/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_weight_loader.h"

#include <algorithm>

#include "models/base/utils.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/string_utils.h"
#include "utils/utils.h"

namespace ksana_llm {

DeepSeekV41WeightLoader::DeepSeekV41WeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                                 std::shared_ptr<Environment> env,
                                                 std::shared_ptr<Context> context)
    : DeepSeekV4WeightLoader(model_config, env, context) {
  deepseek_v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(model_config_);

  // The Engram hash table is ~98 GB per layer and its module does not exist yet (Step 4/5), so
  // keeping it resident on device is pure waste until then: only copy it when explicitly asked.
  enable_engram_device_table_ = IsEnvEnabled("ENABLE_DSV41_ENGRAM_DEVICE_TABLE");
  KLLM_LOG_INFO << fmt::format(
      "deepseek_v41: Engram device table {} (set ENABLE_DSV41_ENGRAM_DEVICE_TABLE=1 to load engram.embed.* "
      "onto device)",
      enable_engram_device_table_ ? "enabled" : "disabled");

  // DeepSeek-V4.1 runs a smaller MoE (128 routed experts) inside the DSpark stages than on the
  // backbone (384). The per-layer expert tensors are sized from each stage's own expert count, but
  // the per-rank expert window (expert_map, and the `expert_start_id`/`expert_end_id` it is built
  // from) is still keyed by backbone expert ids and derived from the backbone count. With EP > 1 a
  // DSpark stage would therefore be handed the wrong expert slice — and, since its tensors are now
  // sized from 128, would even write past them — so refuse that combination rather than corrupt it
  // silently. EP == 1 covers every global id, so the stage's own (smaller) id range maps to itself.
  // This is a deliberate delivery boundary, not a bug: expert parallelism is out of scope for this
  // change, which ships tensor-parallel support only.
  // TODO(winminkong): dsv4.1支持开启 dspark+EP
  if (deepseek_v41_config_ != nullptr) {
    const size_t num_experts = deepseek_v41_config_->moe_config.num_experts;
    const size_t dspark_experts = deepseek_v41_config_->dspark_config.RoutedExperts(num_experts);
    if (dspark_experts != num_experts) {
      const ExpertParallelConfig &expert_parallel_config = deepseek_v41_config_->expert_parallel_config;
      const size_t global_expert_para_size =
          expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
      KLLM_CHECK_WITH_INFO(
          global_expert_para_size <= 1,
          fmt::format("deepseek_v41 DSpark layers route over {} experts while the backbone routes over {}; this "
                      "change supports tensor parallelism only, and expert parallel size {} would corrupt them "
                      "because the per-rank expert window (expert_map) is derived from the backbone expert count. "
                      "Run with expert_para_size=1 and expert_world_size=1, or make the expert window per-layer "
                      "first.",
                      dspark_experts, num_experts, global_expert_para_size));
    }
  }
}

DeepSeekV41WeightLoader::~DeepSeekV41WeightLoader() {}

bool DeepSeekV41WeightLoader::IsV41OwnedWeight(const std::string& weight_name) const {
  static const std::vector<uint32_t> kEmptyCompressRatios;
  const std::vector<uint32_t>& compress_ratios =
      deepseek_v41_config_ != nullptr ? deepseek_v41_config_->dsv4_attn_config.compress_ratios
                                            : kEmptyCompressRatios;
  return IsV41OwnedWeightName(weight_name, compress_ratios);
}

Status DeepSeekV41WeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  // Text-only adaptation: the released checkpoint is a VL model, so drop the vision tower, the
  // aligner and the image placeholders before the shared V4 filter runs. `gate.bias_vl` is the
  // per-layer vision routing bias and belongs to the same group. Without this the V4 loader would
  // route all of them through its direct-copy fallback and waste device memory on dead tensors.
  weight_names.erase(std::remove_if(weight_names.begin(), weight_names.end(), IsV41VlmWeightName),
                     weight_names.end());

  return DeepSeekV4WeightLoader::FilterWeightNames(weight_names);
}

void DeepSeekV41WeightLoader::CopyReplicatedWeightToDevice(
    const std::string& weight_name, const Tensor& host_weight_tensor,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, host_weight_tensor.shape, nullptr,
                    &(context_->device->GetMemoryManageStream()));
  MemcpyAsync(dev_tensor.GetPtr<void>(), host_weight_tensor.GetPtr<void>(), host_weight_tensor.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  device_model_weights[weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4.1: [replicated] stored: {}, shape: {}, dtype: {}", weight_name,
                                Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV41WeightLoader::ShardEngramEmbeddingRows(
    const std::string& weight_name, const Tensor& host_weight_tensor, int layer_idx, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  KLLM_CHECK_WITH_INFO(host_weight_tensor.shape.size() == 2,
                       fmt::format("engram weight {} must be 2D, got {} dims", weight_name,
                                   host_weight_tensor.shape.size()));

  const size_t tensor_para_size = context_->global->GetTensorParallelSize();
  const size_t tensor_para_rank = static_cast<size_t>(dev_rank) % tensor_para_size;
  const size_t total_rows = host_weight_tensor.shape[0];
  const size_t cols = host_weight_tensor.shape[1];
  const size_t row_bytes = cols * GetTypeSize(host_weight_tensor.dtype);

  // Same layout as the reference ParallelEngramEmbedding: every rank owns
  // ceil(total_rows / tp) consecutive rows starting at rank * part_rows. The math lives in
  // ComputeRowShard so it is unit-testable without a device.
  const RowShard shard = ComputeRowShard(total_rows, tensor_para_size, tensor_para_rank);
  const size_t part_rows = shard.part_rows;
  const size_t row_start = shard.row_start;
  const size_t local_rows = shard.local_rows;

  Tensor dev_tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, {part_rows, cols}, nullptr,
                    &(context_->device->GetMemoryManageStream()));
  if (local_rows > 0) {
    MemcpyAsync(dev_tensor.GetPtr<void>(), host_weight_tensor.GetPtr<void>() + row_start * row_bytes,
                local_rows * row_bytes, MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  }
  // The tail of the last rank is never looked up (the lookup masks out-of-range bucket ids), but
  // zero it so the resident bytes are deterministic.
  if (part_rows > local_rows) {
    std::vector<char> zeros((part_rows - local_rows) * row_bytes, 0);
    MemcpyAsync(dev_tensor.GetPtr<void>() + local_rows * row_bytes, zeros.data(), zeros.size(),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  }

  device_model_weights[weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format(
      "V4.1: Dev_rank: {}, [Engram embed shard] layer: {}, stored: {}, rows [{}, {}) of {}, shape: {}, dtype: {}",
      dev_rank, layer_idx, weight_name, row_start, row_start + local_rows, total_rows,
      Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

Status DeepSeekV41WeightLoader::ProcessV41OwnedWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  if (host_model_weights.empty()) {
    return Status();
  }
  KLLM_CHECK_WITH_INFO(deepseek_v41_config_ != nullptr,
                       "deepseek v41 weight loader requires a DeepSeekV41Config");

  for (const auto& [weight_name, host_weight_tensor] : host_model_weights) {
    // `engram.embed.{weight,weight_scale_inv}` is the hashed n-gram table and is the only sharded
    // Engram weight. Loading it onto device is opt-in (`ENABLE_DSV41_ENGRAM_DEVICE_TABLE`): it is
    // ~98 GB per layer and the Engram module does not exist yet (Step 4/5), so while the switch is
    // off the table is skipped here and only the replicated Engram weights below are loaded.
    if (IsV41EngramEmbedWeightName(weight_name)) {
      if (!enable_engram_device_table_) {
        KLLM_LOG_INFO << fmt::format(
            "V4.1: skipping Engram hash table {} (set ENABLE_DSV41_ENGRAM_DEVICE_TABLE=1 to load it); the "
            "replicated Engram weights are still loaded",
            weight_name);
      } else {
        const int layer_idx = GetLayerIdxFromName(weight_name);
        KLLM_CHECK_WITH_INFO(layer_idx >= 0,
                             fmt::format("cannot resolve layer index from engram weight: {}", weight_name));
        if (deepseek_v41_config_->engram_config.Enabled()) {
          // Cross-check the checkpoint against config.json: a mismatch here means the row shard would
          // be computed against the wrong table size.
          const size_t expected_rows = deepseek_v41_config_->engram_config.NumEmbeddingsForLayer(layer_idx);
          KLLM_CHECK_WITH_INFO(expected_rows == 0 || expected_rows == host_weight_tensor.shape[0],
                               fmt::format("engram table size mismatch on layer {}: config.json says {} rows, "
                                           "weight {} has {} rows",
                                           layer_idx, expected_rows, weight_name, host_weight_tensor.shape[0]));
        }
        ShardEngramEmbeddingRows(weight_name, host_weight_tensor, layer_idx, dev_rank, device_model_weights);
      }
      continue;
    }

    // Everything else claimed here is replicated on every rank: `engram.wkv.{weight,weight_scale_inv}`,
    // `engram.q_weight`, `engram.k_weight` (the Engram module all-reduces the fetched rows instead of
    // sharding the projection) and the un-fused compressor `wkv` of the ratio<=1 layers.
    if (weight_name.find("compressor.wkv") != std::string::npos) {
      KLLM_LOG_INFO << fmt::format(
          "V4.1: layer {} keeps a standalone compressor wkv (compress_ratio <= 1); loaded replicated without "
          "fusing it into wkv_gate",
          GetLayerIdxFromName(weight_name));
    }
    CopyReplicatedWeightToDevice(weight_name, host_weight_tensor, device_model_weights);
  }
  return Status();
}

Status DeepSeekV41WeightLoader::ProcessModelWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights,
    std::unordered_map<std::string, Tensor>& left_host_weights) {
  // The V4 loader already knows how to load (or fall back to a direct copy for) every other tensor
  // of this checkpoint, including the renamed DSpark MTP weights and the compressor fusion for the
  // ratio>1 layers. Peel the V4.1-owned tensors out first and hand it the rest: none of them are MoE
  // experts, so this cannot break the per-layer expert grouping the V4 loader relies on.
  std::unordered_map<std::string, Tensor> v4_weights;
  std::unordered_map<std::string, Tensor> v41_weights;
  for (const auto& [weight_name, weight_tensor] : host_model_weights) {
    if (IsV41OwnedWeight(weight_name)) {
      v41_weights.emplace(weight_name, weight_tensor);
      continue;
    }

    // Every DSpark stage routes with its own gate, so the gate's row count must equal the stage's
    // expert count: that is what keeps top-k inside the slots the stage owns (and it also catches a
    // checkpoint whose MTP MoE is smaller than the config declares).
    if (deepseek_v41_config_ != nullptr && weight_name.find(".mtp.") != std::string::npos &&
        weight_name.find(".mlp.gate.weight") != std::string::npos) {
      const size_t backbone_num_experts = deepseek_v41_config_->moe_config.num_experts;
      const size_t expected_rows = deepseek_v41_config_->dspark_config.RoutedExperts(backbone_num_experts);
      KLLM_CHECK_WITH_INFO(
          weight_tensor.shape[0] == expected_rows,
          fmt::format("deepseek_v41: DSpark gate {} has {} rows but the stage is expected to route over {} experts "
                      "(dspark_n_routed_experts={}); top-k could select expert slots the stage does not own",
                      weight_name, weight_tensor.shape[0], expected_rows,
                      deepseek_v41_config_->dspark_config.dspark_n_routed_experts));
    }

    v4_weights.emplace(weight_name, weight_tensor);
  }

  STATUS_CHECK_RETURN(
      DeepSeekV4WeightLoader::ProcessModelWeights(v4_weights, dev_rank, device_model_weights, left_host_weights));
  return ProcessV41OwnedWeights(v41_weights, dev_rank, device_model_weights);
}

}  // namespace ksana_llm
