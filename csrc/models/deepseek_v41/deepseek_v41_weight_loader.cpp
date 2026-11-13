/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_weight_loader.h"

#include <algorithm>

#include "models/base/utils.h"
#include "models/quant/kunlun_int8_weight_quant.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/string_utils.h"

namespace ksana_llm {

DeepSeekV41WeightLoader::DeepSeekV41WeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                                 std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : DeepSeekV4WeightLoader(model_config, env, context) {
  deepseek_v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(model_config_);

  // DSpark stages run a smaller MoE than the backbone (128 vs 384 experts), so the count and the
  // per-rank expert window are resolved per layer from BaseModelConfig::NumRoutedExpertsForLayer.
  if (deepseek_v41_config_ != nullptr) {
    if (runtime_config_.mtp_step_num == 0) {
      KLLM_LOG_DEBUG << "deepseek_v41: mtp_step_num=0, DSpark stages are not built; no per-layer expert counts "
                        "to report";
    } else {
      const size_t backbone_experts = deepseek_v41_config_->NumRoutedExpertsForLayer(0);
      const size_t stage_experts =
          deepseek_v41_config_->NumRoutedExpertsForLayer(static_cast<int>(deepseek_v41_config_->num_layer));
      KLLM_CHECK_WITH_INFO(
          stage_experts > 0 && stage_experts <= backbone_experts,
          fmt::format("deepseek_v41: DSpark stages must route over a non-zero number of experts no larger than the "
                      "backbone's, but the config implies {} stage experts against {} backbone experts",
                      stage_experts, backbone_experts));
      const ExpertParallelConfig& expert_parallel_config = deepseek_v41_config_->expert_parallel_config;
      const size_t global_expert_para_size =
          expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
      KLLM_LOG_INFO << fmt::format(
          "deepseek_v41: {} backbone experts, {} experts per DSpark stage, global expert parallel size {}; per-rank "
          "expert windows and the runtime expert count are resolved per layer",
          backbone_experts, stage_experts, global_expert_para_size);
    }
  }
}

DeepSeekV41WeightLoader::~DeepSeekV41WeightLoader() {}

size_t DeepSeekV41WeightLoader::GetSharedExpertTensorParallelSize() const {
  // V4.1 combines shared and routed experts before the node-wide FFN reduction.
  return runtime_config_.enable_full_shared_expert ? 1 : context_->global->GetTensorParallelSize();
}

bool DeepSeekV41WeightLoader::IsV41OwnedWeight(const std::string& weight_name) const {
  static const std::vector<uint32_t> kEmptyCompressRatios;
  const std::vector<uint32_t>& compress_ratios =
      deepseek_v41_config_ != nullptr ? deepseek_v41_config_->dsv4_attn_config.compress_ratios : kEmptyCompressRatios;
  return IsV41OwnedWeightName(weight_name, compress_ratios);
}

Status DeepSeekV41WeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  // The Python plugin owns the vision tower, aligner and image delimiter embeddings, so keep them
  // out of the C++ text backbone. CUDA also keeps the per-layer gate.bias_vl because it participates
  // in C++ MoE expert selection for image-span tokens there.
  weight_names.erase(std::remove_if(weight_names.begin(), weight_names.end(), IsV41VlmWeightName), weight_names.end());

  // The Engram hash table (`engram.embed.*`, ~98 GB per layer) always lives on host: the Engram
  // module mmaps the safetensors files itself (CreateEngram -> LoadEngramLayerWeights) and gathers
  // from there, so nothing downstream needs these tensors. Dropping the names before staging also
  // keeps the shared V4 pre-process from dequantizing the ~3 GB E8M0 table scale into a 12+ GB
  // FP32 host tensor that nobody consumes.
  weight_names.erase(std::remove_if(weight_names.begin(), weight_names.end(), IsV41EngramEmbedWeightName),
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

Status DeepSeekV41WeightLoader::ProcessV41OwnedWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  if (host_model_weights.empty()) {
    return Status();
  }
  KLLM_CHECK_WITH_INFO(deepseek_v41_config_ != nullptr, "deepseek v41 weight loader requires a DeepSeekV41Config");

  for (const auto& [weight_name, host_weight_tensor] : host_model_weights) {
    // `engram.embed.*` is the hashed n-gram table and always stays on host: the Engram module
    // mmaps the safetensors files itself (CreateEngram -> LoadEngramLayerWeights) and gathers from
    // host, so it is never copied to device. These names are normally already dropped by
    // FilterWeightNames; skipping here is a guard so a name that reaches this point through some
    // other path can never fall through to the replicated copy below (a ~98 GB device allocation).
    if (IsV41EngramEmbedWeightName(weight_name)) {
      KLLM_LOG_INFO << fmt::format(
          "V4.1: skipping Engram hash table {} (it stays on host; the Engram module reads it via "
          "mmap); the replicated Engram weights are still loaded",
          weight_name);
      continue;
    }

    // Column-parallel Engram wkv: the projection's output dim (rows of the [N, K] weight) is
    // split across the TP ranks.
    const bool is_engram_wkv_scale = weight_name.find(".engram.wkv.weight_scale_inv") != std::string::npos;
    const bool is_engram_wkv_value =
        !is_engram_wkv_scale && weight_name.find(".engram.wkv.weight") != std::string::npos;
    if (is_engram_wkv_scale || is_engram_wkv_value) {
      KLLM_CHECK_WITH_INFO(deepseek_v41_config_ != nullptr && deepseek_v41_config_->mhc != nullptr,
                           "Engram wkv sharding needs the V4.1 mhc config");
      if (is_engram_wkv_value) {
        const DataType expected_dtype = IsKunlunModel() ? DataType::TYPE_INT8 : DataType::TYPE_FP8_E4M3;
        KLLM_CHECK_WITH_INFO(host_weight_tensor.dtype == expected_dtype,
                             "Engram wkv sharding requires int8 weights on Kunlun or fp8 weights on CUDA");
      } else if (is_engram_wkv_scale) {
        // PreProcessModelWeights has already converted E8M0 scales to fp32; anything else
        // reaching the sharding path would be reinterpreted by the blockwise-fp8 kernels.
        KLLM_CHECK_WITH_INFO(host_weight_tensor.dtype == DataType::TYPE_FP32,
                             "Engram wkv sharding requires fp32 blockwise scales, got a different dtype");
      }
      const size_t tp = context_->global->GetTensorParallelSize();
      const size_t kv_width =
          (static_cast<size_t>(deepseek_v41_config_->mhc->hc_mult) + 1) * deepseek_v41_config_->hidden_units;
      KLLM_CHECK_WITH_INFO(kv_width % tp == 0 && (kv_width / tp) % 64 == 0,
                           fmt::format("Engram wkv cannot be column-sharded at TP{}: kv_width {} must split into "
                                       "64-aligned slices",
                                       tp, kv_width));
      Tensor dev_tensor;
      STATUS_CHECK_RETURN(
          weight_impl_->SplitOptTrans(host_weight_tensor, dev_tensor, dev_rank, tp, /*transpose=*/false));
      device_model_weights[weight_name] = dev_tensor;
      KLLM_LOG_INFO << fmt::format("V4.1: [TP{}] column-sharded Engram wkv tensor: {}, shape: {}", tp, weight_name,
                                   Vector2Str(std::vector<size_t>(dev_tensor.shape)));
      continue;
    }

    // Everything else claimed here is replicated on every rank: the engram projections (the Engram
    // module all-reduces fetched rows instead of sharding) and the standalone compressor
    // projections (the ratio<=1 `wkv`).
    CopyReplicatedWeightToDevice(weight_name, host_weight_tensor, device_model_weights);
    // The bf16 compressor wkv feeds the plain cublas gemm, do transpose here.
    // The KUNLUN trans_b layout keeps [N, K] untransposed, so the permute is CUDA-only.
    if (weight_name.find("compressor.wkv.weight") != std::string::npos &&
        host_weight_tensor.dtype == DataType::TYPE_BF16 && !fc_use_transb_layout_) {
      weight_impl_->PermuteWeight(device_model_weights[weight_name], {1, 0}, dev_rank);
    }
  }
  return Status();
}

Status DeepSeekV41WeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                    int dev_rank,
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

    // Each DSpark stage routes with its own gate, so its row count must match what NumRoutedExpertsForLayer
    // resolves for a draft stage (all stages share the count, hence the first one).
    if (deepseek_v41_config_ != nullptr && weight_name.find(".mtp.") != std::string::npos &&
        weight_name.find(".mlp.gate.weight") != std::string::npos) {
      const size_t expected_rows =
          deepseek_v41_config_->NumRoutedExpertsForLayer(static_cast<int>(deepseek_v41_config_->num_layer));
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

Status DeepSeekV41WeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                        int dev_rank) {
  STATUS_CHECK_RETURN(DeepSeekV4WeightLoader::PostProcessModelWeights(dev_weights_map, dev_rank));

#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_lm_head_int8) {
    // ProcessLmHeadWeight already keeps the TP row slice in [V/tp, hidden] layout on Kunlun.
    // Quantize only after the shared post-processing has finished, before Linear copies the weight
    // and its scale holder. Main and MTP/DSpark forwards then share this same W8A8 head.
    const std::string key = "lm_head.weight";
    auto it = dev_weights_map.find(key);
    if (it == dev_weights_map.end()) {
      KLLM_LOG_WARNING << "DeepSeek V4.1 enable_lm_head_int8: lm_head.weight is absent on this rank; skipping.";
    } else if (it->second.dtype != TYPE_BF16 && it->second.dtype != TYPE_FP16) {
      KLLM_LOG_WARNING << fmt::format("DeepSeek V4.1 enable_lm_head_int8: skipping {} with dtype {}", key,
                                      static_cast<int>(it->second.dtype));
    } else {
      STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
      KLLM_LOG_INFO << fmt::format("DeepSeek V4.1 LM head INT8 quantization complete on rank {}: [{}]", dev_rank,
                                   Vector2Str(std::vector<size_t>(dev_weights_map.at(key).shape)));
    }
  }
#endif
  return Status();
}

}  // namespace ksana_llm
