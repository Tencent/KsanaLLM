/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/glm5_next/glm5_next_weight_loader.h"

#include <cstring>

#include "model_loader/model_loader_utils.h"
#include "models/base/utils.h"
#include "utils/indexer_skip_config.h"
#include "utils/logger.h"

namespace ksana_llm {

Tensor Glm5NextWeightLoader::CastHostTensorToFp32Device(const Tensor& host_tensor, const std::string& name,
                                                        int dev_rank) {
  Tensor dev_tensor;
  STATUS_CHECK_FAILURE(CopyHostTensorToDevice(host_tensor, dev_rank, dev_tensor));
  if (host_tensor.dtype != DataType::TYPE_FP32) {
    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16,
        fmt::format("weight '{}' has unsupported dtype {}, expected fp32/bf16", name, host_tensor.dtype));
    STATUS_CHECK_FAILURE(CastDeviceTensorType(dev_tensor, TYPE_FP32, dev_rank));
  }
  return dev_tensor;
}

Glm5NextWeightLoader::Glm5NextWeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                           std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : KimiLinearWeightLoader(model_config, env, context),
      config_(std::dynamic_pointer_cast<Glm5NextConfig>(model_config_)) {
  KLLM_CHECK_WITH_INFO(config_ != nullptr, "Glm5NextWeightLoader requires Glm5NextConfig");
}

std::string Glm5NextWeightLoader::CanonicalizeName(const std::string& name) {
  constexpr const char* kLmPrefix = "model.language_model.";
  std::string canonical = name;
  if (canonical.compare(0, strlen(kLmPrefix), kLmPrefix) == 0) {
    canonical = "model." + canonical.substr(strlen(kLmPrefix));
  }
  // The model code and the DeepSeek loader expect the singular form.
  static constexpr const char* kPlural = ".mlp.shared_experts.";
  static constexpr const char* kSingular = ".mlp.shared_expert.";
  for (size_t pos = canonical.find(kPlural); pos != std::string::npos; pos = canonical.find(kPlural, pos)) {
    canonical.replace(pos, strlen(kPlural), kSingular);
    pos += strlen(kSingular);
  }
  return canonical;
}

Status Glm5NextWeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  const std::vector<std::string> skip_list = {"self_attn.rotary_emb.inv_freq", "rotary_emb.inv_freq", "model.visual."};

  const int lower_layer_idx = pipeline_config_.lower_layer_idx;
  const int upper_layer_idx = pipeline_config_.upper_layer_idx;
  const int lower_nextn_layer_idx = pipeline_config_.lower_nextn_layer_idx;
  const int upper_nextn_layer_idx = pipeline_config_.upper_nextn_layer_idx;

  const std::unordered_set<int> indexer_skip_layers =
      GetIndexerSkipLayers(config_->num_layer, config_->num_nextn_predict_layers, config_->dsa_config);

  for (auto it = weight_names.begin(); it != weight_names.end();) {
    if (CheckWeightNameMatched(*it, skip_list, false)) {
      it = weight_names.erase(it);
      continue;
    }

    // Layer ranges are computed on the canonical name; the parent's
    // GetLayerIdxFromName regex full-matches "model.layers.N.*" only.
    const std::string canonical = CanonicalizeName(*it);
    const int layer_idx = GetLayerIdxFromName(canonical);
    // NextN uses RMSNorm (not mHC) and reuses the main embed / lm_head.
    if (layer_idx >= static_cast<int>(config_->num_layer) &&
        (runtime_config_.mtp_step_num == 0 || !context_->global->IsSamplingNode() ||
         layer_idx >= static_cast<int>(config_->num_layer + config_->num_nextn_predict_layers) ||
         CheckWeightNameMatched(canonical, {".hc_attn_", ".hc_ffn_", ".embed_tokens.", "shared_head.head"}, false))) {
      it = weight_names.erase(it);
      continue;
    }

    // Skip some layers in distributed mode.
    if (lower_layer_idx >= 0 && upper_layer_idx >= 0) {
      if (layer_idx >= 0 && ((layer_idx < lower_layer_idx || layer_idx > upper_layer_idx) &&
                             (layer_idx < lower_nextn_layer_idx || layer_idx > upper_nextn_layer_idx))) {
        it = weight_names.erase(it);
        continue;
      }
      // Skip nextn layer in distributed non-sampling node.
      if (layer_idx >= 0 && !context_->global->IsSamplingNode() &&
          (layer_idx >= lower_nextn_layer_idx && layer_idx <= upper_nextn_layer_idx)) {
        it = weight_names.erase(it);
        continue;
      }
    }

    // Skip the weights of unused indexers (empty for GLM defaults; kept for
    // env overrides KLLM_INDEX_TOPK_PATTERN / _FREQ / _OFFSET).
    if (indexer_skip_layers.count(layer_idx)) {
      if (CheckWeightNameMatched(canonical, {fmt::format("model.layers.{}.self_attn.indexer.", layer_idx)},
                                 MatchMode::PartialMatch)) {
        it = weight_names.erase(it);
        continue;
      }
    }

    if (!context_->global->IsStandalone()) {
      // Skip embedding on non-master nodes.
      if (context_->global->IsDistributedWorker() &&
          !(context_->global->IsSamplingNode() && runtime_config_.mtp_step_num > 0)) {
        if (CheckWeightNameMatched(canonical, {"model.embed_tokens.weight"}, true)) {
          it = weight_names.erase(it);
          continue;
        }
      }

      // Skip lm_head/final_norm if not tail mode.
      if (!context_->global->IsDistributedLastWorker()) {
        if (CheckWeightNameMatched(canonical, {"lm_head.weight"}, true) ||
            CheckWeightNameMatched(canonical, {"model.norm.weight"}, true)) {
          it = weight_names.erase(it);
          continue;
        }
      }
    }
    ++it;
  }
  return Status();
}

Status Glm5NextWeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                 int dev_rank,
                                                 std::unordered_map<std::string, Tensor>& device_model_weights,
                                                 std::unordered_map<std::string, Tensor>& left_host_weights) {
  // Tensor is a lightweight handle, so copying the map is cheap. Weights that
  // are already canonical pass through unchanged.
  std::unordered_map<std::string, Tensor> canonical_weights;
  canonical_weights.reserve(host_model_weights.size());
  for (const auto& [name, tensor] : host_model_weights) {
    canonical_weights.emplace(CanonicalizeName(name), tensor);
  }
  return KimiLinearWeightLoader::ProcessModelWeights(canonical_weights, dev_rank, device_model_weights,
                                                     left_host_weights);
}

bool Glm5NextWeightLoader::TryProcessCustomWeight(const std::string& name, const Tensor& host_tensor, int dev_rank,
                                                  std::unordered_map<std::string, Tensor>& device_weights) {
  // Names here are canonical: the "model.language_model." prefix has been
  // stripped by ProcessModelWeights before the parent dispatches to us.

  // 1. Hyper-connection weights: replicated raw copy, no split/transpose
  //    (same treatment as DeepSeek-V4). GLM has no hc_head_* tensors.
  //    Unlike DeepSeek-V4 (fp32 checkpoint), GLM-5.3-Flash ships hc_*_fn in
  //    bf16; the mhc GEMM/kernels require fp32, so cast before upload.
  if (name.find(".hc_attn_") != std::string::npos || name.find(".hc_ffn_") != std::string::npos) {
    device_weights[name] = CastHostTensorToFp32Device(host_tensor, name, dev_rank);
    return true;
  }

  // 2. DSA indexer k-pool compression weights (sparse-attention layers).
  if (CheckWeightNameEndMatched(name, {".self_attn.indexer.index_kpool_compress_ape"})) {
    // The kpool kernels read the APE table as fp32, but the checkpoint ships
    // it in bf16.
    device_weights[name] = CastHostTensorToFp32Device(host_tensor, name, dev_rank);
    return true;
  }
  if (CheckWeightNameEndMatched(name, {".self_attn.indexer.index_kpool_compress_gate"})) {
    Tensor dev_tensor;
    CopyHostTensorToDevice(host_tensor, dev_rank, dev_tensor);
    if (!fc_use_transb_layout_) {
      weight_impl_->PermuteWeight(dev_tensor, {1, 0}, dev_rank);
    }
    device_weights[name] = dev_tensor;
    return true;
  }

  // 3. GLM ships A_log as 1-D [num_heads]; reshape to the Kimi-Linear
  //    [1, 1, num_heads, 1] layout and delegate the split/sharding to the
  //    parent handler.
  if (CheckWeightNameEndMatched(name, {".self_attn.A_log"}) &&
      host_tensor.shape == std::vector<size_t>({config_->head_num})) {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_FP32,
                         fmt::format("GLM-5-next weight '{}' dtype mismatch", name));
    Tensor reshaped = host_tensor;
    reshaped.shape = {1, 1, config_->head_num, 1};
    return KimiLinearWeightLoader::TryProcessCustomWeight(name, reshaped, dev_rank, device_weights);
  }

  // 4. KDA layers -> Kimi-Linear handler; MLA/MoE/indexer/MTP fall through to
  //    the DeepSeek parent.
  return KimiLinearWeightLoader::TryProcessCustomWeight(name, host_tensor, dev_rank, device_weights);
}

}  // namespace ksana_llm
