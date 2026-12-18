/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/glm5_next/glm5_next_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "device/device_utils.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/utils.h"
#ifdef ENABLE_KUNLUN
#  include "models/quant/kunlun_int8_weight_quant.h"
#endif
#include "utils/indexer_skip_config.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/utils.h"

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
  if (config_->quant_config.expert_dtype == "w4a8_int4") {
    for (const auto& [name, tensor] : host_model_weights) {
      STATUS_CHECK_RETURN(ValidateGlm5NextW4A8HostTensor(name, tensor, *config_));
    }
  }

  std::unordered_map<std::string, Tensor> canonical_weights;
  canonical_weights.reserve(host_model_weights.size());
  for (const auto& [name, tensor] : host_model_weights) {
    canonical_weights.emplace(CanonicalizeName(name), tensor);
  }
#ifdef ENABLE_KUNLUN
  // When enable_lm_head_int8 is set, keep lm_head in untransposed [vocab/tp, hidden] layout so
  // QuantizeWeightToInt8 + KunlunInt8MatMulLayer consume [N, K] directly without a post-load transpose.
  if (runtime_config_.enable_lm_head_int8 && !config_->is_embedding_model && !config_->tie_word_embeddings) {
    auto lm_it = canonical_weights.find("lm_head.weight");
    if (lm_it != canonical_weights.end()) {
      Tensor dev_tensor;
      STATUS_CHECK_RETURN(weight_impl_->SplitOptTrans(lm_it->second, dev_tensor, dev_rank,
                                                      context_->global->GetTensorParallelSize(),
                                                      /*transpose=*/false));
      device_model_weights["lm_head.weight"] = dev_tensor;
      canonical_weights.erase(lm_it);
    }
  }
#endif
  return KimiLinearWeightLoader::ProcessModelWeights(canonical_weights, dev_rank, device_model_weights,
                                                     left_host_weights);
}

Status Glm5NextWeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                     int dev_rank) {
  STATUS_CHECK_RETURN(KimiLinearWeightLoader::PostProcessModelWeights(dev_weights_map, dev_rank));
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_lm_head_int8 && !config_->is_embedding_model && !config_->tie_word_embeddings) {
    const std::string key = "lm_head.weight";
    auto it = dev_weights_map.find(key);
    if (it == dev_weights_map.end()) {
      KLLM_LOG_WARNING << "Glm5Next enable_lm_head_int8: lm_head.weight is absent on this rank; skipping.";
    } else if (it->second.dtype != TYPE_BF16 && it->second.dtype != TYPE_FP16) {
      KLLM_LOG_WARNING << fmt::format("Glm5Next enable_lm_head_int8: skipping {} with dtype {}", key,
                                      static_cast<int>(it->second.dtype));
    } else {
      STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
      KLLM_LOG_INFO << fmt::format("Glm5Next LM head INT8 quantization complete on rank {}: [{}]", dev_rank,
                                   Vector2Str(std::vector<size_t>(dev_weights_map.at(key).shape)));
    }
  }
  if (IsEnvEnabled("KSANA_KDA_INT8_WEIGHT")) {
    size_t quantized_count = 0;
    for (int layer_idx = 0; layer_idx < static_cast<int>(config_->num_layer); ++layer_idx) {
      if (!config_->kimi_linear_config.IsKdaLayer(layer_idx)) continue;
      const std::string prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
      for (const char* suffix : {".fused_qkvbfg_a_proj.weight", ".o_proj.weight"}) {
        const std::string key = prefix + suffix;
        auto it = dev_weights_map.find(key);
        if (it == dev_weights_map.end()) continue;
        if (it->second.dtype != TYPE_BF16 && it->second.dtype != TYPE_FP16) continue;
        STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
        ++quantized_count;
      }
    }
    if (quantized_count == 0) {
      KLLM_LOG_WARNING << fmt::format(
          "Glm5Next KDA INT8 weight quantization quantized 0 tensors on rank {} "
          "(requires KSANA_KDA_FUSED_A=1 / .fused_qkvbfg_a_proj.weight and BF16/FP16 dtype).",
          dev_rank);
    } else {
      KLLM_LOG_INFO << fmt::format("Glm5Next KDA INT8 weight quantization complete on rank {}: {} tensors", dev_rank,
                                   quantized_count);
    }
  }
#endif
  return Status();
}

#if defined(ENABLE_KUNLUN)
// fc_use_transb_layout_ is only ever true on Kunlun (see DeepseekV3WeightLoader's
// constructor), so this packing has no live caller on the other backends.
bool Glm5NextWeightLoader::TryStoreKunlunKdaGemm(const std::string& name, const Tensor& host_tensor, int dev_rank,
                                                 std::unordered_map<std::string, Tensor>& device_weights) {
  if (!fc_use_transb_layout_) {
    return false;
  }
  const int layer_idx = GetLayerIdxFromName(name);
  if (layer_idx < 0 || !config_->kimi_linear_config.IsKdaLayer(layer_idx)) {
    return false;
  }

  const std::string prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
  const std::string name_prefix = prefix + ".";
  if (name.compare(0, name_prefix.size(), name_prefix) != 0) {
    return false;
  }
  const std::string_view suffix(name.data() + name_prefix.size(), name.size() - name_prefix.size());

  const size_t attn_tp_size = context_->global->GetAttentionTensorParallelSize();
  const size_t num_heads = config_->head_num;
  const size_t head_dim = config_->kimi_linear_config.head_dim;
  const size_t hidden_units = config_->hidden_units;
  const size_t channels = num_heads * head_dim;
  const size_t local_heads = num_heads / attn_tp_size;
  const size_t local_channels = local_heads * head_dim;
  Stream& stream = context_->device->GetMemoryManageStream();
  const bool pack_fused_a = IsEnvEnabled("KSANA_KDA_FUSED_A");
  auto fused_a = [&]() -> Tensor& {
    const std::string fused_name = prefix + ".fused_qkvbfg_a_proj.weight";
    auto it = device_weights.find(fused_name);
    if (it == device_weights.end()) {
      const size_t fused_rows = 3 * local_channels + local_heads + 2 * head_dim;
      Tensor created(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16, {fused_rows, hidden_units}, nullptr,
                     &stream);
      MemsetAsync(created.GetPtr<void>(), 0, created.GetTotalBytes(), stream);
      it = device_weights.emplace(fused_name, created).first;
    }
    return it->second;
  };

  if (suffix == "q_proj.weight" || suffix == "k_proj.weight" || suffix == "v_proj.weight") {
    const int qkv_component = suffix == "q_proj.weight" ? 0 : (suffix == "k_proj.weight" ? 1 : 2);
    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16 && host_tensor.shape == std::vector<size_t>({channels, hidden_units}),
        fmt::format("GLM-5-next weight '{}' dtype/shape mismatch", name));
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(host_tensor, shard, dev_rank, attn_tp_size, false));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({local_channels, hidden_units}),
                         fmt::format("GLM-5-next weight '{}' shard layout mismatch", name));
    // Kunlun [N, K]. Separate fused_qkv stays available. KSANA_KDA_FUSED_A also
    // packs [q|k|v|beta|f_a|g_a]; plain bf16 N=6416 matches those pieces.
    const size_t row_bytes = hidden_units * GetTypeSize(DataType::TYPE_BF16);
    if (pack_fused_a) {
      MemcpyAsync(static_cast<char*>(fused_a().GetPtr<void>()) +
                      static_cast<size_t>(qkv_component) * local_channels * row_bytes,
                  shard.GetPtr<void>(), shard.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
    }
    const std::string qkv_name = prefix + ".fused_qkv_proj.weight";
    if (device_weights.find(qkv_name) == device_weights.end()) {
      device_weights[qkv_name] = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16,
                                        {3 * local_channels, hidden_units}, nullptr, &stream);
    }
    MemcpyAsync(static_cast<char*>(device_weights.at(qkv_name).GetPtr<void>()) +
                    static_cast<size_t>(qkv_component) * local_channels * row_bytes,
                shard.GetPtr<void>(), shard.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
    return true;
  }

  if (suffix == "b_proj.weight") {
    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16 && host_tensor.shape == std::vector<size_t>({num_heads, hidden_units}),
        fmt::format("GLM-5-next weight '{}' dtype/shape mismatch", name));
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(host_tensor, shard, dev_rank, attn_tp_size, false));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({local_heads, hidden_units}),
                         fmt::format("GLM-5-next weight '{}' shard layout mismatch", name));
    if (pack_fused_a) {
      const size_t row_bytes = hidden_units * GetTypeSize(DataType::TYPE_BF16);
      MemcpyAsync(static_cast<char*>(fused_a().GetPtr<void>()) + 3 * local_channels * row_bytes, shard.GetPtr<void>(),
                  shard.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
    }
    device_weights[name] = shard;
    return true;
  }

  if (suffix == "f_a_proj.weight" || suffix == "g_a_proj.weight") {
    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16 && host_tensor.shape == std::vector<size_t>({head_dim, hidden_units}),
        fmt::format("GLM-5-next weight '{}' dtype/shape mismatch", name));
    Tensor shard;
    STATUS_CHECK_FAILURE(CopyHostTensorToDevice(host_tensor, dev_rank, shard));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({head_dim, hidden_units}),
                         fmt::format("GLM-5-next weight '{}' replicated layout mismatch", name));
    if (pack_fused_a) {
      const size_t which = suffix == "f_a_proj.weight" ? 0 : 1;
      const size_t row_bytes = hidden_units * GetTypeSize(DataType::TYPE_BF16);
      const size_t row_offset = 3 * local_channels + local_heads + which * head_dim;
      // The device shard matches the checkpoint. A device-to-device copy of these
      // 128 rows into the fused tail does not: the prefix matches and the rest
      // comes back as NaN. Write the host bytes straight into the packed rows.
      char* fused_rows = static_cast<char*>(fused_a().GetPtr<void>()) + row_offset * row_bytes;
      for (size_t row = 0; row < head_dim; ++row) {
        MemcpyAsync(fused_rows + row * row_bytes,
                    static_cast<const char*>(host_tensor.GetPtr<void>()) + row * row_bytes, row_bytes,
                    MEMCPY_HOST_TO_DEVICE, stream);
      }
      // Checkpoint bytes are finite. Compare host, the replicated device shard,
      // and the packed rows before any later GEMM can overwrite the buffer.
    }
    device_weights[name] = shard;
    return true;
  }

  if (suffix == "f_b_proj.weight" || suffix == "g_b_proj.weight") {
    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16 && host_tensor.shape == std::vector<size_t>({channels, head_dim}),
        fmt::format("GLM-5-next weight '{}' dtype/shape mismatch", name));
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(host_tensor, shard, dev_rank, attn_tp_size, false));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({local_channels, head_dim}),
                         fmt::format("GLM-5-next weight '{}' shard layout mismatch", name));
    device_weights[name] = shard;
    return true;
  }

  if (suffix == "o_proj.weight") {
    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16 && host_tensor.shape == std::vector<size_t>({hidden_units, channels}),
        fmt::format("GLM-5-next weight '{}' dtype/shape mismatch", name));
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->TransSplitOptTrans(host_tensor, shard, dev_rank, attn_tp_size, true));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({hidden_units, local_channels}),
                         fmt::format("GLM-5-next weight '{}' shard layout mismatch", name));
    device_weights[prefix + ".o_proj.weight"] = shard;
    return true;
  }
  return false;
}

#endif  // ENABLE_KUNLUN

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

  // 4. Kunlun stores KDA Linear weights as [N, K]. CUDA keeps the Kimi-Linear layout.
#if defined(ENABLE_KUNLUN)
  if (TryStoreKunlunKdaGemm(name, host_tensor, dev_rank, device_weights)) {
    return true;
  }
  // Replicate NextN eh_proj [H, 2H] on every rank in trans_b layout so MTP steps
  // avoid a per-step BKCL AllGather + Permute (only +48 MiB/rank on GLM-5.3-Flash).
  if (fc_use_transb_layout_ && CheckWeightNameEndMatched(name, {".eh_proj.weight"})) {
    Tensor dev_tensor;
    STATUS_CHECK_FAILURE(CopyHostTensorToDevice(host_tensor, dev_rank, dev_tensor));
    device_weights[name] = dev_tensor;
    device_weights[name + ".replicated"] = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT8, {1});
    return true;
  }
#endif

  // 5. q/k/v_conv1d → fused qkv_conv1d in fp32.
  //    The checkpoint stores bf16; this loader keeps it as fp32 storage and the
  //    consumers cast it to bf16 at use. Reading the bf16 bytes as float* instead
  //    would reinterpret the bit patterns and produce garbage KDA output.
  if (CheckWeightNameEndMatched(
          name, {".self_attn.q_conv1d.weight", ".self_attn.k_conv1d.weight", ".self_attn.v_conv1d.weight"})) {
    const int layer_idx = GetLayerIdxFromName(name);
    if (layer_idx < 0 || !config_->kimi_linear_config.IsKdaLayer(layer_idx)) {
      return false;
    }
    const int conv_component = name.find(".q_conv1d.weight") != std::string::npos   ? 0
                               : name.find(".k_conv1d.weight") != std::string::npos ? 1
                                                                                     : 2;
    const size_t attn_tp_size = context_->global->GetAttentionTensorParallelSize();
    const size_t num_heads = config_->head_num;
    const size_t head_dim = config_->kimi_linear_config.head_dim;
    const size_t conv_width = config_->kimi_linear_config.short_conv_kernel_size;
    const size_t channels = num_heads * head_dim;
    const size_t local_channels = (num_heads / attn_tp_size) * head_dim;
    Stream& stream = context_->device->GetMemoryManageStream();

    KLLM_CHECK_WITH_INFO(
        host_tensor.dtype == DataType::TYPE_BF16 &&
            host_tensor.shape == std::vector<size_t>({channels, 1, conv_width}),
        fmt::format("GLM-5-next weight '{}' dtype/shape mismatch", name));
    Tensor source_matrix = host_tensor;
    source_matrix.shape = {channels, conv_width};
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(source_matrix, shard, dev_rank, attn_tp_size, false));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({local_channels, conv_width}),
                         fmt::format("GLM-5-next weight '{}' shard layout mismatch", name));
    if (shard.dtype != DataType::TYPE_FP32) {
      STATUS_CHECK_FAILURE(CastDeviceTensorType(shard, DataType::TYPE_FP32, dev_rank));
    }

    const std::string prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
    const std::string fused_name = prefix + ".qkv_conv1d.weight";
    if (device_weights.find(fused_name) == device_weights.end()) {
      device_weights[fused_name] = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                                          {3 * local_channels, conv_width}, nullptr, &stream);
    }
    const size_t row_offset = static_cast<size_t>(conv_component) * local_channels;
    MemcpyAsync(static_cast<char*>(device_weights.at(fused_name).GetPtr<void>()) +
                    row_offset * conv_width * GetTypeSize(DataType::TYPE_FP32),
                shard.GetPtr<void>(), shard.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
    return true;
  }

  // 6. Remaining KDA tensors (A_log, dt_bias, o_norm) and non-KDA names.
  return KimiLinearWeightLoader::TryProcessCustomWeight(name, host_tensor, dev_rank, device_weights);
}

}  // namespace ksana_llm
