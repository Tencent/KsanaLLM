/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/qwen3_5_weight_loader.h"

#include <memory>

#ifdef ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <string>

#include "device/device_types.h"
#include "device/device_utils.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/utils.h"
#include "models/quant/kunlun_int8_weight_quant.h"  // QuantizeWeightToInt8（enable_gdn_int8 的 W 侧）
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

bool HasValidQwenInt8ChannelScales(const Tensor& weight, const Tensor& scales) {
  if (weight.dtype != TYPE_INT8 || scales.dtype != TYPE_FP32 || (weight.shape.size() != 2 && weight.shape.size() != 3))
    return false;
  for (size_t dimension : weight.shape)
    if (dimension == 0) return false;
  auto expected = weight.shape;
  expected.back() = 1;
  return scales.shape == expected;
}

Qwen35WeightLoader::Qwen35WeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                         std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : BaseModelWeightLoader(model_config, env, context),
      common_weight_loader_(std::make_shared<CommonModelWeightLoader>(model_config, env, context)) {
  env->GetPipelineConfig(pipeline_config_);
  env->GetRuntimeConfig(runtime_config_);
  tp_ = runtime_config_.parallel_basic_config.tensor_parallel_size;
  attn_tp_ = context_->global->GetAttentionTensorParallelSize();
  weight_method_ = std::make_shared<WeightMethod>(common_weight_loader_, tp_);
}

Status Qwen35WeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  // 仅 MTP 启用且为本采样节点时保留 mtp.* 权重（重映射为 model.layers.{num_layer}.*）。
  const bool mtp_enabled = pipeline_config_.lower_nextn_layer_idx >= 0;
  const bool is_sampling_node = context_->global->IsSamplingNode();
  auto qwen3_5_config = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  const bool tie_word_embeddings = qwen3_5_config && qwen3_5_config->tie_word_embeddings;
  // 采样节点（尾节点）保留 embed_tokens：tie 时由它物化 lm_head，MTP 草稿模型的 embedding 也读它。
  const bool tail_keeps_embed = context_->global->IsDistributedLastWorker() && (tie_word_embeddings || mtp_enabled);
  const std::vector<std::string> skip_list = {"model.visual."};
  const std::vector<std::string> master_only_list = {"model.embed_tokens.weight",
                                                     "model.language_model.embed_tokens.weight"};
  const std::vector<std::string> tail_only_list = {"lm_head.weight"};

  const int lower_layer_idx = pipeline_config_.lower_layer_idx;
  const int upper_layer_idx = pipeline_config_.upper_layer_idx;

  for (auto it = weight_names.begin(); it != weight_names.end();) {
    if (CheckWeightNameMatched(*it, skip_list, MatchMode::PartialMatch)) {
      it = weight_names.erase(it);
      continue;
    }
    if (it->find("mtp.") == 0) {
      if (!(mtp_enabled && is_sampling_node)) {
        it = weight_names.erase(it);
        continue;
      }
      ++it;
      continue;
    }

    if (lower_layer_idx >= 0 && upper_layer_idx >= 0) {
      const int layer_idx = GetLayerIdxFromName(*it);
      if (layer_idx >= 0 && (layer_idx < lower_layer_idx || layer_idx > upper_layer_idx)) {
        it = weight_names.erase(it);
        continue;
      }
    }

    if (!context_->global->IsStandalone()) {
      if (context_->global->IsDistributedWorker()) {
        if (!tail_keeps_embed && CheckWeightNameMatched(*it, master_only_list, false)) {
          it = weight_names.erase(it);
          continue;
        }
      }
      if (!context_->global->IsDistributedLastWorker()) {
        if (CheckWeightNameMatched(*it, tail_only_list, false)) {
          it = weight_names.erase(it);
          continue;
        }
      }
    }
    ++it;
  }
  return Status();
}

Status Qwen35WeightLoader::PreProcessModelWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights) {
  (void)host_model_weights;
  return Status();
}

std::string Qwen35WeightLoader::StripLanguageModelPrefix(const std::string& key) {
  constexpr const char* kLmPrefix = "model.language_model.";
  if (key.compare(0, std::strlen(kLmPrefix), kLmPrefix) == 0) {
    return std::string("model.") + key.substr(std::strlen(kLmPrefix));
  }
  return key;
}

std::string Qwen35WeightLoader::RemapMtpLayers(const std::string& key) {
  auto qwen3_5_config = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  if (!qwen3_5_config) {
    return key;
  }
  constexpr const char* kMtpLayersPrefix = "mtp.layers.0.";
  if (key.compare(0, std::strlen(kMtpLayersPrefix), kMtpLayersPrefix) == 0) {
    // mtp.layers.0.<suffix> -> model.layers.{num_layer}.<suffix>
    return fmt::format("model.layers.{}.{}", static_cast<int>(qwen3_5_config->num_layer),
                       key.substr(std::strlen(kMtpLayersPrefix)));
  }
  return key;
}

Status Qwen35WeightLoader::ProcessCommonWeights(
    const std::string& canonical_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  if (IsW8A8() && CheckWeightNameEndMatched(canonical_name,
                                            {".self_attn.o_proj.weight_scale", ".linear_attn.out_proj.weight_scale"})) {
    device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
    return Status();
  }

  // FP8 scale 随权重同 TP 方式分裂；GDN scale 走 LoadLinearAttnWeight，其余按 key 分裂。
  if (CheckWeightNameMatched(canonical_name, {".weight_scale_inv"}, MatchMode::PartialMatch)) {
    // EP>1 时 expert 的 scale 交回 MoE loader 的 expert 分支按 moe_tp 直存，不按全局 tp 切。
    if (runtime_config_.parallel_basic_config.expert_world_size *
                runtime_config_.parallel_basic_config.expert_parallel_size >
            1 &&
        CheckWeightNameMatched(canonical_name, {".mlp.experts."}, MatchMode::PartialMatch)) {
      return Status(RET_MODEL_LOAD_FAILED, "unhandled");
    }
    if (CheckWeightNameMatched(canonical_name, {".linear_attn."}, MatchMode::PartialMatch)) {
      LoadLinearAttnWeight(canonical_name, host_weight_tensor, device_model_weights, dev_rank);
      return Status();
    }
    // o_proj/down_proj 输出维并行取 ColPara，其余 RowPara；FA 权重用 attn_tp_ 分裂。
    const bool is_attn = CheckWeightNameMatched(canonical_name, {".self_attn."}, MatchMode::PartialMatch);
    const bool is_col = CheckWeightNameMatched(
        canonical_name, {".self_attn.o_proj.weight_scale_inv", ".down_proj.weight_scale_inv"},
        MatchMode::PartialMatch);
    const TensorParallelMode m = is_col ? TensorParallelMode::ColPara : TensorParallelMode::RowPara;
    device_model_weights[canonical_name] =
        common_weight_loader_->TensorParallelSplit(host_weight_tensor, dev_rank, is_attn ? attn_tp_ : tp_, m);
    return Status();
  }

  if (CheckWeightNameMatched(canonical_name, {".linear_attn."}, MatchMode::PartialMatch)) {
    LoadLinearAttnWeight(canonical_name, host_weight_tensor, device_model_weights, dev_rank);
    return Status();
  }

  if (CheckWeightNameMatched(canonical_name, {".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"},
                             MatchMode::PartialMatch)) {
    // q_proj 含 attn_output_gate 折叠的 [q|gate] 行，PostProcess 再解交织。
    device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
        host_weight_tensor, dev_rank, attn_tp_, TensorParallelMode::RowPara);
    return Status();
  }
  if (CheckWeightNameMatched(canonical_name, {".self_attn.o_proj"}, MatchMode::PartialMatch)) {
    device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
        host_weight_tensor, dev_rank, attn_tp_, TensorParallelMode::ColPara);
    return Status();
  }
  if (CheckWeightNameMatched(canonical_name, {".self_attn.q_norm", ".self_attn.k_norm"}, MatchMode::PartialMatch)) {
    LoadShiftedNormWeight(canonical_name, host_weight_tensor, dev_rank, device_model_weights);
    // HF 名为 q_norm/k_norm，CommonAttention 查 query_layernorm/key_layernorm，加别名。
    RegisterFaLayerNormAlias(canonical_name, device_model_weights);
    return Status();
  }

  if (CheckWeightNameMatched(canonical_name, {"input_layernorm", "post_attention_layernorm", "model.norm.weight"},
                             MatchMode::PartialMatch)) {
    LoadShiftedNormWeight(canonical_name, host_weight_tensor, dev_rank, device_model_weights);
    return Status();
  }

  if (canonical_name == "model.embed_tokens.weight") {
    // embed 只在 master 落地；尾节点只在 MTP 草稿模型需要时保留。
    if (!context_->global->IsDistributedWorker() ||
        (context_->global->IsDistributedLastWorker() && pipeline_config_.lower_nextn_layer_idx >= 0)) {
      weight_method_->GetCommonMethod()->load_embed_tokens(device_model_weights, canonical_name, host_weight_tensor,
                                                            dev_rank);
    }

    // tie：lm_head 复用同一 host 张量，只有采样节点（尾节点）用它。
    auto qwen3_5_config = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
    if (qwen3_5_config && qwen3_5_config->tie_word_embeddings &&
        (context_->global->IsDistributedLastWorker() || context_->global->IsStandalone())) {
      weight_method_->GetCommonMethod()->load_lm_head(device_model_weights, "lm_head.weight", host_weight_tensor,
                                                       dev_rank);
    }
    return Status();
  }
  if (canonical_name == "lm_head.weight") {
    weight_method_->GetCommonMethod()->load_lm_head(device_model_weights, canonical_name, host_weight_tensor,
                                                     dev_rank);
    return Status();
  }

  // MTP 顶层权重保留 mtp.* 原名（mtp.layers.0.* 已在上面重映射）。
  if (canonical_name == "mtp.pre_fc_norm_embedding.weight" ||
      canonical_name == "mtp.pre_fc_norm_hidden.weight" ||
      canonical_name == "mtp.norm.weight") {
    LoadShiftedNormWeight(canonical_name, host_weight_tensor, dev_rank, device_model_weights);
    return Status();
  }
  if (canonical_name == "mtp.fc.weight") {
    // [H, 2H] 投影：dim0 按 TP 分裂再转置为 [2H, H/TP]（eh_proj 契约）。
    Tensor fc_dev;
    common_weight_loader_->SplitOptTrans(host_weight_tensor, fc_dev, dev_rank, tp_, /*transpose=*/true);
    device_model_weights[canonical_name] = std::move(fc_dev);
    return Status();
  }
  return Status(RET_MODEL_LOAD_FAILED, "unhandled");
}

Status Qwen35WeightLoader::LoadShiftedNormWeight(const std::string& canonical_name,
                                                  const Tensor& host_weight_tensor, int dev_rank,
                                                  std::unordered_map<std::string, Tensor>& device_model_weights) {
  // host 权重可能是 safetensors 只读 mmap 视图，不能原地 +1：拷贝进 shifted_host_tensors_
  // （保活到 MoveToDevice 异步上卡完成），再 +1 后上卡。
  Tensor shifted(MemoryLocation::LOCATION_HOST, host_weight_tensor.dtype, host_weight_tensor.shape);
  std::memcpy(shifted.GetPtr<void>(), host_weight_tensor.GetPtr<void>(), host_weight_tensor.GetTotalBytes());
  AddOneToRmsNormWeightInPlace(shifted);
  shifted_host_tensors_.push_back(shifted);
  device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(shifted, dev_rank);
  return Status();
}

Status Qwen35WeightLoader::LoadLinearAttnWeight(
    const std::string& weight_name, const Tensor& weight_tensor,
    std::unordered_map<std::string, Tensor>& device_model_weights, int dev_rank) {
  auto qwen_cfg = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  const int num_kh = static_cast<int>(qwen_cfg ? qwen_cfg->linear_num_key_heads : 16);
  const int num_vh = static_cast<int>(qwen_cfg ? qwen_cfg->linear_num_value_heads : 48);
  const int hk = static_cast<int>(qwen_cfg ? qwen_cfg->linear_key_head_dim : 128);
  const int hv = static_cast<int>(qwen_cfg ? qwen_cfg->linear_value_head_dim : 128);
  const size_t type_size = GetTypeSize(weight_tensor.dtype);
  const size_t conv_dim = 2 * static_cast<size_t>(num_kh) * hk + static_cast<size_t>(num_vh) * hv;

  if (attn_tp_ > 1 && (CheckWeightNameMatched(weight_name, {".in_proj_qkv."}, MatchMode::PartialMatch) ||
                          CheckWeightNameMatched(weight_name, {".conv1d."}, MatchMode::PartialMatch))) {
    const size_t rows = weight_tensor.shape[0];
    const size_t kg = static_cast<size_t>(num_kh) * hk * rows / conv_dim;
    const size_t vg = static_cast<size_t>(num_vh) * hv * rows / conv_dim;
    KLLM_CHECK_WITH_INFO(kg % attn_tp_ == 0 && vg % attn_tp_ == 0,
                         fmt::format("GDN {} rows Q/K={} V={} not divisible by attn_tp={}", weight_name, kg, vg,
                                     attn_tp_));
    const size_t kl = kg / attn_tp_;
    const size_t vl = vg / attn_tp_;

    std::vector<size_t> trail(weight_tensor.shape.begin() + 1, weight_tensor.shape.end());
    std::vector<size_t> merged_shape = {kl * 2 + vl};
    merged_shape.insert(merged_shape.end(), trail.begin(), trail.end());
    Tensor merged(MemoryLocation::LOCATION_DEVICE, weight_tensor.dtype, merged_shape);

    size_t row_bytes = type_size;
    for (size_t d = 1; d < weight_tensor.shape.size(); ++d)
      row_bytes *= weight_tensor.shape[d];

    const size_t rank_off = static_cast<size_t>(dev_rank % attn_tp_);
    size_t dst_row = 0;

    auto copy_to_merged = [&](size_t start, size_t local) {
      const void* src = static_cast<const uint8_t*>(weight_tensor.GetPtr<void>()) +
                        (start + rank_off * local) * row_bytes;
      Memcpy2DAsync(static_cast<uint8_t*>(merged.GetPtr<void>()) + dst_row * row_bytes,
                    row_bytes, src, row_bytes, row_bytes, local, MEMCPY_HOST_TO_DEVICE,
                    context_->device->GetMemoryManageStream());
      dst_row += local;
    };

    copy_to_merged(0, kl);               // Q
    copy_to_merged(kg, kl);              // K
    copy_to_merged(kg * 2, vl);          // V

    device_model_weights[weight_name] = std::move(merged);
    return Status();
  }

  if (CheckWeightNameMatched(weight_name, {".conv1d.weight"}, MatchMode::PartialMatch)) {
    device_model_weights[weight_name] = common_weight_loader_->MoveToDevice(weight_tensor, dev_rank);
    return Status();
  }

  TensorParallelMode tp_mode;
  if (CheckWeightNameMatched(weight_name, {".out_proj."}, MatchMode::PartialMatch)) {
    tp_mode = TensorParallelMode::ColPara;
  } else if (CheckWeightNameMatched(weight_name, {".norm."}, MatchMode::PartialMatch)) {
    device_model_weights[weight_name] = common_weight_loader_->MoveToDevice(weight_tensor, dev_rank);
    return Status();
  } else {
    tp_mode = TensorParallelMode::RowPara;
  }

  device_model_weights[weight_name] =
      common_weight_loader_->TensorParallelSplit(weight_tensor, dev_rank, attn_tp_, tp_mode);
  return Status();
}

Status Qwen35WeightLoader::CastGdnFp32ParamsAndTargetDtype(
    std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank, DataType target_dtype) {
  for (auto& [name, dev_tensor] : dev_weights_map) {
    if (!(dev_tensor.dtype == DataType::TYPE_FP16 || dev_tensor.dtype == DataType::TYPE_BF16 ||
          dev_tensor.dtype == DataType::TYPE_FP32)) {
      continue;
    }
    if (name.find("weight_scale") != std::string::npos) {
      STATUS_CHECK_RETURN(common_weight_loader_->CastDeviceTensorType(dev_tensor, DataType::TYPE_FP32, dev_rank));
      continue;
    }
    if (name.find(".linear_attn.A_log") != std::string::npos ||
        name.find(".linear_attn.dt_bias") != std::string::npos) {
      if (dev_tensor.dtype != DataType::TYPE_FP32) {
        KLLM_LOG_DEBUG << fmt::format("Force FP32 GDN scalar {} from {}", name, dev_tensor.dtype);
        STATUS_CHECK_RETURN(common_weight_loader_->CastDeviceTensorType(dev_tensor, DataType::TYPE_FP32, dev_rank));
      }
      continue;
    }
    if (dev_tensor.dtype != target_dtype) {
      KLLM_LOG_DEBUG << fmt::format("Cast weight {} from {} to {}", name, dev_tensor.dtype, target_dtype);
      STATUS_CHECK_RETURN(common_weight_loader_->CastDeviceTensorType(dev_tensor, target_dtype, dev_rank));
    }
  }
  return Status();
}

bool Qwen35WeightLoader::IsW8A8() const {
  const auto config = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  return config && config->quant_config.method == QUANT_W8A8_DCU;
}

Status Qwen35WeightLoader::BindGdnInt8WeightScales(std::unordered_map<std::string, Tensor>& weights) {
  if (!IsW8A8()) return Status();
  std::vector<std::pair<Tensor*, Tensor*>> bindings;
  for (auto& [name, tensor] : weights) {
    if (tensor.dtype != TYPE_INT8 || name.find(".linear_attn.") == std::string::npos ||
        !CheckWeightNameEndMatched(name, {".weight"}))
      continue;
    auto scale = weights.find(name + "_scale");
    if (tensor.shape.size() != 2 || scale == weights.end() || !HasValidQwenInt8ChannelScales(tensor, scale->second)) {
      return Status(RET_MODEL_LOAD_FAILED, "Qwen INT8 GDN requires FP32 [N,1] channel scale: " + name);
    }
    bindings.emplace_back(&tensor, &scale->second);
  }
  // Validate the whole set before changing bindings.
  for (const auto& [weight, scale] : bindings) weight->weight_scales = scale;
  return Status();
}

Status Qwen35WeightLoader::MergeInt8Projections(std::unordered_map<std::string, Tensor>& weights,
                                                const std::string& first, const std::string& second,
                                                const std::string& merged, int dev_rank) {
  for (const auto& key : {first, second}) {
    const auto w = weights.find(key), s = weights.find(key + "_scale");
    if (w == weights.end() || s == weights.end() || w->second.shape.size() != 2 ||
        !HasValidQwenInt8ChannelScales(w->second, s->second)) {
      return Status(RET_MODEL_LOAD_FAILED, "Invalid INT8 projection/FP32 channel scale: " + key);
    }
  }
  if (weights.at(first).shape[1] != weights.at(second).shape[1]) {
    return Status(RET_MODEL_LOAD_FAILED, "INT8 projection fusion requires equal input dimensions: " + merged);
  }
  // Retain source storage until AutoMergeWeight's asynchronous copies finish.
  const std::vector<Tensor> sources = {weights.at(first), weights.at(second), weights.at(first + "_scale"),
                                       weights.at(second + "_scale")};
  const Status weight_status = common_weight_loader_->AutoMergeWeight({first, second}, merged, weights, dev_rank);
  if (!weight_status.OK()) {
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return weight_status;
  }
  const Status scale_status = common_weight_loader_->AutoMergeWeight({first + "_scale", second + "_scale"},
                                                                     merged + "_scale", weights, dev_rank);
  StreamSynchronize(context_->device->GetMemoryManageStream());
  STATUS_CHECK_RETURN(scale_status);
  weights.at(merged).weight_scales = &weights.at(merged + "_scale");
  return Status();
}

Status Qwen35WeightLoader::BindFp8WeightScales(std::unordered_map<std::string, Tensor>& weights) {
  for (auto& [name, tensor] : weights) {
    if (tensor.dtype != DataType::TYPE_FP8_E4M3) continue;
    auto scale_it = weights.find(name + "_scale_inv");
    if (scale_it == weights.end() || scale_it->second.dtype != DataType::TYPE_FP32) {
      return Status(RET_MODEL_LOAD_FAILED,
                    fmt::format("Qwen3.5 FP8 weight {} requires an FP32 weight_scale_inv", name));
    }
    tensor.weight_scales = &scale_it->second;
  }
  return Status();
}

bool Qwen35WeightLoader::RegisterFaLayerNormAlias(
    const std::string& canonical_name, std::unordered_map<std::string, Tensor>& device_model_weights) {
  if (CheckWeightNameMatched(canonical_name, {".self_attn.q_norm", ".self_attn.k_norm"},
                             MatchMode::PartialMatch)) {
    std::string alt_name = canonical_name;
    size_t pos = alt_name.find(".q_norm.");
    if (pos != std::string::npos) {
      alt_name.replace(pos, 8, ".query_layernorm.");
    } else {
      pos = alt_name.find(".k_norm.");
      if (pos != std::string::npos) alt_name.replace(pos, 8, ".key_layernorm.");
    }
    device_model_weights[alt_name] = device_model_weights[canonical_name];
    return true;
  }
  return false;
}

static Status PostProcessFaLayerFp8(std::unordered_map<std::string, Tensor>& weights, int layer_idx,
                                    size_t head_dim, std::shared_ptr<Context> context) {
#ifndef ENABLE_CUDA
  return Status(RetCode::RET_INVALID_ARGUMENT, "PostProcessFaLayerFp8 requires CUDA");
#else
  const std::string p = fmt::format("model.layers.{}.self_attn.", layer_idx);
  Tensor& q = weights.at(p + "q_proj.weight");
  Tensor& k = weights.at(p + "k_proj.weight");
  Tensor& v = weights.at(p + "v_proj.weight");
  Tensor& qs = weights.at(p + "q_proj.weight_scale_inv");
  Tensor& ks = weights.at(p + "k_proj.weight_scale_inv");
  Tensor& vs = weights.at(p + "v_proj.weight_scale_inv");
  KLLM_CHECK_WITH_INFO(head_dim % 128 == 0 && q.shape[0] % (2 * head_dim) == 0,
                       fmt::format("Qwen3.5 FP8 FA invalid head_dim={} q_rows={}", head_dim, q.shape[0]));
  const size_t num_heads = q.shape[0] / (2 * head_dim);
  const size_t query_dim = num_heads * head_dim;
  const size_t hidden = q.shape[1];
  const size_t scale_cols = qs.shape[1];
  auto stream = context->device->GetMemoryManageStream();
  Tensor query_weight(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP8_E4M3, {query_dim, hidden});
  Tensor gate_weight(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP8_E4M3, {query_dim, hidden});
  Tensor query_scale(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {query_dim / 128, scale_cols});
  Tensor gate_scale(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, {query_dim / 128, scale_cols});
  // 逐头 [query | gate] 交织行，用 2D 行块拷贝解交织。
  auto deinterleave = [&](const Tensor& src, Tensor& query_dst, Tensor& gate_dst, size_t head_dim_in,
                          size_t width) {
    const size_t type_size = GetTypeSize(src.dtype);
    const size_t row_bytes = width * type_size;
    const size_t src_pitch = 2 * head_dim_in * row_bytes;
    const size_t dst_pitch = head_dim_in * row_bytes;
    const size_t height = src.shape[0] / (2 * head_dim_in);
    const uint8_t* src_ptr = static_cast<const uint8_t*>(src.GetPtr<void>());
    Memcpy2DAsync(query_dst.GetPtr<void>(), dst_pitch, src_ptr, src_pitch, dst_pitch, height,
                  MEMCPY_DEVICE_TO_DEVICE, stream);
    Memcpy2DAsync(gate_dst.GetPtr<void>(), dst_pitch, src_ptr + dst_pitch, src_pitch, dst_pitch, height,
                  MEMCPY_DEVICE_TO_DEVICE, stream);
  };
  deinterleave(q, query_weight, gate_weight, head_dim, hidden);
  deinterleave(qs, query_scale, gate_scale, head_dim / 128, scale_cols);
  auto cat3 = [&](Tensor& a, Tensor& b, Tensor& c, DataType dtype) {
    Tensor out(MemoryLocation::LOCATION_DEVICE, dtype, {a.shape[0] + b.shape[0] + c.shape[0], a.shape[1]});
    uint8_t* dst = static_cast<uint8_t*>(out.GetPtr<void>());
    for (Tensor* src : {&a, &b, &c}) {
      MemcpyAsync(dst, src->GetPtr<void>(), src->GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
      dst += src->GetTotalBytes();
    }
    return out;
  };
  weights.insert_or_assign(p + "query_key_value.weight", cat3(query_weight, k, v, DataType::TYPE_FP8_E4M3));
  weights.insert_or_assign(p + "query_key_value.weight_scale_inv", cat3(query_scale, ks, vs, DataType::TYPE_FP32));
  weights.insert_or_assign(p + "attn_gate.weight", std::move(gate_weight));
  weights.insert_or_assign(p + "attn_gate.weight_scale_inv", std::move(gate_scale));
  for (const char* suffix : {"q_proj.weight", "k_proj.weight", "v_proj.weight", "q_proj.weight_scale_inv",
                             "k_proj.weight_scale_inv", "v_proj.weight_scale_inv"}) {
    weights.erase(p + suffix);
  }
  StreamSynchronize(stream);
  return Status();
#endif
}

#ifdef ENABLE_DCU
static Status PostProcessFaLayerInt8(std::unordered_map<std::string, Tensor>& weights, int layer_idx, size_t head_dim,
                                     const std::shared_ptr<Context>& context) {
  const std::string p = fmt::format("model.layers.{}.self_attn.", layer_idx);
  for (const char* op : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
    const std::string name = p + op;
    auto w = weights.find(name + ".weight"), s = weights.find(name + ".weight_scale");
    if (w == weights.end() || s == weights.end() || w->second.shape.size() != 2 ||
        !HasValidQwenInt8ChannelScales(w->second, s->second)) {
      return Status(RET_MODEL_LOAD_FAILED, "Qwen INT8 FA requires matrix weights and FP32 [N,1] scales: " + name);
    }
  }
  auto& q = weights.at(p + "q_proj.weight");
  auto& k = weights.at(p + "k_proj.weight");
  auto& v = weights.at(p + "v_proj.weight");
  const size_t hidden = q.shape[1];
  if (!head_dim || !q.shape[0] || q.shape[0] % (2 * head_dim) || !hidden || k.shape[1] != hidden ||
      v.shape != k.shape || !k.shape[0] || k.shape[0] % head_dim ||
      weights.at(p + "o_proj.weight").shape != std::vector<size_t>{hidden, q.shape[0] / 2}) {
    return Status(RET_MODEL_LOAD_FAILED, "Qwen INT8 FA has inconsistent local projection dimensions");
  }
  const size_t q_rows = q.shape[0] / 2;
  auto& stream = context->device->GetMemoryManageStream();
  Tensor qw(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {q_rows, hidden});
  Tensor gw(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {q_rows, hidden});
  Tensor qs(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {q_rows, 1});
  Tensor gs(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {q_rows, 1});
  auto split = [&](const Tensor& src, Tensor& query, Tensor& gate) {
    const size_t width = head_dim * src.shape[1] * GetTypeSize(src.dtype);
    const auto* data = src.GetPtr<uint8_t>();
    Memcpy2DAsync(query.GetPtr<void>(), width, data, 2 * width, width, q_rows / head_dim, MEMCPY_DEVICE_TO_DEVICE,
                  stream);
    Memcpy2DAsync(gate.GetPtr<void>(), width, data + width, 2 * width, width, q_rows / head_dim,
                  MEMCPY_DEVICE_TO_DEVICE, stream);
  };
  split(q, qw, gw);
  split(weights.at(p + "q_proj.weight_scale"), qs, gs);
  auto concatenate = [&](const Tensor& a, const Tensor& b, const Tensor& c) {
    Tensor out(MemoryLocation::LOCATION_DEVICE, a.dtype, {a.shape[0] + b.shape[0] + c.shape[0], a.shape[1]});
    auto* dst = out.GetPtr<uint8_t>();
    for (const Tensor* src : {&a, &b, &c}) {
      MemcpyAsync(dst, src->GetPtr<void>(), src->GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
      dst += src->GetTotalBytes();
    }
    return out;
  };
  Tensor qkv = concatenate(qw, k, v);
  Tensor scales = concatenate(qs, weights.at(p + "k_proj.weight_scale"), weights.at(p + "v_proj.weight_scale"));
  // Loading is not on the inference hot path; finish copies before releasing source storage.
  StreamSynchronize(stream);
  weights.insert_or_assign(p + "query_key_value.weight", std::move(qkv));
  weights.insert_or_assign(p + "query_key_value.weight_scale", std::move(scales));
  weights.insert_or_assign(p + "attn_gate.weight", std::move(gw));
  weights.insert_or_assign(p + "attn_gate.weight_scale", std::move(gs));
  for (const char* op : {"query_key_value", "attn_gate", "o_proj"}) {
    weights.at(p + op + ".weight").weight_scales = &weights.at(p + op + ".weight_scale");
  }
  for (const char* op : {"q_proj", "k_proj", "v_proj"}) {
    weights.erase(p + op + ".weight");
    weights.erase(p + op + ".weight_scale");
  }
  return Status();
}
#endif

Status Qwen35WeightLoader::PostProcessFaLayer(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                               int layer_idx, int dev_rank) {
  auto qwen3_5_config = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  const size_t size_per_head = qwen3_5_config ? qwen3_5_config->size_per_head : 256;
  const std::string q_key = fmt::format("model.layers.{}.self_attn.q_proj.weight", layer_idx);
  auto q_it = dev_weights_map.find(q_key);
  if (q_it == dev_weights_map.end()) return Status();

  const std::string k_key = fmt::format("model.layers.{}.self_attn.k_proj.weight", layer_idx);
  const std::string v_key = fmt::format("model.layers.{}.self_attn.v_proj.weight", layer_idx);
  const std::string o_key = fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx);
  auto k_it = dev_weights_map.find(k_key);
  auto v_it = dev_weights_map.find(v_key);
  if (k_it == dev_weights_map.end() || v_it == dev_weights_map.end()) return Status();

  Tensor& q = q_it->second;
  Tensor& k = k_it->second;
  Tensor& v = v_it->second;
#ifdef ENABLE_DCU
  if (IsW8A8() && q.dtype == TYPE_INT8) {
    return PostProcessFaLayerInt8(dev_weights_map, layer_idx, size_per_head, context_);
  }
#endif
  if (q.dtype == DataType::TYPE_FP8_E4M3) {
    return PostProcessFaLayerFp8(dev_weights_map, layer_idx, size_per_head, context_);
  }
  const size_t hidden = q.shape[1];
  const DataType dtype = q.dtype;
  const size_t head_dim = size_per_head;

  if (q.shape[0] % (2 * head_dim) != 0) {
    KLLM_LOG_ERROR << fmt::format("q_proj rows {} not divisible by 2*head_dim {}; layer {}",
                                  q.shape[0], 2 * head_dim, layer_idx);
    return Status();
  }
  const size_t num_heads = q.shape[0] / (2 * head_dim);
  const size_t query_dim = num_heads * head_dim;

  Tensor query_part(MemoryLocation::LOCATION_DEVICE, dtype, {query_dim, hidden});
  Tensor gate_part(MemoryLocation::LOCATION_DEVICE, dtype, {query_dim, hidden});
  auto& fuse_stream = context_->device->GetMemoryManageStream();

  // 逐头 [query | gate] 交织行，2D 行块拷贝解交织（设备抽象层 Memcpy2DAsync）。
  [[maybe_unused]] auto deinterleave_query_gate = [&]() {
    const size_t type_size = GetTypeSize(dtype);
    const size_t row_bytes = hidden * type_size;
    const size_t src_pitch = 2 * head_dim * row_bytes;
    const size_t dst_pitch = head_dim * row_bytes;
    const uint8_t* src_ptr = static_cast<const uint8_t*>(q.GetPtr<void>());
    Memcpy2DAsync(query_part.GetPtr<void>(), dst_pitch, src_ptr, src_pitch, dst_pitch, num_heads,
                  MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
    Memcpy2DAsync(gate_part.GetPtr<void>(), dst_pitch, src_ptr + dst_pitch, src_pitch, dst_pitch, num_heads,
                  MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
  };
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  deinterleave_query_gate();
#  ifdef ENABLE_CUDA
  // 抽象层无 GetLastError 等价物，此诊断块仅 NVIDIA 构建保留。
  {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      KLLM_LOG_ERROR << "Qwen3.5 PostProcessFaLayer CUDA error: " << cudaGetErrorString(err);
      cudaGetLastError();
    }
  }
#  endif
#elif defined(ENABLE_KUNLUN)
  // 昆仑：同样走 Memcpy2DAsync（设备抽象层已实现），无 CUDA 诊断。
  deinterleave_query_gate();
#else
  return Status(RetCode::RET_INVALID_ARGUMENT, "PostProcessFaLayer requires CUDA or Kunlun");
#endif

  const size_t key_dim = k.shape[0];
  const size_t value_dim = v.shape[0];
  const size_t fused_dim = query_dim + key_dim + value_dim;
  Tensor qkv(MemoryLocation::LOCATION_DEVICE, dtype, {fused_dim, hidden});
  uint8_t* dst = static_cast<uint8_t*>(qkv.GetPtr<void>());
  MemcpyAsync(dst, query_part.GetPtr<void>(), query_part.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
  MemcpyAsync(dst + query_part.GetTotalBytes(), k.GetPtr<void>(), k.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              fuse_stream);
  MemcpyAsync(dst + query_part.GetTotalBytes() + k.GetTotalBytes(), v.GetPtr<void>(), v.GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, fuse_stream);

  // Kunlun keeps proj weights in the loaded [n, k] layout: MatMulLayer reads n = weight.shape[0]
  // and calls XpuFcFusion with w_trans=true, so the transpose must be skipped — same guard as
  // CommonMethod::process_attn_qkv_proj / process_attn_o_proj. Permuting here turned the gate
  // proj into [k, n], so MatMulLayer reported n = hidden and produced [tokens, hidden] instead of
  // [tokens, query_dim], tripping MlaOutputGateLayer's x==gate shape check.
#ifndef ENABLE_KUNLUN
  common_weight_loader_->Permute2D(qkv, dev_rank);
  common_weight_loader_->Permute2D(gate_part, dev_rank);
  auto o_it = dev_weights_map.find(o_key);
  if (o_it != dev_weights_map.end()) {
    common_weight_loader_->Permute2D(o_it->second, dev_rank);
  }
#endif

  dev_weights_map.insert_or_assign(fmt::format("model.layers.{}.self_attn.query_key_value.weight", layer_idx),
                                    std::move(qkv));
  dev_weights_map.insert_or_assign(fmt::format("model.layers.{}.self_attn.attn_gate.weight", layer_idx),
                                    std::move(gate_part));
  dev_weights_map.erase(q_key);
  dev_weights_map.erase(k_key);
  dev_weights_map.erase(v_key);
  return Status();
}

Status Qwen35WeightLoader::PostProcessSharedExpert(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                    int layer_idx, int dev_rank) {
  const std::string g_key = fmt::format("model.layers.{}.mlp.shared_expert.gate_proj.weight", layer_idx);
  const std::string u_key = fmt::format("model.layers.{}.mlp.shared_expert.up_proj.weight", layer_idx);
  auto g_it = dev_weights_map.find(g_key);
  auto u_it = dev_weights_map.find(u_key);
#ifdef ENABLE_DCU
  const std::string d_key = fmt::format("model.layers.{}.mlp.shared_expert.down_proj.weight", layer_idx);
  auto d_it = dev_weights_map.find(d_key);
  const bool int8_shared = (g_it != dev_weights_map.end() && g_it->second.dtype == TYPE_INT8) ||
                           (u_it != dev_weights_map.end() && u_it->second.dtype == TYPE_INT8) ||
                           (d_it != dev_weights_map.end() && d_it->second.dtype == TYPE_INT8);
  if (IsW8A8() && int8_shared) {
    for (const auto& name : {g_key, u_key, d_key}) {
      auto w = dev_weights_map.find(name);
      auto s = dev_weights_map.find(name + "_scale");
      if (w == dev_weights_map.end() || s == dev_weights_map.end() || w->second.shape.size() != 2 ||
          !HasValidQwenInt8ChannelScales(w->second, s->second)) {
        return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid shared INT8 weight/scale: " + name);
      }
    }
    if (g_it->second.shape != u_it->second.shape ||
        d_it->second.shape != std::vector<size_t>{g_it->second.shape[1], g_it->second.shape[0]}) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Inconsistent shared INT8 projection shapes");
    }
    const std::string merged = fmt::format("model.layers.{}.mlp.shared_expert.gate_up_proj.weight", layer_idx);
    STATUS_CHECK_RETURN(MergeInt8Projections(dev_weights_map, g_key, u_key, merged, dev_rank));
    dev_weights_map.at(d_key).weight_scales = &dev_weights_map.at(d_key + "_scale");
    return Status();
  }
#endif
  if (g_it == dev_weights_map.end() || u_it == dev_weights_map.end()) return Status();

  // gate 在前：SiluMul kernel 计算 silu(前半) * 后半，同 process_mlp_gate_up_proj 约定。
  STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(
      {g_key, u_key},
      fmt::format("model.layers.{}.mlp.shared_expert.gate_up_proj.weight", layer_idx),
      dev_weights_map, dev_rank));
  const std::string gs_key = g_key + "_scale_inv";
  const std::string us_key = u_key + "_scale_inv";
  if (dev_weights_map.count(gs_key) && dev_weights_map.count(us_key)) {
    STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(
        {gs_key, us_key}, fmt::format("model.layers.{}.mlp.shared_expert.gate_up_proj.weight_scale_inv", layer_idx),
        dev_weights_map, dev_rank));
  }
  return Status();
}

Status Qwen35WeightLoader::PostProcessInProjBA(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                int layer_idx, int dev_rank) {
  const std::string b_key = fmt::format("model.layers.{}.linear_attn.in_proj_b.weight", layer_idx);
  const std::string a_key = fmt::format("model.layers.{}.linear_attn.in_proj_a.weight", layer_idx);
  if (dev_weights_map.find(b_key) == dev_weights_map.end() ||
      dev_weights_map.find(a_key) == dev_weights_map.end()) return Status();

#ifdef ENABLE_DCU
  if (IsW8A8() && (dev_weights_map.at(b_key).dtype == TYPE_INT8 || dev_weights_map.at(a_key).dtype == TYPE_INT8)) {
    return MergeInt8Projections(dev_weights_map, b_key, a_key,
                                fmt::format("model.layers.{}.linear_attn.in_proj_ba.weight", layer_idx), dev_rank);
  }
#endif
  // b 在前：GEMM 输出 ba[t, 0:HV]=b、ba[t, HV:2HV]=a，对齐层内交织布局。
  STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(
      {b_key, a_key},
      fmt::format("model.layers.{}.linear_attn.in_proj_ba.weight", layer_idx),
      dev_weights_map, dev_rank));
  const std::string bs_key = b_key + "_scale_inv";
  const std::string as_key = a_key + "_scale_inv";
  if (dev_weights_map.count(bs_key) && dev_weights_map.count(as_key)) {
    STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(
        {bs_key, as_key},
        fmt::format("model.layers.{}.linear_attn.in_proj_ba.weight_scale_inv", layer_idx),
        dev_weights_map, dev_rank));
  }
  return Status();
}

// in_proj_qkv + in_proj_z → in_proj_qkvz（dim0 vstack，顺序 qkv|z）。
//
// 默认路径：forward 侧用一次宽 N GEMM 出 [T, conv_dim + value_dim]，再用
// xpukernel::split 沿 axis=1 拆回两块**稠密**布局。2 GEMM → 1 GEMM + 1 split。
//
// ⚠ **故意不含 in_proj_ba**：
//   `use_fast_bfp16_fc` 的权重是 `XpuInitTeWeight` 按**整个张量**求一个 absmax ⇒ 一个
//   fp32 scale。把 ba 并进来会让它共用 qkv 的大 scale，而 ba 只有 2*HV 列、幅值又小，
//   量化步长被放大的比例直接作用在 sigmoid/softplus+exp 的衰减门上。ba 单独一个 GEMM
//   的列数极少（2*HV = 32），开销可忽略。
//   （同一理由也写在下方 INT8 量化块里：ba 从来都不参与量化。）
//
// 为什么融合后还必须 split 一次：conv1d / infer_ops::transpose / rms_norm_gated 三个消费方
// 都假定输入稠密连续，而一次 GEMM 的输出是行主序按行交织的（T > 1 时与稠密布局不重合）。
// xSGL 在融合投影之后同样跑一个 split/reshape/cat 把布局掰回稠密。
//
// 与 enable_gdn_int8 互斥：AutoMergeWeight 会 erase 输入 key，量化块按
// in_proj_qkv / in_proj_z 逐名查找就再也找不到它们 —— 调用点在这种情况下回退并告警。
Status Qwen35WeightLoader::PostProcessInProjQkvz(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                 int layer_idx, int dev_rank, bool* merged) {
  KLLM_CHECK_WITH_INFO(merged != nullptr, "PostProcessInProjQkvz: merged must not be null.");
  *merged = false;
  const std::string prefix = fmt::format("model.layers.{}.linear_attn.", layer_idx);
  const std::string qkv_key = prefix + "in_proj_qkv.weight";
  const std::string z_key = prefix + "in_proj_z.weight";
  // 两把 key 任一缺失 = 本层不参与合并（可预期：非 GDN 层，或 checkpoint 未提供），
  // 用 *merged = false 与「真的合并失败」（返回非 OK）区分开。
  if (dev_weights_map.find(qkv_key) == dev_weights_map.end() ||
      dev_weights_map.find(z_key) == dev_weights_map.end()) {
    return Status();
  }
  // qkv 在前、z 在后 —— 与 module 侧 split_list = {conv_dim, value_dim} 严格对齐。
#ifdef ENABLE_DCU
  if (IsW8A8() && (dev_weights_map.at(qkv_key).dtype == TYPE_INT8 || dev_weights_map.at(z_key).dtype == TYPE_INT8)) {
    STATUS_CHECK_RETURN(
        MergeInt8Projections(dev_weights_map, qkv_key, z_key, prefix + "in_proj_qkvz.weight", dev_rank));
    *merged = true;
    return Status();
  }
#endif
  STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight({qkv_key, z_key}, prefix + "in_proj_qkvz.weight",
                                                             dev_weights_map, dev_rank));
  *merged = true;
  return Status();
}

Status Qwen35WeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                int dev_rank,
                                                std::unordered_map<std::string, Tensor>& device_model_weights,
                                                std::unordered_map<std::string, Tensor>& left_host_weights) {
  for (const auto& [host_weight_name, host_weight_tensor] : host_model_weights) {
    KLLM_LOG_DEBUG << fmt::format("Dev_rank: {}, processing weight: {}, shape: {}", dev_rank, host_weight_name,
                                  Vector2Str(std::vector<size_t>(host_weight_tensor.shape)));

    std::string canonical_name = StripLanguageModelPrefix(host_weight_name);
    canonical_name = RemapMtpLayers(canonical_name);

    Status st = ProcessCommonWeights(canonical_name, host_weight_tensor, dev_rank, device_model_weights);
    if (st.OK()) continue;

    if (CheckWeightNameMatched(canonical_name, {".mlp.gate_proj", ".mlp.up_proj"},
                               MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] =
          common_weight_loader_->TensorParallelSplit(host_weight_tensor, dev_rank, tp_, TensorParallelMode::RowPara);
      continue;
    }
    if (CheckWeightNameMatched(canonical_name, {".mlp.down_proj"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] =
          common_weight_loader_->TensorParallelSplit(host_weight_tensor, dev_rank, tp_, TensorParallelMode::ColPara);
      continue;
    }

    // K3 式留档：框架（model_loader L100-102）会把 left_host_weights 回灌下一分片续处理，
    // 不认识的 key 不能静默丢弃。
    KLLM_LOG_WARNING << fmt::format("Qwen3.5 weight loader: unrecognised key {} (canonical {}), left to next file",
                                    host_weight_name, canonical_name);
    left_host_weights[host_weight_name] = host_weight_tensor;
  }
  return Status();
}

Status Qwen35WeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                    int dev_rank) {
  auto qwen3_5_config = std::dynamic_pointer_cast<Qwen35Config>(model_config_);

  // 转成 weight_data_type，避免磁盘 FP32 权重显存翻倍且 dtype 不匹配。
  STATUS_CHECK_RETURN(CastGdnFp32ParamsAndTargetDtype(dev_weights_map, dev_rank,
                                                       qwen3_5_config->weight_data_type));

  // --- gate+up 合并为 gate_up_proj（TwoLayeredFFN 单 GEMM 路径）---
  // 必须在转置前：helper 对未转置 [inter, hidden] vstack 后自行 Permute2D。FP8 跳过
  // （helper 不并 scale 且强制转置，会破坏 BlockwiseMatMul 的 [out,in]+scale 布局）。
  {
    const int num_layers = static_cast<int>(qwen3_5_config->num_layer);
    int merged_count = 0;
    for (int i = 0; i < num_layers; ++i) {
      const std::string gate_key = fmt::format("model.layers.{}.mlp.gate_proj.weight", i);
      auto gate_it = dev_weights_map.find(gate_key);
      if (gate_it == dev_weights_map.end()) continue;
      if (gate_it->second.dtype == DataType::TYPE_FP8_E4M3) continue;
      STATUS_CHECK_RETURN(weight_method_->GetCommonMethod()->process_mlp_gate_up_proj(
          dev_weights_map, fmt::format("model.layers.{}.mlp.gate_proj.", i), dev_rank));
      ++merged_count;
    }
    KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess dense MLP gate_up merge done: {} layers", merged_count);
  }

  // --- in_proj b+a 合并为 in_proj_ba（消 1 GEMM/步；FP8 scale 一并合并）---
  {
    const int num_layers = static_cast<int>(qwen3_5_config->num_layer);
    int merged_count = 0;
    for (int i = 0; i < num_layers; ++i) {
      const std::string b_key = fmt::format("model.layers.{}.linear_attn.in_proj_b.weight", i);
      if (dev_weights_map.find(b_key) == dev_weights_map.end()) continue;
      STATUS_CHECK_RETURN(PostProcessInProjBA(dev_weights_map, i, dev_rank));
      ++merged_count;
    }
    KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess GDN in_proj ba merge done: {} layers", merged_count);
  }

  // --- in_proj_qkv / z 二合一（昆仑专属，默认路径）---
  // **不含 ba**：见 PostProcessInProjQkvz 的说明。
  // 位置放在 in_proj_ba 合并之后只是沿用原有顺序，二者已无依赖关系。转置循环对
  // `.linear_attn.in_proj_` 的 key 在昆仑上是 no-op（#ifndef ENABLE_KUNLUN），
  // 所以合并出的 in_proj_qkvz.weight 保持 HF [n, k] 布局，与 MatMulLayer 的 w_trans=true 一致。
  //
  // 与 enable_gdn_int8 **可以共存**：合并发生在量化**之前**，量化块会按
  // in_proj_qkvz 这个新 key 量化合并后的权重。INT8 是 per-output-channel scale，
  // 合并后每个输出通道仍有自己的 scale ⇒ 与分别量化数值等价。
  // 权重缺失时 PostProcessInProjQkvz 报 "跳过"（*merged = false），module 侧按
  // in_proj_qkvz.weight 是否存在自动回退到三次独立 GEMM；而合并**失败**直接上抛 ——
  // 两者不能混为一谈，否则一个可预期的 checkpoint 差异和一个真实的加载错误在日志里长得一样。
#if defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
  if (model_config_->gdn != nullptr) {
    const int num_layers = static_cast<int>(qwen3_5_config->num_layer);
    // 期望值 = 本模型的 LA（GDN）层数；full-attention / nextn 层本来就没有 in_proj_*。
    int expected = 0;
    std::vector<int> skipped_layers;
    for (int i = 0; i < num_layers; ++i) {
      if (!model_config_->gdn->IsFullAttentionLayer(static_cast<uint32_t>(i))) ++expected;
    }
    int merged_count = 0;
    for (int i = 0; i < num_layers; ++i) {
      bool merged = false;
      STATUS_CHECK_RETURN(PostProcessInProjQkvz(dev_weights_map, i, dev_rank, &merged));
      if (merged) {
        ++merged_count;
      } else if (!model_config_->gdn->IsFullAttentionLayer(static_cast<uint32_t>(i))) {
        skipped_layers.push_back(i);
      }
    }
    if (merged_count == expected) {
      KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess GDN in_proj qkvz merge done: {} layers", merged_count);
    } else {
      // 半融合会让同一模型里既有「一次宽 N GEMM + split」又有「三次独立 GEMM」：性能与数值
      // 都不可预期，所以这里必须点出来是哪些层没合。
      KLLM_LOG_WARNING << fmt::format(
          "Qwen3.5 PostProcess GDN in_proj qkvz merge: {} of {} GDN layers merged; layers {} keep the 3-GEMM path "
          "(check in_proj_qkv/in_proj_z presence in the checkpoint).",
          merged_count, expected, Vector2Str(skipped_layers));
    }
  }
#endif

  // --- MLP 权重转置（MatMulLayer 用 CUBLAS_OP_N，需物理转置为 [in, out]）---
  {
    std::vector<std::string> all_keys;
    all_keys.reserve(dev_weights_map.size());
    for (const auto& [k, _] : dev_weights_map) all_keys.push_back(k);
    KLLM_LOG_DEBUG << "Qwen3.5 PostProcess transpose: scanning " << all_keys.size() << " weights";

    int transposed_count = 0;
    for (const auto& key : all_keys) {
      const bool is_gate = (key.find(".mlp.gate_proj.weight") != std::string::npos);
      const bool is_up = (key.find(".mlp.up_proj.weight") != std::string::npos);
      const bool is_down = (key.find(".mlp.down_proj.weight") != std::string::npos);
      // GDN 投影 / down_proj 走 MatMulLayer：CUDA 用 CUBLAS_OP_N，HF 的 [out,in] 需转置为
      // [in,out]；Kunlun 的 MatMulLayer 反而要求保持 [n,k]（见下方 guard）。
      const bool is_gdn_proj = (key.find(".linear_attn.in_proj_") != std::string::npos) ||
                               (key.find(".linear_attn.out_proj.") != std::string::npos);
      if (!is_gate && !is_up && !is_down && !is_gdn_proj) continue;
      if (key.find("weight_scale") != std::string::npos) continue;
      // 载入期 INT8 量化产生的 1-D scale（下面的 enable_gdn_int8 块）。它含
      // `.linear_attn.in_proj_`，会被当成 is_gdn_proj 匹配上；当前量化块排在转置之后，
      // 加上这行是为了让"量化必须在转置之后"这条不变量即使被改动也不会静默出错。
      if (key.find(".int8_scale") != std::string::npos) continue;
      // FP8 走 BlockwiseMatMulLayer 需 [out,in]（不转置），仅 bf16 MatMulLayer 需转置。
      if (dev_weights_map[key].dtype == DataType::TYPE_FP8_E4M3) continue;

      // Kunlun MatMulLayer keeps the loaded [n, k] layout (w_trans=true), so skip Permute2D —
      // same guard as CommonMethod::process_mlp_down_proj and the GDN proj methods.
#ifndef ENABLE_KUNLUN
#  ifdef ENABLE_DCU
      if (dev_weights_map[key].dtype == TYPE_INT8) continue;
#  endif
      common_weight_loader_->Permute2D(dev_weights_map[key], dev_rank);
      ++transposed_count;
#endif
    }

#ifdef ENABLE_CUDA
    // 抽象层无 GetLastError 等价物，此诊断块仅 NVIDIA 构建保留。
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      KLLM_LOG_ERROR << "Qwen3.5 PostProcess transpose CUDA error: " << cudaGetErrorString(err);
      cudaGetLastError();
    }
#endif
    KLLM_LOG_INFO << "Qwen3.5 PostProcess transpose done: " << transposed_count << " weights transposed";
  }

  // --- GDN 投影 INT8 量化（yaml setting.global.enable_gdn_int8，默认关；昆仑专属）---
  //
  // 只量化 **in_proj_qkv / in_proj_z / out_proj**：
  //   * **in_proj_ba 不量化**：0.8B 上它只有 n = 2*HV = 32 列，GEMM 小到可忽略，而它喂的是
  //     sigmoid/softplus+exp 的衰减门 —— 量化只有精度风险没有收益。
  //   * **in_proj_qkv 与 in_proj_z 默认不融合成一个权重**：层内 proj_ws_ 只是 hidden_buffer_1
  //     上的一块边界区域，两者各写**稠密、顺序拼接**的块，而一次 GEMM 的输出是行主序
  //     [T, conv+value]（按行交错）—— T>1 会整段错位（乱码）。详见
  //     gated_deltanet_attention.h 里 in_proj_qkv_ 的说明。
  //     投影二合一是默认路径（见上方合并块），这里量化**合并后**的
  //     in_proj_qkvz，因此下面按开关切换量化名单。二者可共存：
  //     合并发生在量化之前，且 INT8 是 per-output-channel scale ⇒ 数值等价。
  //
  // 量化后 MatMulLayerFactory 会把这些 Linear 自动路由到 KunlunInt8MatMulLayer
  // （激活的 per-token 量化在 kernel 内做），forward 侧无需改动。
  //
  // 位置约束：**必须在上面那个 MLP/GDN 转置循环之后** —— 量化会新增 `{name}.int8_scale`
  // 这个 key，它含 `.linear_attn.in_proj_`，会被该循环的 is_gdn_proj 匹配上（NVIDIA 侧会对
  // 一个 1-D [n] 张量调 Permute2D）。
  //
  // 不量化：conv1d（无 INT8 算子；xSGL 也硬编码 quant_config=None 并临时关掉 fast-bfp16）与
  // GDN core（conv/gating/delta rule/rms_norm_gated 全是非 GEMM，且 g/beta 与 rec state 的
  // 契约是 FP32）。FP8/其它 dtype 的权重按 dtype 跳过 —— FP8 走 BlockwiseMatMulLayer 的
  // [out,in]+block scale 布局，与 INT8 的 [n,k]+per-channel scale 不兼容。
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_gdn_int8) {
    const int num_layers = static_cast<int>(qwen3_5_config->num_layer);
    // 投影二合一是默认路径，所以量化合并后的 in_proj_qkvz（不是原来的 qkv/z 两个 key）。
    // 若该层没有合并成功（权重缺失），in_proj_qkvz 找不到会直接 continue，此时 qkv/z 保持
    // 未量化 —— 与 module 侧的回退一致（module 也按 in_proj_qkvz 是否存在决定走哪条）。
    const std::vector<std::string> projections = {"in_proj_qkvz", "out_proj"};
    int quantized = 0;
    int skipped = 0;
    for (int i = 0; i < num_layers; ++i) {
      const std::string prefix = fmt::format("model.layers.{}.linear_attn.", i);
      for (const std::string& proj : projections) {
        const std::string key = prefix + proj + ".weight";
        auto it = dev_weights_map.find(key);
        if (it == dev_weights_map.end()) continue;
        if (it->second.dtype != DataType::TYPE_BF16 && it->second.dtype != DataType::TYPE_FP16) {
          KLLM_LOG_WARNING << fmt::format("enable_gdn_int8: skip {} (dtype {} is neither BF16 nor FP16)", key,
                                          static_cast<int>(it->second.dtype));
          ++skipped;
          continue;
        }
        STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
        ++quantized;
      }
    }
    KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess GDN int8 quant done: {} projections (skipped {})", quantized,
                                 skipped);
  }
#endif

  // --- 稠密 MLP 的 INT8 量化（yaml setting.global.enable_mlp_int8，默认关；昆仑专属）---
  //
  // 量化 **gate_up_proj**（[2*inter, hidden]）与 **down_proj**（[hidden, inter]）两个权重。
  // 为什么只有这两个：它们就是稠密 MLP 的全部 GEMM；`gate_proj`/`up_proj` 此时已经被上面的
  // gate_up 合并消掉了（merged key 不含 `.mlp.up_proj.weight` 子串，所以不会被转置循环误判）。
  //
  // **MLP 的算子融合不需要新代码**，它已经是融合态：
  //   * gate+up 在权重加载期并成一个 `gate_up_proj` ⇒ 1 次 GEMM（不是 2 次）；
  //   * 激活走 `SiluMulLayer::ForwardFusedT` → `XpuRowBasedSiluMul`，**单个 kernel** 完成
  //     「按行切半 + silu + 乘」（`TwoLayeredFFN` 里 `fuse_gate_up_proj_ == true` 就只调它，
  //     不走 split / silu / mul 三次）；
  //   * INT8 路径把 **per-token 激活量化融进 GEMM 的 epilogue**（`XpuInt8ScaledMM` 内部先
  //     `quant2d` 再 `fc_fusion`，scale_a_mode=1 逐 token / scale_b_mode=1 逐通道反量化），
  //     所以开这个开关后整条 MLP 是「INT8 GEMM(含量化) → 融合 silu_mul → INT8 GEMM(含量化)」，
  //     和 xSGL 的 `fused_w8a8_int8_mlp` 是同一套算子序列。
  //
  // 位置约束：与 GDN 那条同理，必须在**转置循环之后** —— 量化会新增 `{name}.int8_scale`，
  // 而它含 `.mlp.down_proj.weight` 子串会被转置循环的 is_down 匹配上（NVIDIA 侧会对 1-D
  // 张量调 Permute2D）。转置循环里已有 `key.find(".int8_scale") != npos` 的守卫兜住这一点。
  //
  // 注意：MLP 权重在昆仑上保持 HF 的 [n, k]（不转置），正好是 KunlunInt8MatMulLayer /
  // XpuInt8ScaledMM 要求的 `w [n, k]` + trans_b=true 布局，所以量化前无需任何重排。
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_mlp_int8) {
    const int num_layers = static_cast<int>(qwen3_5_config->num_layer);
    const std::vector<std::string> projections = {"gate_up_proj", "down_proj"};
    int quantized = 0;
    int skipped = 0;
    for (int i = 0; i < num_layers; ++i) {
      const std::string prefix = fmt::format("model.layers.{}.mlp.", i);
      for (const std::string& proj : projections) {
        const std::string key = prefix + proj + ".weight";
        auto it = dev_weights_map.find(key);
        if (it == dev_weights_map.end()) continue;
        if (it->second.dtype != DataType::TYPE_BF16 && it->second.dtype != DataType::TYPE_FP16) {
          KLLM_LOG_WARNING << fmt::format("enable_mlp_int8: skip {} (dtype {} is neither BF16 nor FP16)", key,
                                          static_cast<int>(it->second.dtype));
          ++skipped;
          continue;
        }
        STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
        ++quantized;
      }
    }
    KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess MLP int8 quant done: {} weights (skipped {})", quantized,
                                 skipped);
    // `QuantizeWeightToInt8` 对**不存在的 key 是静默 no-op**，所以权重名写错时这里会安静地
    // 什么都没做、而开关看起来"生效了"。稠密模型的 MLP 必然有这两个权重，量化到 0 个就是 bug。
    if (quantized == 0) {
      KLLM_LOG_WARNING << "enable_mlp_int8 is ON but no MLP weight was quantized — check the weight names "
                          "(expected model.layers.*.mlp.{gate_up_proj,down_proj}.weight).";
    }
  }
#endif

  // --- FA 投影打包 ---
  {
    const int num_layers = static_cast<int>(qwen3_5_config->num_layer);
    int packed_count = 0;
    // 含 MTP 层（idx=num_layers），否则 SimpleDecoderLayer 运行时读不到融合 key。
    for (int i = 0; i <= num_layers; ++i) {
      // 仅处理 FA 层（纯 GDN 模型无 q_proj 则跳过）。
      if (dev_weights_map.find(fmt::format("model.layers.{}.self_attn.q_proj.weight", i)) == dev_weights_map.end())
        continue;
      Status st = PostProcessFaLayer(dev_weights_map, i, dev_rank);
      if (st.OK()) {
        ++packed_count;
      } else {
        // 失败必须报出来，否则 FA 层会拿到未初始化的 query_key_value / attn_gate。
        KLLM_LOG_ERROR << fmt::format("Qwen3.5 PostProcessFaLayer layer {} failed: {}", i, st.GetMessage());
      }
    }
    KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess attn pack done: {} FullAttention layers", packed_count);
  }

#ifdef ENABLE_DCU
  if (IsW8A8()) STATUS_CHECK_RETURN(BindGdnInt8WeightScales(dev_weights_map));
#endif
  STATUS_CHECK_RETURN(BindFp8WeightScales(dev_weights_map));

  // load_lm_head 得 [vocab/tp, hidden]，转置为 [hidden, vocab/tp]。
  if (dev_weights_map.find("lm_head.weight") != dev_weights_map.end()) {
    weight_method_->GetCommonMethod()->process_lm_head(dev_weights_map, "lm_head.", dev_rank);
  }

  // --- lm_head 的 INT8 量化（yaml setting.global.enable_lm_head_int8，默认关；昆仑专属）---
  //
  // **位置必须在 process_lm_head 之后**：`process_lm_head` 是权重布局的最后一道工序
  // （昆仑上是 no-op，因为 `Permute2D` 被 `#ifndef ENABLE_KUNLUN` 跳过），量化要读最终布局。
  //
  // 布局恰好合规：`load_lm_head` 得到 [vocab/tp, hidden]（= `w [n, k]`），昆仑不转置，
  // 正是 KunlunInt8MatMulLayer / XpuInt8ScaledMM 要求的 `w [n, k]` + trans_b=true。
  //
  // **与 embed_tokens 的 tie 是安全的**：`load_lm_head` 走 `TensorParallelSplit` /
  // `LmHeadTensorParallelSplit`，**新建**一个 device 张量（不是共享 embed 的 buffer），而且
  // `QuantizeWeightToInt8` 也是新建 INT8 张量后替换 map 里那一项 —— 两边的 embed 查找
  // （`XpuEmbeddingLookup<T>` 要 bf16/fp16）读的仍是原来那份 bf16/fp16 buffer，不受影响。
  //
  // forward 侧无需改动：lm_head 就是一个 `Linear("lm_head.weight", ...)`
  // （common_model.cpp:203），MatMulLayerFactory 看到 (TYPE_INT8, weight_scales != nullptr)
  // 就自动路由到 KunlunInt8MatMulLayer（per-token 激活量化在 kernel 内做）。
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_lm_head_int8) {
    const std::string key = "lm_head.weight";
    auto it = dev_weights_map.find(key);
    if (it == dev_weights_map.end()) {
      KLLM_LOG_WARNING << "enable_lm_head_int8 is ON but lm_head.weight is not in the weight map "
                          "(non-sampling node?); nothing quantized.";
    } else if (it->second.dtype != DataType::TYPE_BF16 && it->second.dtype != DataType::TYPE_FP16) {
      KLLM_LOG_WARNING << fmt::format("enable_lm_head_int8: skip {} (dtype {} is neither BF16 nor FP16)", key,
                                      static_cast<int>(it->second.dtype));
    } else {
      STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
      KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess lm_head int8 quant done: [{}]",
                                   Vector2Str(std::vector<size_t>(dev_weights_map[key].shape)));
    }
  }
#endif

  // Full inventory: 层创建时报缺 key 时的排查入口（DEBUG 级，不进生产日志）。
  for (const auto& [name, tensor] : dev_weights_map) {
    KLLM_LOG_DEBUG << fmt::format("Dev_rank: {}, [inventory] {}: {}", dev_rank, name,
                                  Vector2Str(std::vector<size_t>(tensor.shape)));
  }

  // 加载收尾：同步异步上卡后释放 shifted host 缓冲（norm +1 clone 保活使命完成）。
  StreamSynchronize(context_->device->GetMemoryManageStream());
  shifted_host_tensors_.clear();
  shifted_host_tensors_.shrink_to_fit();
  return Status();
}

}  // namespace ksana_llm
