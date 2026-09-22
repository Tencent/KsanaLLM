/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/qwen3_5_weight_loader.h"

#ifdef ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <cstring>

#include "device/device_types.h"
#include "device/device_utils.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/utils.h"
#include "models/qwen3_5/qwen3_5_config.h"

namespace ksana_llm {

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

#ifdef ENABLE_CUDA
  // 逐头 [query | gate] 交织行，2D 行块拷贝解交织。
  const size_t type_size = GetTypeSize(dtype);
  const size_t row_bytes = hidden * type_size;
  const size_t src_pitch = 2 * head_dim * row_bytes;
  const size_t dst_pitch = head_dim * row_bytes;
  const uint8_t* src_ptr = static_cast<const uint8_t*>(q.GetPtr<void>());
  Memcpy2DAsync(query_part.GetPtr<void>(), dst_pitch, src_ptr, src_pitch, dst_pitch, num_heads,
                MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
  Memcpy2DAsync(gate_part.GetPtr<void>(), dst_pitch, src_ptr + dst_pitch, src_pitch, dst_pitch, num_heads,
                MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
#else
  return Status(RetCode::RET_INVALID_ARGUMENT, "PostProcessFaLayer requires CUDA");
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

  common_weight_loader_->Permute2D(qkv, dev_rank);
  common_weight_loader_->Permute2D(gate_part, dev_rank);
  auto o_it = dev_weights_map.find(o_key);
  if (o_it != dev_weights_map.end()) {
    common_weight_loader_->Permute2D(o_it->second, dev_rank);
  }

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
      // GDN 投影走 MatMulLayer(CUBLAS_OP_N)，HF 的 [out,in] 需转置为 [in,out]。
      const bool is_gdn_proj = (key.find(".linear_attn.in_proj_") != std::string::npos) ||
                               (key.find(".linear_attn.out_proj.") != std::string::npos);
      if (!is_gate && !is_up && !is_down && !is_gdn_proj) continue;
      if (key.find("weight_scale") != std::string::npos) continue;
      // FP8 走 BlockwiseMatMulLayer 需 [out,in]（不转置），仅 bf16 MatMulLayer 需转置。
      if (dev_weights_map[key].dtype == DataType::TYPE_FP8_E4M3) continue;

      common_weight_loader_->Permute2D(dev_weights_map[key], dev_rank);
      ++transposed_count;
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
      if (st.OK()) ++packed_count;
    }
    KLLM_LOG_INFO << fmt::format("Qwen3.5 PostProcess attn pack done: {} FullAttention layers", packed_count);
  }

  STATUS_CHECK_RETURN(BindFp8WeightScales(dev_weights_map));

  // load_lm_head 得 [vocab/tp, hidden]，转置为 [hidden, vocab/tp]。
  if (dev_weights_map.find("lm_head.weight") != dev_weights_map.end()) {
    weight_method_->GetCommonMethod()->process_lm_head(dev_weights_map, "lm_head.", dev_rank);
  }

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
