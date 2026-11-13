/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <regex>  // NOLINT
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "device/device_types.h"
#include "device/device_utils.h"
#include "models/base/common_model_weight_loader.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// `model.layers.<N>.<...>` → N；不匹配或没有数字返回 -1。
int ParseLayerIndex(const std::string& canonical_name) {
  static constexpr const char* kPrefix = "model.layers.";
  const size_t prefix_len = std::strlen(kPrefix);
  if (canonical_name.compare(0, prefix_len, kPrefix) != 0) {
    return -1;
  }
  int idx = 0;
  size_t pos = prefix_len;
  size_t digits = 0;
  while (pos < canonical_name.size() && std::isdigit(static_cast<unsigned char>(canonical_name[pos])) != 0) {
    idx = idx * 10 + (canonical_name[pos] - '0');
    ++pos;
    ++digits;
  }
  return digits > 0 ? idx : -1;
}

}  // namespace

Qwen4ExpWeightLoader::Qwen4ExpWeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                           std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : Qwen35MoeWeightLoader(model_config, env, context) {
  qwen4_exp_config_ = std::dynamic_pointer_cast<Qwen4ExpConfig>(model_config);
  KLLM_CHECK_WITH_INFO(qwen4_exp_config_ != nullptr, "Qwen4ExpWeightLoader requires Qwen4ExpConfig");
}

// --- static helpers -----------------------------------------------------------

bool Qwen4ExpWeightLoader::IsHyperConnectionWeight(const std::string& name) {
  // 命中示例：
  //   model.language_model.layers.<n>.attn_hyper_connection.hc_norm.weight
  //   model.language_model.layers.<n>.mlp_hyper_connection.input_mix_weight_down.weight
  //   model.language_model.hyper_connection_mixer.hc_norm.weight
  //   mtp.layers.<n>.attn_hyper_connection.block_inject_weight.weight
  //   mtp.hyper_connection_mixer.*
  return name.find("hyper_connection") != std::string::npos ||
         name.find("hyper_connection_mixer") != std::string::npos;
}

bool Qwen4ExpWeightLoader::IsPleWeight(const std::string& name) {
  // 命中示例（ple_layer_ids=[2] 为 1-based：(layer_id+1)∈ple_layer_ids → HF layers.1）：
  //   model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight
  //   model.language_model.layers.1.ple.ple_embedding.layer_multipliers
  //   model.language_model.layers.1.ple.norm_conv.weight
  //   model.language_model.layers.2.ple.key_proj.weight
  return name.find(".ple.") != std::string::npos;
}

bool Qwen4ExpWeightLoader::IsQsaIndexerWeight(const std::string& name) {
  // 命中示例：
  //   model.language_model.layers.<n>.self_attn.indexer.index_qk_proj.weight
  //   model.language_model.layers.<n>.self_attn.indexer.q_layernorm.weight
  return name.find(".self_attn.indexer.") != std::string::npos;
}

bool Qwen4ExpWeightLoader::IsMtpFusionWeight(const std::string& name) {
  // mtp.fc_embedding.weight / mtp.fc_hidden.weight：MTP 残差融合（hc>1 路径）的
  // replicated [out=2560, in=2560] torch Linear。基类只识别 qwen3.5 的
  // mtp.fc.weight（[H, 2H] eh_proj），这两个名字落入 unrecognized → left_host_weights，
  // 需在此按 replicated 整张上卡（PostProcess 再 Permute2D 成 cublas 的 [in, out]）。
  return name == "mtp.fc_embedding.weight" || name == "mtp.fc_hidden.weight";
}

bool Qwen4ExpWeightLoader::IsVisionWeight(const std::string& name) {
  // 本期不接入 vision forward；weight 需被 filter，避免下游 ProcessModelWeights 报缺 layer。
  return name.find("model.visual.") == 0 || name.find(".visual.") != std::string::npos;
}

Qwen4ExpWeightLoader::PleShardKey Qwen4ExpWeightLoader::ParsePleShardName(const std::string& weight_name) {
  // sglang qwen4_exp.py load_qwen4_exp_ple_shard: `\.ngram_embedding\.shard_(\d+)\.weight$`。
  // 真实命名（已对 checkpoint 验证）：`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight`
  // prefix 取 `.ngram_embedding.shard_N` 之前的部分，合并目标为 `<prefix>.ngram_embedding.weight`。
  static const std::regex kShardRe(R"(^(.+)\.ngram_embedding\.shard_(\d+)\.weight$)");
  std::smatch m;
  if (std::regex_match(weight_name, m, kShardRe)) {
    return {m[1].str(), std::stoi(m[2].str())};
  }
  return {"", -1};
}

// --- overrides ---------------------------------------------------------------

Status Qwen4ExpWeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  // 先调基类完成 Qwen35-MoE 侧过滤。
  STATUS_CHECK_RETURN(Qwen35MoeWeightLoader::FilterWeightNames(weight_names));

  // 剔除 vision 权重（本期 skip，不影响 language forward）。
  size_t before = weight_names.size();
  weight_names.erase(std::remove_if(weight_names.begin(), weight_names.end(),
                                    [](const std::string& name) { return IsVisionWeight(name); }),
                     weight_names.end());
  size_t after = weight_names.size();
  if (before != after) {
    KLLM_LOG_INFO << fmt::format("Qwen4-Exp: skipped {} vision weights (not consumed this iteration)",
                                 before - after);
  }
  return Status();
}

Status Qwen4ExpWeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                 int dev_rank,
                                                 std::unordered_map<std::string, Tensor>& device_model_weights,
                                                 std::unordered_map<std::string, Tensor>& left_host_weights) {
  // QSA applies the q/k Gemma norms as (1 + w) on the RAW checkpoint weight
  // (qsa_attention.cpp), while the base loader pre-increments q_norm/k_norm
  // for the plain-RMSNorm fused path. Stash the raw tensors and overwrite the
  // shifted device entries after the base pass. The MTP layer (num_layer)
  // stays on the dense path and keeps the shifted form.
  std::unordered_map<std::string, Tensor> raw_qk_norms;
  if (qwen4_exp_config_->qsa_config.enable) {
    const std::string mtp_layer_prefix = fmt::format("model.layers.{}.self_attn.", qwen4_exp_config_->num_layer);
    for (const auto& kv : host_model_weights) {
      std::string canon = StripLanguageModelPrefix(kv.first);
      if (canon.compare(0, mtp_layer_prefix.size(), mtp_layer_prefix) == 0) {
        continue;
      }
      if (canon.find(".self_attn.q_norm.weight") != std::string::npos ||
          canon.find(".self_attn.k_norm.weight") != std::string::npos) {
        raw_qk_norms.emplace(std::move(canon), kv.second);
      }
    }
  }

  // 先调基类处理主干（GDN + FA + MoE + FP8）；特殊分支（hyper_connection / PLE / QSA）由下面复制加载。
  STATUS_CHECK_RETURN(Qwen35MoeWeightLoader::ProcessModelWeights(host_model_weights, dev_rank, device_model_weights,
                                                                  left_host_weights));

  for (const auto& [canon, host_tensor] : raw_qk_norms) {
    device_model_weights[canon] = common_weight_loader_->MoveToDevice(host_tensor, dev_rank);
  }
  if (!raw_qk_norms.empty()) {
    KLLM_LOG_INFO << fmt::format("Qwen4-Exp: loaded {} raw (unshifted) QSA q/k norm weights", raw_qk_norms.size());
  }

  // kv head 复制（kv head 数 < attn TP，本模型 TP8 走这里）：覆盖基类的行切结果。
  STATUS_CHECK_RETURN(
      ReloadKvHeadReplicatedAttentionWeights(host_model_weights, dev_rank, device_model_weights));

  // PLE shard 表按 TP 行切片合并（每 rank 只物化自己的行子集，~6.4GB/rank @ TP8，
  // 等价 sglang copy_ple_rows_to_tp_embedding 的 [tp_start, tp_end) 交集拷贝）。
  STATUS_CHECK_RETURN(MergePleShards(host_model_weights, dev_rank, device_model_weights, left_host_weights));

  // hyper_connection / PLE / QSA 权重均为 replicated（sglang ReplicatedLinear / 普通 buffer），
  // 整张复制到 device，不参与 TP 切分。shard 名不按 replicated 处理：本 rank 待合并的
  // shard 必须留在 left_host_weights 里跨 batch 存活，直到 shard 集齐触发 MergePleShards；
  // 只清掉落在其他 rank 区间 [shard_start, shard_end) 之外的 shard（本 rank 永远不会消费，
  // ~320M 行 fp8 整表留在 host 白占内存）。
  const int tp_size = context_->global->GetTensorParallelSize();
  KLLM_CHECK_WITH_INFO(tp_size > 0 && dev_rank >= 0, "Qwen4-Exp PLE requires a positive TP size and nonnegative rank");
  const int tp_rank = dev_rank % tp_size;
  const uint32_t total_shards = qwen4_exp_config_->ple_config.split_ngram_parts;
  size_t skipped_shards = 0;
  if (total_shards > 0 && total_shards % static_cast<uint32_t>(tp_size) == 0) {
    const int64_t shards_per_rank = static_cast<int64_t>(total_shards) / tp_size;
    const int64_t shard_start = static_cast<int64_t>(tp_rank) * shards_per_rank;
    const int64_t shard_end = shard_start + shards_per_rank;
    for (auto it = left_host_weights.begin(); it != left_host_weights.end();) {
      const int64_t idx = ParsePleShardName(it->first).shard_idx;
      if (idx >= 0 && (idx < shard_start || idx >= shard_end)) {
        it = left_host_weights.erase(it);
        ++skipped_shards;
      } else {
        ++it;
      }
    }
  }
  if (skipped_shards > 0) {
    KLLM_LOG_INFO << fmt::format("Qwen4-Exp: dropped {} non-local PLE shard tensors from left host weights",
                                 skipped_shards);
  }

  size_t replicated = 0;
  std::vector<std::string> to_move;
  to_move.reserve(left_host_weights.size());
  for (const auto& kv : left_host_weights) {
    if (ParsePleShardName(kv.first).shard_idx >= 0) {
      continue;  // PLE shards are merged by MergePleShards, never replicated wholesale.
    }
    if (IsHyperConnectionWeight(kv.first) || IsPleWeight(kv.first) || IsQsaIndexerWeight(kv.first) ||
        IsMtpFusionWeight(kv.first)) {
      to_move.push_back(kv.first);
    }
  }
  for (const auto& name : to_move) {
    const Tensor& host_tensor = left_host_weights.at(name);
    // Store under the canonical name (model.*): the checkpoint prefixes the
    // text stack with `model.language_model.`, the modules bind `model.*`.
    device_model_weights[StripLanguageModelPrefix(name)] = common_weight_loader_->MoveToDevice(host_tensor, dev_rank);
    left_host_weights.erase(name);
    ++replicated;
  }
  if (replicated > 0) {
    KLLM_LOG_INFO << fmt::format(
        "Qwen4-Exp: replicated {} hyper_connection/PLE/QSA/MTP-fusion tensors to device rank {}",
                                 replicated, dev_rank);
  }
  return Status();
}

Status Qwen4ExpWeightLoader::MergePleShards(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                            int dev_rank,
                                            std::unordered_map<std::string, Tensor>& device_model_weights,
                                            std::unordered_map<std::string, Tensor>& left_host_weights) {
  // shard 命名：`<prefix>.ngram_embedding.shard_<N>.weight`（prefix = `...ple.ple_embedding`）
  // 合并目标：`<prefix>.ngram_embedding.weight`（dim=0 vstack，按 N 升序，~320M 行 fp8 大表）。
  //
  // TP 语义（等价 sglang copy_ple_rows_to_tp_embedding）：ngram 表按“行 vocab 分区”切 TP ——
  // rank r 持有全局行 [r * rows_per_rank, min(global_rows, (r+1)*rows_per_rank))，
  // rows_per_rank = ceil(global_rows / tp)。每 shard 行数相同且 shard 数能被 tp 整除时，
  // 分区边界与 shard 边界对齐，rank 只需合并自己的 shard 子集，不物化整表（~6.4GB/rank @ TP8）。
  // 模型侧 PleLayer 用同样的 rows_per_rank 公式推导 row_base。

  // group by prefix; value 是 (shard_idx, weight_name) 列表。
  std::unordered_map<std::string, std::vector<std::pair<int, std::string>>> groups;
  for (const auto& kv : host_model_weights) {
    const PleShardKey key = ParsePleShardName(kv.first);
    if (key.shard_idx >= 0) {
      groups[key.prefix].emplace_back(key.shard_idx, kv.first);
    }
  }
  if (groups.empty()) {
    return Status();
  }

  KLLM_CHECK_WITH_INFO(common_weight_loader_ != nullptr,
                       "Qwen4ExpWeightLoader::MergePleShards requires common_weight_loader_");

  const int tp_size = context_->global->GetTensorParallelSize();
  KLLM_CHECK_WITH_INFO(tp_size > 0 && dev_rank >= 0, "Qwen4-Exp PLE requires a positive TP size and nonnegative rank");
  const int tp_rank = dev_rank % tp_size;

  // The framework calls ProcessModelWeights once PER safetensors file, so each
  // call only sees the shards of that file (plus everything left_host_weights
  // carried over). Merging a partial set would silently truncate the ngram
  // table: wait until this rank's full shard range [shard_start, shard_end)
  // has been observed (out-of-range shards of other ranks are dropped by the
  // caller after each batch, so a rank never sees the full set unless TP=1).
  // Unconsumed shards stay in left_host_weights, which the framework re-feeds
  // into the next batch.
  const uint32_t total_shards = qwen4_exp_config_->ple_config.split_ngram_parts;
  KLLM_CHECK_WITH_INFO(total_shards > 0 && total_shards % static_cast<uint32_t>(tp_size) == 0,
                       fmt::format("Qwen4-Exp PLE: split_ngram_parts {} not divisible by TP {}", total_shards,
                                   tp_size));
  const int64_t shards_per_rank = static_cast<int64_t>(total_shards) / tp_size;
  const int64_t my_shard_start = static_cast<int64_t>(tp_rank) * shards_per_rank;
  const int64_t my_shard_end = my_shard_start + shards_per_rank;

  for (auto& kv : groups) {
    const std::string& prefix = kv.first;
    auto& shards = kv.second;
    size_t local_seen = 0;
    for (const auto& si : shards) {
      if (si.first >= my_shard_start && si.first < my_shard_end) {
        ++local_seen;
      }
    }
    if (local_seen < static_cast<size_t>(shards_per_rank)) {
      continue;
    }
    // 按 shard_idx 升序（HF 检查点没保证 unordered_map 遍历顺序）。
    std::sort(shards.begin(), shards.end(),
              [](const std::pair<int, std::string>& a, const std::pair<int, std::string>& b) {
                return a.first < b.first;
              });

    // 所有 shard 行数必须一致（sglang 允许最后一块较短，但本模型实测 128 × 2500012 完全均分）。
    const int64_t shard_rows = static_cast<int64_t>(host_model_weights.at(shards.front().second).shape[0]);
    for (const auto& si : shards) {
      KLLM_CHECK_WITH_INFO(static_cast<int64_t>(host_model_weights.at(si.second).shape[0]) == shard_rows,
                           "Qwen4-Exp PLE shards must have equal row counts for TP slicing");
    }
    const int n_shards = static_cast<int>(total_shards);
    const int64_t global_rows = shard_rows * n_shards;
    // rows_per_rank 与 sglang vocab 分区一致（ceil），并需能被 shard 粒度整除。
    const int64_t rows_per_rank = (global_rows + tp_size - 1) / tp_size;
    KLLM_CHECK_WITH_INFO(global_rows % tp_size == 0 && (global_rows / tp_size) % shard_rows == 0,
                         "Qwen4-Exp PLE shard count must be divisible by tensor-parallel size for rank slicing");
    const int64_t rank_start_row = static_cast<int64_t>(tp_rank) * rows_per_rank;
    const int64_t rank_end_row = rank_start_row + rows_per_rank;
    // 本 rank 的 shard 子集（my_shard_start/my_shard_end 见函数头），已按 shard_idx 升序。
    std::vector<std::string> local_shard_names;
    local_shard_names.reserve(shards_per_rank);
    for (const auto& si : shards) {
      if (si.first < my_shard_start || si.first >= my_shard_end) {
        continue;
      }
      local_shard_names.push_back(si.second);
    }
    KLLM_CHECK_WITH_INFO(static_cast<int>(local_shard_names.size()) == shards_per_rank,
                         "Qwen4-Exp PLE shard subset mismatch");

    // 目标表整块分配，逐 shard 从 host 直接拷进自己的行区间。不能走
    // MoveToDevice + AutoMergeWeight：那条路要求各 shard 与拼接结果同时在卡上，
    // 峰值是 2x 表大小。TP=8 时 2x6.4GB 还放得下，TP=1 时整表 ~51GB 双份必然 OOM。
    const Tensor& first_shard_host = host_model_weights.at(local_shard_names.front());
    const size_t row_width = first_shard_host.shape[1];
    const size_t local_rows = static_cast<size_t>(shard_rows) * static_cast<size_t>(shards_per_rank);
    Tensor merged(MemoryLocation::LOCATION_DEVICE, first_shard_host.dtype, {local_rows, row_width});
    size_t dst_offset = 0;
    for (const auto& shard_name : local_shard_names) {
      const Tensor& host_shard = host_model_weights.at(shard_name);
      KLLM_CHECK_WITH_INFO(host_shard.shape[1] == row_width,
                           "Qwen4-Exp PLE shards must have equal row widths for TP slicing");
      MemcpyAsync(merged.GetPtr<uint8_t>() + dst_offset, host_shard.GetPtr<void>(), host_shard.GetTotalBytes(),
                  MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
      dst_offset += host_shard.GetTotalBytes();
    }
    const std::string merged_name = StripLanguageModelPrefix(prefix) + ".ngram_embedding.weight";
    device_model_weights[merged_name] = merged;
    // 拷完再释放 host 侧 shard，设备峰值始终只有一张表。
    for (const auto& shard_name : local_shard_names) {
      left_host_weights.erase(shard_name);
    }
    const Tensor& merged_dev = device_model_weights.at(merged_name);
    KLLM_LOG_INFO << fmt::format(
        "Qwen4-Exp PLE: rank {} merged shards [{}, {}) into {} ({}x{}, global rows [{}, {}))", dev_rank, my_shard_start,
        my_shard_end, merged_name, merged_dev.shape[0], merged_dev.shape[1], rank_start_row, rank_end_row);
  }
  return Status();
}

Status Qwen4ExpWeightLoader::ReloadKvHeadReplicatedAttentionWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  // sglang QKVParallelLinear（layers/linear.py）在 kv head 数 < attn TP 时把 kv head 在
  // TP 组内复制：num_kv_head_replicas = kv_tp_size / total_num_kv_heads，
  // shard_id = kv_tp_rank / num_kv_head_replicas 即本 rank 持有的 kv head，每 rank 本地
  // 仍是整数个 kv head（本模型 2 kv head / TP8 → 1 个，rank r 取 head r / 4）。
  // 基类 ProcessCommonWeights 对 `.self_attn.k_proj/v_proj` 一律走 RowPara 行切
  // （512 行 / 8 = 64 行/rank = 1/4 个 head），而 QSA / dense FA 模块按
  // num_kv_heads_per_tp=1 即 256 行读写 K/V（layer_creation_context.cpp:44 的
  // DivRoundUp 契约），本地行内容与本 rank 应有的 kv head 完全对不上：KV cache 被
  // 写坏且不报错。这里按 kv head 复制语义重载这两张权重（基类结果被覆盖）。
  const int attn_tp = context_->global->GetAttentionTensorParallelSize();
  const size_t num_kv_heads = qwen4_exp_config_->num_key_value_heads;
  if (attn_tp <= 1 || num_kv_heads == 0 || static_cast<size_t>(attn_tp) <= num_kv_heads) {
    return Status();  // 每 rank 至少 1 个 kv head：行切本身就是 head 粒度的
  }
  KLLM_CHECK_WITH_INFO(attn_tp % static_cast<int>(num_kv_heads) == 0,
                       fmt::format("Qwen4-Exp: attn TP {} must be a multiple of num_key_value_heads {} "
                                   "(kv head replication, sglang QKVParallelLinear semantics)",
                                   attn_tp, num_kv_heads));
  const size_t replicas = static_cast<size_t>(attn_tp) / num_kv_heads;
  const size_t local_kv_head = static_cast<size_t>(dev_rank) / replicas;
  const size_t head_dim = qwen4_exp_config_->size_per_head;
  KLLM_CHECK_WITH_INFO(local_kv_head < num_kv_heads,
                       fmt::format("Qwen4-Exp: rank {} maps to kv head {} but only {} exist", dev_rank, local_kv_head,
                                   num_kv_heads));

  auto has_suffix = [](const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
  };

  size_t reloaded = 0;
  for (const auto& [host_name, host_tensor] : host_model_weights) {
    const std::string canon = RemapMtpLayers(StripLanguageModelPrefix(host_name));
    if (!has_suffix(canon, ".self_attn.k_proj.weight") && !has_suffix(canon, ".self_attn.v_proj.weight")) {
      continue;
    }
    // MTP 层走 dense fused MHA（query_key_value 打包），且未启用时权重已被过滤。
    if (ParseLayerIndex(canon) >= static_cast<int>(qwen4_exp_config_->num_layer)) {
      continue;
    }
    KLLM_CHECK_WITH_INFO(device_model_weights.count(canon) > 0,
                         fmt::format("Qwen4-Exp: {} missing from device weights before kv head replication", canon));
    KLLM_CHECK_WITH_INFO(
        device_model_weights.count(canon + "_scale_inv") == 0,
        fmt::format("Qwen4-Exp: {} is FP8 blockwise-quantized; kv head replication 未同步重载 block scale, "
                    "需要按 head_dim / block_n 重算 scale 行区间",
                    canon + "_scale_inv"));
    KLLM_CHECK_WITH_INFO(host_tensor.shape.size() == 2 && host_tensor.shape[0] == num_kv_heads * head_dim,
                         fmt::format("Qwen4-Exp: {} expects [num_kv_heads({}) * size_per_head({}), hidden], got {}",
                                     canon, num_kv_heads, head_dim, Vector2Str(host_tensor.shape)));
    const size_t in_dim = host_tensor.shape[1];
    const size_t row_bytes = in_dim * GetTypeSize(host_tensor.dtype);
    Tensor dev_tensor(MemoryLocation::LOCATION_DEVICE, host_tensor.dtype, {head_dim, in_dim});
    const uint8_t* src =
        static_cast<const uint8_t*>(host_tensor.GetPtr<void>()) + local_kv_head * head_dim * row_bytes;
    Memcpy2DAsync(dev_tensor.GetPtr<void>(), row_bytes, src, row_bytes, row_bytes, head_dim, MEMCPY_HOST_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
    device_model_weights[canon] = std::move(dev_tensor);
    ++reloaded;
  }
  if (reloaded > 0) {
    KLLM_LOG_INFO << fmt::format(
        "Qwen4-Exp: rank {} reloaded {} full-attention k/v proj as kv head {} (rows [{}, {}) of {} x {}), "
        "attn TP {} / kv heads {} = {} replicas",
        dev_rank, reloaded, local_kv_head, local_kv_head * head_dim, (local_kv_head + 1) * head_dim, head_dim,
        head_dim * num_kv_heads, attn_tp, num_kv_heads, replicas);
  }
  return Status();
}

Status Qwen4ExpWeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                     int dev_rank) {
  // QSA FA layers stay unpacked: the module binds separate q/k/v GEMMs and
  // applies the per-head gate itself, while the base loader fuses q/k/v into
  // query_key_value (+ attn_gate) for the dense MHA path. Hide the fused
  // q_proj from the base FA pack, then de-interleave it below. The MTP layer
  // keeps the dense fused form.
  const bool use_qsa = qwen4_exp_config_->qsa_config.enable;
  std::vector<int> qsa_fused_layers;
  if (use_qsa) {
    for (uint32_t i = 0; i < qwen4_exp_config_->num_layer; ++i) {
      const std::string q_key = fmt::format("model.layers.{}.self_attn.q_proj.weight", i);
      auto it = dev_weights_map.find(q_key);
      if (it == dev_weights_map.end()) continue;  // GDN layer or not on this rank
      dev_weights_map[q_key + "#qsa_fused"] = it->second;
      dev_weights_map.erase(it);
      qsa_fused_layers.push_back(static_cast<int>(i));
    }
  }

  // 隐藏 PLE 合并表：它是 embedding 查找表（自带 per-shard weight_scale），不是
  // block-quant GEMM 权重 —— 基类 BindFp8WeightScales 会因缺 <name>_scale_inv
  // 直接报错并中止 LoadWeights（QSA unpack / PLE postprocess 全部跳过，
  // FA 层空权重在 warmup 时段错误）。
  std::vector<std::pair<std::string, Tensor>> hidden_ple_tables;
  for (const uint32_t one_based : qwen4_exp_config_->ple_config.layer_ids) {
    if (one_based == 0) {
      continue;
    }
    const std::string merged_name =
        fmt::format("model.layers.{}.ple.ple_embedding.ngram_embedding.weight", one_based - 1u);
    auto it = dev_weights_map.find(merged_name);
    if (it == dev_weights_map.end()) {
      continue;
    }
    hidden_ple_tables.emplace_back(merged_name, std::move(it->second));
    dev_weights_map.erase(it);
  }

  // 先调基类完成主干（GDN + FA + MoE + FP8）的 FP8 scale 绑定与融合。
  STATUS_CHECK_RETURN(Qwen35MoeWeightLoader::PostProcessModelWeights(dev_weights_map, dev_rank));

  for (auto& [name, tensor] : hidden_ple_tables) {
    dev_weights_map[name] = std::move(tensor);
  }

  if (use_qsa && !qsa_fused_layers.empty()) {
    auto& fuse_stream = context_->device->GetMemoryManageStream();
    for (const int layer_idx : qsa_fused_layers) {
      const std::string p = fmt::format("model.layers.{}.self_attn.", layer_idx);
      Tensor& q = dev_weights_map.at(p + "q_proj.weight#qsa_fused");
      KLLM_CHECK_WITH_INFO(q.dtype != DataType::TYPE_FP8_E4M3,
                           fmt::format("QSA FA unpack expects bf16 attention weights, layer {}", layer_idx));
      const size_t head_dim = qwen4_exp_config_->size_per_head;
      const size_t hidden = q.shape[1];
      KLLM_CHECK_WITH_INFO(q.shape[0] % (2 * head_dim) == 0,
                           fmt::format("QSA fused q_proj rows {} not divisible by 2*head_dim {} (layer {})",
                                       q.shape[0], 2 * head_dim, layer_idx));
      const size_t num_heads = q.shape[0] / (2 * head_dim);
      const size_t query_dim = num_heads * head_dim;
      // 逐头 [query | gate] 交织行：每 2*head_dim 行块取前/后 head_dim 行。
      Tensor query_part(MemoryLocation::LOCATION_DEVICE, q.dtype, {query_dim, hidden});
      Tensor gate_part(MemoryLocation::LOCATION_DEVICE, q.dtype, {query_dim, hidden});
      const size_t row_bytes = hidden * GetTypeSize(q.dtype);
      const size_t src_pitch = 2 * head_dim * row_bytes;
      const size_t dst_pitch = head_dim * row_bytes;
      const uint8_t* src = static_cast<const uint8_t*>(q.GetPtr<void>());
      Memcpy2DAsync(query_part.GetPtr<void>(), dst_pitch, src, src_pitch, dst_pitch, num_heads,
                    MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
      Memcpy2DAsync(gate_part.GetPtr<void>(), dst_pitch, src + dst_pitch, src_pitch, dst_pitch, num_heads,
                    MEMCPY_DEVICE_TO_DEVICE, fuse_stream);
      // Separate-GEMM consumers take the [in, out] cublas layout.
      common_weight_loader_->Permute2D(query_part, dev_rank);
      common_weight_loader_->Permute2D(gate_part, dev_rank);
      dev_weights_map[p + "q_proj.weight"] = std::move(query_part);
      dev_weights_map[p + "attn_gate.weight"] = std::move(gate_part);
      dev_weights_map.erase(p + "q_proj.weight#qsa_fused");
      for (const char* proj : {"k_proj.weight", "v_proj.weight", "o_proj.weight", "indexer.index_qk_proj.weight"}) {
        auto proj_it = dev_weights_map.find(p + proj);
        if (proj_it != dev_weights_map.end()) {
          common_weight_loader_->Permute2D(proj_it->second, dev_rank);
        }
      }
    }
    StreamSynchronize(fuse_stream);
    KLLM_LOG_INFO << fmt::format("Qwen4-Exp QSA postprocess: unpacked {} FA layers (separate q/k/v + attn_gate)",
                                 qsa_fused_layers.size());
  }

  // PLE 权重 replicated 整张加载（不 TP 切分），但 key/value 投影是 torch
  // Linear 的 [out, in] 布局，模型侧 cublas GEMM 需要 B = [k=in, n=out] = Wᵀ：
  //   key_proj   [10240, 2560] -> [2560, 10240]   （embed_dim -> hc*hs）
  //   value_proj [2560, 2560]  -> [2560, 2560]    （embed_dim -> hs，方形也需
  //    逐元素转置，Permute2D）
  // conv1d 是 depthwise 权重 [10240, 1, 4] -> [10240, 4]（groups == channels，
  // kernel 维保持最后，kernels 以 [c, k] 直读）。
  for (const uint32_t one_based : qwen4_exp_config_->ple_config.layer_ids) {
    if (one_based == 0) {
      continue;
    }
    const std::string ple_prefix = fmt::format("model.layers.{}.ple", one_based - 1u);
    const std::string key_proj_name = ple_prefix + ".key_proj.weight";
    const std::string value_proj_name = ple_prefix + ".value_proj.weight";
    const std::string conv1d_name = ple_prefix + ".conv1d.weight";
    KLLM_CHECK_WITH_INFO(dev_weights_map.count(key_proj_name) > 0 && dev_weights_map.count(value_proj_name) > 0 &&
                             dev_weights_map.count(conv1d_name) > 0,
                         "Qwen4-Exp PLE key_proj/value_proj/conv1d weights missing for " + ple_prefix);
    STATUS_CHECK_RETURN(common_weight_loader_->Permute2D(dev_weights_map.at(key_proj_name), dev_rank));
    STATUS_CHECK_RETURN(common_weight_loader_->Permute2D(dev_weights_map.at(value_proj_name), dev_rank));
    Tensor& conv1d = dev_weights_map.at(conv1d_name);
    const size_t channels =
        static_cast<size_t>(qwen4_exp_config_->hyper_connection_config.hc_count) * qwen4_exp_config_->hidden_units;
    KLLM_CHECK_WITH_INFO(
        conv1d.shape.size() == 3 && conv1d.shape[1] == 1 && conv1d.shape[0] == channels,
        fmt::format("Qwen4-Exp conv1d weight must be [channels, 1, kernel] (got {})", Vector2Str(conv1d.shape)));
    conv1d.shape = {conv1d.shape[0], conv1d.shape[2]};
    KLLM_LOG_INFO << fmt::format(
        "Qwen4-Exp PLE postprocess: {}: key_proj {}x{} value_proj {}x{} conv1d {}x{}", ple_prefix,
        dev_weights_map.at(key_proj_name).shape[0], dev_weights_map.at(key_proj_name).shape[1],
        dev_weights_map.at(value_proj_name).shape[0], dev_weights_map.at(value_proj_name).shape[1], conv1d.shape[0],
        conv1d.shape[1]);
  }

  // MTP 残差融合投影（replicated）：torch Linear [out=2560, in=2560] -> cublas
  // B=[k=in, n=out]（方形也需逐元素转置，同 PLE value_proj）。MTP 未启用时权重
  // 已在 FilterWeightNames 被剔除，count==0 直接跳过。
  for (const char* fc_name : {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
    auto it = dev_weights_map.find(fc_name);
    if (it == dev_weights_map.end()) {
      continue;
    }
    STATUS_CHECK_RETURN(common_weight_loader_->Permute2D(it->second, dev_rank));
    KLLM_LOG_INFO << fmt::format("Qwen4-Exp MTP postprocess: {} -> {}x{}", fc_name, it->second.shape[0],
                                 it->second.shape[1]);
  }
  return Status();
}

}  // namespace ksana_llm
