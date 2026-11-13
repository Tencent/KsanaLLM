/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/qwen3_5_moe/qwen3_5_moe_weight_loader.h"
#include "models/qwen4_exp/qwen4_exp_config.h"

namespace ksana_llm {

// Qwen4-Exp weight loader：继承 Qwen35MoeWeightLoader 拿到 GDN + FA + MoE + FP8 blockwise
// 全套加载逻辑；新增：
//   - hyper_connection 权重按 replicated 加载（不 TP 切分）
//   - PLE shard 按 TP 行分区子集拼接（`ple.ple_embedding.ngram_embedding.shard_0..127` →
//     rank 本地 `ngram_embedding.weight`，128 shard × 2500012 行 fp8，TP8 每 rank ~6.4GB）
//   - PLE ngram buffers（layer_multipliers / ngram_heads_vocab_sizes / ngram_heads_offsets /
//     weight_scale）按 replicated 加载
//   - QSA indexer 权重加载
//   - Vision 权重 skip（本期不接入 forward）
//   - MTP 层 hyper_connection 支持（hc_count+1）
class Qwen4ExpWeightLoader : public Qwen35MoeWeightLoader {
 public:
  Qwen4ExpWeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                       std::shared_ptr<Context> context);
  ~Qwen4ExpWeightLoader() override = default;

  // 过滤 vision 权重与其他不参与本次 forward 的 tensor。
  Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  // 处理 hyper_connection / PLE / QSA indexer 独有权重；其他复用基类实现。
  Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                             std::unordered_map<std::string, Tensor>& device_model_weights,
                             std::unordered_map<std::string, Tensor>& left_host_weights) override;

  // 基类完成 FP8 scale 绑定与融合；PLE / hyper_connection / QSA 权重保持原样（replicated）。
  Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank) override;

 protected:
  // 把 `<prefix>.ngram_embedding.shard_<N>.weight`（prefix = `...ple.ple_embedding`）按 index 顺序，
  // 按本 rank 的 TP 行分区子集合并（dim=0 vstack）：
  //   1) regex 解析 shard 名 → group by prefix
  //   2) 校验 shard 行数一致且 shard 数能被 tp 整除
  //   3) rank r 只合并 shard 子集 [r * n_shards/tp, (r+1) * n_shards/tp)
  //   4) 调 common_weight_loader_->AutoMergeWeight(dim=0) 合并成 `<prefix>.ngram_embedding.weight`
  //   5) 从 left_host_weights 抹掉原始 shard entries
  // 行分区与 sglang `copy_ple_rows_to_tp_embedding` 等价（rank r 全局行 [r*rows_per_rank, ...)，
  // rows_per_rank = ceil(global_rows / tp)）；本模型 128 shard × 2500012 行，TP8 下每 rank 16 shard
  // ~6.4GB，不物化 51GB 整表。PleLayer 侧 row_base 用同样公式推导。
  Status MergePleShards(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                        std::unordered_map<std::string, Tensor>& device_model_weights,
                        std::unordered_map<std::string, Tensor>& left_host_weights);

  // kv head 数 < attn TP 时，把 full_attention 层的 k_proj/v_proj 由「整张行切」
  // 重载为「按 kv head 复制切分」（等价 sglang QKVParallelLinear 的
  // num_kv_head_replicas 语义）。TP >= num_kv_heads 时是 no-op。
  Status ReloadKvHeadReplicatedAttentionWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                int dev_rank,
                                                std::unordered_map<std::string, Tensor>& device_model_weights);

 public:
  // 纯字符串解析：把 `<prefix>.ngram_embedding.shard_<N>.weight` 拆成 (prefix, shard_idx)。
  // 真实命名（checkpoint 实测）：`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_17.weight`
  // → prefix = `model.language_model.layers.1.ple.ple_embedding`。
  // shard_idx == -1 表示不匹配。用于 MergePleShards 的分组阶段；也作为 T12 单测入口，避免 CUDA 依赖。
  struct PleShardKey {
    std::string prefix;  // e.g. `model.layers.1.ple.ple_embedding`
    int shard_idx;       // -1 = not a shard
  };
  static PleShardKey ParsePleShardName(const std::string& weight_name);

 private:
  // 判断某 tensor name 是否属于 hyper_connection 分支（layer 级 + 全局 mixer）。
  static bool IsHyperConnectionWeight(const std::string& name);
  // 判断某 tensor name 是否属于 PLE 分支。
  static bool IsPleWeight(const std::string& name);
  // 判断某 tensor name 是否属于 QSA indexer 分支。
  static bool IsQsaIndexerWeight(const std::string& name);
  // 判断某 tensor name 是否属于 MTP 残差融合分支（replicated [out, in] torch Linear，
  // 基类的 mtp.fc.weight 分支是 qwen3.5 的 [H, 2H] eh_proj，不匹配这两个名字）。
  static bool IsMtpFusionWeight(const std::string& name);
  // 判断某 tensor name 是否属于 vision 分支（本期 skip）。
  static bool IsVisionWeight(const std::string& name);

  std::shared_ptr<Qwen4ExpConfig> qwen4_exp_config_;
};

}  // namespace ksana_llm
