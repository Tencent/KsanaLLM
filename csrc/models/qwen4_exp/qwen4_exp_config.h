/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "models/qwen3_5_moe/qwen3_5_moe_config.h"
#include "configure/model_structures.h"

namespace ksana_llm {

// Qwen4-Exp (Qwen3.8-Flash-Next) hyper-connection (Gated Residual) geometry.
// 每层 attn/mlp 前后各一次 mix/combine；权重按 replicated 加载（sglang GatedResidual 无 TP 切分）。
struct HyperConnectionConfig {
  uint32_t hc_count = 4;                  // hc_count；checkpoint 实测 MTP 层同为 4（hc*hs=10240）
  uint32_t hc_lowrank = 320;              // hc_lowrank
  // hc_norm 为 per-branch grouped Gemma norm：权重 [hc*hs]=10240 每 branch 独立，
  // group=hs=2560（GroupedGemmaRMSNorm，kernel 走 ple_grouped_rmsnorm_one_plus_w）。
  bool hc_per_branch_norm = true;
  // sglang GatedResidual 在 mtp_hc 且 role 含 "mtp" 时 hc+1；本 checkpoint（Qwen3.8-
  // Flash-Next-FP8）的 mtp.hyper_connection_mixer.* / mtp.layers.0.* 权重均为
  // [4, 10240] / [10240] → MTP hc = 4，不 +1（10240 % 2048 == 0，fused 路径可用）。
  bool mtp_hc = false;
};

// Qwen4-Exp N-gram Embedding (PLE) geometry。
// ngram 表 [padded_vocab, 160] fp8 按 vocab 行 TP 切（loader MergePleShards 已按
// rank 合并本地 shard）；key/value_proj + 三组 grouped norm + depthwise conv1d 全
// 复制。per-head vocab（16 head 各自的素数区间）与 layer_multipliers 均在
// checkpoint buffer（...ple_embedding.ngram_heads_vocab_sizes / offsets /
// layer_multipliers），模型侧直接绑定，无需 C++ 重算素数。
struct PleConfig {
  std::vector<uint32_t> layer_ids;        // ple_layer_ids（HF 1-based，通常 [2] → HF layer 1）
  uint32_t ngram_size = 3;                // over_embedding_n；conv dilation = ngram_size
  uint32_t heads_per_ngram = 8;           // over_embedding_k
  uint32_t ngram_heads = 16;              // (ngram_size-1) * heads_per_ngram，派生量
  uint32_t ngram_vocab_size_base = 20000000u;   // num_embeddings 底
  uint32_t split_ngram_parts = 128;       // HF shard 数
  uint32_t make_ngram_vocab_size_divisible_by = 128;
  uint32_t ple_conv_kernel_size = 4;
  uint32_t ple_embed_dim = 2560;          // 16 heads * 160 cols，key_proj 的 K 维
  int64_t eos_token_id = 248044;          // ngram hash 的 EOS 段重置（text_config.eos_token_id）
};

// Qwen4-Exp QSA (Qwen Sparse Attention) indexer geometry.
// 每层独立压缩，与 DeepSeek V4 DSA 不完全等价，但可尝试复用 flash_sparse_mla_indexer_layer；
// 若 kernel diff 不达则从 sglang layers/attention/dsa/dsa_indexer.py 新移植。
struct QsaConfig {
  // sglang `is_qwen_qsa`: the compressed variant is enabled by the presence of
  // `indexer_n_heads` in the HF text config (set by the qwen4_exp parser).
  bool enable = false;
  uint32_t indexer_budget = 2048;
  uint32_t indexer_compress_ratio = 4;
  uint32_t indexer_head_dim = 128;
  uint32_t indexer_n_heads = 4;
  uint32_t indexer_kv_heads = 1;
};

// Qwen4-Exp 主 config：继承 Qwen35MoeConfig 拿到 GDN + FA + MoE + FP8 + MTP 全套，
// 追加 hyper_connection / PLE / QSA 三块 Qwen4-Exp 独有几何。
// 消费方约定：linear_attn 层参数走 BaseModelConfig::gdn；full_attention 层的 QSA
// 走 qsa_config；hyper_connection 与 PLE 走各自 sub-config。
struct Qwen4ExpConfig : public Qwen35MoeConfig {
  virtual ~Qwen4ExpConfig() {}

  // 三块 Qwen4-Exp 独有 sub-config（value 成员，由 parser 填充后可从 model.cpp 直接读）。
  HyperConnectionConfig hyper_connection_config;
  PleConfig ple_config;
  QsaConfig qsa_config;

  // 隐式复用 BaseModelConfig::mhc 作 bank 宽度载体（DeepSeek V4 同款 value 成员 +
  // 指针回填）：hc_mult = hc_count。只影响 forwarding_context max_dim 与
  // ModelRunner::GetHiddenShape 的 per_token_width（MTP next-step hidden = hc bank
  // [t, hc*hs]）；Qwen4-Exp 不实例化 Mhc module，不触发 MHC kernel 路径。
  MhcConfig mhc_config;

  // MTP 分支独立 rope_theta（HF `mtp.rope_theta`，Qwen4-Exp 用 1e7）。
  float mtp_rope_theta = 10000000.0f;

  // partial_rotary_factor 已由 Qwen35Config 承载；不重复声明。
  // linear_num_key_heads / linear_num_value_heads / linear_key_head_dim 等也已由 Qwen35Config 承载。
  // gdn.full_attention_layers 与 layer_types 循环由 Qwen35ConfigParser::ParseModelConfig 落地。
};

}  // namespace ksana_llm
