/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen4_exp/qwen4_exp_config_parser.h"

#include <memory>
#include <string>
#include <vector>

#include "utils/logger.h"

namespace ksana_llm {

Status Qwen4ExpConfigParser::ParseModelConfig(const nlohmann::json& config_json,
                                              const ParallelismBasicConfig& parallel_basic_config,
                                              const std::string& model_dir,
                                              std::shared_ptr<BaseModelConfig>& model_config) {
  // 基类解析 GDN + FA + MoE + FP8 + MTP 主干（CreateConfig 已产出 Qwen4ExpConfig）。
  STATUS_CHECK_RETURN(
      Qwen35MoeConfigParser::ParseModelConfig(config_json, parallel_basic_config, model_dir, model_config));

  auto qwen4_exp_config = std::dynamic_pointer_cast<Qwen4ExpConfig>(model_config);
  if (!qwen4_exp_config) {
    return Status(RET_MODEL_LOAD_FAILED, "Qwen4-Exp config cast failed");
  }
  qwen4_exp_config->type = "qwen4_exp";

  // ---- HyperConnection (Gated Residual) ----
  auto& hc = qwen4_exp_config->hyper_connection_config;
  hc.hc_count = config_json.value("hc_count", 4u);
  hc.hc_lowrank = config_json.value("hc_lowrank", 320u);
  hc.hc_per_branch_norm = config_json.value("hc_per_branch_norm", true);
  // 本 checkpoint MTP 层 hc 不 +1（mtp.*hyper_connection* 权重均为 [4, 10240]）。
  hc.mtp_hc = config_json.value("mtp_hc", false);

  // 隐式复用 BaseModelConfig::mhc 作 bank 宽度载体（DeepSeek V4 同款回填）：
  // hc_mult = hc_count 使 forwarding_context 的 max_dim 覆盖 [t, hc*hs]=10240
  // bank，且 ModelRunner GetHiddenShape 的 per_token_width 与 MTP next-step
  // hidden（= hc bank）一致。Qwen4-Exp 不实例化 Mhc module（initial/final 由
  // HyperConnectionLayer 承担），此处只影响 buffer 尺寸，不触发 MHC kernel 路径。
  qwen4_exp_config->mhc = &qwen4_exp_config->mhc_config;
  qwen4_exp_config->mhc_config.hc_mult = hc.hc_count;
  qwen4_exp_config->mhc_config.hc_sinkhorn_iters = 0;
  qwen4_exp_config->mhc_config.hc_eps = 0.0f;

  // ---- PLE (N-gram Embedding) ----
  auto& ple = qwen4_exp_config->ple_config;
  if (config_json.contains("ple_layer_ids") && config_json["ple_layer_ids"].is_array()) {
    ple.layer_ids = config_json["ple_layer_ids"].get<std::vector<uint32_t>>();
  }
  ple.ngram_size = config_json.value("ngram_size", 3u);
  ple.heads_per_ngram = config_json.value("heads_per_ngram", 8u);
  ple.ngram_heads = (ple.ngram_size > 0 ? ple.ngram_size - 1 : 0) * ple.heads_per_ngram;
  ple.ngram_vocab_size_base = config_json.value("ngram_vocab_size_base", 20000000u);
  ple.split_ngram_parts = config_json.value("split_ngram_parts", 128u);
  ple.make_ngram_vocab_size_divisible_by =
      config_json.value("make_ngram_vocab_size_divisible_by", 128u);
  ple.ple_conv_kernel_size = config_json.value("ple_conv_kernel_size", 4u);
  ple.ple_embed_dim =
      config_json.value("ple_embed_dim", static_cast<uint32_t>(qwen4_exp_config->hidden_units));
  // ngram hash 的 EOS 段重置（sglang Qwen4ExpNGramEmbedding: config.eos_token_id）。
  ple.eos_token_id = config_json.value("eos_token_id", static_cast<int64_t>(248044));

  // ---- QSA (Qwen Sparse Attention) indexer ----
  auto& qsa = qwen4_exp_config->qsa_config;
  // sglang is_qwen_qsa: `indexer_n_heads` present in the text config = the
  // compressed QSA variant. Without it the FA layers stay dense MHA.
  qsa.enable = config_json.contains("indexer_n_heads");
  qsa.indexer_budget = config_json.value("indexer_budget", 2048u);
  qsa.indexer_compress_ratio = config_json.value("indexer_compress_ratio", 4u);
  qsa.indexer_head_dim = config_json.value("indexer_head_dim", 128u);
  qsa.indexer_n_heads = config_json.value("indexer_n_heads", 4u);
  qsa.indexer_kv_heads = config_json.value("indexer_kv_heads", 1u);

  // ---- MTP 独立 rope_theta ----
  // HF `mtp.rope_theta`（本模型为 1e7），与 language rope_theta 独立。
  if (config_json.contains("mtp") && config_json["mtp"].is_object()) {
    qwen4_exp_config->mtp_rope_theta =
        config_json["mtp"].value("rope_theta", qwen4_exp_config->rope_theta);
  } else {
    qwen4_exp_config->mtp_rope_theta = qwen4_exp_config->rope_theta;
  }

  KLLM_LOG_INFO << fmt::format(
      "Qwen4-Exp config parsed: hc_count={}, hc_lowrank={}, hc_per_branch_norm={}, mtp_hc={}, "
      "hc_mult={}, ple_layers={}, ngram={}x{}(heads={}), ple_eos={}, qsa_enable={}, indexer_budget={}, "
      "mtp_rope_theta={}",
      hc.hc_count, hc.hc_lowrank, hc.hc_per_branch_norm, hc.mtp_hc, qwen4_exp_config->mhc_config.hc_mult,
      ple.layer_ids.size(), ple.ngram_size, ple.heads_per_ngram, ple.ngram_heads, ple.eos_token_id, qsa.enable,
      qsa.indexer_budget, qwen4_exp_config->mtp_rope_theta);

  return Status();
}

}  // namespace ksana_llm
