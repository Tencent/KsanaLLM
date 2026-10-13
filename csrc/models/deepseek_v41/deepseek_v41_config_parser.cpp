/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_config_parser.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "utils/logger.h"

namespace ksana_llm {

nlohmann::json DeepSeekV41ConfigParser::FlattenTextConfig(const nlohmann::json &config_json) {
  if (!config_json.contains("text_config") || !config_json.at("text_config").is_object()) {
    return config_json;
  }

  nlohmann::json flat = config_json.at("text_config");
  // Top-level keys that the DeepSeek-V4 parser reads but that the V4.1 checkpoint keeps
  // outside `text_config`. They are copied into the flattened object unless text_config already
  // provides them.
  constexpr const char *kVlmTopLevelKeys[] = {"quantization_config", "bos_token_id", "eos_token_id", "pad_token_id",
                                              "tie_word_embeddings", "torch_dtype",  "dtype",        "architectures"};
  for (const char *key : kVlmTopLevelKeys) {
    if (!flat.contains(key) && config_json.contains(key)) {
      flat[key] = config_json.at(key);
    }
  }
  return flat;
}

Status DeepSeekV41ConfigParser::ParseEngramConfig(const nlohmann::json &config_json,
                                                  std::shared_ptr<DeepSeekV41Config> config) {
  EngramConfig &engram = config->engram_config;
  if (config_json.contains("engram_layer_ids") && config_json.at("engram_layer_ids").is_array()) {
    engram.engram_layer_ids = config_json.at("engram_layer_ids").get<std::vector<int>>();
  }
  if (config_json.contains("engram_num_embeddings") && config_json.at("engram_num_embeddings").is_array()) {
    engram.engram_num_embeddings = config_json.at("engram_num_embeddings").get<std::vector<size_t>>();
  }
  engram.engram_max_ngram_size = config_json.value("engram_max_ngram_size", 1u);
  engram.engram_vocab_size = config_json.value("engram_vocab_size", 0u);
  engram.engram_n_heads = config_json.value("engram_n_heads", 0u);
  engram.engram_head_dim = config_json.value("engram_head_dim", 0u);
  engram.engram_pad_token_id = config_json.value("engram_pad_token_id", 2u);
  engram.engram_compressed_vocab_size = config_json.value("engram_compressed_vocab_size", 0u);

  if (!engram.Enabled()) {
    // Missing `engram_layer_ids` removes the n-gram memory from the served model without failing.
    // That is legitimate for a checkpoint without Engram, but if other `engram_*` keys are present
    // the key was most likely renamed or kept outside `text_config`, and the model would silently
    // run without Engram and mismatch the checkpoint's expected outputs.
    bool has_other_engram_keys = false;
    for (auto it = config_json.begin(); it != config_json.end(); ++it) {
      if (it.key().rfind("engram_", 0) == 0) {
        has_other_engram_keys = true;
        break;
      }
    }
    if (has_other_engram_keys) {
      KLLM_LOG_WARNING << "deepseek_v41: config.json carries engram_* keys but no engram_layer_ids; Engram is "
                          "disabled and the model will be served without its n-gram memory";
    } else {
      KLLM_LOG_WARNING << "Engram is disabled (no engram_layer_ids in config.json)";
    }
    return Status();
  }

  // A layer count at or below an Engram layer id leaves that layer without its Engram module. That is expected for a
  // truncated load (for example a num_hidden_layers override for a partial test). A full model has num_hidden_layers
  // above every Engram layer id, so this warning is never printed for it.
  std::string dropped_engram_layers;
  for (const int layer_id : engram.engram_layer_ids) {
    if (static_cast<int64_t>(layer_id) >= static_cast<int64_t>(config->num_layer)) {
      dropped_engram_layers += (dropped_engram_layers.empty() ? "" : ",") + std::to_string(layer_id);
    }
  }
  if (!dropped_engram_layers.empty()) {
    KLLM_LOG_WARNING << fmt::format(
        "deepseek_v41: num_hidden_layers={} is at or below Engram layer id(s) {}; those Engram modules are not built. "
        "This is expected for a truncated load and is not a complete model.",
        config->num_layer, dropped_engram_layers);
  }

  // `engram_num_embeddings` is indexed by the position of the layer inside `engram_layer_ids`;
  // without a one-to-one mapping the per-layer table size (and therefore the row sharding) cannot
  // be resolved.
  KLLM_CHECK_WITH_INFO(engram.engram_layer_ids.size() == engram.engram_num_embeddings.size(),
                       fmt::format("engram_num_embeddings size {} does not match engram_layer_ids size {}",
                                   engram.engram_num_embeddings.size(), engram.engram_layer_ids.size()));
  KLLM_CHECK_WITH_INFO(engram.engram_max_ngram_size >= 1 && engram.engram_n_heads > 0 && engram.engram_head_dim > 0,
                       fmt::format("invalid engram shape: max_ngram_size={}, n_heads={}, head_dim={}",
                                   engram.engram_max_ngram_size, engram.engram_n_heads, engram.engram_head_dim));

  std::string layer_list;
  for (size_t i = 0; i < engram.engram_layer_ids.size(); ++i) {
    layer_list += fmt::format("{}(rows={}){}", engram.engram_layer_ids[i], engram.engram_num_embeddings[i],
                              i + 1 == engram.engram_layer_ids.size() ? "" : ", ");
  }
  KLLM_LOG_INFO << fmt::format(
      "Using engram model, layers: [{}], max_ngram_size: {}, n_hash_cols: {}, head_dim: {}, vocab_size: {}, "
      "compressed_vocab_size: {}, pad_token_id: {}",
      layer_list, engram.engram_max_ngram_size, engram.NumHashCols(), engram.engram_head_dim, engram.engram_vocab_size,
      engram.engram_compressed_vocab_size, engram.engram_pad_token_id);
  return Status();
}

Status DeepSeekV41ConfigParser::ParseDsv41AttnConfig(const nlohmann::json &config_json,
                                                     std::shared_ptr<DeepSeekV41Config> config) {
  Dsv41AttnConfig &attn = config->dsv41_attn_config;

  if (config_json.contains("kv_source_layer_ids") && config_json.at("kv_source_layer_ids").is_array()) {
    auto vec = config_json.at("kv_source_layer_ids").get<std::vector<uint32_t>>();
    attn.kv_source_layer_ids = std::unordered_set<uint32_t>(vec.begin(), vec.end());
  }
  if (config_json.contains("index_source_layer_ids") && config_json.at("index_source_layer_ids").is_array()) {
    auto vec = config_json.at("index_source_layer_ids").get<std::vector<uint32_t>>();
    attn.index_source_layer_ids = std::unordered_set<uint32_t>(vec.begin(), vec.end());
  }
  attn.candidate_source_layer_id = config_json.value("candidate_source_layer_id", -1);
  attn.candidate_topk_blocks = config_json.value("candidate_topk_blocks", 0u);
  attn.candidate_block_size = config_json.value("candidate_block_size", 0u);

  config->dsv41_attn = &config->dsv41_attn_config;

  // unordered_set iteration order is unspecified; sort for a deterministic log line.
  auto join_ids = [](const std::unordered_set<uint32_t> &ids) {
    std::vector<uint32_t> sorted_ids(ids.begin(), ids.end());
    std::sort(sorted_ids.begin(), sorted_ids.end());
    std::string joined;
    for (size_t i = 0; i < sorted_ids.size(); ++i) {
      joined += fmt::format("{}{}", sorted_ids[i], i + 1 == sorted_ids.size() ? "" : ", ");
    }
    return joined;
  };

  if (attn.IsHierarchicalIndexerEnabled()) {
    const uint32_t candidate_layer = static_cast<uint32_t>(attn.candidate_source_layer_id);

    // The candidate source layer feeds both the KV and the indexer scores for the layers above it.
    KLLM_CHECK_WITH_INFO(
        attn.IsKvSourceLayer(candidate_layer) && attn.IsIndexSourceLayer(candidate_layer),
        fmt::format("deepseek_v41: candidate_source_layer_id {} must be both a kv source layer and an index source "
                    "layer, kv_source_layer_ids=[{}], index_source_layer_ids=[{}]",
                    candidate_layer, join_ids(attn.kv_source_layer_ids), join_ids(attn.index_source_layer_ids)));

    // The candidate source layer keep its KV uncompressed (compress_ratio 1), and the
    // selection geometry is fixed: exactly 2048 top-k blocks of 8 tokens each.
    const std::vector<uint32_t> &compress_ratios = config->dsv4_attn_config.compress_ratios;
    KLLM_CHECK_WITH_INFO(compress_ratios[candidate_layer] == 1u,
                         fmt::format("deepseek_v41: candidate_source_layer_id {} must have compress_ratio 1, got {}",
                                     candidate_layer, compress_ratios[candidate_layer]));
    KLLM_CHECK_WITH_INFO(attn.candidate_topk_blocks == 2048u && attn.candidate_block_size == 8u,
                         fmt::format("deepseek_v41: candidate_topk_blocks must be 2048 and candidate_block_size must "
                                     "be 8 when candidate_source_layer_id is set, got candidate_topk_blocks={}, "
                                     "candidate_block_size={}",
                                     attn.candidate_topk_blocks, attn.candidate_block_size));
  }

  KLLM_LOG_INFO << fmt::format(
      "deepseek_v41: kv_source_layer_ids=[{}], index_source_layer_ids=[{}], candidate_source_layer_id={}, "
      "candidate_topk_blocks={}, candidate_block_size={}",
      join_ids(attn.kv_source_layer_ids), join_ids(attn.index_source_layer_ids), attn.candidate_source_layer_id,
      attn.candidate_topk_blocks, attn.candidate_block_size);
  return Status();
}

Status DeepSeekV41ConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                                 const ParallelismBasicConfig &parallel_basic_config,
                                                 const std::string &model_dir,
                                                 std::shared_ptr<BaseModelConfig> &model_config) {
  KLLM_LOG_INFO << "Parse config using deepseek v41 config parser";
  std::shared_ptr<DeepSeekV41Config> v41_config = std::make_shared<DeepSeekV41Config>();
  model_config = v41_config;

  const nlohmann::json text_json = FlattenTextConfig(config_json);

  // Everything V4.1 shares with DeepSeek-V4 (common / MoE / MLA / DSA / DSv4 attn / MHC /
  // DSpark / quantization) is parsed by the V4 parser.
  STATUS_CHECK_RETURN(ParseV4Config(text_json, parallel_basic_config, model_dir, v41_config));

  // `text_config.model_type` is "deepseek_v41_text"; normalize to the checkpoint's model_type so
  // downstream string-dispatch (model instance creation, MoE backend selection) sees a stable name.
  v41_config->type = config_json.value("model_type", "deepseek_v41");
  v41_config->image_token_id = config_json.value("image_token_id", -1);
  v41_config->vision_enabled = config_json.contains("vision_config") && config_json.at("vision_config").is_object() &&
                               config_json.at("vision_config").value("num_hidden_layers", 0) > 0;
  if (v41_config->vision_enabled) {
    KLLM_CHECK_WITH_INFO(v41_config->image_token_id >= 0,
                         "deepseek_v41: vision_config requires a valid top-level image_token_id");
    // MoE 读的是夹紧后的 input_ids。pad 必须夹回 image_token_id，视觉 bias 才选得到。
    v41_config->mm_prefix_image_token_id = v41_config->image_token_id;
  }

  // Three V4 defaults do not hold for this checkpoint:
  //  * The V4 hash layers key experts off `mlp.gate.tid2eid`; V4.1 ships no tid2eid tensor
  //    and gates every layer with a learned router, so num_hash_layers must be 0. (The shared V4
  //    parser defaults to 3 because the key is absent from config.json.)
  //  * V4.1 ships `ffn.gate.bias` on every MoE layer and its reference gate adds that bias
  //    to the routing scores before the top-k (`indices = (scores + bias).topk(...)`), so the
  //    correction bias is live. The shared V4 parser force-disables it.
  //  * V4 normalizes each 512-dim Q head after wq_b (the shared V4 parser sets use_qk_norm=true);
  //    V4.1 has no such per-head norm, so use_qk_norm must be false.
  v41_config->num_hash_layers = 0;
  v41_config->moe_config.use_e_score_correction_bias = true;
  v41_config->use_qk_norm = false;
  // V4.1 runs mHC with the shifted scheme,
  v41_config->mhc_config.hc_use_shift = true;
  if (!config_json.contains("intermediate_size") && config_json.contains("moe_intermediate_size")) {
    v41_config->inter_size = config_json.value("moe_intermediate_size", v41_config->moe_config.moe_inter_size);
  }
  KLLM_LOG_INFO << fmt::format(
      "deepseek_v41: num_hash_layers overridden to {}, use_e_score_correction_bias overridden to {}, "
      "use_qk_norm overridden to {}, hc_use_shift overridden to {}, inter_size overridden to {}",
      v41_config->num_hash_layers, v41_config->moe_config.use_e_score_correction_bias, v41_config->use_qk_norm,
      v41_config->mhc_config.hc_use_shift, v41_config->inter_size);

  // NOTE: `mla_config` is deliberately left at the shared parser's defaults. config.json carries no
  // kv_lora_rank, so the parser keeps its 512 default, which is what keeps `dsv4_attn` bound in
  // MakeLayerCreateInfo (its condition is `num_hash_layers > 0 || mla->kv_lora_rank > 0`) now that
  // num_hash_layers is 0. Do not zero kv_lora_rank here without revisiting that condition.
  // The invariant is asserted rather than only documented: zeroing kv_lora_rank (here or in the
  // shared V4 parser's defaults) would otherwise change the attention layer type silently.
  KLLM_CHECK_WITH_INFO(v41_config->mla_config.kv_lora_rank > 0,
                       "deepseek_v41: kv_lora_rank must stay > 0, otherwise dsv4_attn is not bound in "
                       "ConvertModelConfigToLayerCreateInfo and the attention layer type changes silently");

  // V4.1 only: the Engram n-gram memory.
  STATUS_CHECK_RETURN(ParseEngramConfig(text_json, v41_config));

  // V4.1 only: the CSA2 attention config.
  STATUS_CHECK_RETURN(ParseDsv41AttnConfig(text_json, v41_config));
  return Status();
}

}  // namespace ksana_llm
