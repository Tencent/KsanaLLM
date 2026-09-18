/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_config_parser.h"

#include "utils/logger.h"

namespace ksana_llm {

namespace {

// Top-level keys that the DeepSeek-V4 parser reads but that the V4.1 checkpoint keeps
// outside `text_config`. They are copied into the flattened object unless text_config already
// provides them.
constexpr const char *kVlmTopLevelKeys[] = {"quantization_config", "bos_token_id", "eos_token_id",
                                            "pad_token_id",        "tie_word_embeddings", "torch_dtype",
                                            "dtype",               "architectures"};

}  // namespace

nlohmann::json DeepSeekV41ConfigParser::FlattenTextConfig(const nlohmann::json &config_json) {
  if (!config_json.contains("text_config") || !config_json.at("text_config").is_object()) {
    return config_json;
  }

  nlohmann::json flat = config_json.at("text_config");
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

Status DeepSeekV41ConfigParser::ParseSourceLayerConfig(const nlohmann::json &config_json,
                                                       std::shared_ptr<DeepSeekV41Config> config) {
  Dsv4AttnConfig &attn = config->dsv4_attn_config;

  if (config_json.contains("kv_source_layer_ids") && config_json.at("kv_source_layer_ids").is_array()) {
    attn.kv_source_layer_ids = config_json.at("kv_source_layer_ids").get<std::vector<uint32_t>>();
  }
  if (config_json.contains("index_source_layer_ids") && config_json.at("index_source_layer_ids").is_array()) {
    attn.index_source_layer_ids = config_json.at("index_source_layer_ids").get<std::vector<uint32_t>>();
  }
  attn.candidate_source_layer_id = config_json.value("candidate_source_layer_id", 0u);

  if (!attn.HasSourceLayerConfig()) {
    // Without the source-layer lists the layers below cannot tell whether they need to
    // compress/index themselves, so the bounded-replay tail has no valid boundary.
    KLLM_LOG_INFO << "deepseek_v41: no kv_source_layer_ids in config.json; decoder SWA bounded replay is unavailable";
    return Status();
  }

  std::string kv_list;
  for (size_t i = 0; i < attn.kv_source_layer_ids.size(); ++i) {
    kv_list += fmt::format("{}{}", attn.kv_source_layer_ids[i],
                           i + 1 == attn.kv_source_layer_ids.size() ? "" : ", ");
  }
  std::string index_list;
  for (size_t i = 0; i < attn.index_source_layer_ids.size(); ++i) {
    index_list += fmt::format("{}{}", attn.index_source_layer_ids[i],
                              i + 1 == attn.index_source_layer_ids.size() ? "" : ", ");
  }
  KLLM_LOG_INFO << fmt::format(
      "deepseek_v41: kv_source_layer_ids=[{}], index_source_layer_ids=[{}], candidate_source_layer_id={}, "
      "late_layer_start={}",
      kv_list, index_list, attn.candidate_source_layer_id, attn.LateLayerStart());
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

  // Two V4 defaults do not hold for this checkpoint:
  //  * The V4 hash layers key experts off `mlp.gate.tid2eid`; V4.1 ships no tid2eid tensor
  //    and gates every layer with a learned router, so num_hash_layers must be 0. (The shared V4
  //    parser defaults to 3 because the key is absent from config.json.)
  //  * V4.1 ships `ffn.gate.bias` on every MoE layer and its reference gate adds that bias
  //    to the routing scores before the top-k (`indices = (scores + bias).topk(...)`), so the
  //    correction bias is live. The shared V4 parser force-disables it.
  v41_config->num_hash_layers = 0;
  v41_config->moe_config.use_e_score_correction_bias = true;
  KLLM_LOG_INFO << fmt::format(
      "deepseek_v41: num_hash_layers overridden to {}, use_e_score_correction_bias overridden to {}, "
      "num_nextn_predict_layers: {}",
      v41_config->num_hash_layers, v41_config->moe_config.use_e_score_correction_bias,
      v41_config->num_nextn_predict_layers);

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

  // V4.1 only: the source-layer scheme that decoder SWA bounded replay depends on.
  STATUS_CHECK_RETURN(ParseSourceLayerConfig(text_json, v41_config));
  return Status();
}

}  // namespace ksana_llm
