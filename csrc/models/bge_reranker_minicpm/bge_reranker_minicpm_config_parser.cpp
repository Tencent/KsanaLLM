/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/bge_reranker_minicpm/bge_reranker_minicpm_config_parser.h"

#include "configure/json_config_utils.h"
#include "models/bge_reranker_minicpm/bge_reranker_minicpm_config.h"

namespace ksana_llm {

Status BgeRerankerMinicpmConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                                        const ParallelismBasicConfig &parallel_basic_config,
                                                        const std::string &model_dir,
                                                        std::shared_ptr<BaseModelConfig> &model_config) {
  auto bge_reranker_minicpm_model_config = std::make_shared<BgeRerankerMinicpmConfig>();
  model_config = bge_reranker_minicpm_model_config;

  bge_reranker_minicpm_model_config->weight_data_type = GetModelDataType(config_json);

  // Reference: https://huggingface.co/BAAI/bge-reranker-v2-minicpm-layerwise/blob/main/config.json
  bge_reranker_minicpm_model_config->head_num = config_json.value("num_attention_heads", 36);
  bge_reranker_minicpm_model_config->num_key_value_heads = config_json.value("num_key_value_heads", 36);
  bge_reranker_minicpm_model_config->inter_size = config_json.value("intermediate_size", 5760);
  bge_reranker_minicpm_model_config->vocab_size = config_json.value("vocab_size", 122753);
  bge_reranker_minicpm_model_config->num_layer = config_json.value("num_hidden_layers", 40);
  bge_reranker_minicpm_model_config->hidden_units = config_json.value("hidden_size", 2304);
  bge_reranker_minicpm_model_config->rope_theta = config_json.value("rope_theta", 10000.0f);
  bge_reranker_minicpm_model_config->layernorm_eps = config_json.value("rms_norm_eps", 1e-5);
  bge_reranker_minicpm_model_config->start_id = config_json.value("bos_token_id", 1);
  bge_reranker_minicpm_model_config->end_id = config_json.value("eos_token_id", 2);
  bge_reranker_minicpm_model_config->max_position_embeddings = config_json.value("max_position_embeddings", 2048);

  bge_reranker_minicpm_model_config->emb_scale = config_json.value("scale_emb", 1.0f);
  bge_reranker_minicpm_model_config->scale_depth = config_json.value("scale_depth", 1.0f);
  bge_reranker_minicpm_model_config->start_layer = config_json.value("start_layer", 1);

  return Status();
}

}  // namespace ksana_llm
