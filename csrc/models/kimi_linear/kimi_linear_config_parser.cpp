/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_linear/kimi_linear_config_parser.h"

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status KimiLinearConfigParser::ParseModelConfig(const nlohmann::json& config_json,
                                                const ParallelismBasicConfig& parallel_basic_config,
                                                const std::string& model_dir,
                                                std::shared_ptr<BaseModelConfig>& model_config) {
  KLLM_LOG_INFO << "Parse config using kimi_linear config parser";
  auto config = std::make_shared<KimiLinearConfig>();
  model_config = config;
  config->model_dir = model_dir;
  config->weight_data_type = GetModelDataType(config_json);
  KLLM_CHECK_WITH_INFO(
      !(config_json.contains("quantization_config") && !config_json.at("quantization_config").is_null()),
      "Kimi-Linear only supports its BF16 checkpoint; quantization is disabled");

  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(config->expert_parallel_config);
  config->tensor_para_size = parallel_basic_config.tensor_parallel_size;
  config->attn_data_para_size = parallel_basic_config.attn_data_parallel_size;
  config->expert_para_size = parallel_basic_config.expert_parallel_size == 0
                                 ? 1
                                 : static_cast<int>(parallel_basic_config.expert_parallel_size);
  KLLM_CHECK_WITH_INFO(config->tensor_para_size > 0 && config->tensor_para_size % config->expert_para_size == 0,
                       "Kimi-Linear tensor_parallel_size must divide evenly by expert_parallel_size");
  config->moe_tensor_para_size = config->tensor_para_size / config->expert_para_size;

  ParseKimiLinearAttributes(config_json, *config);
  config->type = "kimi_linear";
  KLLM_CHECK_WITH_INFO(!config->kimi_linear_config.use_full_rank_gate,
                       "Kimi-Linear standalone only supports low-rank gate; use_full_rank_gate must be false");
  config->rope_theta = config_json.value("rope_theta", 10000.0f);
  config->start_id = config_json.value("bos_token_id", 1u);
  if (config_json.contains("eos_token_id") && config_json.at("eos_token_id").is_array()) {
    config->end_ids = config_json.at("eos_token_id").get<std::vector<uint32_t>>();
  } else {
    config->end_ids = {config_json.value("eos_token_id", 2u)};
  }
  config->pad_id = config_json.value("pad_token_id", 0u);
  if (config_json.contains("max_position_embeddings") && config_json.at("max_position_embeddings").is_number()) {
    config->max_position_embeddings = config_json.at("max_position_embeddings").get<uint32_t>();
  } else {
    config->max_position_embeddings = config_json.value("model_max_length", 0u);
  }
  config->tie_word_embeddings = config_json.value("tie_word_embeddings", false);
  config->exist_tie_embeddings_param = config_json.contains("tie_word_embeddings");
  config->is_visual = config_json.contains("visual");
  return Status();
}

}  // namespace ksana_llm
