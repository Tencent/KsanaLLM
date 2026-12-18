/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/glm5_next/glm5_next_config_parser.h"

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status Glm5NextConfigParser::ParseModelConfig(const nlohmann::json& config_json,
                                              const ParallelismBasicConfig& parallel_basic_config,
                                              const std::string& model_dir,
                                              std::shared_ptr<BaseModelConfig>& model_config) {
  KLLM_LOG_INFO << "Parse config using glm5_next config parser";
  // GLM-5-next is multimodal: the LLM backbone lives in text_config while
  // quantization_config stays at the top level.
  const bool is_visual = config_json.contains("vision_config");
  const nlohmann::json& text_config = config_json.contains("text_config") ? config_json.at("text_config") : config_json;

  auto config = std::make_shared<Glm5NextConfig>();
  model_config = config;
  config->model_dir = model_dir;
  config->weight_data_type = GetModelDataType(text_config);
  config->is_visual = is_visual;

  Singleton<Environment>::GetInstance()->GetExpertParallelConfig(config->expert_parallel_config);
  config->tensor_para_size = parallel_basic_config.tensor_parallel_size;
  config->attn_data_para_size = parallel_basic_config.attn_data_parallel_size;
  config->expert_para_size = parallel_basic_config.expert_parallel_size == 0
                                 ? 1
                                 : static_cast<int>(parallel_basic_config.expert_parallel_size);
  KLLM_CHECK_WITH_INFO(config->tensor_para_size > 0 && config->tensor_para_size % config->expert_para_size == 0,
                       "GLM-5-next tensor_parallel_size must divide evenly by expert_parallel_size");
  config->moe_tensor_para_size = config->tensor_para_size / config->expert_para_size;

  ParseGlm5NextAttributes(text_config, *config);
  config->type = "glm5_next";
  config->start_id = text_config.value("bos_token_id", 1u);
  if (text_config.contains("eos_token_id") && text_config.at("eos_token_id").is_array()) {
    config->end_ids = text_config.at("eos_token_id").get<std::vector<uint32_t>>();
  } else {
    config->end_ids = {text_config.value("eos_token_id", 2u)};
  }
  config->pad_id = text_config.value("pad_token_id", 0u);
  if (text_config.contains("max_position_embeddings") && text_config.at("max_position_embeddings").is_number()) {
    config->max_position_embeddings = text_config.at("max_position_embeddings").get<uint32_t>();
  } else {
    config->max_position_embeddings = text_config.value("model_max_length", 0u);
  }
  config->tie_word_embeddings = text_config.value("tie_word_embeddings", false);
  config->exist_tie_embeddings_param = text_config.contains("tie_word_embeddings");

  auto env = Singleton<Environment>::GetInstance();
  return ParseQuantConfig(config_json, config, env->GetYamlWeightQuantMethod(), env->GetYamlGptqBackend());
}

Status Glm5NextConfigParser::ParseQuantConfig(const nlohmann::json& config_json,
                                              std::shared_ptr<Glm5NextConfig> glm5_next_config,
                                              const std::string& yaml_weight_quant_method,
                                              const std::string& yaml_gptq_backend) {
  // Parse quantize_config.json and hf_quant_config.json fallbacks.
  nlohmann::json quantize_config = ReadJsonFromFile(glm5_next_config->model_dir + "/quantize_config.json");
  nlohmann::json hf_quant_config = ReadJsonFromFile(glm5_next_config->model_dir + "/hf_quant_config.json");

  nlohmann::json quantization_config;
  if (config_json.contains("quantization_config")) {
    glm5_next_config->quant = &glm5_next_config->quant_config;
    quantization_config = config_json.at("quantization_config");
  } else if (!quantize_config.empty()) {
    KLLM_LOG_INFO << "No quantization_config in config.json, but find quantize_config.json";
    glm5_next_config->quant = &glm5_next_config->quant_config;
    quantization_config = quantize_config;
  } else if (!hf_quant_config.empty()) {
    KLLM_LOG_INFO << "No quantization_config in config.json, no quantize_config.json, but find hf_quant_config.json";
    glm5_next_config->quant = &glm5_next_config->quant_config;
    quantization_config = ParseAndConvertQuantConfig(hf_quant_config);
  }

  if (glm5_next_config->quant != nullptr) {
    std::string quant_method = quantization_config.at("quant_method");
    if (quant_method == "gptq" || quant_method == "rtn") {
      ParseGPTQQuantConfig(quantization_config, glm5_next_config->moe != nullptr, glm5_next_config->quant_config);
    } else if (quant_method == "awq") {
      ParseAWQQuantConfig(quantization_config, glm5_next_config->moe != nullptr, glm5_next_config->quant_config);
    } else if (quant_method == "fp8") {
      ParseFP8QuantConfig(quantization_config, glm5_next_config->moe != nullptr, glm5_next_config->quant_config);
    } else if (quant_method == "w4a8") {
      ParseW4A8Int4QuantConfig(quantization_config, glm5_next_config->quant_config);
    } else if (quant_method == "compressed-tensors") {
      ParseCompressedTensorsQuantConfig(quantization_config, glm5_next_config->moe != nullptr,
                                        glm5_next_config->quant_config, glm5_next_config->sub_quant_configs);
      glm5_next_config->is_compressed_tensors = true;
    } else {
      KLLM_THROW(fmt::format("Not support quant method: {}", quant_method));
    }
  } else if (yaml_weight_quant_method != "auto" && !yaml_gptq_backend.empty()) {
    if (glm5_next_config->moe != nullptr) {
      KLLM_THROW(fmt::format("Not support quant_method {} for moe model.", yaml_weight_quant_method));
    }
    if (yaml_weight_quant_method == "fp8_e4m3") {
      // when quantization_config in config.json is null,
      // quant method is decided by quantization_config in yaml.
      glm5_next_config->quant = &glm5_next_config->quant_config;
      glm5_next_config->quant_config.method = QUANT_FP8_E4M3;
      glm5_next_config->quant_config.is_checkpoint_fp8_serialized = false;
      glm5_next_config->quant_config.is_activation_scheme_static = false;
      KLLM_LOG_INFO << fmt::format(
          "using quant model, quant method: {}, is_checkpoint_fp8_serialized: {}, "
          "is_activation_scheme_static: {}",
          yaml_weight_quant_method, glm5_next_config->quant_config.is_checkpoint_fp8_serialized,
          glm5_next_config->quant_config.is_activation_scheme_static);
    } else {
      KLLM_THROW(fmt::format("Not support quant_method {}.", yaml_weight_quant_method));
    }
  }

  if (glm5_next_config->quant != nullptr && glm5_next_config->ContainGptqWeights()) {
    glm5_next_config->quant_config.backend = MACHETE_LINEAR_BACKEND;
  } else {
    KLLM_LOG_INFO << "Not using any Quant Backend";
  }

  return Status();
}

}  // namespace ksana_llm
