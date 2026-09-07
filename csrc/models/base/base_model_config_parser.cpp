/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/base_model_config_parser.h"

#include <unordered_set>

#include "utils/logger.h"

namespace ksana_llm {

void ParseRopeScaling(const nlohmann::json &config_json, BaseModelConfig &cfg) {
  auto rope_scaling_setting = config_json.value("rope_scaling", nlohmann::json());
  if (!rope_scaling_setting.is_null()) {
    cfg.rope_scaling_factor_config.type = rope_scaling_setting.value("type", "default");
    // Fit llama3.1 config which uses "rope_type" instead of "type".
    cfg.rope_scaling_factor_config.type = rope_scaling_setting.value("rope_type", cfg.rope_scaling_factor_config.type);
    // Adjust the rope_scaling type based on the position_embedding_xdrope flag.
    if (config_json.value("position_embedding_xdrope", false)) {
      cfg.rope_scaling_factor_config.type = "xdrope";
    }
    // Adjust the rope_scaling type based on the mrope_section.
    if (rope_scaling_setting.contains("mrope_section") && cfg.rope_scaling_factor_config.type != "mrope") {
      KLLM_LOG_DEBUG << fmt::format("Replace rope_scaling type {} with mrope", cfg.rope_scaling_factor_config.type);
      cfg.rope_scaling_factor_config.type = "mrope";
    }
    cfg.rope_scaling_factor_config.factor = rope_scaling_setting.value("factor", 1.0f);
    KLLM_LOG_DEBUG << fmt::format("rope_scaling type: {} factor: {}", cfg.rope_scaling_factor_config.type,
                                  cfg.rope_scaling_factor_config.factor);

    std::unordered_set<std::string> possible_rope_types = {"su", "longrope", "llama3", "xdrope"};
    if (possible_rope_types.find(cfg.rope_scaling_factor_config.type) == possible_rope_types.end()) {
      if (cfg.rope_scaling_factor_config.type == "yarn") {
        cfg.rope_scaling_factor_config.original_max_position_embeddings =
            rope_scaling_setting.value("original_max_position_embeddings", 32768);
        // For deepseek_yarn config.
        cfg.rope_scaling_factor_config.beta_fast = rope_scaling_setting.value("beta_fast", 32.0f);
        cfg.rope_scaling_factor_config.beta_slow = rope_scaling_setting.value("beta_slow", 1.0f);
        cfg.rope_scaling_factor_config.mscale = rope_scaling_setting.value("mscale", 1.0f);
        cfg.rope_scaling_factor_config.mscale_all_dim = rope_scaling_setting.value("mscale_all_dim", 1.0f);
      }
      // For dynamic alpha.
      if (cfg.rope_scaling_factor_config.type == "dynamic" && rope_scaling_setting.contains("alpha")) {
        cfg.rope_scaling_factor_config.has_alpha = true;
        cfg.rope_scaling_factor_config.scaling_alpha = rope_scaling_setting.value("alpha", 1.0f);
      }
    }

    // arc-hunyuan-video with xdrope.
    if (cfg.rope_scaling_factor_config.type == "xdrope") {
      cfg.rope_scaling_factor_config.has_alpha = true;
      cfg.rope_scaling_factor_config.scaling_alpha = rope_scaling_setting.value("alpha", 1.0f);
      cfg.rope_scaling_factor_config.beta_fast = rope_scaling_setting.value("beta_fast", 32.0f);
      cfg.rope_scaling_factor_config.beta_slow = rope_scaling_setting.value("beta_slow", 1.0f);
      cfg.rope_scaling_factor_config.mscale = rope_scaling_setting.value("mscale", 1.0f);
      cfg.rope_scaling_factor_config.mscale_all_dim = rope_scaling_setting.value("mscale_all_dim", 1.0f);
      std::vector<float> float_xdrope_section = config_json["xdrope_section"].get<std::vector<float>>();
      // xdrope_section: float -> int, then cumsum for the operator.
      std::vector<int> int_xdrope_section(float_xdrope_section.size());
      for (size_t i = 0; i < int_xdrope_section.size(); i++) {
        int_xdrope_section[i] = static_cast<int>(float_xdrope_section[i] * cfg.size_per_head / 2);
      }
      for (size_t i = 1; i < int_xdrope_section.size(); i++) {
        int_xdrope_section[i] += int_xdrope_section[i - 1];
      }
      cfg.rope_scaling_factor_config.xdrope_section = int_xdrope_section;
    }

    if (cfg.rope_scaling_factor_config.type == "llama3") {
      cfg.rope_scaling_factor_config.low_freq_factor = rope_scaling_setting.value("low_freq_factor", 1.0f);
      cfg.rope_scaling_factor_config.high_freq_factor = rope_scaling_setting.value("high_freq_factor", 4.0f);
      cfg.rope_scaling_factor_config.original_max_position_embeddings =
          rope_scaling_setting.value("original_max_position_embeddings", 8192);
    }

    if (cfg.rope_scaling_factor_config.type == "mrope") {
      auto &mrope_section = cfg.rope_scaling_factor_config.mrope_section;
      mrope_section = rope_scaling_setting["mrope_section"].get<std::vector<int>>();
      KLLM_CHECK_WITH_INFO(mrope_section.size() == 3,
                           "The length of mrope section used for multimodal rotary embedding must be 3.");
      // Perform a prefix sum to facilitate the MRotaryEmbedding kernel.
      for (int i = 1; i < 3; i++) {
        mrope_section[i] += mrope_section[i - 1];
      }
      cfg.rope_scaling_factor_config.mrope_interleaved = rope_scaling_setting.value("mrope_interleaved", false);
    }

    // InternLM2 use InternLM2RotaryEmbedding.
    if (cfg.type == "internlm2" || cfg.type == "internlmxcomposer2" || cfg.type == "internvl_chat") {
      KLLM_LOG_DEBUG << "InternLM2 Model use InternLM2RotaryEmbedding";
      cfg.rope_scaling_factor_config.type = "internlm2_dynamic";
    }
  }
  // MLA model has special rotary dim; deepseek_v4 rope also uses deepseek_rope logic.
  if (cfg.mla != nullptr) {
    cfg.rope_scaling_factor_config.use_deepseek_rope = true;
  }
  if (cfg.dsv4_attn != nullptr) {
    cfg.rope_scaling_factor_config.use_deepseek_v4_rope = true;
  }
}

BaseModelConfigParser::~BaseModelConfigParser() {}

Status BaseModelConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                               const ParallelismBasicConfig &parallel_basic_config,
                                               const std::string &model_dir,
                                               std::shared_ptr<BaseModelConfig> &model_config) {
  KLLM_THROW("ParseModelConfig from json config not implemented.");
  return Status();
}

// Parse config from gguf files.
Status BaseModelConfigParser::ParseModelConfig(const std::unordered_map<std::string, GGUFMetaValue> &gguf_meta,
                                               std::shared_ptr<BaseModelConfig> &model_config) {
  KLLM_THROW("ParseModelConfig from gguf meta not implemented.");
  return Status();
}

}  // namespace ksana_llm
