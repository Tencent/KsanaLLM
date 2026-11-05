/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen/qwen_config_parser.h"

#include <memory>

#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "models/qwen/qwen_config.h"
#include "utils/singleton.h"

namespace ksana_llm {

QwenConfigParser::QwenConfigParser() {}

QwenConfigParser::~QwenConfigParser() {}

Status QwenConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                          const ParallelismBasicConfig &parallel_basic_config,
                                          const std::string &model_dir,
                                          std::shared_ptr<BaseModelConfig> &model_config) {
  std::shared_ptr<QwenConfig> qwen_model_config = std::make_shared<QwenConfig>();
  model_config = qwen_model_config;

  qwen_model_config->weight_data_type = GetModelDataType(config_json);
  qwen_model_config->type = config_json.value("model_type", "qwen");

  // Use Qwen3-32B config as default values
  qwen_model_config->head_num = config_json.value("num_attention_heads", 64);
  qwen_model_config->num_key_value_heads = config_json.value("num_key_value_heads", 8);
  qwen_model_config->inter_size = config_json.value("intermediate_size", 25600);
  qwen_model_config->vocab_size = config_json.value("vocab_size", 151936);
  qwen_model_config->num_layer = config_json.value("num_hidden_layers", 64);
  qwen_model_config->hidden_units = config_json.value("hidden_size", 5120);
  qwen_model_config->rope_theta = config_json.value("rope_theta", 1000000.0f);
  qwen_model_config->layernorm_eps = config_json.value("rms_norm_eps", 1e-6);
  qwen_model_config->start_id = config_json.value("bos_token_id", 151643);
  qwen_model_config->end_id = config_json.value("eos_token_id", 151645);
  qwen_model_config->end_ids = std::vector<uint32_t>{qwen_model_config->end_id};
  qwen_model_config->pad_id = config_json.value("pad_token_id", 0);
  qwen_model_config->max_position_embeddings = config_json.value("max_position_embeddings", 40960);
  if (!config_json.contains("tie_word_embeddings")) {
    qwen_model_config->exist_tie_embeddings_param = false;
  }
  qwen_model_config->tie_word_embeddings = config_json.value("tie_word_embeddings", false);
  const bool is_qwen3_vl = config_json.contains("_qwen3_vl_has_visual");
  // PytorchConfigParser flattens the wrapper to "qwen3_vl_text"; restore "qwen3_vl" so the DeepStack
  // and visual gates still see the wrapper, not a text-only backbone.
  if (is_qwen3_vl) {
    qwen_model_config->type = "qwen3_vl";
  }
  qwen_model_config->is_visual =
      is_qwen3_vl ? config_json["_qwen3_vl_has_visual"].get<bool>() : config_json.contains("visual");
  qwen_model_config->num_deepstack_layers = config_json.value("_qwen3_vl_num_deepstack_layers", 0);
  // qwen3 (dense and vl) applies pre-RoPE QK-Norm; the qwen/qwen2 family uses QKV bias.
  // These were previously patched in model_instance.cpp; derive them from model_type here.
  const bool is_qwen3 = qwen_model_config->type.find("qwen3") != std::string::npos;
  qwen_model_config->enable_qk_pre_norm_before_rotary_pos = is_qwen3;
  qwen_model_config->enable_add_qkv_bias = qwen_model_config->type.find("qwen") != std::string::npos && !is_qwen3;

  if (config_json.contains("head_dim")) {
    qwen_model_config->size_per_head = config_json.value("head_dim", 128);
  } else {
    qwen_model_config->size_per_head = qwen_model_config->hidden_units / qwen_model_config->head_num;
  }
  qwen_model_config->rotary_embedding = qwen_model_config->size_per_head;

  // EAGLE3 draft discovery must run unconditionally: the schedule parser zeroes `eagle3_step_num`
  // when no draft was discovered here, and defers the target-dependent geometry parse to UpdateModelConfig.
  DiscoverEagle3DraftConfig(model_dir, qwen_model_config->eagle3_config);
  if (HasEagle3Draft(qwen_model_config->eagle3_config)) {
    qwen_model_config->eagle3 = &qwen_model_config->eagle3_config;
  }

  // parse quantization config
  auto env = Singleton<Environment>::GetInstance();
  ParseQuantConfig(config_json, qwen_model_config, env->GetYamlWeightQuantMethod(), env->GetYamlGptqBackend());
  return Status();
}

void ParseModelOptQuantConfig(const nlohmann::json &config_json, std::shared_ptr<QwenConfig> qwen_config,
                              QuantConfig &quant_config) {
  std::string algo = config_json.value("quant_algo", "");
  if (algo == "W4A8_AWQ") {
    quant_config.method = QUANT_W4A8_AWQ;
    KLLM_LOG_INFO << "using quant model, quant method W4A8_AWQ";
  } else {
    // TODO(jinxcwu) 支持所有量化类型后，需要修改回 KLLM_THROW
    KLLM_LOG_ERROR << "only support W4A8_AWQ algo in modelopt";
  }
}

Status QwenConfigParser::ParseQuantConfig(const nlohmann::json &config_json, std::shared_ptr<QwenConfig> qwen_config,
                                          const std::string &yaml_weight_quant_method,
                                          const std::string &yaml_gptq_backend) {
  // Handle quantization config from config.json
  qwen_config->quant = config_json.contains("quantization_config") ? &qwen_config->quant_config : nullptr;
  if (qwen_config->quant != nullptr) {
    std::string quant_method = config_json["quantization_config"].at("quant_method");
    if (quant_method == "modelopt") {
      ParseModelOptQuantConfig(config_json["quantization_config"], qwen_config, qwen_config->quant_config);
    } else if (quant_method == "gptq") {
      ParseGPTQQuantConfig(config_json["quantization_config"], qwen_config->moe != nullptr, qwen_config->quant_config);
    } else if (quant_method == "awq") {
      // NOTE: Qwen dense model, so is_moe = false.
      ParseAWQQuantConfig(config_json["quantization_config"], /*is_moe=*/false, qwen_config->quant_config);
    } else if (quant_method == "fp8") {
      // Parse FP8 from checkpoint: detects per-tensor (static) vs blockwise (weight_block_size present,
      // dynamic activation). Shared with qwen3_moe/deepseek so dense Qwen3 also supports blockwise FP8.
      ParseFP8QuantConfig(config_json["quantization_config"], qwen_config->moe != nullptr, qwen_config->quant_config);
    } else {
      // TODO(jinxcwu) 支持所有量化类型后，需要修改回 KLLM_THROW
      KLLM_LOG_ERROR << fmt::format("Not support quant method: {}", quant_method);
    }
    // Choice quant backends
    if (qwen_config->quant_config.method == QUANT_GPTQ && qwen_config->quant_config.desc_act == true) {
      qwen_config->quant_config.backend = MARLIN_LINEAR_BACKEND;
      KLLM_LOG_INFO << "Using MARLIN Quant Backend, only support MARLIN backend in desc_act mode";
    } else if (qwen_config->quant_config.method == QUANT_GPTQ || qwen_config->quant_config.method == QUANT_AWQ) {
      if (yaml_gptq_backend == "cutlass") {
        qwen_config->quant_config.backend = CUTLASS_LINEAR_BACKEND;
        KLLM_LOG_INFO << "Using CUTLASS Quant Backend";
      } else if (yaml_gptq_backend == "marlin") {
        qwen_config->quant_config.backend = MARLIN_LINEAR_BACKEND;
        KLLM_LOG_INFO << "Using MARLIN Quant Backend";
      } else {
        KLLM_THROW(fmt::format("Not support quant backend {}.", yaml_gptq_backend));
      }
    }
  } else if (yaml_weight_quant_method != "auto" && !yaml_weight_quant_method.empty()) {
    // Handle dynamic FP8 quantization from YAML config
    if (yaml_weight_quant_method == "fp8_e4m3") {
      qwen_config->quant = &qwen_config->quant_config;
      qwen_config->quant_config.method = QUANT_FP8_E4M3;
      qwen_config->quant_config.is_checkpoint_fp8_serialized = false;
      qwen_config->quant_config.is_activation_scheme_static = false;
      KLLM_LOG_INFO << fmt::format(
          "using dynamic fp8 quant model, quant method: {}, is_checkpoint_fp8_serialized: {}, "
          "is_activation_scheme_static: {}",
          yaml_weight_quant_method, qwen_config->quant_config.is_checkpoint_fp8_serialized,
          qwen_config->quant_config.is_activation_scheme_static);
    } else {
      KLLM_LOG_ERROR << fmt::format("Not support yaml quant_method: {}", yaml_weight_quant_method);
    }
  }
  return Status();
}
}  // namespace ksana_llm
