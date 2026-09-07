/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_k3/kimi_k3_config_parser.h"

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status KimiK3ConfigParser::ParseModelConfig(const nlohmann::json& config_json,
                                            const ParallelismBasicConfig& parallel_basic_config,
                                            const std::string& model_dir,
                                            std::shared_ptr<BaseModelConfig>& model_config) {
  // PytorchConfigParser 按外层 model_type=kimi_k3 选 parser，内层 LLM 在 text_config。
  if (config_json.contains("text_config")) {
    return ParseModelConfig(config_json.at("text_config"), parallel_basic_config, model_dir, model_config);
  }
  KLLM_LOG_INFO << "Parse config using kimi_k3 config parser";
  std::shared_ptr<KimiK3Config> kimi_k3_config = std::make_shared<KimiK3Config>();
  model_config = kimi_k3_config;
  kimi_k3_config->model_dir = model_dir;
  auto env = Singleton<Environment>::GetInstance();
  env->GetExpertParallelConfig(kimi_k3_config->expert_parallel_config);
  kimi_k3_config->tensor_para_size = parallel_basic_config.tensor_parallel_size;
  kimi_k3_config->attn_data_para_size = parallel_basic_config.attn_data_parallel_size;
  size_t ep = parallel_basic_config.expert_parallel_size;
  kimi_k3_config->expert_para_size = ep == 0 ? 1 : ep;
  kimi_k3_config->moe_tensor_para_size = kimi_k3_config->tensor_para_size / kimi_k3_config->expert_para_size;
  kimi_k3_config->weight_data_type = GetModelDataType(config_json);

  // 1. Common attributes.
  // 3. MLA config.
  // 4. MoE config (kimi_k3 key names differ from deepseek).
  // 5. Kimi Linear (KDA) hybrid attention config.
  ParseKimiLinearAttributes(config_json, *kimi_k3_config);
  kimi_k3_config->type = "kimi_k3";
  kimi_k3_config->rope_theta = config_json.value("rope_theta", 10000.0f);
  kimi_k3_config->start_id = config_json.value("bos_token_id", 163584);
  // eos_token_id can be an array or a single value.
  if (config_json.contains("eos_token_id") && config_json.at("eos_token_id").is_array()) {
    kimi_k3_config->end_ids = config_json.at("eos_token_id").get<std::vector<uint32_t>>();
  } else {
    kimi_k3_config->end_ids = {static_cast<unsigned int>(config_json.value("eos_token_id", 163586))};
  }
  if (config_json.contains("pad_token_id") && config_json.at("pad_token_id").is_null()) {
    kimi_k3_config->pad_id = 0;
  } else {
    kimi_k3_config->pad_id = config_json.value("pad_token_id", 163839);
  }
  kimi_k3_config->max_position_embeddings = config_json.value("max_position_embeddings", 1048576);
  kimi_k3_config->exist_tie_embeddings_param = config_json.contains("tie_word_embeddings");
  kimi_k3_config->tie_word_embeddings = config_json.value("tie_word_embeddings", false);
  kimi_k3_config->is_visual = config_json.contains("visual");
  kimi_k3_config->activation_situ_beta = config_json.value("activation_situ_beta", 4.0f);
  kimi_k3_config->activation_situ_linear_beta = config_json.value("activation_situ_linear_beta", 25.0f);
  // Mirror onto MoeConfig so the MoE layer factory (moe_layer_factory.cpp) can pass
  // the SiTU params down to the kernel, matching the pre-refactor ModelConfig fields.
  kimi_k3_config->moe_config.situ_beta = kimi_k3_config->activation_situ_beta;
  kimi_k3_config->moe_config.situ_linear_beta = kimi_k3_config->activation_situ_linear_beta;
  kimi_k3_config->moe_config.routed_expert_hidden_size = config_json.value("routed_expert_hidden_size", 3584);
  kimi_k3_config->moe_config.latent_moe_use_norm = config_json.value("latent_moe_use_norm", true);
  kimi_k3_config->attn_res_config.attn_res_block_size = config_json.value("attn_res_block_size", 0u);
  kimi_k3_config->attn_res = &kimi_k3_config->attn_res_config;
  KLLM_CHECK_WITH_INFO(kimi_k3_config->kimi_linear_config.head_dim == kimi_k3_config->mla_config.v_head_dim,
                       "linear_attn_config.head_dim must equal v_head_dim");
  KLLM_LOG_INFO << fmt::format(
      "kimi_k3 config: experts={}/{} topk={} moe_inter={} kda_layers={} head_dim={} attn_res_block_size={}",
      kimi_k3_config->moe_config.num_experts, kimi_k3_config->moe_config.num_shared_experts,
      kimi_k3_config->moe_config.experts_topk, kimi_k3_config->moe_config.moe_inter_size,
      kimi_k3_config->kimi_linear_config.kda_layers.size(), kimi_k3_config->kimi_linear_config.head_dim,
      kimi_k3_config->attn_res_config.attn_res_block_size);
  // 7. Quantization config. Real K3 files keep quantization_config in text_config.
  ParseQuantConfig(config_json, kimi_k3_config, env->GetYamlWeightQuantMethod(), env->GetYamlGptqBackend());
  return Status();
}

Status KimiK3ConfigParser::ParseQuantConfig(const nlohmann::json& config_json,
                                            std::shared_ptr<KimiK3Config> kimi_k3_config,
                                            const std::string& yaml_weight_quant_method,
                                            const std::string& yaml_gptq_backend) {
  // Parse quantize_config.json and hf_quant_config.json fallbacks.
  nlohmann::json quantize_config = ReadJsonFromFile(kimi_k3_config->model_dir + "/quantize_config.json");
  nlohmann::json hf_quant_config = ReadJsonFromFile(kimi_k3_config->model_dir + "/hf_quant_config.json");

  nlohmann::json quantization_config;
  if (config_json.contains("quantization_config")) {
    kimi_k3_config->quant = &kimi_k3_config->quant_config;
    quantization_config = config_json["quantization_config"];
  } else if (!quantize_config.empty()) {
    KLLM_LOG_INFO << "No quantization_config in config.json, but find quantize_config.json";
    kimi_k3_config->quant = &kimi_k3_config->quant_config;
    quantization_config = quantize_config;
  } else if (!hf_quant_config.empty()) {
    KLLM_LOG_INFO << "No quantization_config in config.json, no quantize_config.json, but find hf_quant_config.json";
    kimi_k3_config->quant = &kimi_k3_config->quant_config;
    quantization_config = ParseAndConvertQuantConfig(hf_quant_config);
  }

  if (kimi_k3_config->quant != nullptr) {
    std::string quant_method = quantization_config.at("quant_method");
    if (quant_method == "gptq" || quant_method == "rtn") {
      ParseGPTQQuantConfig(quantization_config, kimi_k3_config->moe != nullptr, kimi_k3_config->quant_config);
    } else if (quant_method == "awq") {
      ParseAWQQuantConfig(quantization_config, kimi_k3_config->moe != nullptr, kimi_k3_config->quant_config);
    } else if (quant_method == "fp8") {
      ParseFP8QuantConfig(quantization_config, kimi_k3_config->moe != nullptr, kimi_k3_config->quant_config);
    } else if (quant_method == "compressed-tensors") {
      // Kimi-K3 ships mxfp4-pack-quantized weights described as compressed-tensors.
      ParseCompressedTensorsQuantConfig(quantization_config, kimi_k3_config->moe != nullptr,
                                        kimi_k3_config->quant_config, kimi_k3_config->sub_quant_configs);
      kimi_k3_config->is_compressed_tensors = true;
    } else {
      KLLM_THROW(fmt::format("Not support quant method: {}", quant_method));
    }
  }
  kimi_k3_config->quant_config.expert_dtype = config_json.value("expert_dtype", "none");

  if (kimi_k3_config->quant != nullptr && kimi_k3_config->ContainGptqWeights()) {
    kimi_k3_config->quant_config.backend = MACHETE_LINEAR_BACKEND;
  } else {
    KLLM_LOG_INFO << "Not using any Quant Backend";
  }

  return Status();
}

}  // namespace ksana_llm
