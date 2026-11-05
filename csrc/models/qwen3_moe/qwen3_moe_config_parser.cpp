/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_moe/qwen3_moe_config_parser.h"

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#include "models/eagle3/eagle3_draft_config.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#endif

#include "utils/singleton.h"
namespace ksana_llm {

Status Qwen3MoeConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                              const ParallelismBasicConfig &parallel_basic_config,
                                              const std::string &model_dir,
                                              std::shared_ptr<BaseModelConfig> &model_config) {
  std::shared_ptr<Qwen3MoeConfig> qwen3_moe_model_config = std::make_shared<Qwen3MoeConfig>();
  model_config = qwen3_moe_model_config;

  qwen3_moe_model_config->weight_data_type = GetModelDataType(config_json);
  qwen3_moe_model_config->type = config_json.value("model_type", "qwen3_moe");

  // Reference: https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/main/config.json
  qwen3_moe_model_config->head_num = config_json.value("num_attention_heads", 32);
  qwen3_moe_model_config->num_key_value_heads = config_json.value("num_key_value_heads", 4);
  qwen3_moe_model_config->inter_size = config_json.value("intermediate_size", 6144);
  qwen3_moe_model_config->vocab_size = config_json.value("vocab_size", 151936);
  qwen3_moe_model_config->num_layer = config_json.value("num_hidden_layers", 48);
  qwen3_moe_model_config->hidden_units = config_json.value("hidden_size", 2048);
  qwen3_moe_model_config->rope_theta = config_json.value("rope_theta", 10000000.0f);
  qwen3_moe_model_config->layernorm_eps = config_json.value("rms_norm_eps", 1e-6);
  qwen3_moe_model_config->start_id = config_json.value("bos_token_id", 151643);
  qwen3_moe_model_config->end_id = config_json.value("eos_token_id", 151645);
  qwen3_moe_model_config->end_ids = std::vector<uint32_t>{qwen3_moe_model_config->end_id};
  qwen3_moe_model_config->pad_id = config_json.value("pad_token_id", 0);
  qwen3_moe_model_config->max_position_embeddings = config_json.value("max_position_embeddings", 262144);

  if (!config_json.contains("tie_word_embeddings")) {
    qwen3_moe_model_config->exist_tie_embeddings_param = false;
  }
  qwen3_moe_model_config->tie_word_embeddings = config_json.value("tie_word_embeddings", false);
  qwen3_moe_model_config->is_visual = config_json.contains("visual");
  qwen3_moe_model_config->enable_qk_pre_norm_before_rotary_pos = true;

  if (config_json.contains("head_dim")) {
    qwen3_moe_model_config->size_per_head = config_json.value("head_dim", 128);
  } else {
    qwen3_moe_model_config->size_per_head = qwen3_moe_model_config->hidden_units / qwen3_moe_model_config->head_num;
  }
  qwen3_moe_model_config->rotary_embedding = qwen3_moe_model_config->size_per_head;

  // Parse MoE config
  ParseMoeConfig(config_json, qwen3_moe_model_config);

  // EAGLE3 draft discovery must run unconditionally: the schedule parser zeroes `eagle3_step_num`
  // when no draft was discovered here, and defers the target-dependent geometry parse to UpdateModelConfig.
  DiscoverEagle3DraftConfig(model_dir, qwen3_moe_model_config->eagle3_config);
  if (HasEagle3Draft(qwen3_moe_model_config->eagle3_config)) {
    qwen3_moe_model_config->eagle3 = &qwen3_moe_model_config->eagle3_config;
  }

  // Parse quantization config
  auto env = Singleton<Environment>::GetInstance();
  ParseQuantConfig(config_json, qwen3_moe_model_config, env->GetYamlWeightQuantMethod(), env->GetYamlGptqBackend());

  return Status();
}

Status Qwen3MoeConfigParser::ParseMoeConfig(const nlohmann::json &config_json,
                                            std::shared_ptr<Qwen3MoeConfig> qwen3_moe_config) {
  qwen3_moe_config->moe = &qwen3_moe_config->moe_config;

  // Reference: https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/blob/main/config.json
  qwen3_moe_config->moe_config.num_experts = config_json.value("num_experts", 128);
  qwen3_moe_config->moe_config.experts_topk = config_json.value("num_experts_per_tok", 8);
  qwen3_moe_config->moe_config.moe_inter_size = config_json.value("moe_intermediate_size", 768);

  // Check if shared experts exist
  qwen3_moe_config->has_shared_experts = config_json.value("num_shared_experts", 0) > 0;
  if (qwen3_moe_config->has_shared_experts) {
    qwen3_moe_config->moe_config.num_shared_experts = config_json.value("num_shared_experts", 0);
  }

  // Parse routing strategy
  qwen3_moe_config->moe_config.router_aux_loss_coef = config_json.value("router_aux_loss_coef", 0.001f);
  qwen3_moe_config->moe_config.norm_topk_prob = config_json.value("norm_topk_prob", true);

  // Triton fused_moe requires pre-compiled kernels that are only available on SM90+.
#ifdef ENABLE_CUDA
  if (GetCurrentDeviceSmVersion() >= kMinSmVersionForVllmMoe) {
    qwen3_moe_config->moe_config.use_vllm_moe = true;
  }
#endif
#ifdef ENABLE_KUNLUN
  // Kunlun: xblas moe_fc_fusion + infer_ops::swiglu (turn=true) expects [gate|up] layout
  // (aligned with xsglang w13 = [gate_proj | up_proj]). use_vllm_moe=true selects this layout
  // in qwen3_moe_weight_loader's process_experts_proj.
  qwen3_moe_config->moe_config.use_vllm_moe = true;
#endif

  KLLM_LOG_INFO << fmt::format(
      "MoE Config: num_experts={}, num_experts_per_tok={}, moe_intermediate_size={}, "
      "has_shared_experts={}, norm_topk_prob={}, use_vllm_moe={}",
      qwen3_moe_config->moe_config.num_experts, qwen3_moe_config->moe_config.experts_topk,
      qwen3_moe_config->moe_config.moe_inter_size, qwen3_moe_config->has_shared_experts,
      qwen3_moe_config->moe_config.norm_topk_prob, qwen3_moe_config->moe_config.use_vllm_moe);

  return Status();
}

Status Qwen3MoeConfigParser::ParseQuantConfig(const nlohmann::json &config_json,
                                              std::shared_ptr<Qwen3MoeConfig> qwen3_moe_config,
                                              const std::string &yaml_weight_quant_method,
                                              const std::string &yaml_gptq_backend) {
  // Handle quantization config from config.json
  qwen3_moe_config->quant = config_json.contains("quantization_config") ? &qwen3_moe_config->quant_config : nullptr;
  if (qwen3_moe_config->quant != nullptr) {
    std::string quant_method = config_json["quantization_config"].at("quant_method");
    if (quant_method == "fp8") {
      ParseFP8QuantConfig(config_json["quantization_config"], qwen3_moe_config->moe != nullptr,
                          qwen3_moe_config->quant_config);
    } else {
      KLLM_LOG_ERROR << fmt::format("unsupported quant method: {}", quant_method);
      return Status(RET_MODEL_LOAD_FAILED, fmt::format("unsupported quant method: {}", quant_method));
    }
  } else if (yaml_weight_quant_method != "auto" && !yaml_weight_quant_method.empty()) {
    KLLM_LOG_ERROR << fmt::format("unsupported quant method: {}", yaml_weight_quant_method);
    return Status(RET_MODEL_LOAD_FAILED, fmt::format("unsupported quant method: {}", yaml_weight_quant_method));
  }
  return Status();
}
}  // namespace ksana_llm