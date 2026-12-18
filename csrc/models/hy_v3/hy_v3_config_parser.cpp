/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/hy_v3/hy_v3_config_parser.h"

#include <stdexcept>

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "configure/quant_config_parser.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#endif
#include "utils/singleton.h"

namespace ksana_llm {

Status HyV3ConfigParser::ParseModelConfig(const nlohmann::json &config_json,
                                          const ParallelismBasicConfig &parallel_basic_config,
                                          const std::string &model_dir,
                                          std::shared_ptr<BaseModelConfig> &model_config) {
  std::shared_ptr<HyV3Config> hy_v3_config = std::make_shared<HyV3Config>();
  model_config = hy_v3_config;

  hy_v3_config->model_dir = model_dir;
  const bool is_w8a8 = config_json.contains("quantization_config") &&
                       config_json["quantization_config"].value("quant_method", "") == "w8a8_int8";
  if (is_w8a8) {
    try {
      hy_v3_config->weight_data_type = GetModelDataType(config_json);
    } catch (const std::runtime_error& error) {
      return Status(RET_MODEL_LOAD_FAILED, fmt::format("hy_v3 w8a8_int8: {}", error.what()));
    }
  } else {
    hy_v3_config->weight_data_type = (config_json.contains("torch_dtype") || config_json.contains("dtype"))
                                       ? GetModelDataType(config_json)
                                       : DataType::TYPE_BF16;
  }
  hy_v3_config->type = config_json.value("model_type", "hy_v3");

  hy_v3_config->head_num = config_json.value("num_attention_heads", 64);
  hy_v3_config->num_key_value_heads = config_json.value("num_key_value_heads", 8);
  hy_v3_config->inter_size = config_json.value("intermediate_size", 13312);
  hy_v3_config->vocab_size = config_json.value("vocab_size", 120832);
  hy_v3_config->num_layer = config_json.value("num_hidden_layers", 80);
  hy_v3_config->hidden_units = config_json.value("hidden_size", 4096);
  hy_v3_config->layernorm_eps = config_json.value("rms_norm_eps", 1e-5f);
  hy_v3_config->start_id = config_json.value("bos_token_id", 120000);
  hy_v3_config->end_ids = std::vector<uint32_t>{static_cast<uint32_t>(config_json.value("eos_token_id", 120025))};
  hy_v3_config->pad_id = config_json.value("pad_token_id", 120002);
  hy_v3_config->max_position_embeddings = config_json.value("max_position_embeddings", 262144);

  // rope_theta lives inside a nested "rope_parameters" object for hy_v3
  // (there is no top-level "rope_theta"). Fall back to a top-level key for safety.
  if (config_json.contains("rope_parameters") && config_json["rope_parameters"].contains("rope_theta")) {
    hy_v3_config->rope_theta = config_json["rope_parameters"].value("rope_theta", 11158840.0f);
  } else {
    hy_v3_config->rope_theta = config_json.value("rope_theta", 11158840.0f);
  }

  if (!config_json.contains("tie_word_embeddings")) {
    hy_v3_config->exist_tie_embeddings_param = false;
  }
  hy_v3_config->tie_word_embeddings = config_json.value("tie_word_embeddings", false);

  // hy_v3 declares head_dim explicitly (128) and applies RoPE over the full head_dim
  // (no partial rotary factor), so rotary_embedding == size_per_head.
  hy_v3_config->size_per_head = config_json.value("head_dim", hy_v3_config->hidden_units / hy_v3_config->head_num);
  hy_v3_config->rotary_embedding = hy_v3_config->size_per_head;

  // hy_v3 applies pre-RoPE QK-Norm and has no bias on QKV projections.
  hy_v3_config->use_qk_norm = false;                          // hy_v3 does not use post-RoPE QK Norm
  hy_v3_config->enable_qk_pre_norm_before_rotary_pos = true;  // it applies QK Norm before RoPE
  hy_v3_config->enable_add_qkv_bias = config_json.value("attention_bias", false);

  // MTP (Multi-Token Prediction): honor num_nextn_predict_layers from config.json.
  // 0 = disabled; typical hy_v3 checkpoints ship a single MTP head (num_nextn_predict_layers=1)
  // at layer index num_layer.
  hy_v3_config->num_nextn_predict_layers = config_json.value("num_nextn_predict_layers", 0);

  // Parse MoE config
  ParseMoeConfig(config_json, hy_v3_config);

  // Parse quantization config
  auto env = Singleton<Environment>::GetInstance();
  STATUS_CHECK_RETURN(ParseQuantConfig(config_json, hy_v3_config, env->GetYamlWeightQuantMethod(),
                                       env->GetYamlGptqBackend()));

  return Status();
}

Status HyV3ConfigParser::ParseMoeConfig(const nlohmann::json &config_json, std::shared_ptr<HyV3Config> hy_v3_config) {
  hy_v3_config->moe = &hy_v3_config->moe_config;

  hy_v3_config->moe_config.num_experts = config_json.value("num_experts", 192);
  hy_v3_config->moe_config.experts_topk = config_json.value("num_experts_per_tok", 8);
  // hy_v3 exposes both "expert_hidden_dim" and "moe_intermediate_size" (equal); prefer the latter.
  hy_v3_config->moe_config.moe_inter_size =
      config_json.value("moe_intermediate_size", config_json.value("expert_hidden_dim", 1536));
  hy_v3_config->moe_config.first_k_dense_replace = config_json.value("first_k_dense_replace", 1);

  // hy_v3 uses grouped-topk with a single group (equivalent to plain top-k).
  hy_v3_config->moe_config.num_expert_group = config_json.value("n_group", 1);
  hy_v3_config->moe_config.expert_groups_topk = config_json.value("topk_group", 1);

  // hy_v3 routes with sigmoid scoring + aux-loss-free expert bias correction.
  hy_v3_config->moe_config.scoring_func = config_json.value("moe_router_use_sigmoid", true) ? "sigmoid" : "softmax";
  hy_v3_config->moe_config.norm_topk_prob = config_json.value("route_norm", true);
  hy_v3_config->moe_config.routed_scaling_factor = config_json.value("router_scaling_factor", 1.0f);
  hy_v3_config->moe_config.use_e_score_correction_bias = config_json.value("moe_router_enable_expert_bias", true);
  hy_v3_config->moe_config.use_vllm_moe = true;
  // Fp8MoeLayer's InvokeMoeCutlassGemm only wires (greedy, softmax) and (fast, sigmoid),
  // and hy_v3 is sigmoid, so "fast" is the only valid pairing. MoeConfig's default is "greedy".
  hy_v3_config->moe_config.topk_method = "fast";

  // Single merged shared expert.
  hy_v3_config->moe_config.num_shared_experts = config_json.value("num_shared_experts", 1);
  hy_v3_config->has_shared_experts = hy_v3_config->moe_config.num_shared_experts > 0;
  if (hy_v3_config->has_shared_experts) {
    hy_v3_config->moe_config.shared_expert_inter_size =
        hy_v3_config->moe_config.num_shared_experts * hy_v3_config->moe_config.moe_inter_size;
    hy_v3_config->shared_expert_intermediate_size = hy_v3_config->moe_config.shared_expert_inter_size;
  }

  KLLM_LOG_INFO << fmt::format(
      "hy_v3 MoE config: num_experts={}, experts_topk={}, moe_inter_size={}, first_k_dense_replace={}, "
      "scoring_func={}, routed_scaling_factor={}, use_e_score_correction_bias={}, num_shared_experts={}",
      hy_v3_config->moe_config.num_experts, hy_v3_config->moe_config.experts_topk,
      hy_v3_config->moe_config.moe_inter_size, hy_v3_config->moe_config.first_k_dense_replace,
      hy_v3_config->moe_config.scoring_func, hy_v3_config->moe_config.routed_scaling_factor,
      hy_v3_config->moe_config.use_e_score_correction_bias, hy_v3_config->moe_config.num_shared_experts);

  return Status();
}

Status HyV3ConfigParser::ParseQuantConfig(const nlohmann::json &config_json,
                                          std::shared_ptr<HyV3Config> hy_v3_config,
                                          const std::string &yaml_weight_quant_method,
                                          const std::string &yaml_gptq_backend) {
  // hy_v3 supports BF16 (no quantization), FP8-E4M3 static per-tensor quantization, and the
  // Kunlun-only w8a8_int8 checkpoint format.
  if (config_json.contains("quantization_config")) {
    hy_v3_config->quant = &hy_v3_config->quant_config;
  }
  if (hy_v3_config->quant != nullptr) {
    std::string quant_method = config_json["quantization_config"].at("quant_method");
    if (quant_method == "fp8") {
      // Shared with qwen3_moe / glm4_moe / deepseek: detects per-tensor (static) vs
      // blockwise (weight_block_size present, dynamic activation).
      ParseFP8QuantConfig(config_json["quantization_config"], hy_v3_config->moe != nullptr, hy_v3_config->quant_config);
    } else if (quant_method == "w8a8_int8") {
#ifdef ENABLE_KUNLUN
      // Per-channel INT8 weights with FP32 (max-abs) scales, handled by the Kunlun klx kernels.
      hy_v3_config->quant_config.method = QUANT_W8A8_KLX;
      hy_v3_config->quant_config.bits = 8;
      hy_v3_config->quant_config.backend = DEFAULT_LINEAR_BACKEND;
      if (config_json["quantization_config"].contains("ignore")) {
        hy_v3_config->quant_config.ignored_layers =
            config_json["quantization_config"]["ignore"].get<std::vector<std::string>>();
        std::string ignored_names;
        for (const auto &name : hy_v3_config->quant_config.ignored_layers) {
          // Only the fixed HY3 non-quantized layout is supported, not arbitrary mixed precision.
          if (name != "lm_head" && name != "model.embed_tokens") {
            return Status(RET_MODEL_LOAD_FAILED,
                          fmt::format("hy_v3 w8a8_int8: unsupported quantization ignore entry: {}", name));
          }
          ignored_names += ignored_names.empty() ? name : ", " + name;
        }
        KLLM_LOG_INFO << fmt::format("hy_v3 w8a8_int8: ignored layers: {}", ignored_names);
      }

      // MTP is not implemented on the Kunlun w8a8_int8 path. Drop the nextn layers so their
      // weights are filtered out; the generic schedule parser then zeroes mtp_step_num.
      if (hy_v3_config->num_nextn_predict_layers > 0) {
        KLLM_LOG_WARNING << fmt::format(
            "hy_v3 w8a8_int8: dropping {} MTP (nextn) layer(s), which this path does not implement",
            hy_v3_config->num_nextn_predict_layers);
        hy_v3_config->num_nextn_predict_layers = 0;
      }
#else
      KLLM_LOG_ERROR << "hy_v3 w8a8_int8 requires a Kunlun build";
      return Status(RET_MODEL_LOAD_FAILED, "hy_v3 w8a8_int8 requires a Kunlun build (configure with -DWITH_KUNLUN=ON)");
#endif
    } else {
      KLLM_LOG_ERROR << fmt::format("hy_v3 does not support quant method: {}", quant_method);
      return Status(RET_MODEL_LOAD_FAILED, fmt::format("hy_v3 does not support quant method: {}", quant_method));
    }
  }
  if (yaml_weight_quant_method != "auto" && !yaml_weight_quant_method.empty()) {
    KLLM_LOG_ERROR << fmt::format("hy_v3 does not support yaml quant method: {}", yaml_weight_quant_method);
    return Status(RET_MODEL_LOAD_FAILED,
                  fmt::format("hy_v3 does not support yaml quant method: {}", yaml_weight_quant_method));
  }
  return Status();
}

}  // namespace ksana_llm
