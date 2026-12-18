/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "model_loader/config_parser/pytorch_config_parser.h"

#include <vector>

#include "configure/json_config_utils.h"
#include "model_loader/model_loader_utils.h"
#include "utils/string_utils.h"

namespace ksana_llm {

Status PytorchConfigParser::GetJsonConfig(const std::string& model_dir, nlohmann::json& config_json,
                                          ModelArchitecture& model_arch) {
  // Get config path.
  std::filesystem::path abs_model_dir = std::filesystem::absolute(model_dir);
  std::string model_config_file = abs_model_dir.u8string() + "/config.json";

  if (!std::filesystem::exists(model_config_file)) {
    return Status(RET_INVALID_ARGUMENT, "GetJsonConfig error, config.json not found.");
  }

  config_json = ReadJsonFromFile(model_config_file);
  if (config_json.empty()) {
    return Status(RET_INVALID_ARGUMENT,
                  FormatStr("Load model config config_file %s error.", model_config_file.c_str()));
  }

  // Get model arch
  std::string model_type = config_json.at("model_type");
  // openai-gpt 复用 gpt_moe 的 config 解析与推理分派路径。
  // 除修改用于 arch 解析的本地变量外，还需回写 config_json，使下游 parser 写入的
  // base_cfg_->type（及 model_instance 的字符串分派）识别为 gpt_moe，否则会在
  // ModelInstance::Load 报 "Model type openai-gpt is not supported."。
  if (model_type == "openai-gpt") {
    model_type = "gpt_moe";
    config_json["model_type"] = model_type;
  }

  if (model_type == "gpt2_moe") {
    KLLM_LOG_INFO << fmt::format("Reset model_type: {} to gpt_moe", model_type);
    model_type = "gpt_moe";
    config_json["model_type"] = model_type;
  }

  // qwen3_5_text（纯文本 Qwen3.5 checkpoint）直接按 qwen3_5 分派。
  if (model_type == "qwen3_5_text") {
    model_type = "qwen3_5";
    config_json["model_type"] = model_type;
  }

  // Get architectures if available for resolving ambiguous model types
  std::vector<std::string> architectures;
  if (config_json.contains("architectures")) {
    architectures = config_json["architectures"].get<std::vector<std::string>>();
  }

  if (model_type == "qwen2_vl" || model_type == "qwen2_5_vl") {
    KLLM_LOG_INFO << fmt::format("Reset model_type: {} to qwen2", model_type);
    // qwen2-vl/qwen2.5-vl的LLM部分本质上就是qwen2
    model_type = "qwen2";
  }

  if (model_type == "qwen3_vl") {
    KLLM_LOG_INFO << fmt::format("Reset model_type: {} to qwen3", model_type);
    // Qwen3-VL LLM backbone is Qwen3.
    model_type = "qwen3";
    // Qwen3-VL uses nested text_config structure. Extract text_config for config parser
    // and weight loader compatibility (all needed keys are inside text_config).
    if (config_json.contains("text_config")) {
      // Preserve Qwen3-VL vision info before switching to text_config, otherwise the
      // deepstack layer count and visual flag are lost.
      const bool has_visual = config_json.contains("visual") || config_json.contains("vision_config");
      int num_deepstack_layers = 0;
      if (config_json.contains("vision_config")) {
        auto& vc = config_json["vision_config"];
        if (vc.contains("deepstack_visual_indexes")) {
          num_deepstack_layers = static_cast<int>(vc["deepstack_visual_indexes"].size());
        }
      }
      config_json = config_json["text_config"];
      config_json["_qwen3_vl_has_visual"] = has_visual;
      config_json["_qwen3_vl_num_deepstack_layers"] = num_deepstack_layers;
    }
  }

  // Qwen3.5/3.6 VL wrapper：展平 text_config 供下游 parser 使用。
  // qwen4_exp 同构（Qwen3.8-Flash-Next：architectures=Qwen4ExpForConditionalGeneration，
  // text_config.model_type=qwen4_exp_text；quantization_config 仅在顶层）。
  if (model_type == "qwen3_5" || model_type == "qwen3_5_moe" || model_type == "qwen4_exp") {
    if (config_json.contains("text_config")) {
      KLLM_LOG_INFO << "Flatten " << model_type << " text_config into top-level config_json";
      // FP8 量化配置与 vision_config 在顶层，须随展平回填（对齐 EnvModelConfigParser），
      // 否则 is_quant / is_visual 恒 false。
      nlohmann::json text_cfg = config_json["text_config"];
      if (!text_cfg.contains("quantization_config") && config_json.contains("quantization_config")) {
        text_cfg["quantization_config"] = config_json["quantization_config"];
      }
      if (!text_cfg.contains("compression_config") && config_json.contains("compression_config")) {
        text_cfg["compression_config"] = config_json["compression_config"];
      }
      if (!text_cfg.contains("vision_config") && config_json.contains("vision_config")) {
        text_cfg["vision_config"] = config_json["vision_config"];
      }
      config_json = std::move(text_cfg);
    }
  }

  // DeepSeek V4.1-Flash：展平 text_config 供下游 parser 使用。
  // V4.1 config.json 顶层包含 quantization_config / vision_config，核心 LLM 参数在 text_config 中。
  if (model_type == "deepseek_v41") {
    if (config_json.contains("text_config")) {
      KLLM_LOG_INFO << "Flatten deepseek_v41 text_config into top-level config_json";
      nlohmann::json text_cfg = config_json["text_config"];
      // 回填 text_config 中缺失的字段
      if (!text_cfg.contains("quantization_config") && config_json.contains("quantization_config")) {
        text_cfg["quantization_config"] = config_json["quantization_config"];
      }
      if (!text_cfg.contains("vision_config") && config_json.contains("vision_config")) {
        text_cfg["vision_config"] = config_json["vision_config"];
      }
      // V4.1 的 dtype / torch_dtype 和特殊 token id 都在 config.json 顶层（text_config 之外）
      for (const char* key :
           {"torch_dtype", "dtype", "bos_token_id", "eos_token_id", "pad_token_id", "image_token_id",
            "tie_word_embeddings"}) {
        if (!text_cfg.contains(key) && config_json.contains(key)) {
          text_cfg[key] = config_json[key];
        }
      }
      // 保持 model_type 为 "deepseek_v41" 以便工厂路由
      text_cfg["model_type"] = "deepseek_v41";
      config_json = std::move(text_cfg);
    }
  }

  // Kimi-K2.5 is a multimodal model whose LLM backbone is kimi_k2 (DeepSeek V3 variant).
  // Extract text_config which contains the actual LLM parameters.
  if (model_type == "kimi_k25") {
    KLLM_LOG_INFO << fmt::format("Reset model_type: {} to kimi_k2", model_type);
    if (config_json.contains("text_config")) {
      config_json = config_json["text_config"];
    }
    model_type = config_json.value("model_type", "kimi_k2");
  }

  if (model_type != "arc_hunyuan_video" && model_type.find("hunyuan") != std::string::npos) {
    int num_experts = config_json.value("num_experts", 1);
    if (config_json.value("use_mixed_mlp_moe", false)) {
      model_type = "hunyuan_large";
      KLLM_CHECK_WITH_INFO(num_experts > 1, "Only MoE hunyuan_large is supported.");
    } else {
      model_type = "hunyuan_turbo";
      KLLM_CHECK_WITH_INFO(num_experts == 1, "Only dense hunyuan_turbo is supported.");
    }
  }

  Status status = GetModelArchitectureFromString(model_type, model_arch, architectures);
  if (!status.OK()) {
    return status;
  }

  return Status();
}

}  // namespace ksana_llm
