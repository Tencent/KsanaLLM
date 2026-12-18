/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/model_arch.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

// buildin model type.
static const std::unordered_map<std::string, ModelArchitecture> model_type_to_archs = {
    {"llama", ModelArchitecture::ARCH_LLAMA},
    {"qwen2_moe", ModelArchitecture::ARCH_QWEN2_MOE},
    {"qwen2_vl", ModelArchitecture::ARCH_QWEN2_VL},
    {"qwen", ModelArchitecture::ARCH_QWEN},
    {"qwen2", ModelArchitecture::ARCH_QWEN},
    {"qwen3", ModelArchitecture::ARCH_QWEN},
    {"qwen3_vl", ModelArchitecture::ARCH_QWEN},
    {"chatglm", ModelArchitecture::ARCH_CHATGLM},
    {"gpt_moe", ModelArchitecture::ARCH_GPT_MOE},
    {"minicpm", ModelArchitecture::ARCH_MINICPM},
    {"mixtral", ModelArchitecture::ARCH_MIXTRAL},
    {"qwen3_moe", ModelArchitecture::ARCH_QWEN3_MOE},
    {"qwen3_5_moe", ModelArchitecture::ARCH_QWEN3_5_MOE},
    {"qwen3_5", ModelArchitecture::ARCH_QWEN3_5},
    {"deepseek_v2", ModelArchitecture::ARCH_DEEPSEEK},
    {"deepseek_v3", ModelArchitecture::ARCH_DEEPSEEK},
    {"deepseek_v32", ModelArchitecture::ARCH_DEEPSEEK},
    {"glm_moe_dsa", ModelArchitecture::ARCH_DEEPSEEK},
    {"kimi_k2", ModelArchitecture::ARCH_DEEPSEEK},
    {"kimi_k25", ModelArchitecture::ARCH_DEEPSEEK},
    {"internlm2", ModelArchitecture::ARCH_INTERNLM2},
    {"internlmxcomposer2", ModelArchitecture::ARCH_INTERNLMXCOMPOSER2},
    {"arc_hunyuan_video", ModelArchitecture::ARCH_ARC_HUNYUAN_VIDEO},
    {"hunyuan_turbo", ModelArchitecture::ARCH_HUNYUAN_TURBO},
    {"glm4_moe", ModelArchitecture::ARCH_GLM4_MOE},
    {"hy_v3", ModelArchitecture::ARCH_HY_V3},
    {"deepseek_v4", ModelArchitecture::ARCH_DEEPSEEK_V4},
    {"deepseek_v41", ModelArchitecture::ARCH_DEEPSEEK_V41},
    {"kimi_k3", ModelArchitecture::ARCH_KIMI_K3},
    {"kimi_linear", ModelArchitecture::ARCH_KIMI_LINEAR},
    {"glm5_next", ModelArchitecture::ARCH_GLM5_NEXT},
    {"qwen4_exp", ModelArchitecture::ARCH_QWEN4_EXP},
    {"qwen4_exp_text", ModelArchitecture::ARCH_QWEN4_EXP},
};

static const std::unordered_map<ModelArchitecture, std::string> arch_to_model_type = {
    {ModelArchitecture::ARCH_LLAMA, "llama"},
    {ModelArchitecture::ARCH_QWEN2_MOE, "qwen2_moe"},
    {ModelArchitecture::ARCH_QWEN2_VL, "qwen2_vl"},
    {ModelArchitecture::ARCH_QWEN, "qwen3"},
    {ModelArchitecture::ARCH_CHATGLM, "chatglm"},
    {ModelArchitecture::ARCH_GPT_MOE, "gpt_moe"},
    {ModelArchitecture::ARCH_MINICPM, "minicpm"},
    {ModelArchitecture::ARCH_MIXTRAL, "mixtral"},
    {ModelArchitecture::ARCH_QWEN3_MOE, "qwen3_moe"},
    {ModelArchitecture::ARCH_QWEN3_5_MOE, "qwen3_5_moe"},
    {ModelArchitecture::ARCH_QWEN3_5, "qwen3_5"},
    {ModelArchitecture::ARCH_DEEPSEEK, "deepseek_v3"},
    {ModelArchitecture::ARCH_INTERNLM2, "internlm2"},
    {ModelArchitecture::ARCH_INTERNLMXCOMPOSER2, "internlmxcomposer2"},
    {ModelArchitecture::ARCH_ARC_HUNYUAN_VIDEO, "arc_hunyuan_video"},
    {ModelArchitecture::ARCH_HUNYUAN_TURBO, "hunyuan_turbo"},
    {ModelArchitecture::ARCH_GLM4_MOE, "glm4_moe"},
    {ModelArchitecture::ARCH_HY_V3, "hy_v3"},
    {ModelArchitecture::ARCH_DEEPSEEK_V4, "deepseek_v4"},
    {ModelArchitecture::ARCH_DEEPSEEK_V41, "deepseek_v41"},
    {ModelArchitecture::ARCH_KIMI_K3, "kimi_k3"},
    {ModelArchitecture::ARCH_KIMI_LINEAR, "kimi_linear"},
    {ModelArchitecture::ARCH_GLM5_NEXT, "glm5_next"},
    {ModelArchitecture::ARCH_QWEN4_EXP, "qwen4_exp"},
};

Status GetModelArchitectureFromString(const std::string& model_type, ModelArchitecture& model_arch,
                                      const std::vector<std::string>& architectures) {
  std::string resolved_type = model_type;

  // Check architectures field for InternLMXComposer2
  // The model_type in config.json is "internlm2" but architectures contains "InternLMXComposer2ForCausalLM"
  if (model_type == "internlm2" && !architectures.empty()) {
    if (std::find(architectures.begin(), architectures.end(), "InternLMXComposer2ForCausalLM") != architectures.end()) {
      resolved_type = "internlmxcomposer2";
      KLLM_LOG_INFO << "model type changed from internlm2 to internlmxcomposer2";
    }
  }

  for (const auto& [key, value] : model_type_to_archs) {
    if (resolved_type == key) {
      model_arch = value;
      return Status();
    }
  }
  return Status(RET_INVALID_ARGUMENT, fmt::format("Not supported model type: {}", model_type));
}

Status GetModelTypeFromArchitecture(ModelArchitecture model_arch, std::string& model_type) {
  const auto it = arch_to_model_type.find(model_arch);
  if (it != arch_to_model_type.end()) {
    model_type = it->second;
    return Status();
  }
  return Status(RET_INVALID_ARGUMENT, fmt::format("Not supported model arch: {}", static_cast<int>(model_arch)));
}

}  // namespace ksana_llm
