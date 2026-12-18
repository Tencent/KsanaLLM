/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/qwen3_5_moe/qwen3_5_moe_config_parser.h"

#include "utils/logger.h"

namespace ksana_llm {

Status Qwen35MoeConfigParser::ParseModelConfig(const nlohmann::json& config_json,
                                                const ParallelismBasicConfig& parallel_basic_config,
                                                const std::string& model_dir,
                                                std::shared_ptr<BaseModelConfig>& model_config) {
  // 基类解析 GDN/FA 主干（CreateConfig 已产出 Qwen35MoeConfig，直接填充）。
  STATUS_CHECK_RETURN(
      Qwen35ConfigParser::ParseModelConfig(config_json, parallel_basic_config, model_dir, model_config));
  auto moe_cfg = std::dynamic_pointer_cast<Qwen35MoeConfig>(model_config);

  // Bind the MoE sub-config pointer before parsing MoE-specific fields below.
  moe_cfg->moe = &moe_cfg->moe_config;

  // 基类解析量化时 moe 尚未绑定，MoE 动态 FP8 校验被跳过；此处补上。
  if (moe_cfg->quant != nullptr &&
      (moe_cfg->quant_config.method == QUANT_FP8_E4M3 || moe_cfg->quant_config.method == QUANT_BLOCK_FP8_E4M3) &&
      moe_cfg->quant_config.is_fp8_blockwise == false && !moe_cfg->quant_config.is_activation_scheme_static) {
    KLLM_THROW(fmt::format("Not support dyanmic fp8 quant_method for moe model."));
  }

  // Parse MoE-specific fields from config_json.
  moe_cfg->moe_config.num_experts = config_json.value("num_experts", 256);
  if (moe_cfg->moe_config.num_experts > 1) {
    moe_cfg->moe_config.moe_inter_size = config_json.value("moe_intermediate_size", moe_cfg->moe_config.moe_inter_size);
    moe_cfg->moe_config.experts_topk = config_json.value("num_experts_per_tok", 8);
    moe_cfg->moe_config.norm_topk_prob = config_json.value("norm_topk_prob", true);
    moe_cfg->moe_config.routed_scaling_factor =
        config_json.value("routed_scaling_factor", moe_cfg->moe_config.routed_scaling_factor);
    moe_cfg->moe_config.num_shared_experts = config_json.value("num_shared_experts", 1);
    if (moe_cfg->moe_config.num_shared_experts > 0) {
      moe_cfg->has_shared_experts = true;
      if (config_json.contains("shared_expert_intermediate_size")) {
        moe_cfg->moe_config.shared_expert_inter_size =
            config_json.value("shared_expert_intermediate_size", moe_cfg->moe_config.moe_inter_size);
      } else {
        moe_cfg->moe_config.shared_expert_inter_size = moe_cfg->moe_config.moe_inter_size;
      }
    }
  }

  moe_cfg->moe_config.use_vllm_moe = true;  // Qwen3.5-MoE 固定用 vLLM MoE 后端

  model_config = std::move(moe_cfg);
  return Status();
}

}  // namespace ksana_llm
