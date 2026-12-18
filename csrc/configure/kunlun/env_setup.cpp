/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/env_setup.h"

#include "configure/schedule_config_parser.h"
#include "configure/yaml_reader.h"

namespace ksana_llm {

// ---- Kunlun platform env var definitions (defaults) ----

// Platform-generic defaults: injected for ALL models on Kunlun.
// 大部分是 cuda_graph 条件变量 —— 它们是 XPU runtime 级别、与具体模型无关。
// TODO(zhongzhicao): 提供关闭 CUDART_DUMMY_REGISTER 环境变量的 yaml 配置开关，需显式调用unset。
static const std::vector<EnvVar> kPlatformGenericEnvs = {
    {"XMLIR_FORCE_USE_XPU_GRAPH", "1", "enable_cuda_graph", "XMLIR: XPU graph capture/replay"},
    {"XMLIR_DIST_SINGLETON_STREAM", "true", "enable_cuda_graph", "XMLIR: singleton stream for capture"},
    {"DIST_MULTI_STREAM", "true", "enable_cuda_graph", "XMLIR: compute/comm overlap"},
    {"XPU_USE_DEFAULT_CTX", "1", "enable_cuda_graph", "XPU: single context for graph replay"},
    {"CUDART_DUMMY_REGISTER", "1", "", "CUDA12 libcudart: tolerate cudaErrorNotSupported(801) on external context"},
    {"BKCL_INFERENCE", "1", "", "BKCL: inference communication mode"},
};

// DeepSeek-V3 MLA architecture算子库 tuning variables, originating from kimi.sh.
// Shared by every model_type that maps to the DeepSeek-V3 MLA architecture.
static const std::vector<EnvVar> kArchDeepSeekMlaEnvs = {
    {"XMLIR_ENABLE_FAST_FC", "true", "", "XMLIR compiler: enable fast FC fusion"},
    {"XPUAPI_SDNN_BF16_ROUND_MODE", "3", "", "XPUAPI: BF16 round-to-nearest-even"},
    {"BKCL_TREE_THRESHOLD", "1048576", "", "BKCL: tree algorithm threshold"},
    {"XINFER_QUANT_SDNN", "1", "", "XInfer: SDNN quantization path"},
    {"XINFER_SIGMOID_GROUP_TOPK_UNSTABLE", "1", "", "XInfer: MoE topk unstable mode"},
    {"XPU_FLASH_ATTENTION_DECODER_USE_BALANCE", "1", "", "xflash-attn: decode load balance"},
    {"XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION", "1", "", "xflash-attn: decode dynamic partition"},
};

// DeepSeek-V4/V4.1 use xSGL's BF16 rounding / SDNN quantization defaults.
static const std::vector<EnvVar> kArchDeepSeekV4Envs = {
    {"XPUAPI_SDNN_BF16_ROUND_MODE", "3", "", "XPUAPI: BF16 rounding mode"},
    {"BKCL_TREE_THRESHOLD", "524288", "", "BKCL: tree algorithm threshold"},
    {"XINFER_QUANT_SDNN", "1", "", "XInfer: SDNN quantization path"},
};

// GLM-5.3-Flash (glm5_next): fused KDA A-proj + DSA prefill from token 0 + DSv4 SDNN defaults.
static const std::vector<EnvVar> kArchGlm5NextEnvs = {
    {"KSANA_KDA_FUSED_A", "1", "", "KDA: fuse q/k/v/b/f_a/g_a projection"},
    {"KSANA_KDA_INT8_WEIGHT", "0", "", "KDA: quantize fused_qkvbfg_a_proj and o_proj to W8A8 INT8"},
    {"CONTEXT_DSA_THRESHOLD", "0", "", "DSA: enable sparse MLA prefill at all lengths"},
    {"XPUAPI_SDNN_BF16_ROUND_MODE", "3", "", "XPUAPI: BF16 rounding mode"},
    {"BKCL_TREE_THRESHOLD", "524288", "", "BKCL: tree algorithm threshold"},
    {"XINFER_QUANT_SDNN", "1", "", "XInfer: SDNN quantization path"},
};

// Model-specific env overrides/additions, keyed by model_type string.
// kimi_k2, kimi_k25 and deepseek_v3 all map to ARCH_DEEPSEEK but share the
// same DeepSeek-V3 tuning list.
static const std::unordered_map<std::string, std::vector<EnvVar>> kModelSpecificEnvs = {
    {"kimi_k2", kArchDeepSeekMlaEnvs},    {"kimi_k25", kArchDeepSeekMlaEnvs},    {"deepseek_v3", kArchDeepSeekMlaEnvs},
    {"deepseek_v4", kArchDeepSeekV4Envs}, {"deepseek_v41", kArchDeepSeekV4Envs}, {"glm5_next", kArchGlm5NextEnvs},
};

void SetupRuntimeEnv(const RuntimeConfig &runtime_config, const BaseModelConfig &model_config,
                     const YamlReader &yaml_reader) {
  auto model_specific_envs = kModelSpecificEnvs;
  if (model_config.type == "deepseek_v41" && runtime_config.parallel_basic_config.tensor_parallel_size == 4) {
    // P800 TP4 BF16: mesh speeds up AG/A2A and RS chunks up to 256 KiB per rank.
    model_specific_envs.at("deepseek_v41").push_back({"XCCL_MESH_ALGO", "1", "", "BKCL: TP4 mesh collectives"});
  }
  InjectEnvVars(runtime_config, model_config, yaml_reader, "kunlun", kPlatformGenericEnvs, model_specific_envs);
}

void SetupDefaultRuntimeEnv() {
  // No parsed config: inject only the UNCONDITIONAL platform-generic defaults
  // (CUDART_DUMMY_REGISTER and BKCL_INFERENCE). Default RuntimeConfig keeps enable_cuda_graph
  // false so the cuda_graph vars stay out; empty model type skips model-specific.
  // Uses the string overload of InjectEnvVars to avoid pulling model_base.
  RuntimeConfig runtime_config;
  YamlReader yaml_reader;
  InjectEnvVars(runtime_config, std::string(), yaml_reader, "kunlun", kPlatformGenericEnvs);
}

}  // namespace ksana_llm
