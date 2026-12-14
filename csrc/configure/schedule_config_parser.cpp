/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/schedule_config_parser.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/dflash_config.h"
#include "fmt/core.h"
#include "gflags/gflags.h"

#include "configure/env_setup.h"
#include "configure/environment.h"
#include "configure/fp4_moe_backend.h"
#include "configure/moe_parallel_utils.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#include "utils/memory_utils.h"

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "cache_manager/cache_layout/mamba_cache_layout.h"
#include "device/device_utils.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#endif
#include "global_cache_connector/global_cache_circuit_breaker.h"
#include "layers/base_moe_layer.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/qwen4_exp/qwen4_exp_config.h"
#include "utils/logger.h"
#include "utils/optional_file.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"
#include "utils/utils.h"

namespace ksana_llm {

static bool DisableCudaGraphForPrefixOrSplitFuse(bool enable_prefix_caching, size_t split_fuse_token_num) {
  return (ACTIVE_DEVICE_TYPE != DEVICE_TYPE_KUNLUN && enable_prefix_caching) || split_fuse_token_num > 0;
}

static bool DisableCudaGraphForSpeculative(const BatchSchedulerConfig &batch_scheduler_config) {
  return ACTIVE_DEVICE_TYPE == DEVICE_TYPE_KUNLUN &&
         (batch_scheduler_config.enable_speculative_decoding || batch_scheduler_config.mtp_step_num > 0 ||
          batch_scheduler_config.eagle3_step_num > 0 || batch_scheduler_config.ptp_step_num > 0 ||
          batch_scheduler_config.dspark_block_size > 0);
}

// linear-attn（GDN/KDA）的默认 FA 块大小。state 快照在 FA 块末发布/恢复，所以快照边界就是这个值；
// 它必须能被 KDA kernel 的 chunk（64）整除 —— 纯 linear-attn（无 MLA）在 blocked multi-token
// forwarding 下会被抬到 256，256 同样是 64 的倍数。
constexpr size_t kLinearAttnDefaultBlockTokenNum = 64;

void PrepareKVScales(const std::string &model_dir, BaseModelConfig &model_config) {
  // Search for the optional kv_cache_scales.json file
  auto optional_file = Singleton<OptionalFile>::GetInstance();
  // TODO(zhongzhicao): 当前仅尝试从模型文件夹下读取，后续需要从python_dir/kv_scales下读取，并校验模型是否相同
  std::string &kv_scale_path = optional_file->GetOptionalFile(model_dir, "kv_scales", "kv_cache_scales.json");
  if (kv_scale_path == "") {
    KLLM_LOG_WARNING << fmt::format(
        "Loading KV cache scaling factors file error. File not found. Using defalt value 1.0 ");
    return;
  }
  KLLM_LOG_INFO << fmt::format("Found KV cache scaling factors file at {}.", kv_scale_path);

  nlohmann::json kv_scale_json;
  std::ifstream kv_scale_file(kv_scale_path);
  if (!kv_scale_file.is_open()) {
    // TODO(zhongzhicao): load kv scale from model weights
    KLLM_LOG_WARNING << fmt::format("Failed opening KV cache scaling factors file: {}. Using defalt value 1.0 ",
                                    kv_scale_path);
  } else {
    kv_scale_file >> kv_scale_json;
    kv_scale_file.close();
  }

  uint32_t num_layers = kv_scale_json.at("kv_cache").at("scaling_factor").at("0").size();
  // TODO(zhongzhicao): 进行简单校验，后续移除
  if (model_config.num_layer != num_layers) {
    KLLM_LOG_WARNING << fmt::format(
        "Loading KV cache scaling factors error, layer num not aligned. Using "
        "default value 1.0.");
    return;
  }

  // TODO(zhongzhicao): load kv scale for tensor_para_size > 1
  size_t tensor_parallel_size_kv_ = kv_scale_json.at("kv_cache").at("scaling_factor").size();
  if (tensor_parallel_size_kv_ != 1) {
    KLLM_LOG_WARNING << fmt::format(
        "Loading KV cache scaling factors from TP=0. Currently only tp_size = 1 is supported.");
  }
  for (uint32_t i = 0; i < model_config.num_layer; ++i) {
    model_config.k_scales[i] = model_config.v_scales[i] =
        kv_scale_json.at("kv_cache").at("scaling_factor").at("0").at(std::to_string(i));
  }

  KLLM_LOG_INFO << fmt::format(
      "Successfully Loaded KV cache scaling factors. Currently K and V are using the same scaling factors.");
}

bool ResolveUseHpcMoe(MoeBackendConfig::MoeImplChoice choice, const BaseModelConfig &model_config,
                      size_t moe_tensor_para_size, MoeAllToAllMode moe_all_to_all_mode, int device_sm_version) {
  using MoeChoice = MoeBackendConfig::MoeImplChoice;
  if (choice == MoeChoice::HPC) {
    // Not negotiable, unlike the rest of the envelope: MoeLayer only reaches the hpc branch from
    // inside its use_vllm_moe fused-MoE path. With use_vllm_moe=false the layer runs the cutlass
    // MoE instead and hpc would be silently ignored. Fail loudly rather than quietly do something
    // other than what was asked for.
    KLLM_CHECK_WITH_INFO(model_config.moe != nullptr && model_config.moe->use_vllm_moe,
                         "moe_impl=hpc requires a model whose MoE runs on the use_vllm_moe fused path; "
                         "this model uses the cutlass MoE path.");
    return true;
  }
  if (choice == MoeChoice::DEFAULT) {
    return false;
  }

  // ---- auto ----
  auto reject = [](const std::string &why) {
    KLLM_LOG_INFO << "moe_impl=auto: using the default MoE path (" << why << ").";
    return false;
  };

  if (device_sm_version != 90) {
    return reject(fmt::format("hpc-ops MoE is built for sm90a only, device is sm{}", device_sm_version));
  }
  if (model_config.moe == nullptr) {
    return reject("not a MoE model");
  }
  // See the KLLM_CHECK above: the hpc branch lives inside MoeLayer's use_vllm_moe path only.
  if (!model_config.moe->use_vllm_moe) {
    return reject("model does not use the use_vllm_moe fused MoE path");
  }
  if (model_config.weight_data_type != TYPE_BF16) {
    // The hpc-ops MoE emits bf16 and is only instantiated for bf16 activations.
    return reject(fmt::format("activation dtype is {}, not bf16", GetTypeString(model_config.weight_data_type)));
  }
  if (moe_all_to_all_mode != MoeAllToAllMode::DISABLED) {
    return reject("DeepEP all-to-all is enabled");
  }
  // Models with a MoE path of their own; hpc-ops has not been validated against them.
  for (const char *excluded : {"deepseek", "kimi", "glm"}) {
    if (model_config.type.find(excluded) != std::string::npos) {
      return reject(fmt::format("model type '{}' is excluded", model_config.type));
    }
  }

  if (model_config.quant == nullptr) {
    return reject("not a quantized model");
  }
  const QuantConfig &quant = *model_config.quant;
  const bool fp8_blockwise_128 = quant.is_fp8_blockwise && quant.weight_block_size.size() == 2 &&
                                 quant.weight_block_size[0] == kHpcMoeBlockSize &&
                                 quant.weight_block_size[1] == kHpcMoeBlockSize;
  const bool fp8_per_tensor = !quant.is_fp8_blockwise && quant.method == QUANT_FP8_E4M3 &&
                              quant.is_checkpoint_fp8_serialized && quant.is_activation_scheme_static;
  if (!fp8_blockwise_128 && !fp8_per_tensor) {
    return reject("experts are not FP8 blockwise-128x128 nor per-tensor FP8");
  }
  if (quant.enable_moe_int4 || quant.expert_dtype == "fp4") {
    return reject("experts are re-quantized to int4/fp4");
  }

  const size_t hidden_size = static_cast<size_t>(model_config.hidden_units);
  const size_t moe_inter_size_per_rank =
      DivRoundUp(model_config.moe->moe_inter_size, std::max<size_t>(moe_tensor_para_size, 1));
  if (hidden_size % kHpcMoeBlockSize != 0 || moe_inter_size_per_rank % kHpcMoeBlockSize != 0) {
    return reject(fmt::format("hidden_size={} / moe_inter_size_per_rank={} are not both multiples of {}", hidden_size,
                              moe_inter_size_per_rank, kHpcMoeBlockSize));
  }

  KLLM_LOG_INFO << fmt::format(
      "moe_impl=auto: using the hpc-ops fused MoE ({} FP8, hidden_size={}, moe_inter_size_per_rank={}).",
      fp8_blockwise_128 ? "blockwise-128x128" : "per-tensor", hidden_size, moe_inter_size_per_rank);
  return true;
}

// Resolve whether attention should run on the hpc-ops backend. Mirrors ResolveUseHpcMoe: an
// explicit `flash_attn_impl: hpc` forces it on (operator's responsibility), any other explicit
// backend forces it off, and `auto` turns it on only when the model fits the hpc-ops attention
// envelope. hpc-ops attention is a standard GQA kernel family: SM90a, head_dim==128,
// GQA group (heads / kv-heads) in {4, 8}, non-MLA/DSA.
//
// Two classes of constraint, and the difference matters:
//   - HARD (`require`): the kernels cannot run in this configuration. These bind an explicit `hpc`
//     as well, because hpc-ops does not report an unsupported geometry — its dispatchers return
//     without launching anything and leave the output buffer untouched, so the symptom is wrong
//     output rather than a crash. Each one is verified in LLM_kernels' hpc_attention_test.cu.
//   - SOFT (`reject`): the model or runtime is a poor fit, or another backend was asked for. `auto`
//     declines; an explicit `hpc` is honoured, since that is the deployer's call to make.
bool ResolveUseHpcAttention(AttnBackendConfig::FlashAttnImplChoice choice, const BaseModelConfig &model_config,
                            const std::string &kv_cache_dtype_str, size_t block_token_num, int device_sm_version,
                            bool enable_blocked_multi_token_forwarding_kv, bool use_flashinfer_for_decode,
                            size_t mtp_step_num) {
  using Choice = AttnBackendConfig::FlashAttnImplChoice;
  if (choice != Choice::HPC && choice != Choice::AUTO) {
    return false;
  }

  auto reject = [](const std::string &why) {
    KLLM_LOG_INFO << "flash_attn_impl=auto: using the default attention path (" << why << ").";
    return false;
  };
  // Failing a hard requirement under an explicit `hpc` is a startup error: quietly ignoring the
  // requested backend, or running a kernel that writes nothing, are both worse than stopping here.
  auto require = [&](bool satisfied, const std::string &why) {
    if (satisfied) {
      return true;
    }
    KLLM_CHECK_WITH_INFO(choice != Choice::HPC, fmt::format("flash_attn_impl=hpc cannot be used: {}.", why));
    return reject(why);
  };

  // ---- hard requirements (apply to an explicit `hpc` too) ----
  // Every hpc path (prefill and decode) reads K/V through the paged block_table, and
  // PagedAttentionLayer only populates k_cache_ptr/v_cache_ptr/block_table when the flashattn KV
  // layout is on. Without it the kernel is handed null pointers and max_blocks_per_seq=0.
  if (!require(enable_blocked_multi_token_forwarding_kv,
               "setting.attn_backend.enable_blocked_multi_token_forwarding_kv is false (hpc-ops attention reads "
               "the paged KV cache through the block table)")) {
    return false;
  }
  // The paged kernels are instantiated for block_token_num 32 and 64 — for fp8_e4m3 as much as for
  // bf16 (the dispatch_block_size lambdas in hpc-ops' sm90/{static,dynamic}/smallm_*.cu and
  // warp_spec_with_kvcache_fp8_dim128.cu:204). Any other size, ksana's own default of 16 included,
  // reaches no kernel at all.
  if (!require(block_token_num == 32 || block_token_num == 64,
               fmt::format("the hpc-ops paged kernels are instantiated for setting.block_manager.block_token_num "
                           "32 or 64 only, got {}",
                           block_token_num))) {
    return false;
  }
  if (!require(kv_cache_dtype_str != "fp8_e5m2", "hpc-ops attention has no fp8_e5m2 kernel")) {
    return false;
  }
  // Decode q_seq_len is 1 + mtp_step_num, and the two decode kernels stop at different depths: the
  // fp8 dynamic kernel dispatches q_seq_len 1-4, the bf16 static one only 1-3 (its dispatch_mtp has
  // no fourth branch, yet still returns true). Beyond that no launch happens.
  const bool fp8_kv_cache = kv_cache_dtype_str == "fp8_e4m3";
  const size_t max_decode_q_seq_len = fp8_kv_cache ? 4 : 3;
  if (!require(mtp_step_num + 1 <= max_decode_q_seq_len,
               fmt::format("mtp_step_num={} gives decode q_seq_len={}, above the {} that the hpc-ops {} decode "
                           "kernel is instantiated for",
                           mtp_step_num, mtp_step_num + 1, max_decode_q_seq_len, fp8_kv_cache ? "fp8" : "bf16"))) {
    return false;
  }

  if (choice == Choice::HPC) {
    return true;
  }

  // ---- auto ----
  if (device_sm_version != 90) {
    return reject(fmt::format("hpc-ops attention is built for sm90a only, device is sm{}", device_sm_version));
  }
  // hpc decode is dispatched ahead of FlashInfer, so auto-selecting it would silently take decode
  // away from a deployment that asked for FlashInfer. Only an explicit `flash_attn_impl: hpc`
  // overrides that request.
  if (use_flashinfer_for_decode) {
    return reject("use_flashinfer_for_decode is set (FlashInfer was explicitly requested)");
  }
  if (model_config.mla != nullptr || model_config.dsa != nullptr) {
    return reject("model uses MLA/DSA attention (hpc-ops is GQA-only)");
  }
  if (model_config.size_per_head != 128) {
    return reject(fmt::format("head_dim={} is not 128", model_config.size_per_head));
  }
  const size_t kv_heads = model_config.num_key_value_heads;
  if (kv_heads == 0 || model_config.head_num % kv_heads != 0) {
    return reject(fmt::format("num_attention_heads={} is not a multiple of num_key_value_heads={}",
                              model_config.head_num, kv_heads));
  }
  const size_t group = model_config.head_num / kv_heads;
  if (group != 4 && group != 8) {
    return reject(fmt::format("GQA group={} is not in {{4, 8}}", group));
  }
  // Models with a bespoke attention path hpc-ops has not been validated against.
  for (const char *excluded : {"deepseek", "kimi", "glm"}) {
    if (model_config.type.find(excluded) != std::string::npos) {
      return reject(fmt::format("model type '{}' is excluded", model_config.type));
    }
  }
  KLLM_LOG_INFO << fmt::format(
      "flash_attn_impl=auto: using the hpc-ops attention (head_dim=128, GQA group={}, kv_cache={}).", group,
      kv_cache_dtype_str);
  return true;
}

ScheduleConfigParser::ScheduleConfigParser() { Reset(); }

void ScheduleConfigParser::Reset() {
  batch_scheduler_config_ = {};
  cache_manager_config_ = {};
  block_manager_config_ = {};
  pipeline_config_ = {};
  expert_parallel_config_ = {};
  connector_config_ = {};
  runtime_config_ = {};
}

void ScheduleConfigParser::ParseRuntimeConfig(YamlReader &yaml_reader, const BaseModelConfig &model_config) {
  // Read global setting.
  runtime_config_.parallel_basic_config.tensor_parallel_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.tensor_para_size", 0);
  runtime_config_.parallel_basic_config.attn_data_parallel_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.attn_data_para_size", 1);
  runtime_config_.parallel_basic_config.expert_world_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.expert_world_size", 1);
  runtime_config_.parallel_basic_config.expert_parallel_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.expert_para_size", 1);
  // Keep the added MoE checks SM120-only to preserve upstream behavior on other architectures.
#if defined(HAS_SM120) || defined(HAS_SM120A)
  KLLM_CHECK_WITH_INFO(runtime_config_.parallel_basic_config.expert_parallel_size > 0,
                       "expert_para_size must be positive");
  KLLM_CHECK_WITH_INFO(runtime_config_.parallel_basic_config.expert_world_size > 0,
                       "expert_world_size must be positive");
#endif
  runtime_config_.parallel_basic_config.attn_cp_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.context_parallel.attn_cp_size", 1);
#ifdef ENABLE_KUNLUN
  const auto &parallel_config = runtime_config_.parallel_basic_config;
  KLLM_CHECK_WITH_INFO(
      parallel_config.attn_data_parallel_size <= 1,
      fmt::format("Kunlun does not support attention DP: setting.global.attn_data_para_size={}, set these values to 1",
                  parallel_config.attn_data_parallel_size));
#endif
  runtime_config_.parallel_basic_config.deployment_mode =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.context_parallel.deployment_mode", 0);
  runtime_config_.parallel_basic_config.decode_grouping =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.context_parallel.decode_grouping", 0);
  runtime_config_.enable_full_shared_expert =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_full_shared_expert", false);
  // setting.moe: Decode MoE 优化开关组（默认全部关闭）
  {
    const std::string raw_yaml_fast =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.moe.decode_fast_moe", "off");
    int32_t parsed_max_tokens = 0;
    bool clamped = false;
    if (ParseDecodeFastMoeValue(raw_yaml_fast, parsed_max_tokens, &clamped)) {
      runtime_config_.decode_fast_moe_max_tokens = parsed_max_tokens;
      if (clamped) {
        KLLM_LOG_WARNING << fmt::format("setting.moe.decode_fast_moe='{}' exceeds max {} tokens, clamping to {}",
                                        raw_yaml_fast, kMaxDecodeFastMoeTokens,
                                        runtime_config_.decode_fast_moe_max_tokens);
      }
    } else {
      runtime_config_.decode_fast_moe_max_tokens = 0;
      KLLM_LOG_WARNING << fmt::format("Ignoring invalid setting.moe.decode_fast_moe='{}', falling back to 0 (off)",
                                      raw_yaml_fast);
    }

    int32_t env_max_tokens = runtime_config_.decode_fast_moe_max_tokens;
    bool env_clamped = false;
    const char *raw_env_fast = std::getenv("KSANA_HUMMING_DECODE_MAX_M");
    if (ParseDecodeFastMoeEnv(env_max_tokens, &env_clamped)) {
      runtime_config_.decode_fast_moe_max_tokens = env_max_tokens;
      if (env_clamped) {
        KLLM_LOG_WARNING << fmt::format("KSANA_HUMMING_DECODE_MAX_M='{}' exceeds max {} tokens, clamping to {}",
                                        raw_env_fast, kMaxDecodeFastMoeTokens,
                                        runtime_config_.decode_fast_moe_max_tokens);
      }
      KLLM_LOG_INFO << fmt::format("KSANA_HUMMING_DECODE_MAX_M={} overrides decode_fast_moe_max_tokens -> {}",
                                   raw_env_fast, runtime_config_.decode_fast_moe_max_tokens);
    } else if (raw_env_fast != nullptr && raw_env_fast[0] != '\0') {
      KLLM_LOG_WARNING << fmt::format(
          "Ignoring invalid KSANA_HUMMING_DECODE_MAX_M='{}', keeping decode_fast_moe_max_tokens={}", raw_env_fast,
          runtime_config_.decode_fast_moe_max_tokens);
    }
  }
  runtime_config_.enable_decode_shared_expert_absorption = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.moe.enable_decode_shared_expert_absorption", false);
  {
    bool env_enabled = runtime_config_.enable_decode_shared_expert_absorption;
    const char *raw_env = std::getenv("KSANA_ENABLE_DECODE_SHARED_ABSORPTION");
    if (ParseDecodeSharedExpertAbsorptionEnv(env_enabled)) {
      runtime_config_.enable_decode_shared_expert_absorption = env_enabled;
      KLLM_LOG_INFO << fmt::format(
          "KSANA_ENABLE_DECODE_SHARED_ABSORPTION={} overrides enable_decode_shared_expert_absorption -> {}", raw_env,
          runtime_config_.enable_decode_shared_expert_absorption);
    } else if (raw_env != nullptr && raw_env[0] != '\0') {
      KLLM_LOG_WARNING << fmt::format(
          "Ignoring invalid KSANA_ENABLE_DECODE_SHARED_ABSORPTION='{}', "
          "keeping enable_decode_shared_expert_absorption={}",
          raw_env, runtime_config_.enable_decode_shared_expert_absorption);
    }
  }
  runtime_config_.enable_decode_moe_residual_fusion =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.moe.enable_decode_moe_residual_fusion", false);
  {
    bool env_enabled = runtime_config_.enable_decode_moe_residual_fusion;
    const char *raw_env = std::getenv("KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION");
    if (ParseDecodeMoeResidualFusionEnv(env_enabled)) {
      runtime_config_.enable_decode_moe_residual_fusion = env_enabled;
      KLLM_LOG_INFO << fmt::format(
          "KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION={} overrides enable_decode_moe_residual_fusion -> {}", raw_env,
          runtime_config_.enable_decode_moe_residual_fusion);
    } else if (raw_env != nullptr && raw_env[0] != '\0') {
      KLLM_LOG_WARNING << fmt::format(
          "Ignoring invalid KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION='{}', "
          "keeping enable_decode_moe_residual_fusion={}",
          raw_env, runtime_config_.enable_decode_moe_residual_fusion);
    }
  }
  {
    bool absorb_blocked = false;
    bool residual_blocked = false;
    (void)ResolveDecodeSharedExpertAbsorption(runtime_config_, &absorb_blocked);
    (void)ResolveDecodeMoeResidualFusion(runtime_config_, &residual_blocked);
    if (absorb_blocked) {
      KLLM_LOG_WARNING << "setting.moe.enable_decode_shared_expert_absorption is requested, "
                          "but stays inactive because decode_fast_moe=off (KSANA_HUMMING_DECODE_MAX_M=0)";
    }
    if (residual_blocked) {
      KLLM_LOG_WARNING << "setting.moe.enable_decode_moe_residual_fusion is requested, "
                          "but stays inactive because decode_fast_moe=off (KSANA_HUMMING_DECODE_MAX_M=0)";
    }
  }
  runtime_config_.enable_fast_xbfp16_attn =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_fast_xbfp16_attn", true);
  runtime_config_.enable_cuda_graph =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_cuda_graph", false);
  runtime_config_.enable_small_n_bf16_gemm =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_small_n_bf16_gemm", false);
  // Kunlun gpt_moe INT8 (W8A8) experts. Registered as a yaml field (setting.global.enable_moe_int8)
  // rather than an environment variable, so it stays discoverable and is applied consistently to both
  // the load-time expert quantization and the forward path.
  runtime_config_.enable_moe_int8 =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_moe_int8", false);
  // KUNLUN: single mixed forward vs split kContext->kDecode sub-forwards (default on).
  runtime_config_.enable_kunlun_mixed_forward =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_kunlun_mixed_forward", true);
#ifdef ENABLE_KUNLUN
  // Cuda graph capture is only supported on the split kContext->kDecode forward layout; the mixed
  // single-forward path is incompatible with it. The switch is only consumed on KUNLUN builds, so
  // the check is guarded to avoid aborting CUDA/ACL deployments where the field is a default no-op.
  KLLM_CHECK_WITH_INFO(!(runtime_config_.enable_cuda_graph && runtime_config_.enable_kunlun_mixed_forward),
                       "setting.global.enable_cuda_graph and setting.global.enable_kunlun_mixed_forward cannot "
                       "be enabled at the same time; set enable_kunlun_mixed_forward to false when using cuda graph");
#endif
  // Kunlun Qwen3.5 GDN INT8 (W8A8) 投影。与 enable_moe_int8 同形：yaml 字段，默认关。
  runtime_config_.enable_gdn_int8 =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_gdn_int8", false);
  // Kunlun 稠密 MLP INT8 (W8A8)：gate_up_proj / down_proj 的载入期量化。同上，默认关。
  runtime_config_.enable_mlp_int8 =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_mlp_int8", false);
  // Kunlun lm_head INT8 (W8A8)：单独一个开关（它是三个里精度风险最高的）。同上，默认关。
  runtime_config_.enable_lm_head_int8 =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.enable_lm_head_int8", false);
  ParseKunlunFastBfp16Fc(yaml_reader);
  YAML::Node cuda_graph_bs_node = yaml_reader.GetSequence(yaml_reader.GetRootNode(), "setting.global.cuda_graph_bs");
  if (cuda_graph_bs_node.IsSequence()) {
    for (const auto &item : cuda_graph_bs_node) {
      runtime_config_.cuda_graph_bs.push_back(item.as<int>());
    }
  }

  // DeepSeek-V4.1 only: decoder SWA bounded replay. Registered as a yaml field
  // (not an environment variable) so the optimization stays discoverable and can be
  // turned off per deployment.
  runtime_config_.enable_decoder_swa_bounded_replay = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_decoder_swa_bounded_replay", false);
  if (runtime_config_.enable_decoder_swa_bounded_replay) {
    // The late-layer tail consumes the compressed KV / index state produced by the
    // KV source layers, which only DeepSeek-V4.1 has.
    KLLM_CHECK_WITH_INFO(dynamic_cast<const DeepSeekV41Config *>(&model_config) != nullptr,
                         "enable_decoder_swa_bounded_replay is only supported by deepseek_v41 models");
    // A prefill CUDA graph replays a fixed full-sequence shape, while the tail computes
    // a per-request sliding-window slice, so the two are incompatible.
    KLLM_CHECK_WITH_INFO(!runtime_config_.enable_cuda_graph,
                         "enable_decoder_swa_bounded_replay cannot be combined with enable_cuda_graph");
    // PCP itself is supported: the late layers drop out of the CP path and every rank runs the whole
    // tail redundantly (DeepSeekV41DecoderLayer::Forward). Add-card decode DP grouping is not, and
    // the reason is specific: with EP the FFN slices the trunk at
    // attn_dp_group_offsets_[group] (DeepSeekV41DecoderLayer::Forward's ep_dp_memcpy_active block),
    // and those offsets are accumulated from the FULL per-group row counts. Inside the tail the trunk
    // holds only the tail rows, so a nonzero group offset indexes past them. With a single routing
    // group (the non-add-card case) the offset is always 0 and the slice is the whole trunk, which is
    // exactly right.
    // Unified backend x CP x replay capability matrix (checked alongside MTP x CP in ParseBatchSchedulerConfig).
    enum class ConfigBackend { kCuda, kKunlun, kOther };
    struct CpReplayCapabilities {
      bool bounded_replay;
      bool bounded_replay_adp;
      bool bounded_replay_cp;
      bool bounded_replay_add_card_grouping;
    };
#if defined(ENABLE_CUDA)
    constexpr ConfigBackend kBackend = ConfigBackend::kCuda;
#elif defined(ENABLE_KUNLUN)
    constexpr ConfigBackend kBackend = ConfigBackend::kKunlun;
#else
    constexpr ConfigBackend kBackend = ConfigBackend::kOther;
#endif
    constexpr auto GetCpReplayCapabilities = [](ConfigBackend backend) -> CpReplayCapabilities {
      switch (backend) {
        case ConfigBackend::kCuda:
          return {/*bounded_replay=*/true, /*bounded_replay_adp=*/true, /*bounded_replay_cp=*/true,
                  /*bounded_replay_add_card_grouping=*/false};
        case ConfigBackend::kKunlun:
          return {/*bounded_replay=*/true, /*bounded_replay_adp=*/false, /*bounded_replay_cp=*/true,
                  /*bounded_replay_add_card_grouping=*/false};
        case ConfigBackend::kOther:
          return {/*bounded_replay=*/false, /*bounded_replay_adp=*/false, /*bounded_replay_cp=*/false,
                  /*bounded_replay_add_card_grouping=*/false};
      }
      return {};
    };
    const CpReplayCapabilities caps = GetCpReplayCapabilities(kBackend);
    KLLM_CHECK_WITH_INFO(caps.bounded_replay, "enable_decoder_swa_bounded_replay requires CUDA or Kunlun");
    KLLM_CHECK_WITH_INFO(
        caps.bounded_replay_adp || runtime_config_.parallel_basic_config.attn_data_parallel_size <= 1,
        fmt::format("enable_decoder_swa_bounded_replay with attn_data_para_size {} > 1 is only supported on CUDA",
                    runtime_config_.parallel_basic_config.attn_data_parallel_size));
    KLLM_CHECK_WITH_INFO(
        caps.bounded_replay_cp || runtime_config_.parallel_basic_config.attn_cp_size <= 1,
        fmt::format("enable_decoder_swa_bounded_replay with attn_cp_size {} > 1 is not supported on this backend",
                    runtime_config_.parallel_basic_config.attn_cp_size));
    KLLM_CHECK_WITH_INFO(
        caps.bounded_replay_add_card_grouping || !runtime_config_.parallel_basic_config.IsAddCardDpGrouping(),
        "enable_decoder_swa_bounded_replay does not support decode_grouping=1 (add-card decode DP grouping); "
        "the tail row space and the DP group offsets disagree");
  }

  if (runtime_config_.parallel_basic_config.tensor_parallel_size == 0) {
    int device_size = -1;
    GetDeviceCount(&device_size);
    runtime_config_.parallel_basic_config.tensor_parallel_size = static_cast<size_t>(device_size);
  }

#if defined(HAS_SM120) || defined(HAS_SM120A)
  ResolveMoeTensorParallelSize(runtime_config_.parallel_basic_config.tensor_parallel_size,
                               runtime_config_.parallel_basic_config.expert_parallel_size);
#endif

  ParseEplbEnvConfig();
  ParseExpertLoadMonitorConfig(yaml_reader);

  // Parsing w4afp8_moe_backend from env
  const char *w4afp8_moe_backend = std::getenv("W4AFP8_MOE_BACKEND");
  if (w4afp8_moe_backend) {
    std::string backend_str(w4afp8_moe_backend);
    if (backend_str == "0" || backend_str == "default") {
      runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::Default;
    } else if (backend_str == "1" || backend_str == "group_triton") {
      runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::GroupTriton;
    } else if (backend_str == "2" || backend_str == "tensor_triton") {
      runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::TensorTriton;
    } else {
      runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::Default;
      KLLM_LOG_WARNING << fmt::format("Unknown W4AFP8_MOE_BACKEND value: {}, and set to Default", backend_str);
    }
  } else {
    // 添加默认值
    runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::Default;
    if (model_config.quant != nullptr && model_config.quant->expert_dtype == "fp4") {
      runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::GroupTriton;
      KLLM_LOG_INFO << "Detected FP4 expert model, setting W4AFP8_MOE_BACKEND == GroupTriton";
    } else if (model_config.quant != nullptr && model_config.quant->method == QUANT_GPTQ) {
      // 主量化类型是GPTQ说明是纯int4模型
      runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::Default;
      KLLM_LOG_INFO << "Detected pure int4 model, setting W4AFP8_MOE_BACKEND == Default";
    } else if (!model_config.sub_quant_configs.empty() &&
               (model_config.sub_quant_configs[0].method == QUANT_GPTQ ||
                model_config.sub_quant_configs[0].method == QUANT_W4A8_AWQ)) {
      // 混合量化类型
      if (model_config.sub_quant_configs[0].input_scale) {
        // 有input scale说明是w4af8模型
        runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::Default;
        KLLM_LOG_INFO << "Detected w4afp8 model, setting W4AFP8_MOE_BACKEND == Default";
      } else {
        // 没有input scale说明是moe-int4模型 (GPTQ or compressed-tensors)
        runtime_config_.w4afp8_moe_backend = W4AFP8_MOE_BACKEND::GroupTriton;
        KLLM_LOG_INFO << "Detected moe-int4 model, setting W4AFP8_MOE_BACKEND == GroupTriton";
      }
    }
  }

  // Resolve before weights, layer creation and workspace planning consume the backend.
  int fp4_sm = 0;
#ifdef ENABLE_CUDA
  fp4_sm = GetCurrentDeviceSmVersion();
#endif
  const auto fp4_selection = ResolveFp4MoeBackend(std::getenv("FP4_MOE_BACKEND"), fp4_sm);
  runtime_config_.fp4_moe_backend = fp4_selection.backend;
  if (fp4_selection.legacy_alias) {
    KLLM_LOG_WARNING << "FP4_MOE_BACKEND compatibility alias humming_w4a4 resolves to humming_group_w4a4";
  }
  KLLM_LOG_INFO << fmt::format("FP4_MOE_BACKEND sm={} backend={} source={} (enum={})", fp4_sm, fp4_selection.name,
                               fp4_selection.source, static_cast<int>(fp4_selection.backend));

  // Parsing MoE overlap config.
  // 环境变量使用TODO(xingjinglu): 后续优化项配置迁移至yaml
  bool dispatch_overlap = GetEnvAsPositiveInt("SHARED_EXPERT_DISPATCH_OVERLAP", 0) != 0;
  runtime_config_.enable_shared_expert_moe_dispatch_overlap = dispatch_overlap;

#ifdef ENABLE_KUNLUN
  // Always enable shared expert multi-stream parallel mode on Kunlun.
  runtime_config_.enable_shared_expert_moe_overlap = true;
#else
  bool shared_expert_parallel = GetEnvAsPositiveInt("SHARED_EXPERT_PARALLEL", 0) != 0;
  runtime_config_.enable_shared_expert_moe_overlap = shared_expert_parallel;
#endif

  const size_t tensor_parallel_size = runtime_config_.parallel_basic_config.tensor_parallel_size;
  const size_t attn_data_parallel_size = runtime_config_.parallel_basic_config.attn_data_parallel_size;
  KLLM_CHECK_WITH_INFO(
      tensor_parallel_size > 0 && attn_data_parallel_size > 0,
      fmt::format("Tensor Para Size {}, Data Para Size {} should > 0", tensor_parallel_size, attn_data_parallel_size));
  KLLM_CHECK_WITH_INFO(
      attn_data_parallel_size == 1 || attn_data_parallel_size % 2 == 0,
      fmt::format("Attention Data Para Size(attn_data_para_size) {} should be 1 or a positive even number",
                  attn_data_parallel_size));
  KLLM_CHECK_WITH_INFO(
      tensor_parallel_size >= attn_data_parallel_size,
      fmt::format("Tensor Para Size(tensor_para_size) {} should >= Attention Data Para Size(attn_data_para_size) {}",
                  tensor_parallel_size, attn_data_parallel_size));
  KLLM_CHECK_WITH_INFO(
      tensor_parallel_size % attn_data_parallel_size == 0,
      fmt::format("Tensor Para Size(tensor_para_size) {} % Attention Data Para Size(attn_data_para_size) {} != 0",
                  tensor_parallel_size, attn_data_parallel_size));

#if (defined(ENABLE_ACL) || defined(ENABLE_TOPS))
  if (attn_data_parallel_size > 1) {
    KLLM_THROW(
        fmt::format("Huawei Ascend does not support data parallelism, please set attn_data_parallel_size to 1."));
  }
#endif

  int device_num;
  GetDeviceCount(&device_num);
  KLLM_CHECK_WITH_INFO(device_num >= static_cast<int>(runtime_config_.parallel_basic_config.tensor_parallel_size),
                       fmt::format("{} tensor_parallel_size should not bigger than devices num: {}",
                                   runtime_config_.parallel_basic_config.tensor_parallel_size, device_num));

  // Get each atten data parallel group size.
  // NOTE(karlluo): for tp + attn_dp, all gpus consist tensor parallel group, attn_data_parallel_size is the number of
  // attn dp groups and conduct tp in each dp groups. For example, if tp = 4, then gpus = 4 and attn_dp = 2, then each
  // attn dp group size is 2.
  runtime_config_.parallel_basic_config.attn_tensor_parallel_size =
      runtime_config_.parallel_basic_config.tensor_parallel_size /
      runtime_config_.parallel_basic_config.attn_data_parallel_size;

  // Context parallel (CP) validation. Under CP the attention tensor-parallel size is
  // tensor_parallel_size / attn_cp_size (see CP design §03 decision 1). This runs before
  // GlobalContext exists, so the width is recomputed here; at runtime take it from
  // GlobalContext::GetAttentionTensorParallelSizeForCp() instead of re-deriving it.
  const size_t attn_cp_size = runtime_config_.parallel_basic_config.attn_cp_size;
  if (attn_cp_size == 0) {
    KLLM_THROW(fmt::format("attn_cp_size {} should > 0", attn_cp_size));
  }
  if (attn_cp_size > 1) {
    // CP+DP is not supported yet: attn_tensor_parallel_size is derived as tp/dp while the CP
    // group topology derives it as tp/cp, so the two disagree once both are > 1. Reject the
    // combination up front instead of building an ambiguous rank topology.
    KLLM_CHECK_WITH_INFO(
        runtime_config_.parallel_basic_config.attn_data_parallel_size == 1,
        fmt::format("attn_data_parallel_size {} is not supported together with attn_cp_size {} yet "
                    "(attn_tp_size semantics under CP+DP is undefined); please set attn_data_para_size to 1",
                    runtime_config_.parallel_basic_config.attn_data_parallel_size, attn_cp_size));
    const size_t tp_size = runtime_config_.parallel_basic_config.tensor_parallel_size;
    KLLM_CHECK_WITH_INFO(
        tp_size % attn_cp_size == 0,
        fmt::format("tensor_parallel_size {} must be divisible by attn_cp_size {}", tp_size, attn_cp_size));
    // decode_grouping == 1 only makes sense with CP: without it the routing groups collapse to a
    // single full batch and the flag is silently ignored.
    KLLM_CHECK_WITH_INFO(!(runtime_config_.parallel_basic_config.decode_grouping == 1 && attn_cp_size <= 1),
                         "decode_grouping=1 requires attn_cp_size > 1");
    // deployment_mode == 0 (squeeze) is a single model whose CP groups are sequence-split, not
    // independent replicas, so decode DP grouping (X-1) is impossible -- only add_card supports it.
    KLLM_CHECK_WITH_INFO(
        !(runtime_config_.parallel_basic_config.deployment_mode == 0 &&
          runtime_config_.parallel_basic_config.decode_grouping == 1),
        "decode_grouping=1 requires deployment_mode=1 (add_card); squeeze cannot do decode DP grouping");
    // deployment_mode == 1 (add_card) needs node-wide pure EP: routed experts must stay globally
    // EP-partitioned (expert_para_size == tensor_para_size), else moe_tensor_para_size splits routed
    // experts across CP groups and the humming GEMM goes out of bounds.
    KLLM_CHECK_WITH_INFO(
        !(runtime_config_.parallel_basic_config.deployment_mode == 1 &&
          runtime_config_.parallel_basic_config.expert_parallel_size !=
              runtime_config_.parallel_basic_config.tensor_parallel_size),
        fmt::format("deployment_mode=1 (add_card) requires expert_para_size == tensor_para_size (got {} != {}); "
                    "routed experts must stay node-wide pure EP",
                    runtime_config_.parallel_basic_config.expert_parallel_size,
                    runtime_config_.parallel_basic_config.tensor_parallel_size));
    // enable_full_shared_expert + add-card is unverified: TokenParallelAllGather's collective scope
    // (node-wide vs CP-scoped) was not confirmed for the add-card topology before shipping. Refuse the
    // combination until it is verified and effective_tp is corrected accordingly.
    KLLM_CHECK_WITH_INFO(
        !(runtime_config_.enable_full_shared_expert && runtime_config_.parallel_basic_config.deployment_mode == 1),
        "enable_full_shared_expert with deployment_mode=1 (add_card) is not yet verified");
    KLLM_CHECK_WITH_INFO(
        device_num >= static_cast<int>(attn_cp_size),
        fmt::format("attn_cp_size {} should not be bigger than devices num {}", attn_cp_size, device_num));
  }

  // NOTE(karlluo): When using PP parallelism (pipeline parallelism), the communication mode is selected, with the
  // default value being "default". The "default" mode is the send-receive mode. When node0 completes the inference of
  // the previous task, device0 on node0 sends data to device0 on node1, and device1 on node0 sends data to device1 on
  // node1. The "scatter" mode is the scatter mode. When node0 completes the inference of the previous task, device0 on
  // node0 sends data to device0, device1, device2, etc., on node1.
  const std::string &pp_comm_type_str = yaml_reader.GetScalar<std::string>(
      yaml_reader.GetRootNode(), "setting.global.pipeline_para_comm_type", "default");
  if (pp_comm_type_str == "scatter") {
    pipeline_config_.pipeline_para_comm_type = DistributedCommunicationType::SCATTER;
  }

  // Environment-driven runtime toggles.
  if (std::getenv("ENABLE_O_PROJ_OUT_OF_DP") != nullptr) {
    KLLM_CHECK_WITH_INFO(runtime_config_.parallel_basic_config.attn_tensor_parallel_size == 1,
                         "ENABLE_O_PROJ_OUT_OF_DP only support attn_tensor_parallel_size=1");
    runtime_config_.enable_o_proj_out_of_dp = true;
  }

  if (std::getenv("FORCE_NON_CONTIGUOUS_SWA") != nullptr && strcmp(std::getenv("FORCE_NON_CONTIGUOUS_SWA"), "1") == 0) {
    runtime_config_.force_non_contiguous_swa_mode = true;
    KLLM_LOG_WARNING << "FORCE_NON_CONTIGUOUS_SWA=1: all flash batches will use the SWA cache buffer path.";
  }
}

Status ScheduleConfigParser::ParseBatchSchedulerConfig(YamlReader &yaml_reader, const BaseModelConfig &model_config) {
  // Read batch scheduler config.
  int scheduler_type_int =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.batch_scheduler.scheduler_type", 0);
  if (scheduler_type_int != static_cast<int>(SchedulerType::DEFAULT) &&
      scheduler_type_int != static_cast<int>(SchedulerType::EVENT_DRIVEN)) {
    KLLM_LOG_ERROR << "Unknown scheduler_type: " << scheduler_type_int << ", fallback to DEFAULT.";
    scheduler_type_int = static_cast<int>(SchedulerType::DEFAULT);
  }
  batch_scheduler_config_.scheduler_type = static_cast<SchedulerType>(scheduler_type_int);
  batch_scheduler_config_.schedule_strategy = static_cast<ScheduleStrategy>(
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.batch_scheduler.schedule_strategy", 0));
  batch_scheduler_config_.pp_multibatch_wb_strategy.enable = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.pp_multibatch_wb_strategy.enable", false);
  batch_scheduler_config_.pp_multibatch_wb_strategy.prefill_hold_iters = yaml_reader.GetScalar<int>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.pp_multibatch_wb_strategy.prefill_hold_iters", 30);
  const YAML::Node batch_scheduler_node = yaml_reader.GetMap(yaml_reader.GetRootNode(), "setting.batch_scheduler");
  // yaml-cpp's const operator[] creates an InvalidNode for a missing key.
  YAML::Node max_pp_batch_num_node;
  if (batch_scheduler_node.IsMap()) {
    for (const auto &kv : batch_scheduler_node) {
      if (kv.first.IsScalar() && kv.first.as<std::string>() == "max_pp_batch_num") {
        max_pp_batch_num_node = kv.second;
        break;
      }
    }
  }
  batch_scheduler_config_.max_pp_batch_num_explicitly_set =
      max_pp_batch_num_node.IsDefined() && max_pp_batch_num_node.IsScalar();
  if (batch_scheduler_config_.max_pp_batch_num_explicitly_set) {
    batch_scheduler_config_.max_pp_batch_num = max_pp_batch_num_node.as<size_t>();
  } else {
    batch_scheduler_config_.max_pp_batch_num = 1;
  }
  KLLM_CHECK_WITH_INFO(batch_scheduler_config_.max_pp_batch_num > 0, "max_pp_batch_num should be bigger than 0");
  batch_scheduler_config_.waiting_timeout_in_ms =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.waiting_timeout_in_ms", 600000);
  batch_scheduler_config_.max_waiting_queue_len =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.max_waiting_queue_len", 1200);
  batch_scheduler_config_.max_token_len =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.max_token_len", 0);
  batch_scheduler_config_.max_step_token_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.max_step_tokens", 4096);
  batch_scheduler_config_.max_chunked_kv_tokens =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.max_chunked_kv_tokens", 0);
  batch_scheduler_config_.max_batch_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.max_batch_size", 128);
  KLLM_CHECK_WITH_INFO(
      batch_scheduler_config_.prefill_decode_interval_min_bs <= batch_scheduler_config_.max_batch_size,
      fmt::format("setting.batch_scheduler.prefill_decode_interval_min_bs({}) should not exceed max_batch_size({})",
                  batch_scheduler_config_.prefill_decode_interval_min_bs, batch_scheduler_config_.max_batch_size));
  if (batch_scheduler_config_.prefill_decode_interval == 0 &&
      batch_scheduler_config_.prefill_decode_interval_min_bs > 0) {
    KLLM_LOG_WARNING << "setting.batch_scheduler.prefill_decode_interval_min_bs is ignored because "
                        "setting.batch_scheduler.prefill_decode_interval is 0";
  }
  batch_scheduler_config_.max_pretransfer_batch_size = yaml_reader.GetScalar<size_t>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.max_pretransfer_batch_size", 64);
  batch_scheduler_config_.transfer_layer_chunk_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.transfer_layer_chunk_size", 1);
  batch_scheduler_config_.launch_block_threshold =
      yaml_reader.GetScalar<float>(yaml_reader.GetRootNode(), "setting.batch_scheduler.launch_block_threshold", 2.0);
  batch_scheduler_config_.split_fuse_token_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.split_fuse_token_num", 0);
  batch_scheduler_config_.prefill_decode_interval =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.prefill_decode_interval", 0);
  batch_scheduler_config_.prefill_decode_interval_min_bs = yaml_reader.GetScalar<size_t>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.prefill_decode_interval_min_bs", 0);
  if (batch_scheduler_config_.prefill_decode_interval != 0 &&
      batch_scheduler_config_.scheduler_type != SchedulerType::EVENT_DRIVEN) {
    KLLM_LOG_ERROR << "setting.batch_scheduler.prefill_decode_interval requires "
                      "setting.batch_scheduler.scheduler_type=1 (EVENT_DRIVEN), disabled: "
                      "prefill_decode_interval and prefill_decode_interval_min_bs reset to 0.";
    batch_scheduler_config_.prefill_decode_interval = 0;
    batch_scheduler_config_.prefill_decode_interval_min_bs = 0;
  }
  batch_scheduler_config_.mtp_step_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.mtp_step_num", 0);
  batch_scheduler_config_.enable_speculative_decoding = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_speculative_decoding", false);
  batch_scheduler_config_.speculative_method =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.batch_scheduler.speculative_method", "");
  KLLM_CHECK_WITH_INFO(
      !(batch_scheduler_config_.mtp_step_num > 0 && model_config.num_nextn_predict_layers > 0 &&
        batch_scheduler_config_.enable_speculative_decoding && !batch_scheduler_config_.speculative_method.empty()),
      fmt::format("mtp_step_num={} cannot be combined with speculative_method='{}'",
                  batch_scheduler_config_.mtp_step_num, batch_scheduler_config_.speculative_method));

  if (batch_scheduler_config_.enable_speculative_decoding) {
    if (batch_scheduler_config_.speculative_method.empty()) {
      // MTP registers its decoder via post-init setup and does not rely on speculative_method.
      // When mtp_step_num is configured, leave speculative_method empty — this avoids
      // conflicting Trie/MTP decoders inside CompositeSpeculativeDecoder.
      if (batch_scheduler_config_.mtp_step_num > 0) {
        batch_scheduler_config_.enable_speculative_decoding = false;
      } else {
        batch_scheduler_config_.speculative_method = "trie";
      }
    } else if (!SpeculativeRegistry::Get().HasDecoderMethod(batch_scheduler_config_.speculative_method)) {
      KLLM_LOG_WARNING << fmt::format("Unknown speculative_method: {}, disable speculative decoding.",
                                      batch_scheduler_config_.speculative_method);
      batch_scheduler_config_.enable_speculative_decoding = false;
      batch_scheduler_config_.speculative_method.clear();
    }
  } else if (!batch_scheduler_config_.speculative_method.empty()) {
    KLLM_LOG_WARNING << fmt::format("Speculative decoding is disabled, ignore speculative_method: {}",
                                    batch_scheduler_config_.speculative_method);
    batch_scheduler_config_.speculative_method.clear();
  }
  batch_scheduler_config_.ptp_step_num = model_config.ptp_step_num;
  batch_scheduler_config_.ptp_token_id = model_config.ptp_token_id;

  // Parse generic speculative config key-value pairs for method-specific parameters.
  {
    auto spec_cfg = yaml_reader.GetMap(yaml_reader.GetRootNode(), "setting.batch_scheduler.speculative_config");
    for (auto it = spec_cfg.begin(); it != spec_cfg.end(); ++it) {
      const std::string &key = it->first.as<std::string>();
      const std::string &value = it->second.as<std::string>();
      batch_scheduler_config_.speculative_config[key] = value;
    }
  }

  if (batch_scheduler_config_.enable_speculative_decoding && batch_scheduler_config_.speculative_method == "dflash2") {
    auto dflash_config = std::make_shared<DFlashConfig>();
    STATUS_CHECK_RETURN(ParseDFlashConfig(batch_scheduler_config_.speculative_config, dflash_config.get()));
    batch_scheduler_config_.dflash_config = std::move(dflash_config);
    KLLM_LOG_INFO << fmt::format(
        "DFlash2 config: model_dir={}, block_size={}, draft_tokens={}, layers={}, selector_top_k={}",
        batch_scheduler_config_.dflash_config->model_dir, batch_scheduler_config_.dflash_config->block_size,
        batch_scheduler_config_.dflash_config->DraftTokenNum(),
        batch_scheduler_config_.dflash_config->num_hidden_layers,
        batch_scheduler_config_.dflash_config->selector_top_k);
  }

  if (batch_scheduler_config_.mtp_step_num > 0 && batch_scheduler_config_.ptp_step_num > 0) {
    batch_scheduler_config_.ptp_step_num = 0;
    KLLM_LOG_WARNING << "MTP and PTP cannot be enabled simultaneously, ptp_step_num will be set to 0.";
  }
  if (batch_scheduler_config_.enable_speculative_decoding && batch_scheduler_config_.ptp_step_num > 0) {
    batch_scheduler_config_.ptp_step_num = 0;
    KLLM_LOG_WARNING << "Speculative decoding and PTP cannot be enabled simultaneously, ptp_step_num will be set to 0.";
  }

  if (model_config.num_nextn_predict_layers == 0 && batch_scheduler_config_.mtp_step_num != 0) {
    batch_scheduler_config_.mtp_step_num = 0;
    KLLM_LOG_WARNING << "There is no MTP layer in the model, mtp_step_num will be set to 0.";
  }
  // EAGLE3 owns an external draft checkpoint instead of target-model NextN layers, so parse and validate its
  // step count independently before the registry computes the shared speculative resource budget.
  batch_scheduler_config_.eagle3_step_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.eagle3_step_num", 0);
  if (!HasEagle3Draft(model_config.eagle3) && batch_scheduler_config_.eagle3_step_num != 0) {
    batch_scheduler_config_.eagle3_step_num = 0;
    KLLM_LOG_WARNING << "There is no EAGLE3 draft model in the checkpoint, eagle3_step_num will be set to 0.";
  }
  if (batch_scheduler_config_.eagle3_step_num > 0) {
    const bool has_dspark = model_config.dspark != nullptr && model_config.dspark->dspark_block_size > 0;
    KLLM_CHECK_WITH_INFO(batch_scheduler_config_.mtp_step_num == 0 && !has_dspark &&
                             batch_scheduler_config_.ptp_step_num == 0 &&
                             !batch_scheduler_config_.enable_speculative_decoding,
                         "EAGLE3 cannot be combined with MTP, DSpark, PTP, or CPU speculative decoding.");
  }

  batch_scheduler_config_.dspark_block_size =
      model_config.dspark != nullptr ? model_config.dspark->dspark_block_size : 0;
  batch_scheduler_config_.enable_adaptive_mtp =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_adaptive_mtp", false);
  if (batch_scheduler_config_.enable_adaptive_mtp &&
      (batch_scheduler_config_.dspark_block_size == 0 || batch_scheduler_config_.mtp_step_num == 0)) {
    batch_scheduler_config_.enable_adaptive_mtp = false;
    KLLM_LOG_WARNING << "DSpark is disabled, enable_adaptive_mtp will be set to false.";
  }

  if (runtime_config_.parallel_basic_config.attn_cp_size > 1) {
    KLLM_CHECK_WITH_INFO(
        batch_scheduler_config_.eagle3_step_num == 0,
        fmt::format("eagle3_step_num={} with attn_cp_size={} > 1 is not supported yet; "
                    "set setting.batch_scheduler.eagle3_step_num=0 or setting.context_parallel.attn_cp_size=1.",
                    batch_scheduler_config_.eagle3_step_num, runtime_config_.parallel_basic_config.attn_cp_size));
  }
  if (runtime_config_.parallel_basic_config.attn_cp_size > 1 && batch_scheduler_config_.mtp_step_num > 0) {
    // DSpark / MTP under PCP is verified for squeeze CP without decode grouping
    // (deployment_mode=0, decode_grouping=0, attn_data_parallel_size=1; works with or without
    // enable_decoder_swa_bounded_replay on CUDA and Kunlun). Reject add_card / decode_grouping
    // upfront instead of hitting out-of-bounds KV injection at runtime.
    KLLM_CHECK_WITH_INFO(
        runtime_config_.parallel_basic_config.decode_grouping == 0,
        fmt::format("mtp_step_num={} with attn_cp_size={} > 1 does not support decode_grouping=1; "
                    "set setting.batch_scheduler.mtp_step_num=0 or setting.context_parallel.decode_grouping=0.",
                    batch_scheduler_config_.mtp_step_num, runtime_config_.parallel_basic_config.attn_cp_size));
    KLLM_CHECK_WITH_INFO(
        runtime_config_.parallel_basic_config.deployment_mode == 0,
        fmt::format("mtp_step_num={} with attn_cp_size={} > 1 only supports deployment_mode=0 (squeeze); "
                    "deployment_mode={} (add_card) is not supported with MTP/DSpark yet. "
                    "Set setting.batch_scheduler.mtp_step_num=0 or setting.context_parallel.deployment_mode=0.",
                    batch_scheduler_config_.mtp_step_num, runtime_config_.parallel_basic_config.attn_cp_size,
                    runtime_config_.parallel_basic_config.deployment_mode));
    // Adaptive MTP (dynamic DSpark: a per-request confidence score picks the draft length) is verified
    // with squeeze PCP as well, so it is admitted here via the same two conditions above. The
    // confidence matrix is per decode request -- decode rows are replicated on every CP rank and the
    // D2H copy rides the primary compute stream -- so CP does not add any indexing of its own.
  }

  KLLM_LOG_INFO << "mtp_step_num: " << batch_scheduler_config_.mtp_step_num
                << ", eagle3_step_num: " << batch_scheduler_config_.eagle3_step_num
                << ", model MTP layer: " << model_config.num_nextn_predict_layers
                << ", dspark_block_size: " << batch_scheduler_config_.dspark_block_size;

  batch_scheduler_config_.enable_xgrammar =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_xgrammar", true);
  batch_scheduler_config_.enable_async =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_async", false);
  if (batch_scheduler_config_.pp_multibatch_wb_strategy.enable && batch_scheduler_config_.enable_async) {
    KLLM_LOG_WARNING
        << "Async scheduling and pp balance cannot be enabled simultaneously, enable_async will be set to false.";
    batch_scheduler_config_.enable_async = false;
  }

  // Executor 端 build-ahead + device 侧 token 替换总开关（默认关闭）。
  batch_scheduler_config_.enable_executor_build_ahead = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_executor_build_ahead", false);
  batch_scheduler_config_.enable_prompt_score_pipeline = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_prompt_score_pipeline", false);
  if (batch_scheduler_config_.enable_prompt_score_pipeline) {
    KLLM_CHECK_WITH_INFO(batch_scheduler_config_.enable_async,
                         "enable_prompt_score_pipeline requires enable_async=true.");
    KLLM_CHECK_WITH_INFO(!batch_scheduler_config_.enable_executor_build_ahead,
                         "Prompt-score pipeline does not support executor build-ahead.");
  }

  KLLM_LOG_INFO << "enable_xgrammar: " << batch_scheduler_config_.enable_xgrammar
                << ", enable_executor_build_ahead: " << batch_scheduler_config_.enable_executor_build_ahead;

  batch_scheduler_config_.prompt_score_late_freeze_wait_us = 0;
  if (batch_scheduler_node.IsMap() && batch_scheduler_node["prompt_score_late_freeze_wait_us"]) {
    const YAML::Node wait_node = batch_scheduler_node["prompt_score_late_freeze_wait_us"];
    KLLM_CHECK_WITH_INFO(wait_node.IsScalar(), "prompt_score_late_freeze_wait_us must be a non-negative integer.");
    const int64_t wait_us = wait_node.as<int64_t>();
    const auto max_wait_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::duration::max()).count();
    KLLM_CHECK_WITH_INFO(wait_us >= 0 && wait_us <= max_wait_us,
                         "prompt_score_late_freeze_wait_us must be non-negative and fit the steady-clock duration.");
    batch_scheduler_config_.prompt_score_late_freeze_wait_us = wait_us;
  }

  // Parse ADP Balance Strategy configuration
  batch_scheduler_config_.attention_dp_lb_config.enable_balance = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.attention_dp_lb_config.enable_balance", false);
  batch_scheduler_config_.attention_dp_lb_config.max_waiting_steps = yaml_reader.GetScalar<size_t>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.attention_dp_lb_config.max_waiting_steps", 50);
  batch_scheduler_config_.attention_dp_lb_config.max_waiting_time_in_ms = yaml_reader.GetScalar<size_t>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.attention_dp_lb_config.max_waiting_time_in_ms", 1000);
  batch_scheduler_config_.attention_dp_lb_config.min_qps_for_waiting = yaml_reader.GetScalar<double>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.attention_dp_lb_config.min_qps_for_waiting", -1.0);

  KLLM_LOG_INFO << "ADP Balance Strategy - enable_balance: "
                << batch_scheduler_config_.attention_dp_lb_config.enable_balance
                << ", max_waiting_steps: " << batch_scheduler_config_.attention_dp_lb_config.max_waiting_steps
                << ", max_waiting_time_in_ms: " << batch_scheduler_config_.attention_dp_lb_config.max_waiting_time_in_ms
                << ", min_qps_for_waiting: " << batch_scheduler_config_.attention_dp_lb_config.min_qps_for_waiting;

  // Aggregate speculative resource profiles from registered decoders.
  // Speculative decoder adapters register their resource profiles; the parser
  // aggregates them without knowing the specific speculative method.
  auto spec_profile = SpeculativeRegistry::Get().Aggregate(batch_scheduler_config_);
  batch_scheduler_config_.max_decode_tokens_per_req = 1 + spec_profile.extra_decode_tokens_per_req;
  runtime_config_.spec_extra_kv_tokens = spec_profile.extra_kv_tokens;
  KLLM_LOG_INFO << "Speculative resource profile - spec_extra_kv_tokens: " << runtime_config_.spec_extra_kv_tokens
                << ", max_decode_tokens_per_req: " << batch_scheduler_config_.max_decode_tokens_per_req;
  return Status();
}

// Visual models that rewrite the image prefix before enqueue (model_type matches config.json / plugin name).
static bool VisualModelRewritesImagePrefix(const std::string &model_type) {
  return model_type == "qwen2_vl" || model_type == "qwen2_5_vl" || model_type == "qwen3_vl" ||
         model_type == "qwen3_5" || model_type == "qwen3_5_vl" || model_type == "deepseek_v41";
}

Status ScheduleConfigParser::ParseScheduleConfig(YamlReader &yaml_reader, BaseModelConfig &model_config) {
  // setting.global.force_fp16：整模型按 FP16 跑，权重在**加载期**统一转换
  // （Qwen35WeightLoader::CastGdnFp32ParamsAndTargetDtype 把 dev_weights_map 里所有
  //  fp16/bf16/fp32 权重都转成 target_dtype，weight_scale* 保持 FP32、A_log/dt_bias 强制 FP32）。
  //
  // 只改 weight_data_type 一处就够：inter_data_type（= weight_data_type）、hidden/shared buffer
  // 的 dtype、MatMulLayer / MoE 的分派、KV cache 的 auto dtype、以及 loader 的转换目标
  // 全部由它派生 ⇒ 跑起来与"原生 fp16 checkpoint"不可区分。
  // **必须放在 ParseRuntimeConfig 之前**：kv_cache_dtype 的 auto 分支会读它，晚改就会读到旧 dtype。
  //
  // FP8 显式拒绝：FP8 权重走 BlockwiseMatMulLayer（[out,in] + block scale 布局），转换会破坏它；
  // 而 CastGdnFp32ParamsAndTargetDtype 本来就跳过非 fp16/bf16/fp32 的权重 —— 那样会留下
  // 半 fp16 半 fp8 的混合态，比直接拒绝更难查。
  if (yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.force_fp16", false)) {
    if (model_config.weight_data_type == DataType::TYPE_FP8_E4M3) {
      KLLM_LOG_WARNING << "force_fp16 ignored: checkpoint is FP8 (BlockwiseMatMulLayer needs FP8 weights).";
    } else if (model_config.weight_data_type != DataType::TYPE_FP16) {
      KLLM_LOG_WARNING << "force_fp16: weight_data_type " << GetTypeString(model_config.weight_data_type)
                       << " -> fp16 (all weights are converted at load time).";
      model_config.weight_data_type = DataType::TYPE_FP16;
    }
  }

  ParseRuntimeConfig(yaml_reader, model_config);
  STATUS_CHECK_RETURN(ParseBatchSchedulerConfig(yaml_reader, model_config));

  // Read block manager config.
  block_manager_config_.device_allocator_config.block_token_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.block_manager.block_token_num", 16);
  // If the model uses MLA, automatically enable Flash MLA and set block_token_num appropriately.
  // DSv4 uses a C128 attention cache that requires block_token_num to be a multiple of 128,
  // so use 256 for DSv4 models instead of the standard Flash MLA value of 64.
  if (model_config.mla != nullptr) {
    if (model_config.dsv4_attn != nullptr) {
      block_manager_config_.device_allocator_config.block_token_num = 256;
      KLLM_LOG_INFO << "Automatically activate Flash MLA for DSv4 models, setting block_token_num to 256";
    } else {
      // Flash MLA requires 64-token blocks. Prompts shorter than 64 tokens cannot fill
      // a complete KV block, so prefix cache hits will not occur for such short inputs.
      block_manager_config_.device_allocator_config.block_token_num = 64;
      KLLM_LOG_INFO << "Automatically activate Flash MLA for MLA models, setting block_token_num to 64 for flash_mla";
    }
  }
  // linear-attn：默认 FA 块大小为 64，快照随最终 FA 块边界发布。纯 GDN 且 blocked
  // multi-token forwarding 生效时，FA2 paged 要求 %256==0，在开关定稿后校正。MLA
  // （GLM-5.3-Flash）不抬：flash_mla 与 KDA chunk 都按 64。
  if (model_config.use_linear_attn) {
    block_manager_config_.device_allocator_config.block_token_num = kLinearAttnDefaultBlockTokenNum;
    KLLM_LOG_INFO << "Automatically set block_token_num to " << kLinearAttnDefaultBlockTokenNum
                  << " for linear-attn (FA block = state snapshot block)";
  }
  block_manager_config_.host_allocator_config.block_token_num =
      block_manager_config_.device_allocator_config.block_token_num;
  runtime_config_.attn_backend_config.block_token_num = block_manager_config_.device_allocator_config.block_token_num;

  block_manager_config_.reserved_device_memory_ratio = yaml_reader.GetScalar<float>(
      yaml_reader.GetRootNode(), "setting.block_manager.reserved_device_memory_ratio", 0.01);
  block_manager_config_.block_device_memory_ratio =
      yaml_reader.GetScalar<float>(yaml_reader.GetRootNode(), "setting.block_manager.block_device_memory_ratio", -1.0);
  block_manager_config_.block_host_memory_factor =
      yaml_reader.GetScalar<float>(yaml_reader.GetRootNode(), "setting.block_manager.block_host_memory_factor", 2.0);
  block_manager_config_.dynamic_reusable_memory_ratio = yaml_reader.GetScalar<float>(
      yaml_reader.GetRootNode(), "setting.block_manager.dynamic_reusable_memory_ratio", 1.0);

  // Load cache manager config
  batch_scheduler_config_.swa_block_num_ratio =
      yaml_reader.GetScalar<float>(yaml_reader.GetRootNode(), "setting.cache_manager.swa_block_num_ratio", 0.1f);
  const float swa_ratio = batch_scheduler_config_.swa_block_num_ratio;
  KLLM_CHECK_WITH_INFO(swa_ratio >= 0.0f || swa_ratio == -1.0f, "swa_block_num_ratio must be -1 or non-negative");
  if (swa_ratio == 0.0f) batch_scheduler_config_.swa_block_num_ratio = 0.1f;
  batch_scheduler_config_.mamba_block_num_ratio =
      yaml_reader.GetScalar<float>(yaml_reader.GetRootNode(), "setting.cache_manager.mamba_block_num_ratio", 0.1f);
  cache_manager_config_.min_flexible_cache_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.batch_scheduler.min_flexible_cache_num", 0);
  cache_manager_config_.block_token_num = block_manager_config_.device_allocator_config.block_token_num;
  cache_manager_config_.tensor_para_size = runtime_config_.parallel_basic_config.tensor_parallel_size;
  cache_manager_config_.enable_prefix_caching =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_auto_prefix_cache", false);
  cache_manager_config_.enable_non_contiguous_swa_mode = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.cache_manager.enable_non_contiguous_swa_mode", false);
  cache_manager_config_.enable_swa_encoder_replay = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_swa_encoder_replay", false);
  cache_manager_config_.enable_batch_shared = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.batch_scheduler.enable_intra_batch_prefix_cache", false);
  cache_manager_config_.kunlun_dummy_block_num =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.cache_manager.kunlun_dummy_block_num", 1);
  if (cache_manager_config_.kunlun_dummy_block_num == 0) {
    cache_manager_config_.kunlun_dummy_block_num = 1;
    KLLM_LOG_WARNING << "kunlun_dummy_block_num==0 非法（空列 pad ATB page 0），强制为 1";
  }
  // Platform/model-specific overrides: disable unsupported features before the generic dependency check below.
#ifdef ENABLE_ACL
  if (cache_manager_config_.enable_prefix_caching) {
    cache_manager_config_.enable_prefix_caching = false;
    KLLM_LOG_WARNING << "prefix caching not support NPU, will change enable_prefix_caching as false";
  }
#endif
  // Only models that rewrite the image placeholder can have both vision and prefix cache enabled;
  // other visual models are still demoted to text-only to avoid different images sharing the same
  // image_token_id KV.
  if (model_config.is_visual && cache_manager_config_.enable_prefix_caching &&
      !VisualModelRewritesImagePrefix(model_config.type)) {
    KLLM_LOG_WARNING << "Vision checkpoint has no image-token rewrite; serving as text-only so prefix cache does not "
                        "share image KV. model_type="
                     << model_config.type;
    model_config.is_visual = false;
  }
  // intra-batch prefix cache still demotes visual checkpoints to text-only.
  // split fuse only releases visual models that do image-token rewriting; others are demoted.
  if (model_config.is_visual &&
      (cache_manager_config_.enable_batch_shared ||
       (batch_scheduler_config_.split_fuse_token_num > 0 && !VisualModelRewritesImagePrefix(model_config.type)))) {
    KLLM_LOG_WARNING << "Vision-capable checkpoint served as text-only: split-fuse or intra-batch prefix cache "
                        "requested, setting is_visual=false (multimodal input disabled for this run)";
    model_config.is_visual = false;
  }
  if (model_config.is_visual) {
    if (batch_scheduler_config_.split_fuse_token_num > 0 && !VisualModelRewritesImagePrefix(model_config.type)) {
      KLLM_LOG_WARNING << "SplitFuse not support Visual Model, will change split_fuse_token_num as 0";
      batch_scheduler_config_.split_fuse_token_num = 0;
    }
    if (cache_manager_config_.enable_batch_shared) {
      KLLM_LOG_WARNING << "IntraBatchPrefixCaching not support Visual Model, will change enable_batch_shared as false";
      cache_manager_config_.enable_batch_shared = false;
    }
  }
  // 与 python/ksana_plugin/mm_prefix_cache.py 的 MM_PAD_SHIFT_VALUE 一致。
  // pad = 2^30 + (hash % 2^30)，最大为 2^31-1。词表盖住起点时会和真实 token 撞号。
  constexpr uint32_t kMmPadShiftValue = 1u << 30;
  if (model_config.is_visual && cache_manager_config_.enable_prefix_caching &&
      model_config.vocab_size >= kMmPadShiftValue) {
    KLLM_CHECK_WITH_INFO(false, fmt::format("vocab_size ({}) must be < {} when visual prefix cache is enabled",
                                            model_config.vocab_size, kMmPadShiftValue));
  }
  if (model_config.mla != nullptr) {
    if (cache_manager_config_.enable_batch_shared) {
      KLLM_LOG_WARNING << "IntraBatchPrefixCaching not support MLA Model, will change enable_batch_shared as false";
      cache_manager_config_.enable_batch_shared = false;
    }
  }
  // linear attention 只有实现了 batch shared 的 hidden 态对称点的 module 才能参与去重：
  // GatedDeltaNetAttention（qwen3_5 / qwen3_5_moe，BaseModelConfig::gdn 已绑定）已按
  // "投影/out_proj 留 dedup + core 按 full 跑"补齐。其余 linear-attn 变体（Kimi KDA、
  // GLM5-next 等只置 use_linear_attn、不绑 gdn）没有这套对称点：它们的 conv/rec state 是
  // 每请求一行的累积量，消费端的初态必须靠重放共享前缀才正确，去重会让 state 与 dedup
  // 布局不自洽（静默错位，不会报错）。这里直接关掉。
  if (model_config.use_linear_attn && model_config.gdn == nullptr) {
    if (cache_manager_config_.enable_batch_shared) {
      KLLM_LOG_WARNING << "IntraBatchPrefixCaching not support this linear-attention model (no batch-shared "
                          "gather/restore symmetry), will change enable_batch_shared as false";
      cache_manager_config_.enable_batch_shared = false;
    }
  }

  if (cache_manager_config_.enable_batch_shared) {
    if (cache_manager_config_.min_flexible_cache_num > 0) {
      KLLM_LOG_WARNING << "IntraBatchPrefixCaching conflicts with flexible cache (token indices may shift), "
                          "will change min_flexible_cache_num as 0";
      cache_manager_config_.min_flexible_cache_num = 0;
    }
  }

  // DSv4 模型要求 split_fuse_token_num 必须是 block_token_num 的整数倍, 原因:
  // 1) prefix cache commit 单位是 block, 非倍数会让中间 chunk 的尾 block 无法 shareable, 降低命中率
  // 2) c128 attention indexer 按 128 对齐 (block_token_num=256 已是 128 的倍数, 取 256 倍数自然兼容)
  // 直接报错而不是 round-up/down: 让错误配置立即可见, 避免静默改值引入难调试的问题。
  // 仅对 DSv4 生效, 其他模型保持原行为。
  if (model_config.dsv4_attn != nullptr && batch_scheduler_config_.split_fuse_token_num > 0) {
    const size_t block_token_num = block_manager_config_.device_allocator_config.block_token_num;
    KLLM_CHECK_WITH_INFO(
        batch_scheduler_config_.split_fuse_token_num % block_token_num == 0,
        fmt::format("DSv4 requires split_fuse_token_num ({}) to be a multiple of block_token_num ({}); "
                    "set yaml setting.batch_scheduler.split_fuse_token_num to {}, {}, or any multiple.",
                    batch_scheduler_config_.split_fuse_token_num, block_token_num, block_token_num,
                    block_token_num * 2));
  }

  // Read parallel config.
  expert_parallel_config_.expert_world_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.expert_world_size", 1);
  expert_parallel_config_.expert_para_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.expert_para_size", 1);

  // Read attn backend config.
  runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.attn_backend.enable_blocked_multi_token_forwarding_kv", false);
  runtime_config_.attn_backend_config.use_flashinfer_for_decode =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.attn_backend.use_flashinfer_for_decode", false);
#ifdef ENABLE_DCU
  const std::string prefill_mode = yaml_reader.GetScalar<std::string>(
      yaml_reader.GetRootNode(), "setting.attn_backend.prefill_attention_mode", "prefix_varlen");
  runtime_config_.requires_unified_forward = model_config.gdn != nullptr;
  if (prefill_mode == "prefix_varlen") {
    runtime_config_.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::PREFIX_VARLEN;
  } else if (prefill_mode == "dense_varlen") {
    runtime_config_.attn_backend_config.prefill_attention_mode = PrefillAttentionMode::DENSE_VARLEN;
  } else {
    KLLM_THROW(
        fmt::format("Invalid prefill_attention_mode '{}'; expected prefix_varlen or dense_varlen.", prefill_mode));
  }
#endif
  if (model_config.mla != nullptr) {
    runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    KLLM_LOG_INFO
        << "Automatically activate Flash MLA for MLA models, setting enable_blocked_multi_token_forwarding_kv to true.";
  }
  // For any model with MTP/EAGLE3 enabled, blocked multi-token forwarding KV is required to correctly
  // handle multi-token decode (speculative decoding verification phase). Without this, the standard
  // flash attention path uses seqlen_q == seqlen_k which ignores KV cache for multi-token decode.
  // NOTE: runtime_config_'s draft step counts are not yet assigned at this point (they are copied from
  // batch_scheduler_config_ later in UpdateModelConfig), so we must use batch_scheduler_config_ here.
  if ((batch_scheduler_config_.mtp_step_num + batch_scheduler_config_.eagle3_step_num) > 0 &&
      !runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv) {
    runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    KLLM_LOG_INFO << "Automatically enable blocked multi-token forwarding KV for speculative decoding (mtp_step_num="
                  << batch_scheduler_config_.mtp_step_num
                  << ", eagle3_step_num=" << batch_scheduler_config_.eagle3_step_num << ").";
  }

  // QSA (Qwen4-Exp sparse attention) reads the per-request block table and the
  // layer-major layer_kv_cache_ptr, both of which only exist on the blocked
  // multi-token forwarding KV meta path (attention_meta_builder).
  auto *qwen4_exp_cfg = dynamic_cast<const Qwen4ExpConfig *>(&model_config);
  if (qwen4_exp_cfg != nullptr && qwen4_exp_cfg->qsa_config.enable &&
      !runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv) {
    runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    KLLM_LOG_INFO << "Automatically enable blocked multi-token forwarding KV for QSA (Qwen4-Exp sparse attention).";
  }

  // 纯 linear-attn（无 MLA）走 FA2 paged，块必须 %256==0。GLM 同时有 MLA：上面会把
  // enable_blocked_multi_token_forwarding_kv 强制置真，若这里跟着抬到 256，多 token 精度会坏。
  constexpr size_t kFa2PagedBlockTokenAlignment = 256;
  if (model_config.use_linear_attn && model_config.mla == nullptr &&
#ifdef ENABLE_DCU
      model_config.gdn == nullptr &&
#endif
      runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv &&
      block_manager_config_.device_allocator_config.block_token_num % kFa2PagedBlockTokenAlignment != 0) {
    block_manager_config_.device_allocator_config.block_token_num = kFa2PagedBlockTokenAlignment;
    block_manager_config_.host_allocator_config.block_token_num = kFa2PagedBlockTokenAlignment;
    cache_manager_config_.block_token_num = kFa2PagedBlockTokenAlignment;
    runtime_config_.attn_backend_config.block_token_num = kFa2PagedBlockTokenAlignment;
    KLLM_LOG_INFO << "Raise block_token_num to " << kFa2PagedBlockTokenAlignment
                  << " for linear-attn: FA2 paged requires %" << kFa2PagedBlockTokenAlignment << "==0";
  }

  runtime_config_.attn_backend_config.kv_cache_dtype_str = yaml_reader.GetScalar<std::string>(
      yaml_reader.GetRootNode(), "setting.quantization_config.kv_cache.dtype", "auto");

  KLLM_LOG_INFO << fmt::format("enable_blocked_multi_token_forwarding_kv: {}, kv_cache.dtype: {}",
                               runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv,
                               runtime_config_.attn_backend_config.kv_cache_dtype_str);

  // Parse FlashAttention implementation preference (optional)
  {
    std::string impl =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.attn_backend.flash_attn_impl", "auto");
    // Trim whitespace and treat empty as auto
    auto is_space = [](unsigned char c) {
      return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    impl.erase(impl.begin(), std::find_if(impl.begin(), impl.end(), [&](unsigned char ch) { return !is_space(ch); }));
    impl.erase(std::find_if(impl.rbegin(), impl.rend(), [&](unsigned char ch) { return !is_space(ch); }).base(),
               impl.end());
    if (impl.empty()) {
      impl = "auto";
    }
    std::string impl_lower = impl;
    std::transform(impl_lower.begin(), impl_lower.end(), impl_lower.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    using Choice = AttnBackendConfig::FlashAttnImplChoice;
    Choice choice = Choice::AUTO;
    if (impl_lower == "auto") {
      choice = Choice::AUTO;
    } else if (impl_lower == "fa3") {
      choice = Choice::FA3;
    } else if (impl_lower == "vllm_v26" || impl_lower == "vllm") {
      choice = Choice::VLLM_V26;
    } else if (impl_lower == "flashattn_v26" || impl_lower == "fa2_v26" || impl_lower == "flash_attn_v26") {
      choice = Choice::FA2_V26;
    } else if (impl_lower == "flashattn_v25" || impl_lower == "fa2_v25" || impl_lower == "flash_attn_v25") {
      choice = Choice::FA2_V25;
    } else if (impl_lower == "hpc") {
      choice = Choice::HPC;
    } else if (impl_lower == "fa4" || impl_lower == "flash_attn_4" || impl_lower == "flashattn_v4") {
      choice = Choice::FA4;
    } else {
      KLLM_LOG_WARNING << "Unknown setting.attn_backend.flash_attn_impl='" << impl << "', fallback to 'auto'.";
      choice = Choice::AUTO;
    }
    // The switch alone decides: it is the operator's responsibility to only turn hpc on for configs it
    // supports (see attention_kernel_wrapper). No model-type second-guessing here.
    runtime_config_.attn_backend_config.flash_attn_impl_choice = choice;

    const char *choice_str = (choice == Choice::AUTO)       ? "auto"
                             : (choice == Choice::FA3)      ? "fa3"
                             : (choice == Choice::VLLM_V26) ? "vllm_v26"
                             : (choice == Choice::FA2_V26)  ? "flashattn_v26"
                             : (choice == Choice::FA2_V25)  ? "flashattn_v25"
                             : (choice == Choice::FA4)      ? "fa4"
                                                            : "hpc";
    KLLM_LOG_INFO << "flash_attn_impl: " << choice_str;
  }

  // Parse MoE implementation preference (optional). Mirrors flash_attn_impl above, but lives under
  // setting.moe_backend since it is orthogonal to the attention backend. Only the *request* is
  // recorded here; the AUTO case is resolved in UpdateModelConfig, once the model type,
  // quantization and MoE parallelism are all known (see ResolveUseHpcMoe).
  {
    std::string impl =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.moe_backend.moe_impl", "auto");
    auto is_space = [](unsigned char c) {
      return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    impl.erase(impl.begin(), std::find_if(impl.begin(), impl.end(), [&](unsigned char ch) { return !is_space(ch); }));
    impl.erase(std::find_if(impl.rbegin(), impl.rend(), [&](unsigned char ch) { return !is_space(ch); }).base(),
               impl.end());
    if (impl.empty()) {
      impl = "auto";
    }
    std::string impl_lower = impl;
    std::transform(impl_lower.begin(), impl_lower.end(), impl_lower.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    using MoeChoice = MoeBackendConfig::MoeImplChoice;
    MoeChoice choice = MoeChoice::AUTO;
    if (impl_lower == "auto") {
      choice = MoeChoice::AUTO;
    } else if (impl_lower == "hpc") {
      choice = MoeChoice::HPC;
    } else if (impl_lower == "default") {
      choice = MoeChoice::DEFAULT;
    } else {
      KLLM_LOG_WARNING << "Unknown setting.moe_backend.moe_impl='" << impl << "', fallback to 'auto'.";
      choice = MoeChoice::AUTO;
    }
    runtime_config_.moe_backend_config.moe_impl_choice = choice;
    KLLM_LOG_INFO << "moe_impl: "
                  << (choice == MoeChoice::AUTO  ? "auto"
                      : choice == MoeChoice::HPC ? "hpc"
                                                 : "default");
  }

  // Read MOE topk score threshold
  runtime_config_.moe_topk_score_threshold =
      yaml_reader.GetScalar<float>(yaml_reader.GetRootNode(), "setting.global.moe_topk_score_threshold", 0.0f);

  // Determine MOE all-to-all mode from yaml config.
  {
    std::string mode_str =
        yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.global.moe_all_to_all_mode", "auto");

    // Resolve mode string to enum.
    if (mode_str == "deepep_low_latency") {
      runtime_config_.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_LOW_LATENCY;
    } else if (mode_str == "deepep_normal") {
      runtime_config_.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_NORMAL;
    } else if (mode_str == "auto") {
      // Auto: enable DeepEP Normal when expert_world_size > 1, otherwise disabled.
      if (runtime_config_.parallel_basic_config.expert_world_size > 1) {
        runtime_config_.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_NORMAL;
      } else {
        runtime_config_.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
      }
    } else {
      KLLM_LOG_ERROR << "Unknown moe_all_to_all_mode: " << mode_str
                     << ", valid values: auto, deepep_normal, deepep_low_latency.";
      KLLM_THROW(fmt::format("Unknown moe_all_to_all_mode: {}", mode_str));
    }
  }
  KLLM_LOG_INFO << "MOE all-to-all mode: "
                << (runtime_config_.moe_all_to_all_mode == MoeAllToAllMode::DISABLED             ? "DISABLED"
                    : runtime_config_.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL      ? "DEEPEP_NORMAL"
                    : runtime_config_.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY ? "DEEPEP_LOW_LATENCY"
                                                                                                 : "UNKNOWN");

  // Read deepep_low_latency_max_tokens from yaml config.
  runtime_config_.deepep_low_latency_max_tokens =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global.deepep_low_latency_max_tokens", 256);

  // When DeepEP low_latency is enabled, cap deepep_low_latency_max_tokens
  // to max_batch_size / dp. max_batch_size is the global total across all DPs,
  // so each DP's dispatch buffer only needs to handle its fair share.
  if (runtime_config_.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY) {
    size_t per_dp_batch =
        batch_scheduler_config_.max_batch_size / runtime_config_.parallel_basic_config.attn_data_parallel_size;
    runtime_config_.deepep_low_latency_max_tokens =
        std::min(runtime_config_.deepep_low_latency_max_tokens, per_dp_batch);
    KLLM_LOG_INFO << fmt::format(
        "DeepEP low_latency: deepep_low_latency_max_tokens capped to {} (max_batch_size={}, dp={})",
        runtime_config_.deepep_low_latency_max_tokens, batch_scheduler_config_.max_batch_size,
        runtime_config_.parallel_basic_config.attn_data_parallel_size);
  }

  InitConnectorConfig(yaml_reader);
  InitIpcConfig(yaml_reader);
  InitGlobalCacheConnectorConfig(yaml_reader);
  // 未配 global cache 时 InitGlobalCacheConnectorConfig 会提前 return，这里仍要对齐默认 fetch。
  AlignLongTaskAndFetchThreadNum();
  if (!global_cache_connector_config_.service_endpoint.empty()) {
    KLLM_LOG_INFO << "Global cache connector config parsed: " << global_cache_connector_config_.ToString();
  }

#ifndef ENABLE_DCU
  if (runtime_config_.enable_cuda_graph &&
      DisableCudaGraphForPrefixOrSplitFuse(cache_manager_config_.enable_prefix_caching,
                                           batch_scheduler_config_.split_fuse_token_num)) {
    KLLM_LOG_WARNING << "[XPU Graph] enable_cuda_graph conflicts with prefix cache / "
                        "split-fuse; disabling graph.";
    runtime_config_.enable_cuda_graph = false;
    runtime_config_.cuda_graph_bs.clear();
  }
  if (runtime_config_.enable_cuda_graph && DisableCudaGraphForSpeculative(batch_scheduler_config_)) {
    KLLM_LOG_WARNING << "[XPU Graph] enable_cuda_graph conflicts with speculative decoding; disabling graph.";
    runtime_config_.enable_cuda_graph = false;
    runtime_config_.cuda_graph_bs.clear();
  }

#endif

#ifdef ENABLE_KUNLUN
  // Disable before env setup as well: verify row plans are rebuilt by the layer, not graph replay.
  if (runtime_config_.enable_cuda_graph && model_config.use_linear_attn && model_config.kimi_linear != nullptr &&
      !model_config.kimi_linear->kda_layers.empty() && batch_scheduler_config_.mtp_step_num > 0) {
    KLLM_LOG_WARNING << "[XPU Graph] KDA MTP verify generates per-step version rows; disabling graph.";
    runtime_config_.enable_cuda_graph = false;
    runtime_config_.cuda_graph_bs.clear();
  }
#endif

  // Inject platform-specific runtime environment variables (e.g., Kunlun XMLIR/XPUAPI/BKCL defaults).
  // Controlled by setting.environment_variable_config.enabled (default true).
  // When enabled: YAML overrides > platform defaults, shell export always wins (overwrite=0).
  // When disabled: framework injects nothing; user must export all vars manually.
  bool env_setup_enabled = yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(),
                                                       "setting.environment_variable_config.enable_env_setup", true);
  if (!env_setup_enabled) {
    KLLM_LOG_WARNING << "[Env Setup] environment_variable_config.enable_env_setup=false; framework "
                        "will NOT inject any env vars (YAML overrides and platform defaults "
                        "are both skipped). Ensure all required env vars are exported manually.";
  } else {
    // Pass the full YamlReader to SetupRuntimeEnv; each platform's env_setup.cpp
    // is responsible for extracting its own section from the YAML.
    //
    // Platform → YAML section mapping:
    //   Kunlun  → setting.environment_variable_config.kunlun
    //   NVIDIA  → setting.environment_variable_config.nvidia    (future, currently no-op)
    //   Ascend  → setting.environment_variable_config.ascend    (future, currently no-op)
    //   ZiXiao  → setting.environment_variable_config.zixiao    (future, currently no-op)
    //
    // The "common" section (setting.environment_variable_config.common) is
    // consumed Python-side only (before `import torch`), not here.
    //
    // When adding a new platform, create configure/<platform>/env_setup.cpp
    // and extract your section from the passed YamlReader. Do NOT parse
    // other platforms' sections here.
    //
    // Priority: shell export > YAML config > platform defaults.
    SetupRuntimeEnv(runtime_config_, model_config, yaml_reader);
  }

#ifdef ENABLE_DCU
  runtime_config_.graph_execution = GraphExecutionConfig::FromEnv(batch_scheduler_config_.max_batch_size);
#endif

  return Status();
}

void ScheduleConfigParser::UpdateMembers(const std::string &model_dir, BaseModelConfig &model_config) {
  // Update dtype of kv cache
  auto &kv_cache_dtype_str = runtime_config_.attn_backend_config.kv_cache_dtype_str;
#ifdef ENABLE_KUNLUN
  const std::string requested_kv_cache_dtype = kv_cache_dtype_str;
  bool kunlun_sparse_kv_fallback = false;
#endif
  const bool cake_codec = kv_cache_dtype_str == "nvfp4_ds_mla";
  if (cake_codec) {
#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
    KLLM_CHECK_WITH_INFO(runtime_config_.parallel_basic_config.attn_cp_size == 1,
                         "nvfp4_ds_mla does not support PCP; select a supported FP8 context-parallel configuration");
    const size_t tp = runtime_config_.parallel_basic_config.attn_tensor_parallel_size;
    const size_t heads = tp > 0 ? model_config.head_num / tp : 0;
    KLLM_CHECK_WITH_INFO(GetCurrentDeviceSmVersion() == 120 && model_config.dsv4_attn &&
                             model_config.size_per_head == 512 && model_config.dsv4_attn->qk_rope_head_dim == 64 &&
                             model_config.weight_data_type == TYPE_BF16 && tp > 0 && model_config.head_num % tp == 0 &&
                             (heads == 8 || heads == 16),
                         "nvfp4_ds_mla requires SM120 DSv4/DSv4.1 BF16 448+64 and native H8/H16");
#else
    KLLM_THROW("nvfp4_ds_mla requires an SM120a build");
#endif
  }
  if (model_config.dsa != nullptr && !cake_codec) {
#ifdef ENABLE_KUNLUN
    if (model_config.type == "glm5_next") {
      // GLM-5.3-Flash reads and writes the int8 mixed row (int8 latent + one fp32 scale per 128 dims), so
      // auto means int8 here; an explicit bf16 keeps the 16-bit latent path. fp8 layouts under-allocate the
      // latent and still fall back to the weight dtype.
      if (kv_cache_dtype_str == "auto" || kv_cache_dtype_str == "int8") {
        kv_cache_dtype_str = "int8";
      } else if (kv_cache_dtype_str != "bf16") {
        kunlun_sparse_kv_fallback = true;
        kv_cache_dtype_str = "auto";
      }
    } else {
      // Sparse MLA stores and reads a 16-bit latent without fp8 conversion.
      // Both fp8 layouts under-allocate that latent; explicit fp8_e4m3 is not
      // an exception. Keep the existing auto -> weight dtype resolution.
      kunlun_sparse_kv_fallback = kv_cache_dtype_str != "auto";
      kv_cache_dtype_str = "auto";
    }
#else
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
    // Preserve auto -> packed. Explicit dense512 is supported only for
    // DSV4/DSV4.1's 448+64 geometry with native 8/16 heads on SM120.
    int sm_version = 0;
#    ifdef ENABLE_CUDA
    sm_version = GetCurrentDeviceSmVersion();
#    endif
    const bool is_sm120 = (sm_version / 10) == 12;  // SM120
    if (kv_cache_dtype_str == "auto") {
      kv_cache_dtype_str = "fp8_ds_mla";  // DSv4 default, kept for backwards compatibility
    } else if (kv_cache_dtype_str != "fp8_ds_mla") {
      if (is_sm120) {
        const size_t tp = runtime_config_.parallel_basic_config.attn_tensor_parallel_size;
        const size_t heads = tp > 0 ? model_config.head_num / tp : 0;
        KLLM_CHECK_WITH_INFO(kv_cache_dtype_str == "fp8_e4m3" && model_config.dsv4_attn != nullptr &&
                                 model_config.size_per_head == 512 && (heads == 8 || heads == 16),
                             "SM120 explicit dense KV requires DSV4/DSV4.1 dense512 with native 8/16 heads");
      }
      // sm90 legacy behaviour: fp8_e4m3 selects the custom-MLA path, anything else falls back.
      if (kv_cache_dtype_str != "fp8_e4m3") {
        kv_cache_dtype_str = "fp8_ds_mla";
      }
#  else
    // If fp8_e4m3 is not specified,
    // DSA/DSV4 prefers the custom fp8 format (Better precision,
    // but larger block size, and computation uses BF16)
    if (kv_cache_dtype_str != "fp8_e4m3") {
      kv_cache_dtype_str = "fp8_ds_mla";
#  endif
    }
#endif
  } else if (!cake_codec) {
    // The downgrade below exists because the native FlashAttention blocked-multi-token path throws
    // on an fp8 KV cache. hpc-ops attention has fp8_e4m3 prefill and decode kernels, so it must be
    // exempt. Keyed on the resolved use_hpc_attention (set in UpdateModelConfig) so both an
    // explicit `hpc` and auto->hpc are covered; ResolveUseHpcAttention has already held both paths
    // to the block_token_num (32 or 64) its paged kernels are built for.
    bool supports_prefix_fp8 =
        runtime_config_.attn_backend_config.use_hpc_attention && kv_cache_dtype_str == "fp8_e4m3";
#ifdef ENABLE_DCU
    // The DCU Qwen MoE attention path supports E5M2 for both prefill and MTP verification.
    supports_prefix_fp8 =
        supports_prefix_fp8 || (kv_cache_dtype_str == "fp8_e5m2" &&
                                (model_config.type == "qwen3_5_moe" || model_config.type == "qwen3_5_moe_text"));
#endif
    if (model_config.mla == nullptr && runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv &&
        IsPrefixCachingEnabled() && !supports_prefix_fp8) {
      kv_cache_dtype_str = "auto";
    } else {
      if (kv_cache_dtype_str == "fp8_e4m3") {
        PrepareKVScales(model_dir, model_config);
      } else if (kv_cache_dtype_str != "fp8_e5m2" || model_config.mla != nullptr) {
        kv_cache_dtype_str = "auto";
      }
    }
  }
#ifdef ENABLE_KUNLUN
  // Kunlun DSV4/V4.1 cache writers and attention kernels use BF16 rows.
  if (model_config.dsv4_attn != nullptr) {
    kv_cache_dtype_str = "bf16";
  }
#endif

  if (runtime_config_.attn_backend_config.use_flashinfer_for_decode) {
    for (size_t layer_idx = 0; layer_idx < model_config.k_scales.size(); ++layer_idx) {
      if (model_config.k_scales[layer_idx] != 1.0f || model_config.v_scales[layer_idx] != 1.0f) {
        KLLM_THROW(fmt::format(
            "FlashInfer only supports k_scale == 1.0f and v_scale == 1.0f, but got k_scale={}, v_scale={} at "
            "layer {}. Please set setting.attn_backend.use_flashinfer_for_decode to false in the yaml config.",
            model_config.k_scales[layer_idx], model_config.v_scales[layer_idx], layer_idx));
      }
    }
  }

  // Update kv_cache_dtype based on kv_cache_dtype_str
  auto &kv_cache_dtype = runtime_config_.attn_backend_config.kv_cache_dtype;
  if (cake_codec) {
    kv_cache_dtype = TYPE_NVFP4_DS_MLA;
  } else if (kv_cache_dtype_str == "fp8_e4m3") {
    kv_cache_dtype = TYPE_FP8_E4M3;
  } else if (kv_cache_dtype_str == "fp8_e5m2") {
    kv_cache_dtype = TYPE_FP8_E5M2;
  } else if (kv_cache_dtype_str == "fp8_ds_mla") {
    kv_cache_dtype = TYPE_FP8_DS_MLA;
  } else if (kv_cache_dtype_str == "bf16") {
    kv_cache_dtype = TYPE_BF16;
  } else if (kv_cache_dtype_str == "int8") {
    kv_cache_dtype = TYPE_INT8;
  } else {  // kv_cache_dtype_str == "auto"
    kv_cache_dtype = model_config.weight_data_type;
  }
  KLLM_LOG_INFO << "Automatically adjust kv_cache.dtype to " << kv_cache_dtype_str;

#ifdef ENABLE_KUNLUN
  Glm5Int8KvResolve(kv_cache_dtype == TYPE_INT8);
  if (kunlun_sparse_kv_fallback) {
    KLLM_LOG_WARNING << fmt::format(
        "[Kunlun] kv_cache.dtype fallback: {} -> {} -> {}; kunlun sparse MLA reads either a 16-bit latent or "
        "the int8 mixed row (int8 latent + one fp32 scale per 128 dims).",
        requested_kv_cache_dtype, kv_cache_dtype_str, GetTypeString(kv_cache_dtype));
  }
#endif

  // Update state_dtype of compressor
  if (model_config.dsv4_attn != nullptr) {
    // Use BF16 by default
    if (std::getenv("KLLM_USE_FP32_COMPRESSOR")) {
      runtime_config_.compressor_config.state_dtype = TYPE_FP32;
    } else {
      runtime_config_.compressor_config.state_dtype = TYPE_BF16;
    }
    KLLM_LOG_INFO << "Automatically adjust state.dtype of compressor to "
                  << GetTypeString(runtime_config_.compressor_config.state_dtype);
  }

  // Update reserved memory
  if (model_config.quant != nullptr && model_config.quant->method == QUANT_FP8_E4M3 &&
      model_config.quant->is_checkpoint_fp8_serialized == false) {
    if (block_manager_config_.reserved_device_memory_ratio < 0.02) {
      block_manager_config_.reserved_device_memory_ratio = 0.02;
      KLLM_LOG_INFO
          << "When quant_method is fp8_e4m3, reserved_device_memory_ratio is set to at least 0.02 to prevent oom.";
    }
  } else if (model_config.quant != nullptr && model_config.quant->method == QUANT_GPTQ) {
    if (block_manager_config_.reserved_device_memory_ratio < 0.02) {
      block_manager_config_.reserved_device_memory_ratio = 0.02;
      KLLM_LOG_INFO
          << "When quant_method is gptq, reserved_device_memory_ratio is set to at least 0.02 to prevent oom.";
    }
  }
}

void ScheduleConfigParser::InitConnectorConfig(YamlReader &yaml_reader) {
  // Parse connector role first to check if we should continue parsing
  std::string role_str =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.group_role", "none");

  const bool decode_node_benchmark =
      (std::getenv("DECODE_NODE_BENCHMARK") != nullptr) && (strcmp(std::getenv("DECODE_NODE_BENCHMARK"), "1") == 0);
  if (decode_node_benchmark) {
    role_str = "decode";
  }

  // Convert to lowercase for case-insensitive comparison
  std::transform(role_str.begin(), role_str.end(), role_str.begin(), [](unsigned char c) { return std::tolower(c); });
  // Check if the role is not None
  if (role_str != "none") {
    // Set role based on parsed string
    if (role_str == "prefill") {
      connector_config_.group_role = GroupRole::PREFILL;
    } else if (role_str == "decode") {
      connector_config_.group_role = GroupRole::DECODE;
    } else if (role_str == "both") {
      connector_config_.group_role = GroupRole::BOTH;
    } else {
      connector_config_.group_role = GroupRole::NONE;
      KLLM_LOG_WARNING << fmt::format("Unknown connector role: {}, defaulting to NONE", role_str);
    }
    pd_v2_runtime_config_.group_role = connector_config_.group_role;

    // Only continue parsing if the role is not NONE
    if (connector_config_.group_role != GroupRole::NONE) {
      // pd_v2 backend selector. "v2" flips is_pd_v2 on; any other value
      // (empty, "v1", etc.) keeps V1 behavior. pd_v2-gated code paths (e.g.
      // ExecutorBlockAllocator contiguous KV pool) read this flag via
      // Environment::GetPdV2RuntimeConfig.
      std::string backend =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.backend", "");
      std::transform(backend.begin(), backend.end(), backend.begin(), [](unsigned char c) { return std::tolower(c); });
      connector_config_.is_pd_v2 = (backend == "v2");
      pd_v2_runtime_config_.is_pd_v2 = connector_config_.is_pd_v2;

      // Fail-fast on unsupported pd_v2 config combinations (review §P1.4).
      // pd_v2's hooks (PdV2DecodeHook on Decode, PdV2PrefillIntakeWrapper
      // on Prefill) only attach in the EventDriven scheduler path; under
      // the legacy DEFAULT scheduler the connector is created but never
      // wired, requests would silently bypass pd_v2. GroupRole::BOTH is
      // not implemented — pd_v2 splits Engine and Executor processes per
      // node role, "Both on one process" has no test coverage.
      if (connector_config_.is_pd_v2) {
        if (batch_scheduler_config_.scheduler_type != SchedulerType::EVENT_DRIVEN) {
          KLLM_THROW(
              "setting.connector.backend=v2 requires "
              "setting.batch_scheduler.scheduler_type=1 (EVENT_DRIVEN); "
              "got DEFAULT. pd_v2 hooks only register on the event-driven "
              "schedule path.");
        }
        if (connector_config_.group_role == GroupRole::BOTH) {
          KLLM_THROW(
              "setting.connector.backend=v2 with setting.connector.group_role=both "
              "is not supported. pd_v2 cleanly splits Decode and Prefill into "
              "different processes; co-locating both roles in one engine has no "
              "test coverage and isn't validated.");
        }
      }

      // pd_v2 metadata server (mooncake_master). Empty = "P2PHANDSHAKE"
      // single-machine fallback at connector Initialize.
      connector_config_.metadata_addr =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.metadata_addr", "");
      pd_v2_runtime_config_.metadata_addr = connector_config_.metadata_addr;
      // Redis password for metadata_addr=redis://...; pumped into
      // MC_REDIS_PASSWORD env at connector bootstrap. AUTH issued
      // against Redis server's default user (Redis 6+ ACL with username
      // is not supported in Mooncake v0.3.9 — use default user).
      connector_config_.redis_password =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.redis_password", "");
      pd_v2_runtime_config_.redis_password = connector_config_.redis_password;

      // pd_v2 transfer chunk size — see ConnectorConfig docstring.
      // Read as int so we can detect / reject negative values rather
      // than silently casting to a huge uint32_t (review §P2.2).
      const int chunk_size_raw =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.transfer_layer_chunk_size", 1);
      if (chunk_size_raw < 0) {
        KLLM_THROW(
            fmt::format("setting.connector.transfer_layer_chunk_size must be >= 0, got {}. "
                        "0 disables chunking (whole-model in one batch); positive N triggers "
                        "transfer every N layers.",
                        chunk_size_raw));
      }
      connector_config_.transfer_layer_chunk_size = static_cast<uint32_t>(chunk_size_raw);
      pd_v2_runtime_config_.transfer_layer_chunk_size = connector_config_.transfer_layer_chunk_size;

      // pd_v2 Executor Mooncake RPC base port — per-rank port is assigned
      // as base + executor_rank to avoid collision across executor
      // processes on the same host. Default 20000 keeps single-engine /
      // single-executor dev launches working out of the box.
      connector_config_.pd_v2_executor_rpc_base_port = static_cast<uint32_t>(yaml_reader.GetScalar<int>(
          yaml_reader.GetRootNode(), "setting.connector.pd_v2_executor_rpc_base_port", 20000));
      pd_v2_runtime_config_.pd_v2_executor_rpc_base_port = connector_config_.pd_v2_executor_rpc_base_port;

      // pd_v2 Decode-side "remaining prefill ≤ N stays local" threshold
      // (token count). 0 disables the fast-path. See ConnectorConfig.h
      // for full semantics; PdV2DecodeHook applies it.
      connector_config_.pd_v2_local_complete_threshold =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.pd_v2_local_complete_threshold", 0);
      pd_v2_runtime_config_.pd_v2_local_complete_threshold = connector_config_.pd_v2_local_complete_threshold;

      // pd_v2 Decode peer-selection policy (0=kRoundRobin, 1=kLinUCB).
      // Default 0. kLinUCB enables the LOCAL-vs-REMOTE contextual-bandit
      // router; the pd_v2_linucb_* knobs below are only consulted in that mode.
      connector_config_.pd_v2_selector_policy =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.pd_v2_selector_policy", 0);
      pd_v2_runtime_config_.pd_v2_selector_policy = connector_config_.pd_v2_selector_policy;

      connector_config_.pd_v2_linucb_alpha =
          yaml_reader.GetScalar<double>(yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_alpha", 1.0);
      pd_v2_runtime_config_.pd_v2_linucb_alpha = connector_config_.pd_v2_linucb_alpha;

      connector_config_.pd_v2_linucb_tpot_target_us = yaml_reader.GetScalar<double>(
          yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_tpot_target_us", 50000.0);
      pd_v2_runtime_config_.pd_v2_linucb_tpot_target_us = connector_config_.pd_v2_linucb_tpot_target_us;

      connector_config_.pd_v2_linucb_tpot_safety_factor = yaml_reader.GetScalar<double>(
          yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_tpot_safety_factor", 0.85);
      pd_v2_runtime_config_.pd_v2_linucb_tpot_safety_factor = connector_config_.pd_v2_linucb_tpot_safety_factor;

      connector_config_.pd_v2_linucb_ttft_threshold_us = yaml_reader.GetScalar<double>(
          yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_ttft_threshold_us", 1500000.0);
      pd_v2_runtime_config_.pd_v2_linucb_ttft_threshold_us = connector_config_.pd_v2_linucb_ttft_threshold_us;

      connector_config_.pd_v2_linucb_running_ref =
          yaml_reader.GetScalar<double>(yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_running_ref", 16.0);
      pd_v2_runtime_config_.pd_v2_linucb_running_ref = connector_config_.pd_v2_linucb_running_ref;

      connector_config_.pd_v2_linucb_remaining_ref_tokens = yaml_reader.GetScalar<double>(
          yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_remaining_ref_tokens", 4096.0);
      pd_v2_runtime_config_.pd_v2_linucb_remaining_ref_tokens = connector_config_.pd_v2_linucb_remaining_ref_tokens;

      connector_config_.pd_v2_linucb_remote_lat_ref_us = yaml_reader.GetScalar<double>(
          yaml_reader.GetRootNode(), "setting.connector.pd_v2_linucb_remote_lat_ref_us", 200000.0);
      pd_v2_runtime_config_.pd_v2_linucb_remote_lat_ref_us = connector_config_.pd_v2_linucb_remote_lat_ref_us;

      // pd_v2 control-stage HostStagePool size (bytes). 0 = use the
      // in-source default (HostStagePool::kDefaultPoolBytes = 2 GiB).
      // See docs/technology/design/pd_v2_control_stage.md §5.1 for
      // sizing guidance; raise for multimodal deploys.
      pd_v2_runtime_config_.control_stage_pool_bytes =
          static_cast<uint64_t>(yaml_reader.GetScalar<long long>(  // NOLINT(runtime/int)
              yaml_reader.GetRootNode(), "setting.connector.control_stage_pool_bytes", 0));

      // pd_v2 control-stage maximum concurrent Decode peers. Default 128
      // matches the design's 1:128 fan-in target.
      pd_v2_runtime_config_.control_stage_max_peers = static_cast<uint32_t>(
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.control_stage_max_peers", 128));

      // pd_v2 control-stage AcquireSlots timeout (ms). Negative = wait
      // forever (not recommended). Default 5000 ms.
      pd_v2_runtime_config_.control_stage_acquire_timeout_ms = yaml_reader.GetScalar<int>(
          yaml_reader.GetRootNode(), "setting.connector.control_stage_acquire_timeout_ms", 5000);

      // pd_v2 Decode-side async submit worker thread count. The EDS
      // scheduling thread only enqueues each SubmitPrefillRequest; these
      // workers run the (potentially blocking) stage handshake off the
      // scheduling thread so a stuck/full peer never stalls scheduling.
      // Default 4; clamped to >= 1 by the connector config builder.
      pd_v2_runtime_config_.control_stage_async_workers =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.control_stage_async_workers", 4);

      // Parse connector type
      std::string router_addr =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.router_addr", "");
      if (!router_addr.empty() && router_addr.find("://") == std::string::npos) {
        auto colon_pos = router_addr.rfind(':');
        if (colon_pos == std::string::npos || colon_pos == 0 || colon_pos == router_addr.size() - 1) {
          KLLM_LOG_WARNING << fmt::format("router_addr '{}' is not in 'host:port' format, connections may fail",
                                          router_addr);
        } else {
          std::string port_str = router_addr.substr(colon_pos + 1);
          try {
            int port = std::stoi(port_str);
            if (port < 1 || port > 65535) {
              KLLM_LOG_WARNING << fmt::format("router_addr '{}' has port {} outside valid range 1-65535", router_addr,
                                              port);
            }
          } catch (const std::exception &) {
            KLLM_LOG_WARNING << fmt::format("router_addr '{}' has non-numeric port '{}'", router_addr, port_str);
          }
        }
        router_addr = fmt::format("http://{}", router_addr);
      }
      connector_config_.inference_addr =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.inference_addr", "");
      pd_v2_runtime_config_.inference_addr = connector_config_.inference_addr;
      connector_config_.router_addr = std::move(router_addr);
      pd_v2_runtime_config_.router_addr = connector_config_.router_addr;
      connector_config_.coordinator_addr =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.coordinator_addr", "");
      pd_v2_runtime_config_.coordinator_addr = connector_config_.coordinator_addr;
      connector_config_.cluster_name =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.cluster_name", "");
      pd_v2_runtime_config_.cluster_name = connector_config_.cluster_name;
      connector_config_.heartbeat_interval_ms =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.heartbeat_interval_ms", 5000);
      pd_v2_runtime_config_.heartbeat_interval_ms = connector_config_.heartbeat_interval_ms;
      connector_config_.transfer_batch =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.transfer_batch", 1048576);
      connector_config_.connector_waiting_sec =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.connector_waiting_sec", 1800);
      connector_config_.circular_bucket_size =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.circular_bucket_size", 8192);
      connector_config_.circular_bucket_num =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.circular_bucket_num", 4);
      connector_config_.circular_thread_num =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.circular_thread_num", 4);
      connector_config_.send_thread_num =
          yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.connector.send_thread_num", 4);
      std::string type_str =
          yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.connector.communication_type", "");

      // Convert to lowercase for case-insensitive comparison
      std::transform(type_str.begin(), type_str.end(), type_str.begin(),
                     [](unsigned char c) { return std::tolower(c); });

      if (type_str == "nccl") {
        connector_config_.communication_type = CommunicationType::NCCL;
      } else if (type_str == "zmq") {
        connector_config_.communication_type = CommunicationType::ZMQ;
      } else {
        connector_config_.communication_type = CommunicationType::TCP;
      }

      // Log the parsed configuration
      KLLM_LOG_INFO << fmt::format(
          "Connector config parsed: role={}, type={}, router_addr={}, cluster_name={}, "
          "inference_addr={}, heartbeat_interval={}ms, is_pd_v2={}, metadata_addr={}",
          role_str, type_str, connector_config_.router_addr, connector_config_.cluster_name,
          connector_config_.inference_addr, connector_config_.heartbeat_interval_ms, connector_config_.is_pd_v2,
          connector_config_.metadata_addr);
    }
  } else {
    KLLM_LOG_INFO << "Connector role is set to NONE, skipping connector configuration.";
  }

  if (decode_node_benchmark) {
    connector_config_.router_addr = "decode_benchmark";
  }
}

void ScheduleConfigParser::SetReservedDeviceRatio(float reserved_device_memory_ratio) {
  block_manager_config_.reserved_device_memory_ratio = reserved_device_memory_ratio;
}

Status ScheduleConfigParser::UpdateModelConfig(BaseModelConfig &model_config) {
  const auto &parallel_config = runtime_config_.parallel_basic_config;
  // TODO(zezhao): Support TP > EP > 1 after implementing local reduce within
  // each expert's tensor-parallel group. Multi-node EP currently requires EP == TP.
  if (parallel_config.expert_world_size > 1 &&
      parallel_config.expert_parallel_size != parallel_config.tensor_parallel_size) {
    KLLM_THROW(fmt::format(
        "Multi-node expert parallelism (expert_world_size={}) requires expert_para_size ({}) "
        "to equal tensor_para_size ({}); local reduce for expert tensor parallelism is not supported yet.",
        parallel_config.expert_world_size, parallel_config.expert_parallel_size, parallel_config.tensor_parallel_size));
  }

#if defined(HAS_SM120) || defined(HAS_SM120A)
  ResolveMoeTensorParallelSize(parallel_config.tensor_parallel_size, parallel_config.expert_parallel_size);
  if (model_config.moe != nullptr && model_config.quant != nullptr && model_config.quant->expert_dtype == "fp4") {
    const auto backend = runtime_config_.fp4_moe_backend;
    const bool w4a4 = backend == FP4HummingW4A4 || backend == FP4HummingFusedW4A4;
    if (w4a4 || backend == FP4HummingW4A8) {
      const size_t moe_tp = parallel_config.tensor_parallel_size / parallel_config.expert_parallel_size;
      if (moe_tp > 1) {
        KLLM_CHECK_WITH_INFO(parallel_config.expert_world_size == 1 && parallel_config.attn_data_parallel_size == 1 &&
                                 runtime_config_.moe_all_to_all_mode == MoeAllToAllMode::DISABLED &&
                                 !runtime_config_.enable_load_eplb_config,
                             "Humming mixed MoE TP x EP requires single-node ADP1 without DeepEP or EPLB");
      }
      for (size_t layer = 0; layer < model_config.num_layer + model_config.num_nextn_predict_layers; ++layer) {
        ValidateHummingMoeShape(
            model_config.hidden_units, model_config.moe->moe_inter_size, model_config.NumRoutedExpertsForLayer(layer),
            model_config.NumExpertsPerTokForLayer(layer), parallel_config.tensor_parallel_size,
            parallel_config.expert_parallel_size, parallel_config.expert_world_size, w4a4 ? 128 : 64);
      }
    }
  }

#endif

  // Model parsing only discovers an EAGLE3 checkpoint. Resolve its target-dependent geometry after the
  // schedule switch and JSON target overrides are known, and only when the runtime will actually use it.
  if (IsEagle3Active(model_config.eagle3, batch_scheduler_config_.eagle3_step_num)) {
    Eagle3DraftConfig *eagle3_config = model_config.MutableEagle3DraftConfig();
    KLLM_CHECK_WITH_INFO(
        eagle3_config != nullptr,
        fmt::format("Model type '{}' cannot host an EAGLE3 draft: it has no owned draft config.", model_config.type));
    ParseEagle3DraftConfig(model_config.model_dir, model_config.num_layer, model_config.hidden_units,
                           model_config.vocab_size, *eagle3_config);
    model_config.eagle3 = eagle3_config;
  }

  if (cache_manager_config_.min_flexible_cache_num != 0 && model_config.use_qk_norm) {
    cache_manager_config_.min_flexible_cache_num = 0;
    KLLM_LOG_WARNING << "flexible cache and qk norm cannot be used together, set min_flexible_cache_num to 0";
  }

  // linear-attn（GDN/KDA）的 state 快照只能在 block_token_num 的整数倍上恢复（block_token_num 本身
  // 必须是 64 的倍数），而 flexible cache 会把 prefix_cache_len 推到块中间；此时恢复点与真正要处理的
  // token 错位，state 会算错，故两者互斥。
  if (cache_manager_config_.min_flexible_cache_num != 0 && model_config.use_linear_attn) {
    cache_manager_config_.min_flexible_cache_num = 0;
    KLLM_LOG_WARNING << "flexible cache cannot be used with linear-attn models (state snapshots restore only at "
                        "block boundaries), set min_flexible_cache_num to 0";
  }

  // Runtime mtp_step_num overrides the model's dspark_block_size
  if (auto *dsv4_cfg = dynamic_cast<DeepSeekV4Config *>(&model_config)) {
    auto &dspark_config = dsv4_cfg->dspark_config;
    if (dspark_config.dspark_block_size > 0) {
      if (batch_scheduler_config_.mtp_step_num == 0) {
        KLLM_LOG_INFO << "mtp_step_num=0 disables DSpark: clearing dspark_config.dspark_block_size (was "
                      << dspark_config.dspark_block_size << ") and target_layer_ids.";
        dspark_config.dspark_block_size = 0;
        dspark_config.dspark_target_layer_ids.clear();
      } else if (dspark_config.dspark_block_size != batch_scheduler_config_.mtp_step_num) {
        KLLM_LOG_INFO << "Overriding dspark_config.dspark_block_size " << dspark_config.dspark_block_size
                      << " with mtp_step_num=" << batch_scheduler_config_.mtp_step_num;
        dspark_config.dspark_block_size = batch_scheduler_config_.mtp_step_num;
      }
    }
  }

  // Qwen4-Exp 的 full-attention 层由 QSA 模块承载：其 K/V 与 sglang QKVParallelLinear
  // 同语义 —— kv head 数 < attn TP 时 kv head 在 TP 组内复制，每 rank 本地仍是整数个
  // kv head（Qwen4ExpWeightLoader 按 kv head 重载 k_proj/v_proj）。该组合是受支持的，
  // 因此不套用「kv head 必须能被 TP 整除」的通用约束；dense MHA 路径仍受该约束。
  const auto *qwen4_cfg = dynamic_cast<const Qwen4ExpConfig *>(&model_config);
  const bool qsa_kv_head_replicated = qwen4_cfg != nullptr && qwen4_cfg->qsa_config.enable;
  if (!qsa_kv_head_replicated &&
      (runtime_config_.parallel_basic_config.tensor_parallel_size > model_config.num_key_value_heads ||
       model_config.num_key_value_heads % runtime_config_.parallel_basic_config.tensor_parallel_size != 0) &&
      model_config.num_key_value_heads != 1) {
    KLLM_THROW(
        fmt::format("The size of key_value_heads cannot be evenly divided by the size of "
                    "runtime_config_.parallel_basic_config.tensor_parallel_size. "
                    "{} % {} != 0 ",
                    model_config.num_key_value_heads, runtime_config_.parallel_basic_config.tensor_parallel_size));
  }

  if (model_config.head_num % runtime_config_.parallel_basic_config.attn_tensor_parallel_size != 0) {
    KLLM_THROW(fmt::format("num_attention_heads ({}) must be divisible by attn_tensor_parallel_size ({})",
                           model_config.head_num, runtime_config_.parallel_basic_config.attn_tensor_parallel_size));
  }

  if (model_config.inter_size > 0 &&
      model_config.inter_size % runtime_config_.parallel_basic_config.tensor_parallel_size != 0) {
    KLLM_THROW(fmt::format("intermediate_size ({}) must be divisible by tensor_parallel_size ({})",
                           model_config.inter_size, runtime_config_.parallel_basic_config.tensor_parallel_size));
  }

  if (runtime_config_.parallel_basic_config.tensor_parallel_size <
          runtime_config_.parallel_basic_config.expert_parallel_size ||
      runtime_config_.parallel_basic_config.tensor_parallel_size %
              runtime_config_.parallel_basic_config.expert_parallel_size !=
          0) {
    KLLM_THROW(
        fmt::format("The size of runtime_config_.parallel_basic_config.tensor_parallel_size cannot be evenly divided "
                    "by the size of "
                    "runtime_config_.parallel_basic_config.expert_parallel_size. "
                    "{} % {} != 0 ",
                    runtime_config_.parallel_basic_config.tensor_parallel_size,
                    runtime_config_.parallel_basic_config.expert_parallel_size));
  }

  if (batch_scheduler_config_.max_token_len > 0) {
    if (batch_scheduler_config_.max_token_len > model_config.max_training_seq_len) {
      KLLM_LOG_WARNING << fmt::format(
          "The max_training_seq_len configured in the model's config.json is less than the "
          "max_token_len configured in the ksana yaml file. {} < {}, use {}",
          model_config.max_training_seq_len, batch_scheduler_config_.max_token_len, model_config.max_training_seq_len);
      runtime_config_.max_seq_len = model_config.max_training_seq_len;
    } else {
      runtime_config_.max_seq_len = batch_scheduler_config_.max_token_len;
    }
  } else {
    runtime_config_.max_seq_len = model_config.max_training_seq_len;
  }
  KLLM_LOG_INFO << "Set max_token_len to " << runtime_config_.max_seq_len;
  batch_scheduler_config_.max_token_len = runtime_config_.max_seq_len;

  if ((!batch_scheduler_config_.split_fuse_token_num ||
       !runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv) &&
      batch_scheduler_config_.max_step_token_num < batch_scheduler_config_.max_token_len) {
    KLLM_LOG_WARNING << fmt::format(
        "Reset max_step_token_num {} to max_token_len {}, since split fuse is not enabled or chunked KV is not "
        "supported",
        batch_scheduler_config_.max_step_token_num, batch_scheduler_config_.max_token_len);
    batch_scheduler_config_.max_step_token_num = batch_scheduler_config_.max_token_len;
  }

  if (batch_scheduler_config_.max_chunked_kv_tokens == 0) {
    // Set to max_step_token_num by default
    batch_scheduler_config_.max_chunked_kv_tokens = batch_scheduler_config_.max_step_token_num;
  }
  // max_chunked_kv_tokens must be at least max_seq_len so any single request
  // can fit in one chunk
  if (batch_scheduler_config_.max_chunked_kv_tokens < batch_scheduler_config_.max_token_len) {
    KLLM_LOG_WARNING << fmt::format(
        "Reset max_chunked_kv_tokens {} to max_token_len {} to ensure any single request can fit in one chunk",
        batch_scheduler_config_.max_chunked_kv_tokens, batch_scheduler_config_.max_token_len);
    batch_scheduler_config_.max_chunked_kv_tokens = batch_scheduler_config_.max_token_len;
  }

  // Align max_step_token_num to tp_size for even token distribution across ranks
  batch_scheduler_config_.max_step_token_num =
      RoundUp(batch_scheduler_config_.max_step_token_num, runtime_config_.parallel_basic_config.tensor_parallel_size);

  // KLLM_PCP_OPT_8CARD ("cp add-card"): MoE TP must shard on the CP GROUP's width, not the node's
  // full width, because routed experts are EP-partitioned per group (each CP group is an independent
  // tp4 replica). Otherwise ep=4 would compute tp/ep=2 (cross-group TP) and the humming triton
  // kernel would be fed the wrong inter_size. Flag off (or cp<=1): unchanged.
  size_t moe_tp_base = runtime_config_.parallel_basic_config.tensor_parallel_size;
  if (runtime_config_.parallel_basic_config.attn_cp_size > 1 &&
      runtime_config_.parallel_basic_config.deployment_mode == 1) {
    moe_tp_base /= runtime_config_.parallel_basic_config.attn_cp_size;
  }
  // moe_tp_base / expert_para_size floor-divides to 0 when expert_para_size > moe_tp_base (e.g. 8-card
  // add-card: moe_tp_base = tp/cp = 4, expert_para_size = 8 -> 0), which weight loading then feeds to
  // DivRoundUp as a zero divisor (SIGFPE). 0 here really means "no MoE TP shard" == 1, so clamp to 1.
  runtime_config_.parallel_basic_config.moe_tensor_para_size =
      std::max<size_t>(moe_tp_base / runtime_config_.parallel_basic_config.expert_parallel_size, 1);

  // Resolve setting.moe_backend.moe_impl now that the MoE parallelism is known.
#ifdef ENABLE_CUDA
  const int device_sm_version = GetCurrentDeviceSmVersion();
#else
  const int device_sm_version = 0;
#endif
  runtime_config_.moe_backend_config.use_hpc_moe =
      ResolveUseHpcMoe(runtime_config_.moe_backend_config.moe_impl_choice, model_config,
                       runtime_config_.parallel_basic_config.moe_tensor_para_size, runtime_config_.moe_all_to_all_mode,
                       device_sm_version);

  // Resolve setting.attn_backend.flash_attn_impl (auto -> hpc when the model fits the envelope).
  // Uses the REQUESTED kv-cache dtype string / block size: the resolved kv_cache_dtype is finalized
  // later in UpdateMembers, whose fp8 downgrade guard reads this resolved flag back.
  runtime_config_.attn_backend_config.use_hpc_attention = ResolveUseHpcAttention(
      runtime_config_.attn_backend_config.flash_attn_impl_choice, model_config,
      runtime_config_.attn_backend_config.kv_cache_dtype_str,
      block_manager_config_.device_allocator_config.block_token_num, device_sm_version,
      runtime_config_.attn_backend_config.enable_blocked_multi_token_forwarding_kv,
      runtime_config_.attn_backend_config.use_flashinfer_for_decode, batch_scheduler_config_.mtp_step_num);

  runtime_config_.inter_data_type = model_config.weight_data_type;
  // The xbf16 ("fast bf16") MLA attention path only applies to the bf16 compute path. Force the
  // switch off for any other inter_data_type so downstream (Kunlun) layers never take the
  // (unimplementable) xbf16 branch. Gated here — the earliest point where both the yaml switch and
  // inter_data_type are known — so every layer sees a consistent, already-resolved value.
  if (runtime_config_.enable_fast_xbfp16_attn && runtime_config_.inter_data_type != DataType::TYPE_BF16) {
    KLLM_LOG_WARNING << "enable_fast_xbfp16_attn requested but inter_data_type is not BF16; disabling it.";
    runtime_config_.enable_fast_xbfp16_attn = false;
  }
  // GDN INT8 投影（setting.global.enable_gdn_int8）只建立在昆仑的 klx_int8_scaled_mm 上，而该
  // kernel 只有 bf16/fp16 激活的实例化（KunlunInt8MatMulLayer::Forward 的 DISPATCH_BY_2_DTYPE）。
  // 同上一段：在这里（yaml 开关与 inter_data_type 都已知的最早点）解析成一致的终值，避免下游
  // 各层看到不同状态。FP8 模型另在权重加载期按权重 dtype 跳过（那边才拿得到 dtype）。
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_gdn_int8 && runtime_config_.inter_data_type != DataType::TYPE_BF16 &&
      runtime_config_.inter_data_type != DataType::TYPE_FP16) {
    KLLM_LOG_WARNING << "enable_gdn_int8 requested but inter_data_type is neither BF16 nor FP16; disabling it.";
    runtime_config_.enable_gdn_int8 = false;
  }
#else
  if (runtime_config_.enable_gdn_int8) {
    KLLM_LOG_WARNING << "enable_gdn_int8 is Kunlun-only (klx_int8_scaled_mm); disabling it.";
    runtime_config_.enable_gdn_int8 = false;
  }
#endif
  // MLP INT8（setting.global.enable_mlp_int8）与 GDN 那条共用同一个 kernel
  // （klx_int8_scaled_mm / KunlunInt8MatMulLayer），约束完全一样，照抄一遍。
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_mlp_int8 && runtime_config_.inter_data_type != DataType::TYPE_BF16 &&
      runtime_config_.inter_data_type != DataType::TYPE_FP16) {
    KLLM_LOG_WARNING << "enable_mlp_int8 requested but inter_data_type is neither BF16 nor FP16; disabling it.";
    runtime_config_.enable_mlp_int8 = false;
  }
#else
  if (runtime_config_.enable_mlp_int8) {
    KLLM_LOG_WARNING << "enable_mlp_int8 is Kunlun-only (klx_int8_scaled_mm); disabling it.";
    runtime_config_.enable_mlp_int8 = false;
  }
#endif
  // lm_head INT8（setting.global.enable_lm_head_int8）：同上，共用同一个 kernel 与约束。
#ifdef ENABLE_KUNLUN
  if (runtime_config_.enable_lm_head_int8 && runtime_config_.inter_data_type != DataType::TYPE_BF16 &&
      runtime_config_.inter_data_type != DataType::TYPE_FP16) {
    KLLM_LOG_WARNING << "enable_lm_head_int8 requested but inter_data_type is neither BF16 nor FP16; disabling it.";
    runtime_config_.enable_lm_head_int8 = false;
  }
#else
  if (runtime_config_.enable_lm_head_int8) {
    KLLM_LOG_WARNING << "enable_lm_head_int8 is Kunlun-only (klx_int8_scaled_mm); disabling it.";
    runtime_config_.enable_lm_head_int8 = false;
  }
#endif
  // The xbf16 fast path's deferred full-batch merge writes 2*total_q*H*v_head elements
  // contiguously into hidden_buffer_1 (cast o_new‖o_prefix back to bf16 in ONE kernel;
  // see flash_mla_attention_layer.cpp:459-460). hidden_buffer_1 is sized at
  // max_token_num * H * (qk_nope + v_head) (forwarding_context.cpp:126, Kunlun's
  // kv_b_proj_combined dim), so in the worst case total_q == max_token_num the write fits
  // only if 2*v_head <= qk_nope + v_head, i.e. qk_nope_head_dim >= v_head_dim. A violation
  // would silently overflow hidden_buffer_1 at runtime — surface it here (fail fast) rather
  // than letting it manifest as a far-downstream buffer corruption. This is the only point
  // that has both the yaml switch and the MLA dims in scope.
  if (runtime_config_.enable_fast_xbfp16_attn && model_config.mla != nullptr) {
    KLLM_CHECK_WITH_INFO(
        model_config.mla->qk_nope_head_dim >= model_config.mla->v_head_dim,
        fmt::format("enable_fast_xbfp16_attn requires qk_nope_head_dim ({}) >= v_head_dim ({}) — "
                    "the deferred merge writes 2*H*v_head into hidden_buffer_1 (sized at H*(qk_nope+v_head)).",
                    model_config.mla->qk_nope_head_dim, model_config.mla->v_head_dim));
  }
  // TODO(robertyuan): These members should be removed from other configs
  runtime_config_.max_batch_size = batch_scheduler_config_.max_batch_size;
  if (runtime_config_.enable_cuda_graph && runtime_config_.cuda_graph_bs.empty()) {
    for (int bs = 1; bs <= static_cast<int>(runtime_config_.max_batch_size); ++bs) {
      runtime_config_.cuda_graph_bs.push_back(bs);
    }
    KLLM_LOG_INFO << "[XPU Graph] cuda_graph_bs defaulted to [1.." << runtime_config_.max_batch_size << "]";
  }
  runtime_config_.max_pp_batch_num = batch_scheduler_config_.max_pp_batch_num;
  runtime_config_.max_step_token_num = batch_scheduler_config_.max_step_token_num;
  runtime_config_.max_chunked_kv_tokens = batch_scheduler_config_.max_chunked_kv_tokens;
  runtime_config_.mtp_step_num = batch_scheduler_config_.mtp_step_num;
  runtime_config_.enable_adaptive_mtp = batch_scheduler_config_.enable_adaptive_mtp;
  runtime_config_.eagle3_step_num = batch_scheduler_config_.eagle3_step_num;
  runtime_config_.speculative_method = batch_scheduler_config_.speculative_method;
  runtime_config_.speculative_config = batch_scheduler_config_.speculative_config;
  runtime_config_.dflash_config = batch_scheduler_config_.dflash_config;
  runtime_config_.enable_async = batch_scheduler_config_.enable_async;
  runtime_config_.enable_executor_build_ahead = batch_scheduler_config_.enable_executor_build_ahead;
  runtime_config_.enable_speculative_decoding = batch_scheduler_config_.enable_speculative_decoding;

  runtime_config_.enable_non_contiguous_swa_mode = cache_manager_config_.enable_non_contiguous_swa_mode;
  if (runtime_config_.force_non_contiguous_swa_mode) {
    runtime_config_.enable_non_contiguous_swa_mode = true;
  }
  KLLM_LOG_INFO << fmt::format("enable_non_contiguous_swa_mode: {}, force_non_contiguous_swa_mode: {}",
                               runtime_config_.enable_non_contiguous_swa_mode,
                               runtime_config_.force_non_contiguous_swa_mode);

  runtime_config_.enable_batch_shared = cache_manager_config_.enable_batch_shared;
  runtime_config_.separate_prefill_decode = (connector_config_.group_role != GroupRole::NONE);
  runtime_config_.is_decode_only = (connector_config_.group_role == GroupRole::DECODE);
  // pd_v2 Decode is NOT decode-only: the local-bypass fast path
  // (PdV2DecodeHook::local_complete_threshold) runs prefill on this
  // node for short residuals. is_decode_only=true would let
  // SelectEffectiveStepTokenNum shrink the forwarding buffers
  // (mla_hidden_buffer / shared_buffer) to
  // max_batch_size * max_decode_tokens_per_req, which corrupts
  // local-bypass prefill — produces degenerate output where the model
  // echoes input tokens (memory K7). Override here.
  if (pd_v2_runtime_config_.is_pd_v2 && pd_v2_runtime_config_.group_role == GroupRole::DECODE) {
    runtime_config_.is_decode_only = false;
  }
  // KDA 的 state 快照只按"链式校验"的行序实现（MTP：一次 decode 送 1+mtp 个 token 顺序校验）。
  // EAGLE3 是树形校验、PTP 会插入占位 token，行序语义不同，快照会错位；这两种情况下必须连
  // prefix cache 一起关，否则就变成"只复用 KV 不恢复 state"，会静默算错。
  const bool kda_snapshot_unsupported_spec =
      batch_scheduler_config_.eagle3_step_num > 0 || batch_scheduler_config_.ptp_step_num > 0;
  if (model_config.use_linear_attn && model_config.kimi_linear != nullptr &&
      !model_config.kimi_linear->kda_layers.empty() && kda_snapshot_unsupported_spec) {
    if (cache_manager_config_.enable_prefix_caching) {
      KLLM_LOG_WARNING << "KDA state snapshot does not support EAGLE3/PTP yet; disabling prefix caching to avoid "
                          "reusing KV without restoring the linear-attn state. Set eagle3_step_num/ptp_step_num to 0 "
                          "to keep prefix caching for KDA models (chain MTP is supported).";
    }
    cache_manager_config_.enable_prefix_caching = false;
  }
  runtime_config_.enable_prefix_caching =
      cache_manager_config_.enable_prefix_caching || batch_scheduler_config_.split_fuse_token_num > 0;
  if (runtime_config_.enable_adaptive_mtp) {
    KLLM_CHECK_WITH_INFO(cache_manager_config_.enable_prefix_caching &&
                             runtime_config_.parallel_basic_config.attn_data_parallel_size == 1 &&
                             pipeline_config_.world_size == 1 && !runtime_config_.separate_prefill_decode,
                         "Adaptive DSpark cost profiling requires prefix caching, ADP=1, PP=1 and local prefill");
  }
  runtime_config_.enable_flexible_caching = cache_manager_config_.min_flexible_cache_num > 0;
  // D2D 快照开关：linear-attn 且 cache_manager 的 prefix cache 开（runtime 口径含 split-fuse，更宽）。
  linear_attn_model_ = model_config.use_linear_attn;
  runtime_config_.linear_attn_snapshot_enabled =
      model_config.use_linear_attn && cache_manager_config_.enable_prefix_caching;
  cache_manager_config_.linear_attn_sparse_snapshot_enabled = false;
  runtime_config_.linear_attn_prefill_snapshot_enabled = false;
#ifdef ENABLE_DCU
  cache_manager_config_.linear_attn_sparse_snapshot_enabled =
      runtime_config_.linear_attn_snapshot_enabled && model_config.gdn != nullptr &&
      (model_config.type == "qwen3_5_moe" || model_config.type == "qwen3_5_moe_text");
  runtime_config_.linear_attn_prefill_snapshot_enabled =
      cache_manager_config_.linear_attn_sparse_snapshot_enabled && batch_scheduler_config_.split_fuse_token_num == 0 &&
      batch_scheduler_config_.scheduler_type == SchedulerType::DEFAULT && !runtime_config_.separate_prefill_decode &&
      block_manager_config_.device_allocator_config.block_token_num % 64 == 0;
#endif
  cache_manager_config_.linear_attn_prefill_snapshot_enabled = runtime_config_.linear_attn_prefill_snapshot_enabled;

  // 快照只在块末发布 ⇒ split_fuse 必须按块对齐，否则 chunk 停在块中间、快照发不出去（报错不 round-down）。
  if (runtime_config_.linear_attn_snapshot_enabled && batch_scheduler_config_.split_fuse_token_num > 0) {
    const size_t block_token_num = block_manager_config_.device_allocator_config.block_token_num;
    KLLM_CHECK_WITH_INFO(batch_scheduler_config_.split_fuse_token_num % block_token_num == 0,
                         fmt::format("linear-attn prefix cache requires split_fuse_token_num ({}) to be a multiple of "
                                     "block_token_num ({}); set yaml setting.batch_scheduler.split_fuse_token_num "
                                     "to {} or any multiple.",
                                     batch_scheduler_config_.split_fuse_token_num, block_token_num, block_token_num));
  }

#ifndef ENABLE_DCU
  // Re-check after model-specific prefix and speculative settings are finalized.
  if (runtime_config_.enable_cuda_graph &&
      DisableCudaGraphForPrefixOrSplitFuse(runtime_config_.enable_prefix_caching,
                                           batch_scheduler_config_.split_fuse_token_num)) {
    KLLM_LOG_WARNING << "[XPU Graph] enable_cuda_graph conflicts with prefix cache / "
                        "split-fuse; disabling graph.";
    runtime_config_.enable_cuda_graph = false;
    runtime_config_.cuda_graph_bs.clear();
  }
  if (runtime_config_.enable_cuda_graph && DisableCudaGraphForSpeculative(batch_scheduler_config_)) {
    KLLM_LOG_WARNING << "[XPU Graph] enable_cuda_graph conflicts with speculative decoding; disabling graph.";
    runtime_config_.enable_cuda_graph = false;
    runtime_config_.cuda_graph_bs.clear();
  }

#endif

  // Propagate SWA sliding_window_size from DeepSeek v4 model config.
  if (model_config.dsv4_attn != nullptr) {
    cache_manager_config_.sliding_window_size = model_config.dsv4_attn->sliding_window;
  } else if (model_config.use_linear_attn) {
    // linear-attn：SWA 块存 state 快照、不是滑动窗口，故窗口取 1；快照关掉时该池没有消费者，
    // 窗口取 0 让缓存管理器不建 SWA 分配器（也就不会为它预留显存）。
    cache_manager_config_.sliding_window_size = runtime_config_.linear_attn_snapshot_enabled ? 1 : 0;
  }
  FinalizeSwaEncoderReplayConfig(model_config);
  cache_manager_config_.enable_request_private_swa = runtime_config_.enable_decoder_swa_bounded_replay;
  // Mirror the *effective* encoder-replay flag: CacheManager reserves physical SWA block 0 for the replay zero
  // row under exactly this condition, so the Kunlun attention metadata must not map below-floor columns to row 0
  // (nor clear it) when the reservation is off.
  runtime_config_.enable_swa_encoder_replay = cache_manager_config_.enable_swa_encoder_replay;
  if (runtime_config_.enable_decoder_swa_bounded_replay) {
    KLLM_CHECK_WITH_INFO(!runtime_config_.enable_non_contiguous_swa_mode,
                         "decoder SWA bounded replay requires contiguous SWA blocks");
    KLLM_CHECK_WITH_INFO(!runtime_config_.separate_prefill_decode,
                         "decoder SWA bounded replay does not support PD disaggregation yet");
    KLLM_CHECK_WITH_INFO(!runtime_config_.enable_flexible_caching,
                         "decoder SWA bounded replay does not support flexible cache copies yet");
    KLLM_CHECK_WITH_INFO(cache_manager_config_.enable_prefix_caching,
                         "decoder SWA bounded replay requires enable_auto_prefix_cache so request-private SWA "
                         "bindings are managed by PrefixCacheManager");
    // Approximate late-layer SWA must not be persisted as an exact shared prefix.
    KLLM_CHECK_WITH_INFO(cache_manager_config_.enable_swa_encoder_replay,
                         "decoder SWA bounded replay requires enable_swa_encoder_replay to rebuild private SWA "
                         "and preserve shared FA cache");
  }

  // GLM-5.3-Flash keeps KDA conv/recurrent state, including MTP version rows, in
  // the shared attention metadata. The legacy Mamba pool is unused. Drop it only
  // while prefix cache is on, so the off path keeps today's reservation. Other
  // models keep the ratio from yaml.
  if (model_config.type == "glm5_next" && cache_manager_config_.enable_prefix_caching) {
    batch_scheduler_config_.mamba_block_num_ratio = 0.0f;
  }

  return Status();
}

void ScheduleConfigParser::FinalizeSwaEncoderReplayConfig(const BaseModelConfig &model_config) {
  // 缺 prefix / window / block 或两个近似算法同时开时强制关闭，进程不 abort。
  if (!cache_manager_config_.enable_swa_encoder_replay) {
    return;
  }
  const bool both_approx =
      cache_manager_config_.enable_swa_encoder_replay && cache_manager_config_.enable_swa_approx_alt;
  if (!cache_manager_config_.enable_prefix_caching || cache_manager_config_.sliding_window_size == 0 ||
      cache_manager_config_.block_token_num == 0 || both_approx) {
    KLLM_LOG_WARNING << "disable swa encoder replay, prefix_caching=" << cache_manager_config_.enable_prefix_caching
                     << ", sliding_window_size=" << cache_manager_config_.sliding_window_size
                     << ", block_token_num=" << cache_manager_config_.block_token_num
                     << ", enable_swa_approx_alt=" << cache_manager_config_.enable_swa_approx_alt;
    cache_manager_config_.enable_swa_encoder_replay = false;
    if (both_approx) {
      cache_manager_config_.enable_swa_approx_alt = false;
    }
    return;
  }

  // DeepSeek-V4.1: ratio-1/2 compression pairs tokens, so the replay window must start on an even
  // boundary; non-contiguous SWA mode is rejected by the V4.1 MQA flash path (KLLM_CHECK). Neither
  // can be repaired at runtime, so the feature is switched off instead of aborting the process.
  // Read the *effective* runtime flag: FORCE_NON_CONTIGUOUS_SWA=1 forces it on in the runtime config
  // (assigned before this finalize step), so a yaml-only read would keep the switch on and let the
  // MQA KLLM_CHECK abort the process instead of degrading gracefully.
  if (model_config.dsv41_attn != nullptr) {
    const bool odd_block = cache_manager_config_.block_token_num % 2 != 0;
    const bool non_contiguous = runtime_config_.enable_non_contiguous_swa_mode;
    if (odd_block || non_contiguous) {
      KLLM_LOG_WARNING << "disable swa encoder replay for deepseek_v41, block_token_num="
                       << cache_manager_config_.block_token_num << ", enable_non_contiguous_swa_mode=" << non_contiguous
                       << ", force_non_contiguous_swa_mode=" << runtime_config_.force_non_contiguous_swa_mode;
      cache_manager_config_.enable_swa_encoder_replay = false;
    }
  }
}

void ScheduleConfigParser::InitializeKVCacheConfigs(const BaseModelConfig &model_config,
                                                    const PipelineConfig &pipeline_config,
                                                    std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  const auto kv_cache_layout = block_cache_layout->GetBlockCacheLayout("kv-cache");
  runtime_config_.attn_backend_config.block_size = kv_cache_layout->GetBlockCacheSize();
  runtime_config_.attn_backend_config.layer_num_per_block = kv_cache_layout->GetLayerNumPerBlock();
  // The flat KV block id is scaled by the *occupied* planes (see AppendFlatKVCacheBlkIds).
  runtime_config_.attn_backend_config.full_attention_layer_num = kv_cache_layout->FullAttentionLayerNum();
  KLLM_LOG_INFO << fmt::format("kv-cache layout: block_size={}, layer_num_per_block={}, full_attention_layer_num={}",
                               runtime_config_.attn_backend_config.block_size,
                               runtime_config_.attn_backend_config.layer_num_per_block,
                               runtime_config_.attn_backend_config.full_attention_layer_num);

  // The Draft layout is a separate physical pool; keep its block size out of
  // attn_backend_config.block_size, which describes Target addressing only.
  if (block_cache_layout->IsBlockCacheTypeExist("draft-kv-cache")) {
    block_manager_config_.draft_device_allocator_config.block_size =
        block_cache_layout->GetBlockCacheLayout("draft-kv-cache")->GetBlockCacheSize();
    block_manager_config_.draft_device_allocator_config.block_token_num =
        runtime_config_.attn_backend_config.block_token_num;
    block_manager_config_.draft_device_allocator_config.device = MemoryDevice::MEMORY_DEVICE;
  }

  // Store SWA block size if the "SWA-cache" layout is registered (DeepSeek-V4 models).
  if (block_cache_layout->IsBlockCacheTypeExist("SWA-cache")) {
    block_manager_config_.swa_device_allocator_config.block_size =
        block_cache_layout->GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize();
    block_manager_config_.swa_device_allocator_config.device = MemoryDevice::MEMORY_DEVICE;
  }

  // Store Mamba state block size and backend capacity if the "mamba-state" layout is registered.
  if (block_cache_layout->IsBlockCacheTypeExist("mamba-state")) {
    block_manager_config_.mamba_device_allocator_config.block_size =
        block_cache_layout->GetBlockCacheLayout("mamba-state")->GetBlockCacheSize();
    block_manager_config_.mamba_device_allocator_config.device = MemoryDevice::MEMORY_DEVICE;
  }

#ifdef ENABLE_KUNLUN
  block_manager_config_.int8_sidecar_block_size = 0;
  if (model_config.type == "glm5_next" && Glm5Int8KvEnabled() && model_config.mla != nullptr &&
      Glm5Int8MixedApplies(model_config.mla->kv_lora_rank, model_config.mla->qk_rope_head_dim)) {
    const size_t node_layers = kv_cache_layout->GetLayerNumPerBlock();
    size_t dsa_layers = 0;
    for (size_t l = 0; l < node_layers; ++l) {
      if (kv_cache_layout->GetKvCacheLayerOffsets(static_cast<int32_t>(l), "attention").k_offset != 0) {
        ++dsa_layers;
      }
    }
    // MTP maintains a second sidecar pool on the speculative draft slot covering NextN layers only.
    size_t draft_dsa_layers = 0;
    if (batch_scheduler_config_.mtp_step_num > 0 && model_config.num_nextn_predict_layers > 0 &&
        pipeline_config_.lower_nextn_layer_idx >= 0 &&
        node_layers > static_cast<size_t>(model_config.num_nextn_predict_layers)) {
      const size_t nextn_begin = node_layers - static_cast<size_t>(model_config.num_nextn_predict_layers);
      for (size_t l = nextn_begin; l < node_layers; ++l) {
        if (kv_cache_layout->GetKvCacheLayerOffsets(static_cast<int32_t>(l), "attention").k_offset != 0) {
          ++draft_dsa_layers;
        }
      }
    }
    block_manager_config_.int8_sidecar_block_size = (dsa_layers + draft_dsa_layers) *
                                                    runtime_config_.attn_backend_config.block_token_num *
                                                    Glm5Int8MixedTokenBytes(model_config.mla->kv_lora_rank);
  }
#endif
}

Status ScheduleConfigParser::InitializeBlockManagerConfig(const BaseModelConfig &model_config,
                                                          std::shared_ptr<BaseModelCacheLayout> block_cache_layout) {
  if (pipeline_config_.lower_layer_idx < 0 || pipeline_config_.upper_layer_idx < 0) {
    pipeline_config_.lower_layer_idx = 0;
    pipeline_config_.upper_layer_idx = model_config.num_layer - 1;
    if (model_config.num_nextn_predict_layers != 0 && batch_scheduler_config_.mtp_step_num > 0) {
      pipeline_config_.lower_nextn_layer_idx = model_config.num_layer;
      pipeline_config_.upper_nextn_layer_idx = model_config.num_layer + model_config.num_nextn_predict_layers - 1;
    } else if (runtime_config_.eagle3_step_num > 0) {
      // The draft head occupies the nextn range as a single layer, whatever eagle3_step_num is: the draft
      // is one physical layer run repeatedly, not one layer per speculated token. Reusing the nextn range
      // means ModelInput, ModelInstance::GetLayerNum and the attention local-index mapping account for the
      // draft without changes.
      pipeline_config_.lower_nextn_layer_idx = model_config.num_layer;
      pipeline_config_.upper_nextn_layer_idx = model_config.num_layer;
    }
  }

  InitializeKVCacheConfigs(model_config, pipeline_config_, block_cache_layout);

  block_manager_config_.host_allocator_config.block_size = runtime_config_.attn_backend_config.block_size;
  block_manager_config_.device_allocator_config.block_size = runtime_config_.attn_backend_config.block_size;

  block_manager_config_.host_allocator_config.device = MemoryDevice::MEMORY_HOST;
  block_manager_config_.device_allocator_config.device = MemoryDevice::MEMORY_DEVICE;

  // The default block number, will be overwrited through memory usage.
  block_manager_config_.host_allocator_config.blocks_num = 512 * 10;
  block_manager_config_.device_allocator_config.blocks_num = 512;

  return Status();
}

Status ScheduleConfigParser::GetBatchSchedulerConfig(BatchSchedulerConfig &batch_scheduler_config) {
  batch_scheduler_config = batch_scheduler_config_;
  return Status();
}

void ScheduleConfigParser::SetBatchSchedulerConfig(BatchSchedulerConfig &batch_scheduler_config) {
  batch_scheduler_config_ = batch_scheduler_config;
  runtime_config_.enable_executor_build_ahead = batch_scheduler_config_.enable_executor_build_ahead;
  runtime_config_.max_pp_batch_num = batch_scheduler_config_.max_pp_batch_num;
}

Status ScheduleConfigParser::GetCacheManagerConfig(CacheManagerConfig &cache_manager_config) {
  cache_manager_config = cache_manager_config_;
  return Status();
}

void ScheduleConfigParser::SetCacheManagerConfig(CacheManagerConfig &cache_manager_config) {
  cache_manager_config_ = cache_manager_config;
}

void ScheduleConfigParser::SetPipelineConfig(const PipelineConfig &pipeline_config) {
  KLLM_CHECK_WITH_INFO(pipeline_config.world_size > 0, "pipeline world_size should be bigger than 0");
  pipeline_config_ = pipeline_config;
  const bool should_derive_event_driven_plan_count =
      !batch_scheduler_config_.max_pp_batch_num_explicitly_set &&
      batch_scheduler_config_.scheduler_type == SchedulerType::EVENT_DRIVEN;
  if (should_derive_event_driven_plan_count) {
    batch_scheduler_config_.max_pp_batch_num =
        pipeline_config.world_size + static_cast<size_t>(batch_scheduler_config_.enable_executor_build_ahead);
  }
  const bool pp_balance_has_only_one_plan =
      batch_scheduler_config_.max_pp_batch_num == 1 && batch_scheduler_config_.pp_multibatch_wb_strategy.enable;
  if (pp_balance_has_only_one_plan) {
    KLLM_LOG_WARNING << "Disable pp balance since max_pp_batch_num is 1.";
    batch_scheduler_config_.pp_multibatch_wb_strategy.enable = false;
  }
  // The bucketed PP balance path never advances the schedule step that the decode-only interval counts.
  KLLM_CHECK_WITH_INFO(
      batch_scheduler_config_.prefill_decode_interval == 0 || !batch_scheduler_config_.pp_multibatch_wb_strategy.enable,
      "setting.batch_scheduler.prefill_decode_interval is not supported with "
      "setting.batch_scheduler.pp_multibatch_wb_strategy (bucketed scheduling)");
  runtime_config_.max_pp_batch_num = batch_scheduler_config_.max_pp_batch_num;
}

Status ScheduleConfigParser::GetBlockManagerConfig(BlockManagerConfig &block_manager_config) {
  block_manager_config = block_manager_config_;
  return Status();
}

void ScheduleConfigParser::SetBlockManagerConfig(const BlockManagerConfig &block_manager_config) {
  block_manager_config_ = block_manager_config;
}

Status ScheduleConfigParser::GetRuntimeConfig(RuntimeConfig &runtime_config) {
  runtime_config = runtime_config_;
  return Status();
}

size_t ScheduleConfigParser::CalculateSwaBlockNumber(bool include_prefix) const {
  // 远端缓存和 PD 可保留本地 batch 上界以外的历史；linear-attn 使用状态快照池。
  // 这些模式及 direct cache 使用配置比例，无法由本地请求数推算固定页数。
  if (linear_attn_model_ || !cache_manager_config_.enable_prefix_caching ||
      cache_manager_config_.sliding_window_size == 0 ||
      block_manager_config_.swa_device_allocator_config.block_size == 0 ||
      !global_cache_connector_config_.service_endpoint.empty() || runtime_config_.separate_prefill_decode) {
    return 0;
  }
  size_t step_depth = 1;
  if (batch_scheduler_config_.enable_executor_build_ahead) {
    step_depth = 3;
  } else if (batch_scheduler_config_.enable_async ||
             batch_scheduler_config_.scheduler_type == SchedulerType::EVENT_DRIVEN) {
    step_depth = 2;
  }
  const size_t extra_kv_tokens =
      std::max(runtime_config_.spec_extra_kv_tokens,
               SpeculativeRegistry::Get().Aggregate(batch_scheduler_config_).extra_token_capacity);
  const size_t batch = batch_scheduler_config_.max_batch_size;
  const size_t plans = batch_scheduler_config_.max_pp_batch_num;
  const size_t page_tokens = cache_manager_config_.block_token_num;
  KLLM_CHECK_WITH_INFO(page_tokens > 0, "SWA block_token_num must be positive");
  const size_t window_pages = DivRoundUp(cache_manager_config_.sliding_window_size, page_tokens);
  // 活跃请求保留窗口和草稿尾部，并分别计入未满页。
  const size_t held_pages = batch * plans * (window_pages + 2 + DivRoundUp(extra_kv_tokens, page_tokens));
  const size_t step_pages = plans * step_depth * DivRoundUp(batch_scheduler_config_.max_step_token_num, page_tokens);
  // 对齐 SGLang 默认保留 4 * 本地并发数条 Prefix 尾部的策略，避免复用的窗口被活跃请求挤出。
  // 按本池的页对齐窗口计费，整池保留一次，不随在途批次数重复增加。
  constexpr size_t prefix_tails_per_request = 4;
  const size_t prefix_pages = include_prefix ? prefix_tails_per_request * batch * window_pages : 0;
  const size_t zero_page =
      cache_manager_config_.enable_swa_encoder_replay || cache_manager_config_.enable_request_private_swa ? 1 : 0;
  return held_pages + step_pages + prefix_pages + zero_page;
}

float ScheduleConfigParser::CalculateSwaBlockRatio(size_t device_memory_size, size_t kv_block_size) const {
  const size_t swa_blocks = CalculateSwaBlockNumber(true);
  if (swa_blocks == 0) return 0.1f;
  const size_t swa_bytes = swa_blocks * block_manager_config_.swa_device_allocator_config.block_size;
  KLLM_CHECK_WITH_INFO(device_memory_size >= swa_bytes + 2 * kv_block_size,
                       "SWA budget exceeds available device memory");
  // 换算时少计一个主 KV 页，给浮点比例取整留出空间。
  const size_t kv_blocks = (device_memory_size - swa_bytes) / kv_block_size - 1;
  return static_cast<float>(swa_blocks) / static_cast<float>(kv_blocks);
}

void ScheduleConfigParser::CheckSwaBlockNumber() const {
  const size_t required = CalculateSwaBlockNumber(false);
  const size_t available = block_manager_config_.swa_device_allocator_config.blocks_num;
  KLLM_CHECK_WITH_INFO(
      available >= required,
      fmt::format("SWA pool has {} blocks but batch/step/window require {} blocks", available, required));
}

Status ScheduleConfigParser::CalculateBlockNumber(size_t device_free, size_t device_total) {
  size_t host_total, host_free;
  Status status = GetHostMemoryInfo(&host_free, &host_total);
  if (!status.OK()) {
    return status;
  }

  KLLM_LOG_INFO << "Get memory info, host_total:" << host_total << ", host_free:" << host_free
                << ", device_total:" << device_total << ", device_free:" << device_free
                << ", block_device_memory_ratio:" << block_manager_config_.block_device_memory_ratio
                << ", reserved_device_memory_ratio:" << block_manager_config_.reserved_device_memory_ratio
                << ", block_host_memory_factor:" << block_manager_config_.block_host_memory_factor;

  KLLM_CHECK_WITH_INFO(block_manager_config_.reserved_device_memory_ratio > 0.0,
                       "reserved_device_memory_ratio must be large than 0.0");
  KLLM_CHECK_WITH_INFO(block_manager_config_.block_host_memory_factor >= 0.0, "block_host_memory_factor should >= 0.0");

  const size_t alignment_bytes = 8;
  size_t device_block_memory_size = 0;
  if (block_manager_config_.block_device_memory_ratio >= 0.0) {
    device_block_memory_size =
        DivRoundDown(std::min((static_cast<size_t>(device_total * block_manager_config_.block_device_memory_ratio)),
                              device_free),
                     alignment_bytes) *
        alignment_bytes;
  } else {
    size_t reserved_memory_size = 0;
    float device_reserved_ratio = block_manager_config_.reserved_device_memory_ratio;
    reserved_memory_size = DivRoundUp((device_total * device_reserved_ratio), alignment_bytes) * alignment_bytes;

    device_block_memory_size =
        DivRoundDown((reserved_memory_size < device_free ? device_free - reserved_memory_size : 0ul), alignment_bytes) *
        alignment_bytes;
  }

  const float block_host_memory_ratio = 0.8;
  size_t host_block_memory_size =
      DivRoundDown(
          static_cast<size_t>(std::min(device_block_memory_size * block_manager_config_.block_host_memory_factor,
                                       host_free * block_host_memory_ratio)),
          alignment_bytes) *
      alignment_bytes;

  KLLM_LOG_INFO << "Get block memory info, host_free:" << host_block_memory_size
                << ", device_free:" << device_block_memory_size
                << ", block_size:" << block_manager_config_.host_allocator_config.block_size;

  // 每个主 KV 页配套 swa_block_num_ratio 个 SWA 页。
  // The effective memory cost per KV block is:
  //   kv_block_size + swa_block_num_ratio * swa_block_size
  // so that device_blocks_num = device_block_memory_size / effective_block_size.
  // The Mamba pool follows the same derivation: each KV block carries
  // mamba_block_num_ratio Mamba blocks of memory cost.
  const size_t swa_block_size = block_manager_config_.swa_device_allocator_config.block_size;
  const float mamba_block_num_ratio = batch_scheduler_config_.mamba_block_num_ratio;
  const size_t mamba_block_size = block_manager_config_.mamba_device_allocator_config.block_size;
  const size_t draft_block_size = block_manager_config_.draft_device_allocator_config.block_size;
  size_t effective_block_size = block_manager_config_.device_allocator_config.block_size;
#ifdef ENABLE_KUNLUN
  const size_t sidecar_block_size = block_manager_config_.int8_sidecar_block_size;
  if (sidecar_block_size > 0) {
    effective_block_size += sidecar_block_size;
    KLLM_LOG_INFO << "GLM5 int8 sidecar enabled: main_block_size="
                  << block_manager_config_.device_allocator_config.block_size
                  << ", sidecar_block_size=" << sidecar_block_size << ", effective_block_size=" << effective_block_size;
  }
#endif
  if (draft_block_size > 0) {
    // A Draft block is paired one-to-one with every Target block, so capacity
    // is computed once from the byte cost of the pair.
    effective_block_size += draft_block_size;
    KLLM_LOG_INFO << "EAGLE3 split KV pools: target_block_size="
                  << block_manager_config_.device_allocator_config.block_size
                  << ", draft_block_size=" << draft_block_size << ", effective_block_size=" << effective_block_size;
  }
  if (mamba_block_num_ratio > 0.0f && mamba_block_size > 0) {
    KLLM_CHECK_WITH_INFO(mamba_block_num_ratio < 1.0f, "mamba_block_num_ratio must be between 0 and 1");
    effective_block_size += static_cast<size_t>(mamba_block_num_ratio * static_cast<float>(mamba_block_size));
    KLLM_LOG_INFO << "Mamba enabled: mamba_block_num_ratio=" << mamba_block_num_ratio
                  << ", mamba_block_size=" << mamba_block_size << ", effective_block_size=" << effective_block_size;
  }

  // 保护页由分配器额外申请，每次计算都预留，不取决于比例是否已写回。
  size_t guard_bytes = block_manager_config_.device_allocator_config.block_size + draft_block_size;
#ifdef ENABLE_KUNLUN
  guard_bytes += sidecar_block_size;
#endif
  if (!(linear_attn_model_ && !runtime_config_.linear_attn_snapshot_enabled)) guard_bytes += swa_block_size;
  if (mamba_block_num_ratio > 0.0f) guard_bytes += mamba_block_size;
  KLLM_CHECK_WITH_INFO(guard_bytes < device_block_memory_size, "KV guard pages exceed available device memory");
  device_block_memory_size -= guard_bytes;
  if (batch_scheduler_config_.swa_block_num_ratio == -1.0f) {
    batch_scheduler_config_.swa_block_num_ratio =
        CalculateSwaBlockRatio(device_block_memory_size, effective_block_size);
  }
  // linear-attn 的 SWA 池只做状态快照宿主，快照关闭时不分配。
  const float swa_block_num_ratio = linear_attn_model_ && !runtime_config_.linear_attn_snapshot_enabled
                                        ? 0.0f
                                        : batch_scheduler_config_.swa_block_num_ratio;
  if (swa_block_num_ratio > 0.0f && swa_block_size > 0) {
    // 比例折算后的字节成本向上取整，避免逐页截断累计少算显存。
    effective_block_size += static_cast<size_t>(std::ceil(static_cast<double>(swa_block_num_ratio) * swa_block_size));
    KLLM_LOG_INFO << "SWA enabled: swa_block_num_ratio=" << swa_block_num_ratio << ", swa_block_size=" << swa_block_size
                  << ", effective_block_size=" << effective_block_size;
  }

  size_t device_blocks_num = device_block_memory_size / effective_block_size;
  size_t host_blocks_num = host_block_memory_size / block_manager_config_.host_allocator_config.block_size;
  KLLM_LOG_INFO << "Device blocks limit = " << device_blocks_num << "." << "Host blocks limit = " << host_blocks_num
                << ".";
  // Control max device_blocks_num through KLLM_MAX_DEVICE_BLOCKS
  const char *max_blocks_str = std::getenv("KLLM_MAX_DEVICE_BLOCKS");
  if (max_blocks_str != nullptr) {
    try {
      size_t max_device_blocks = std::stoull(max_blocks_str);
      if (max_device_blocks >= 1 && max_device_blocks <= device_blocks_num) {
        device_blocks_num = max_device_blocks;
        KLLM_LOG_INFO << "Using custom max device blocks limit: " << max_device_blocks;
      }
    } catch (const std::exception &e) {
    }
  }
  KLLM_LOG_INFO << "Reset device_blocks_num:" << device_blocks_num << ", host_block_num:" << host_blocks_num;

  // If the number of available device blocks is less than the launch threshold,
  // inference cannot be performed due to insufficient resources.
  if (device_blocks_num <= batch_scheduler_config_.launch_block_threshold) {
    KLLM_THROW("KsanaLLM has insufficient blocks available; unable to perform inference.");
  }

  size_t usable_tokens = (device_blocks_num - batch_scheduler_config_.launch_block_threshold) *
                         block_manager_config_.device_allocator_config.block_token_num;
  if (usable_tokens < batch_scheduler_config_.max_step_token_num) {
    KLLM_LOG_ERROR << fmt::format(
        "Since available device blocks are insufficient, max_step_token_num is reduced from {} to {}",
        batch_scheduler_config_.max_step_token_num, usable_tokens);
    batch_scheduler_config_.max_step_token_num = usable_tokens;
  }
  if (usable_tokens < batch_scheduler_config_.max_token_len) {
    KLLM_LOG_WARNING << fmt::format(
        "Unable to support configured max_token_len ({}), max available context length is {}",
        batch_scheduler_config_.max_token_len, usable_tokens);
  }

  block_manager_config_.device_allocator_config.blocks_num = device_blocks_num;
  block_manager_config_.host_allocator_config.blocks_num = host_blocks_num;

  // Derive both pools from the final capped count; calculating them
  // independently would break the shared block-ID invariant.
  if (draft_block_size > 0) {
    block_manager_config_.draft_device_allocator_config.blocks_num = device_blocks_num;
    KLLM_LOG_INFO << "EAGLE3 Draft device block num: " << device_blocks_num;
  }

  // Compute and store the SWA device block count.
  if (swa_block_num_ratio > 0.0f && swa_block_size > 0) {
    block_manager_config_.swa_device_allocator_config.blocks_num =
        GetSWADeviceBlockNum(device_blocks_num, swa_block_num_ratio);
    KLLM_LOG_INFO << "SWA device block num: " << block_manager_config_.swa_device_allocator_config.blocks_num;
  }

  // Compute and store the Mamba device block count (same derivation as SWA).
  if (mamba_block_num_ratio > 0.0f && mamba_block_size > 0) {
    block_manager_config_.mamba_device_allocator_config.blocks_num =
        static_cast<size_t>(static_cast<float>(device_blocks_num) * mamba_block_num_ratio);
    KLLM_LOG_INFO << "Mamba device block num: " << block_manager_config_.mamba_device_allocator_config.blocks_num;
  } else {
    block_manager_config_.mamba_device_allocator_config.blocks_num = 0;
  }

  CheckSwaBlockNumber();
  return Status();
}

Status ScheduleConfigParser::ResetPipelineBlockNumber() {
  // Get block number from pipeline config if in distributed mode.
  PipelineConfig pipeline_config;
  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config);

  size_t device_blocks_num = pipeline_config.device_block_num;
  size_t host_block_num = pipeline_config.host_block_num;

  KLLM_LOG_INFO << "Reset device_blocks_num:" << device_blocks_num << ", host_block_num:" << host_block_num;

  block_manager_config_.device_allocator_config.blocks_num = device_blocks_num;
  block_manager_config_.host_allocator_config.blocks_num = host_block_num;

  // Pipeline synchronization publishes only the Target count. Re-derive the
  // paired Draft pool from that synchronized value.
  if (block_manager_config_.draft_device_allocator_config.block_size > 0) {
    block_manager_config_.draft_device_allocator_config.blocks_num = device_blocks_num;
    KLLM_LOG_INFO << "Reset EAGLE3 Draft device block num: " << device_blocks_num;
  }

  // PP 同步后按已确定的比例计算 SWA 和 Mamba 页数。
  // linear-attn 的 SWA 池只做 state 快照宿主：快照关掉时没有消费者，不预留。
  const float swa_block_num_ratio = linear_attn_model_ && !runtime_config_.linear_attn_snapshot_enabled
                                        ? 0.0f
                                        : batch_scheduler_config_.swa_block_num_ratio;
  const size_t swa_block_size = block_manager_config_.swa_device_allocator_config.block_size;
  if (swa_block_num_ratio > 0.0f && swa_block_size > 0) {
    block_manager_config_.swa_device_allocator_config.blocks_num =
        GetSWADeviceBlockNum(device_blocks_num, swa_block_num_ratio);
    KLLM_LOG_INFO << "Reset SWA device block num: " << block_manager_config_.swa_device_allocator_config.blocks_num;
  }

  const float mamba_block_num_ratio = batch_scheduler_config_.mamba_block_num_ratio;
  const size_t mamba_block_size = block_manager_config_.mamba_device_allocator_config.block_size;
  if (mamba_block_num_ratio > 0.0f && mamba_block_size > 0) {
    block_manager_config_.mamba_device_allocator_config.blocks_num =
        static_cast<size_t>(static_cast<float>(device_blocks_num) * mamba_block_num_ratio);
    KLLM_LOG_INFO << "Reset Mamba device block num: " << block_manager_config_.mamba_device_allocator_config.blocks_num;
  } else {
    block_manager_config_.mamba_device_allocator_config.blocks_num = 0;
  }

  CheckSwaBlockNumber();
  return Status();
}

size_t ScheduleConfigParser::GetSWADeviceBlockNum(size_t device_blocks_num, float swa_block_num_ratio) const {
  const size_t ratio_blocks = static_cast<size_t>(static_cast<float>(device_blocks_num) * swa_block_num_ratio);
  // KDA（linear-attn）的 prefix cache 只是「借用」SWA 池存 state 快照，并不是真实 SWA 模型。
  // 真实 SWA 模型（DSV4 等）的池子必须保持原 ratio 语义，绝不能被下面的快照点公式裁剪，
  // 否则窗口块不够、输出直接出错。linear_attn_snapshot_enabled 由 UpdateModelConfig 派生
  // （use_linear_attn && enable_prefix_caching），早于 CalculateBlockNumber，这里可以直接用。
  if (!runtime_config_.linear_attn_snapshot_enabled) {
    return ratio_blocks;
  }
  // KDA 路径下 SWA 池一个槽对应一个 64-token FA 块的 state 快照（绑定是逐块的，见
  // SWACacheManager::GetAllocatableSWACache）。真正装得下 state 的位置是每个 prefill step 末，
  // 即每 split_fuse_token_num 个 token 一个，所以单请求的"有效快照"上限是
  // ceil(max_token_len / split_fuse_token_num)；乘以并发数就是稳态下需要同时驻留的快照量。
  //
  // 这是个容量上限而不是精确需求：逐块绑定仍会为中间块占槽，靠 LRU 换出。把池子压到这个数
  // 能省下几 GB 给 FA/KV 池（sf=8192 时不裁剪会有请求 OOM），代价是缓存树较大时换入换出变多。
  // 实测 500 条 marvis @0.7（命中 89.77%）在该容量下稳定。
  // split_fuse_token_num == 0 is a supported configuration (the example yaml uses it), but it must NOT be
  // replaced by max_step_tokens here: the parser resets max_step_token_num to max_token_len when split fuse is
  // off, so the stride would become the whole sequence, snapshot_points would collapse to 1 and the pool would
  // shrink to max_batch_size slots. Slots are bound per FA block, not per snapshot, so that pool cannot hold
  // even one request's working set (measured: 32 slots, thousands of "no free").
  const size_t snapshot_stride = batch_scheduler_config_.split_fuse_token_num;
  if (snapshot_stride == 0 || batch_scheduler_config_.max_token_len == 0) {
    return ratio_blocks;
  }
  const size_t snapshot_points = (batch_scheduler_config_.max_token_len + snapshot_stride - 1) / snapshot_stride;
  const size_t demand_blocks = static_cast<size_t>(batch_scheduler_config_.max_batch_size) * snapshot_points;
  if (demand_blocks > 0 && demand_blocks < ratio_blocks) {
    KLLM_LOG_INFO << "SWA pool trimmed by snapshot demand: demand_blocks=" << demand_blocks
                  << " (max_batch_size=" << batch_scheduler_config_.max_batch_size
                  << ", snapshot_points=" << snapshot_points << "), ratio_blocks=" << ratio_blocks;
    return demand_blocks;
  }
  return ratio_blocks;
}

size_t ScheduleConfigParser::GetTotalDeviceBlockNum() {
  return block_manager_config_.device_allocator_config.blocks_num;
}

size_t ScheduleConfigParser::GetTotalHostBlockNum() { return block_manager_config_.host_allocator_config.blocks_num; }

std::vector<int> ScheduleConfigParser::GetDataParaGroupDevices(int dp_id) {
  size_t device_count = runtime_config_.parallel_basic_config.tensor_parallel_size;
  size_t group_device_count = device_count / runtime_config_.parallel_basic_config.attn_data_parallel_size;

  std::vector<int> group_devices;
  for (size_t i = 0; i < group_device_count; ++i) {
    group_devices.push_back(dp_id * group_device_count + i);
  }

  return group_devices;
}

bool ScheduleConfigParser::IsPrefixCachingEnabled() { return cache_manager_config_.enable_prefix_caching; }

size_t ScheduleConfigParser::GetTransferLayerChunkSize() { return batch_scheduler_config_.transfer_layer_chunk_size; }

void ScheduleConfigParser::InitializeExpertParallelConfig() {
  const char *const expert_master_host = std::getenv("EXPERT_MASTER_HOST");
  const char *const expert_master_port = std::getenv("EXPERT_MASTER_PORT");
  const char *const expert_node_rank = std::getenv("EXPERT_NODE_RANK");
  const char *const use_tcp_data_channel = std::getenv("USE_TCP_DATA_CHANNEL");

  ExpertParallelConfig expert_parallel_config;
  GetExpertParallelConfig(expert_parallel_config);
  expert_parallel_config.expert_node_rank = expert_node_rank ? std::stoi(expert_node_rank) : 0;
  expert_parallel_config.expert_para_size = runtime_config_.parallel_basic_config.expert_parallel_size;
  expert_parallel_config.expert_tensor_para_size = runtime_config_.parallel_basic_config.tensor_parallel_size /
                                                   runtime_config_.parallel_basic_config.expert_parallel_size;
  expert_parallel_config.global_expert_para_size =
      expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
  if (expert_parallel_config.expert_world_size > 1) {
    if (!expert_master_host || !expert_master_port) {
      throw std::runtime_error(
          "The environment variable MASTER_HOST and MASTER_PORT must be set in distributed expert parallel mode.");
    }
  }

  expert_parallel_config.expert_master_host = expert_master_host ? expert_master_host : "";
  expert_parallel_config.expert_master_port = expert_master_port ? std::stoi(expert_master_port) : 0;

  if (use_tcp_data_channel && strcmp(use_tcp_data_channel, "1") == 0) expert_parallel_config_.use_tcp = true;

  KLLM_LOG_INFO << "InferenceService initialize expert parallel config, expert_master_host:"
                << expert_parallel_config.expert_master_host
                << ", expert_master_port:" << expert_parallel_config.expert_master_port
                << ", expert_world_size:" << expert_parallel_config.expert_world_size
                << ", expert_para_size:" << expert_parallel_config.expert_para_size
                << ", global_expert_para_size:" << expert_parallel_config.global_expert_para_size
                << ", expert_node_rank:" << expert_parallel_config.expert_node_rank
                << ", use_tcp: " << expert_parallel_config.use_tcp;
  SetExpertParallelConfig(expert_parallel_config);
}

void ScheduleConfigParser::ParseEplbEnvConfig() {
  // Load EPLB-related environment variable configurations.
  const char *enable_dump_eplb = std::getenv("ENABLE_DUMP_EPLB");
  if (enable_dump_eplb) {
    std::string enable_dump_str(enable_dump_eplb);
    std::transform(enable_dump_str.begin(), enable_dump_str.end(), enable_dump_str.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    runtime_config_.enable_dump_eplb_data = (enable_dump_str == "true" || enable_dump_str == "1");
  }

  const char *dump_eplb_path = std::getenv("DUMP_EPLB_PATH");
  if (dump_eplb_path) {
    runtime_config_.dump_eplb_path = std::string(dump_eplb_path);
  } else {
    // Set default path: ~/.cache/KsanaLLM/EPLB/
    const char *home_dir = std::getenv("HOME");
    if (home_dir) {
      runtime_config_.dump_eplb_path = std::string(home_dir) + "/.cache/KsanaLLM/EPLB/";
    } else {
      runtime_config_.dump_eplb_path = ".cache/KsanaLLM/EPLB/";
    }
  }

  const char *eplb_config_path = std::getenv("EPLB_CONFIG_PATH");
  if (eplb_config_path) {
    runtime_config_.enable_load_eplb_config = true;
    runtime_config_.eplb_config_path = std::string(eplb_config_path);
  }

  KLLM_LOG_INFO << "EPLB Configuration - enable_dump_eplb_data: " << runtime_config_.enable_dump_eplb_data
                << ", dump_eplb_path: " << runtime_config_.dump_eplb_path
                << ", enable_load_eplb_config: " << runtime_config_.enable_load_eplb_config
                << ", eplb_config_path: " << runtime_config_.eplb_config_path;
}

void ScheduleConfigParser::ParseExpertLoadMonitorConfig(YamlReader &yaml_reader) {
  // GetRootNode() returns a copy and GetScalar() takes its node by value, so each lookup is independent.
  runtime_config_.enable_expert_load_monitor =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.expert_load_monitor.enable", false);
  runtime_config_.expert_load_monitor_interval_ms =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.expert_load_monitor.report_interval_ms",
                                    1000);
  runtime_config_.expert_load_monitor_top_n =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.expert_load_monitor.top_n", 32);
  runtime_config_.expert_load_monitor_report_layer_details = yaml_reader.GetScalar<bool>(
      yaml_reader.GetRootNode(), "setting.expert_load_monitor.report_layer_details", false);

  if (!runtime_config_.enable_expert_load_monitor) return;
  KLLM_CHECK_WITH_INFO(runtime_config_.expert_load_monitor_interval_ms >= 100,
                       "setting.expert_load_monitor.report_interval_ms must be >= 100");
  KLLM_CHECK_WITH_INFO(runtime_config_.expert_load_monitor_top_n >= 1,
                       "setting.expert_load_monitor.top_n must be >= 1");
#ifndef ENABLE_CUDA
  // The implementation is #ifdef ENABLE_CUDA, so this build parses the switch but collects nothing.
  KLLM_LOG_WARNING << "setting.expert_load_monitor.enable is true, but the expert load monitor is CUDA-only in "
                      "this build; it will collect no data.";
#endif
  KLLM_LOG_INFO << "Expert load monitor enabled, report_interval_ms: "
                << runtime_config_.expert_load_monitor_interval_ms
                << ", top_n: " << runtime_config_.expert_load_monitor_top_n
                << ", report_layer_details: " << runtime_config_.expert_load_monitor_report_layer_details;
}

void ScheduleConfigParser::ParseKunlunFastBfp16Fc(YamlReader &yaml_reader) {
#ifdef ENABLE_KUNLUN
  runtime_config_.use_fast_bfp16_fc =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.use_fast_bfp16_fc", true);
  // overwrite=1 so yaml is the source of truth (including explicit false).
  setenv("USE_FAST_BFP16_FC", runtime_config_.use_fast_bfp16_fc ? "1" : "0", 1);
  setenv("KSANA_USE_FAST_BFP16_FC", runtime_config_.use_fast_bfp16_fc ? "1" : "0", 1);
  // EnvFlagOn only treats 1/true/yes as on. Still unset on false so leftover "0" is not "present".
  if (runtime_config_.use_fast_bfp16_fc) {
    setenv("XSGL_INTERTYPE_BFP16", "1", 1);
  } else {
    unsetenv("XSGL_INTERTYPE_BFP16");
  }
  KLLM_LOG_INFO << "[Kunlun] use_fast_bfp16_fc=" << (runtime_config_.use_fast_bfp16_fc ? "true" : "false");
#else
  runtime_config_.use_fast_bfp16_fc =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global.use_fast_bfp16_fc", false);
#endif
}

void ScheduleConfigParser::InitIpcConfig(YamlReader &yaml_reader) {
  long_task_thread_num_ = yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.ipc.long_task_thread_num", 4);
  if (long_task_thread_num_ < 1) {
    KLLM_LOG_WARNING << "long_task_thread_num=" << long_task_thread_num_ << " < 1, clamp to 1";
    long_task_thread_num_ = 1;
  }

  // 写通道等待可写槽位的超时：worker 僵死时 engine 不再永久阻塞；<= 0 保留无限等待语义。
  // 非法值（非整数/超出 int 范围）不应让整个配置解析抛异常，这里降级为默认值并告警。
  // 默认 30 分钟：远大于长 prefill / LoadModel 等单步耗时，避免误判 worker 失联。
  constexpr int kDefaultWriteTimeoutMs = 30 * 60 * 1000;
  try {
    ipc_write_timeout_ms_ = static_cast<int64_t>(yaml_reader.GetScalar<int>(
        yaml_reader.GetRootNode(), "setting.ipc.write_timeout_ms", kDefaultWriteTimeoutMs));
  } catch (const std::exception &e) {
    ipc_write_timeout_ms_ = kDefaultWriteTimeoutMs;
    KLLM_LOG_WARNING << "invalid setting.ipc.write_timeout_ms (" << e.what() << "), fallback to "
                     << kDefaultWriteTimeoutMs;
  }
  if (ipc_write_timeout_ms_ <= 0) {
    KLLM_LOG_WARNING << "ipc write_timeout_ms=" << ipc_write_timeout_ms_ << " <= 0, keep unlimited write waiting";
  } else {
    KLLM_LOG_INFO << "ipc write_timeout_ms=" << ipc_write_timeout_ms_;
  }
}

void ScheduleConfigParser::AlignLongTaskAndFetchThreadNum() {
  // 未启用 global cache 时 fetch 仍为结构体默认值。不一致则两侧都抬到 max，
  // 保证 Query H2D stream 池与 long-task 并行度 1:1。
  int &fetch_thread_num = global_cache_connector_config_.fetch_thread_num;
  if (fetch_thread_num < 1) {
    KLLM_LOG_WARNING << "fetch_thread_num=" << fetch_thread_num << " < 1, clamp to 1";
    fetch_thread_num = 1;
  }
  if (fetch_thread_num != long_task_thread_num_) {
    const int yaml_long_task = long_task_thread_num_;
    const int yaml_fetch = fetch_thread_num;
    const int aligned = std::max(yaml_fetch, yaml_long_task);
    KLLM_LOG_WARNING << "long_task_thread_num=" << yaml_long_task << " and fetch_thread_num=" << yaml_fetch
                     << " differ; align both to " << aligned;
    long_task_thread_num_ = aligned;
    fetch_thread_num = aligned;
  }
  KLLM_LOG_INFO << "aligned long_task_thread_num=" << long_task_thread_num_
                << ", fetch_thread_num=" << fetch_thread_num;
}

void ScheduleConfigParser::InitGlobalCacheConnectorConfig(YamlReader &yaml_reader) {
  // yaml 未配 service_endpoint 则不启用；端口须与 serving --mooncake-*-port 对齐，由部署方保证。
  std::string endpoint = yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(),
                                                            "setting.global_cache_connector.service_endpoint", "");
  if (endpoint.empty()) {
    KLLM_LOG_INFO << "Global cache connector endpoint not configured, skipping.";
    return;
  }

  global_cache_connector_config_.service_endpoint = endpoint;
  global_cache_connector_config_.backend_type = yaml_reader.GetScalar<std::string>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.backend_type", "mooncake");
  // GET（全局 cache 查询）超时。查询在 prefill 的关键路径上同步等待，所以按"卡死上限"处理：
  // yaml 的 timeout_ms 是**硬上限**（实际生效预算按工作量动态推导，见 budget_* 配置），
  // 最终值必须 > 0 且不超过 kMaxGlobalCacheGetTimeoutMs，避免误配把请求路径拖死。
  // 默认值取测试标定值 1500ms 上浮约 30%（不配置也能直接用）。
  // 默认值/上限统一在 global_cache_connector_types.h 的 global_cache_defaults 里定义。
  constexpr int kDefaultGlobalCacheGetTimeoutMs = global_cache_defaults::kGetTimeoutMs;
  constexpr int kMaxGlobalCacheGetTimeoutMs = global_cache_defaults::kMaxGetTimeoutMs;
  int get_timeout_ms = yaml_reader.GetScalar<int>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.timeout_ms", kDefaultGlobalCacheGetTimeoutMs);
  if (get_timeout_ms <= 0) {
    KLLM_LOG_WARNING << "global_cache_connector.timeout_ms=" << get_timeout_ms << " is not positive, fallback to "
                     << kDefaultGlobalCacheGetTimeoutMs << "ms";
    get_timeout_ms = kDefaultGlobalCacheGetTimeoutMs;
  }
  if (get_timeout_ms > kMaxGlobalCacheGetTimeoutMs) {
    KLLM_LOG_WARNING << "global cache get timeout " << get_timeout_ms << "ms exceeds the upper bound "
                     << kMaxGlobalCacheGetTimeoutMs << "ms, clamped";
    get_timeout_ms = kMaxGlobalCacheGetTimeoutMs;
  }
  global_cache_connector_config_.timeout_ms = get_timeout_ms;
  KLLM_LOG_INFO << "global cache get timeout: " << get_timeout_ms << "ms (upper bound " << kMaxGlobalCacheGetTimeoutMs
                << "ms)";
  global_cache_connector_config_.max_retry =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.max_retry", 3);
  global_cache_connector_config_.fetch_thread_num =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.fetch_thread_num",
                                 global_cache_defaults::kFetchThreadNum);
  global_cache_connector_config_.role =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.global_cache_connector.role", "");
  if (!global_cache_connector_config_.role.empty() && global_cache_connector_config_.role != "prefill" &&
      global_cache_connector_config_.role != "decode") {
    KLLM_LOG_WARNING << "Unknown global cache connector role: '" << global_cache_connector_config_.role
                     << "', expected 'prefill', 'decode' or empty. Treating as standalone.";
    global_cache_connector_config_.role = "";
  }

  // 真实 Mooncake Store 配置字段
  global_cache_connector_config_.protocol =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.global_cache_connector.protocol", "tcp");
  global_cache_connector_config_.rdma_devices =
      yaml_reader.GetScalar<std::string>(yaml_reader.GetRootNode(), "setting.global_cache_connector.rdma_devices", "");
  global_cache_connector_config_.master_server_addr = yaml_reader.GetScalar<std::string>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.master_server_addr", "127.0.0.1:50051");
  global_cache_connector_config_.local_buffer_size =
      yaml_reader.GetScalar<size_t>(yaml_reader.GetRootNode(), "setting.global_cache_connector.local_buffer_size",
                                    global_cache_defaults::kLocalBufferSize);
  // Mooncake 侧超时：rpc_* 对应单次 master RPC；put_timeout_ms 是单次 put 操作预算
  // （get 操作预算复用上面的 timeout_ms）。
  global_cache_connector_config_.rpc_timeout_ms =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.rpc_timeout_ms", 3000);
  global_cache_connector_config_.rpc_connect_timeout_ms = yaml_reader.GetScalar<int>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.rpc_connect_timeout_ms", 1000);
  // 连接重试预算（补丁 0003）：0/0 = 只连一次、失败不等待。Mooncake 默认的
  // 3 次重试 + 每次 1s 等待会让 master 挂掉后一次 RPC 固定花 4.4s。
  global_cache_connector_config_.rpc_connect_retry_count = yaml_reader.GetScalar<int>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.rpc_connect_retry_count", 0);
  global_cache_connector_config_.rpc_reconnect_wait_ms =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.rpc_reconnect_wait_ms", 0);
  global_cache_connector_config_.put_timeout_ms = yaml_reader.GetScalar<int>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.put_timeout_ms", global_cache_defaults::kPutTimeoutMs);
  if (global_cache_connector_config_.rpc_timeout_ms < 0) {
    KLLM_LOG_WARNING << "rpc_timeout_ms < 0, clamp to 0 (use Mooncake default)";
    global_cache_connector_config_.rpc_timeout_ms = 0;
  }
  if (global_cache_connector_config_.rpc_connect_timeout_ms < 0) {
    KLLM_LOG_WARNING << "rpc_connect_timeout_ms < 0, clamp to 0 (use Mooncake default)";
    global_cache_connector_config_.rpc_connect_timeout_ms = 0;
  }
  if (global_cache_connector_config_.rpc_connect_retry_count < 0) {
    KLLM_LOG_WARNING << "rpc_connect_retry_count < 0, clamp to 0 (single connect attempt)";
    global_cache_connector_config_.rpc_connect_retry_count = 0;
  }
  if (global_cache_connector_config_.rpc_reconnect_wait_ms < 0) {
    KLLM_LOG_WARNING << "rpc_reconnect_wait_ms < 0, clamp to 0 (no wait between attempts)";
    global_cache_connector_config_.rpc_reconnect_wait_ms = 0;
  }
  if (global_cache_connector_config_.put_timeout_ms <= 0) {
    KLLM_LOG_WARNING << "put_timeout_ms=" << global_cache_connector_config_.put_timeout_ms
                     << " is not positive, fallback to 2000ms";
    global_cache_connector_config_.put_timeout_ms = 2000;
  }
  // 超时预算模型：budget = fixed + keys*per_key + bytes/bandwidth，各项均可用 yaml 覆盖。
  // 缺省值是本机（H20 / TCP / block 512KB 级）实测标定值，换机器或协议应重新标定。
  global_cache_connector_config_.budget_fixed_overhead_ms =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.budget_fixed_overhead_ms",
                                 global_cache_defaults::kBudgetFixedOverheadMs);
  global_cache_connector_config_.budget_per_key_us =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.budget_per_key_us",
                                 global_cache_defaults::kBudgetPerKeyUs);
  global_cache_connector_config_.budget_get_bandwidth_mb_per_ms = yaml_reader.GetScalar<double>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.budget_get_bandwidth_mb_per_ms",
      global_cache_defaults::kBudgetGetBandwidthMbPerMs);
  global_cache_connector_config_.budget_put_bandwidth_mb_per_ms = yaml_reader.GetScalar<double>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.budget_put_bandwidth_mb_per_ms",
      global_cache_defaults::kBudgetPutBandwidthMbPerMs);
  global_cache_connector_config_.budget_safety_factor =
      yaml_reader.GetScalar<double>(yaml_reader.GetRootNode(), "setting.global_cache_connector.budget_safety_factor",
                                    global_cache_defaults::kBudgetSafetyFactor);
  global_cache_connector_config_.budget_min_ms = yaml_reader.GetScalar<int>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.budget_min_ms", global_cache_defaults::kBudgetMinMs);
  KLLM_LOG_INFO << "global cache timeout budget: fixed=" << global_cache_connector_config_.budget_fixed_overhead_ms
                << "ms, per_key=" << global_cache_connector_config_.budget_per_key_us
                << "us, get_bw=" << global_cache_connector_config_.budget_get_bandwidth_mb_per_ms
                << "MB/ms, put_bw=" << global_cache_connector_config_.budget_put_bandwidth_mb_per_ms
                << "MB/ms, safety=" << global_cache_connector_config_.budget_safety_factor
                << ", min=" << global_cache_connector_config_.budget_min_ms << "ms";
  global_cache_connector_config_.put_hotkey_window_sec = yaml_reader.GetScalar<int64_t>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.put_hotkey_window_sec", 0);
  if (global_cache_connector_config_.put_hotkey_window_sec < 0) {
    KLLM_LOG_WARNING << "put_hotkey_window_sec=" << global_cache_connector_config_.put_hotkey_window_sec
                     << " < 0, clamp to 0 (disabled)";
    global_cache_connector_config_.put_hotkey_window_sec = 0;
  }

  // 熔断配置（yaml）：get/put 各一份实例，任何失败/超时立即打开，指数退避 + 单飞探活。
  global_cache_connector_config_.breaker_enabled =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global_cache_connector.breaker_enabled", true);
  global_cache_connector_config_.breaker_backoff_base_ms = yaml_reader.GetScalar<int64_t>(
      yaml_reader.GetRootNode(), "setting.global_cache_connector.breaker_backoff_base_ms",
      global_cache_defaults::kBreakerBackoffBaseMs);
  global_cache_connector_config_.breaker_backoff_max_ms =
      yaml_reader.GetScalar<int64_t>(yaml_reader.GetRootNode(), "setting.global_cache_connector.breaker_backoff_max_ms",
                                     global_cache_defaults::kBreakerBackoffMaxMs);
  global_cache_connector_config_.breaker_fast_fail_ms =
      yaml_reader.GetScalar<int64_t>(yaml_reader.GetRootNode(), "setting.global_cache_connector.breaker_fast_fail_ms",
                                     global_cache_defaults::kBreakerFastFailMs);
  global_cache_connector_config_.breaker_probe_lease_ms =
      yaml_reader.GetScalar<int64_t>(yaml_reader.GetRootNode(), "setting.global_cache_connector.breaker_probe_lease_ms",
                                     global_cache_defaults::kBreakerProbeLeaseMs);
  if (global_cache_connector_config_.breaker_backoff_base_ms <= 0) {
    global_cache_connector_config_.breaker_backoff_base_ms = global_cache_defaults::kBreakerBackoffBaseMs;
  }
  if (global_cache_connector_config_.breaker_backoff_max_ms < global_cache_connector_config_.breaker_backoff_base_ms) {
    global_cache_connector_config_.breaker_backoff_max_ms = global_cache_connector_config_.breaker_backoff_base_ms;
  }
  if (global_cache_connector_config_.breaker_fast_fail_ms <= 0) {
    global_cache_connector_config_.breaker_fast_fail_ms = global_cache_defaults::kBreakerFastFailMs;
  }
  if (global_cache_connector_config_.breaker_probe_lease_ms <= 0) {
    global_cache_connector_config_.breaker_probe_lease_ms = global_cache_defaults::kBreakerProbeLeaseMs;
  }
  KLLM_LOG_INFO << "global cache circuit breaker: enabled=" << global_cache_connector_config_.breaker_enabled
                << ", backoff_base_ms=" << global_cache_connector_config_.breaker_backoff_base_ms
                << ", backoff_max_ms=" << global_cache_connector_config_.breaker_backoff_max_ms
                << ", fast_fail_ms=" << global_cache_connector_config_.breaker_fast_fail_ms
                << ", probe_lease_ms=" << global_cache_connector_config_.breaker_probe_lease_ms;

  // key 取证日志（原 KSANA_GC_KEY_DBG 环境变量）。
  global_cache_connector_config_.debug_key_log =
      yaml_reader.GetScalar<bool>(yaml_reader.GetRootNode(), "setting.global_cache_connector.debug_key_log", false);

  // 把熔断配置下发给进程内实例（get/put 各一份）。
  {
    GlobalCacheCircuitBreaker::BreakerConfig breaker_config;
    breaker_config.enabled = global_cache_connector_config_.breaker_enabled;
    breaker_config.backoff_base_ms = global_cache_connector_config_.breaker_backoff_base_ms;
    breaker_config.backoff_max_ms = global_cache_connector_config_.breaker_backoff_max_ms;
    breaker_config.fast_fail_ms = global_cache_connector_config_.breaker_fast_fail_ms;
    breaker_config.probe_lease_ms = global_cache_connector_config_.breaker_probe_lease_ms;
    GlobalCacheCircuitBreaker::Configure(breaker_config);
  }

  // SWA 稀疏存储策略：尾部 N 个密存 + 前段每隔 K 个稀存。
  global_cache_connector_config_.swa_tail_block_num =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.swa_tail_block_num",
                                 global_cache_defaults::kSwaTailBlockNum);
  global_cache_connector_config_.swa_front_equal_parts =
      yaml_reader.GetScalar<int>(yaml_reader.GetRootNode(), "setting.global_cache_connector.swa_front_equal_parts", 5);
  if (global_cache_connector_config_.swa_tail_block_num < 1) {
    KLLM_LOG_WARNING << "swa_tail_block_num must be >= 1, got " << global_cache_connector_config_.swa_tail_block_num
                     << ", reset to 1.";
    global_cache_connector_config_.swa_tail_block_num = 1;
  }
  // 首尾两段不上传，至少 3 等分才有中间上传点。
  if (global_cache_connector_config_.swa_front_equal_parts < 3) {
    KLLM_LOG_WARNING << "swa_front_equal_parts must be >= 3, got "
                     << global_cache_connector_config_.swa_front_equal_parts << ", reset to 3.";
    global_cache_connector_config_.swa_front_equal_parts = 3;
  }

  // 从已解析的 batch_scheduler / block_manager 配置中填充，用于 connector 提前初始化 staging pool。
  // block_byte_size 依赖模型配置计算，在 engine/executor 创建 connector 时再填充。
  global_cache_connector_config_.max_step_tokens = batch_scheduler_config_.max_step_token_num;
  global_cache_connector_config_.max_token_len = batch_scheduler_config_.max_token_len;
  global_cache_connector_config_.block_token_num =
      static_cast<int>(block_manager_config_.device_allocator_config.block_token_num);
}

}  // namespace ksana_llm
