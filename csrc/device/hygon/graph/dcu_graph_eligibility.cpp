/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "device/hygon/graph/dcu_graph_eligibility.h"

namespace ksana_llm {

bool UsesCacheFreePrefillAttention(const RuntimeConfig& runtime) {
  return runtime.attn_backend_config.prefill_attention_mode == PrefillAttentionMode::DENSE_VARLEN &&
         !runtime.enable_prefix_caching && !runtime.enable_flexible_caching && !runtime.separate_prefill_decode &&
         !runtime.attn_backend_config.use_flashinfer_for_decode;
}

Status ValidateDcuGraphConfig(const RuntimeConfig& runtime) {
  if (runtime.enable_cuda_graph && runtime.graph_execution.prefill_mode != GraphExecutionMode::DISABLED &&
      runtime.enable_batch_shared) {
    return Status(RET_INVALID_ARGUMENT,
                  "DCU HIP Graph and intra-batch prefix cache are mutually exclusive; disable Graph or "
                  "setting.batch_scheduler.enable_intra_batch_prefix_cache.");
  }
  return Status();
}

DcuGraphEligibility ResolveDcuGraphEligibility(const BaseModelConfig& model, const RuntimeConfig& runtime,
                                               bool standalone) {
  DcuGraphEligibility result;
  result.requested = runtime.enable_cuda_graph && runtime.graph_execution.prefill_mode != GraphExecutionMode::DISABLED;
  if (!result.requested) return result;
  if (model.model_arch != ModelArchitecture::ARCH_GPT_MOE || !model.moe || model.is_visual ||
      model.is_embedding_model || model.use_linear_attn || !UsesCacheFreePrefillAttention(runtime)) {
    result.reason = "requires cache-free GPT-MoE prefill; this configuration uses eager execution";
    return result;
  }
  const auto& parallel = runtime.parallel_basic_config;
  if (!standalone || parallel.tensor_parallel_size != 1 || parallel.attn_data_parallel_size != 1 ||
      parallel.attn_cp_size != 1 || parallel.dcp_size != 1 || runtime.mtp_step_num != 0 ||
      runtime.enable_speculative_decoding || runtime.linear_attn_snapshot_enabled || runtime.enable_batch_shared) {
    result.reason = "requires standalone TP1/DP1 prefill without speculative work, snapshots or batch sharing";
    return result;
  }
  result.enabled = true;
  return result;
}

}  // namespace ksana_llm
