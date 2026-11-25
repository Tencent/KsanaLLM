/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "device/hygon/graph/dcu_graph_eligibility.h"
#include "device/hygon/graph/graph_shape.h"
#include "models/base/attention_meta/attention_meta_builder.h"

namespace ksana_llm {
namespace {
bool UsesFullDecodeGraph(const BaseModelConfig& model, const RuntimeConfig& runtime, bool standalone) {
  return runtime.graph_execution.decode_mode == GraphExecutionMode::FULL &&
         ResolveDcuGraphEligibility(model, runtime, standalone).enabled;
}
}  // namespace

void ConfigureDcuAttentionBuilder(AttentionBuilderConfig& config) {
  const bool full_decode_graph =
      config.context && config.context->global &&
      UsesFullDecodeGraph(config.model_config, config.runtime_config, config.context->global->IsStandalone());
  config.decode_block_table_bucket = full_decode_graph ? GraphSequenceLengthBucket : nullptr;
}

size_t GetDcuBlockTableCapacity(const BaseModelConfig& model, const RuntimeConfig& runtime, bool standalone) {
  size_t columns = attention_meta_builder_detail::ComputeMaxBlocksPerSeq(model, runtime);
  const size_t block_tokens = runtime.attn_backend_config.block_token_num;
  if (columns > 0 && UsesFullDecodeGraph(model, runtime, standalone)) {
    // Only block IDs are padded; this does not increase the physical KV pointer-list budget.
    columns = DivRoundUp(GraphSequenceLengthBucket(columns * block_tokens), block_tokens);
  }
  return runtime.max_batch_size * columns;
}

Status ValidateDcuModelConfig(const BaseModelConfig& model, const RuntimeConfig& runtime, bool standalone) {
  const bool qwen = model.type == "qwen3_5" || model.type == "qwen3_5_text" || model.type == "qwen3_5_moe" ||
                    model.type == "qwen3_5_moe_text";
  if (!qwen || !model.gdn || !model.use_linear_attn) return Status();
  const auto& p = runtime.parallel_basic_config;
  const size_t tp = p.tensor_parallel_size;
  if (!standalone || (tp != 1 && tp != 2) || p.attn_data_parallel_size != 1 || p.attn_cp_size != 1 ||
      p.expert_parallel_size != 1 || p.expert_world_size != 1 || runtime.enable_batch_shared ||
      runtime.enable_flexible_caching || runtime.separate_prefill_decode) {
    return Status(
        RET_INVALID_ARGUMENT,
        "DCU Qwen GDN requires standalone TP1/TP2, attention DP1 and EP1 without batch sharing, flexible cache or PD");
  }
  if (runtime.inter_data_type != TYPE_BF16 || runtime.mtp_step_num > 3) {
    return Status(RET_INVALID_ARGUMENT, "DCU Qwen GDN requires BF16 activations and MTP steps in [0,3]");
  }
  const QuantMode quant = model.quant ? model.quant->method : QUANT_NONE;
  if (quant != QUANT_NONE && quant != QUANT_W8A8_DCU) {
    return Status(RET_INVALID_ARGUMENT, "DCU Qwen GDN supports BF16 or INT8 W8A8 weights");
  }
  if (quant == QUANT_W8A8_DCU && (!model.moe || model.hidden_units != 2048 || model.moe->num_experts != 256 ||
                                  model.moe->experts_topk != 8 || model.moe->moe_inter_size != 512)) {
    return Status(RET_INVALID_ARGUMENT,
                  "DCU Qwen W8A8 requires the 256/top8 MoE with hidden=2048 and intermediate=512");
  }
  const auto& gdn = *model.gdn;
  if (gdn.num_key_heads <= 0 || gdn.num_key_heads % tp != 0 || gdn.num_value_heads != 2 * gdn.num_key_heads ||
      (gdn.num_key_heads / tp != 8 && gdn.num_key_heads / tp != 16) || gdn.head_k_dim != 128 || gdn.head_v_dim != 128 ||
      gdn.conv_kernel_dim != 4) {
    return Status(RET_INVALID_ARGUMENT,
                  "DCU Qwen GDN has no AOT specialization for the selected heads, dimensions or convolution width");
  }
  const bool specialized_paged =
      runtime.mtp_step_num > 0 || runtime.attn_backend_config.kv_cache_dtype == TYPE_FP8_E5M2 ||
      (runtime.enable_cuda_graph && runtime.graph_execution.decode_mode != GraphExecutionMode::DISABLED);
  if (specialized_paged &&
      (runtime.attn_backend_config.block_token_num != 64 || model.size_per_head != 256 || model.head_num % tp != 0 ||
       model.num_key_value_heads % tp != 0 || (model.head_num / tp != 8 && model.head_num / tp != 16) ||
       model.num_key_value_heads / tp != model.head_num / tp / 8)) {
    return Status(RET_INVALID_ARGUMENT,
                  "DCU Qwen MTP, E5M2 or decode graphs require block64 and supported local FA heads with head_dim256");
  }
  return Status();
}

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
  result.requested =
      runtime.enable_cuda_graph && (runtime.graph_execution.prefill_mode != GraphExecutionMode::DISABLED ||
                                    runtime.graph_execution.decode_mode != GraphExecutionMode::DISABLED);
  if (!result.requested) return result;
  const auto& parallel = runtime.parallel_basic_config;
  const bool qwen_gdn = model.gdn && model.moe && (model.type == "qwen3_5_moe" || model.type == "qwen3_5_moe_text");
  if (qwen_gdn) {
    if (!standalone || (parallel.tensor_parallel_size != 1 && parallel.tensor_parallel_size != 2) ||
        parallel.attn_data_parallel_size != 1 || parallel.attn_cp_size != 1 || parallel.expert_parallel_size != 1 ||
        parallel.expert_world_size != 1 || runtime.inter_data_type != TYPE_BF16 || runtime.enable_batch_shared ||
        runtime.separate_prefill_decode || runtime.enable_flexible_caching ||
        runtime.graph_execution.capture_policy != GraphCapturePolicy::LAZY) {
      result.reason = "Qwen decode graphs require standalone BF16 TP1/TP2, lazy capture and no batch sharing/PD";
      return result;
    }
    if (runtime.graph_execution.prefill_mode != GraphExecutionMode::DISABLED) {
      result.reason = "Qwen prefill graph capture has not been admitted; use eager prefill";
      return result;
    }
    result.enabled = true;
    return result;
  }
  if (model.model_arch != ModelArchitecture::ARCH_GPT_MOE || !model.moe || model.is_visual ||
      model.is_embedding_model || model.use_linear_attn || !UsesCacheFreePrefillAttention(runtime)) {
    result.reason = "requires cache-free GPT-MoE prefill; this configuration uses eager execution";
    return result;
  }
  if (runtime.graph_execution.capture_policy != GraphCapturePolicy::STARTUP ||
      runtime.graph_execution.decode_mode != GraphExecutionMode::DISABLED || !standalone ||
      parallel.tensor_parallel_size != 1 || parallel.attn_data_parallel_size != 1 || parallel.attn_cp_size != 1 ||
      runtime.mtp_step_num != 0 || runtime.enable_speculative_decoding || runtime.linear_attn_snapshot_enabled ||
      runtime.enable_batch_shared) {
    result.reason = "requires standalone TP1/DP1 prefill without speculative work, snapshots or batch sharing";
    return result;
  }
  result.enabled = true;
  return result;
}

}  // namespace ksana_llm
