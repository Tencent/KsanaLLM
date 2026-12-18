/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include "layers/moe_layer.h"

#include <atomic>
#include <string>

#include "kernels/hygon/aiter_moe_tuned_config.h"
#include "kernels/hygon/aiter_moe_wrapper.h"

namespace ksana_llm {

namespace {
std::atomic<bool> g_aiter_asm_moe_invoked{false};
}  // namespace

Status MoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  if (parameters.empty() || parameters.front().type() != typeid(MoeLayerParameters)) {
    return Status(RET_INVALID_ARGUMENT, "DCU MoeLayer requires MoeLayerParameters.");
  }
  params_ = std::any_cast<MoeLayerParameters>(parameters.front());
  const bool gpt_gelu = inter_data_type_ == DataType::TYPE_FP16 && params_.activation_function == "gelu";
  const bool qwen_swiglu = inter_data_type_ == DataType::TYPE_BF16 &&
                           (params_.activation_function == "swiglu" || params_.activation_function == "silu");
  if (!gpt_gelu && !qwen_swiglu) {
    return Status(RET_UNDEFINED_REFERENCE,
                  fmt::format("DCU AITER MoeLayer supports fp16+gelu or bf16+swiglu, got dtype={} activation={}.",
                              static_cast<int>(inter_data_type_), params_.activation_function));
  }
  if (params_.scoring_func != "softmax" || params_.topk_method != "greedy") {
    return Status(RET_UNDEFINED_REFERENCE,
                  "DCU AITER MoeLayer currently supports softmax + greedy top-k routing only.");
  }
  if (params_.fp8_weight_dtype != DataType::TYPE_INVALID || params_.int_weight_dtype != DataType::TYPE_INVALID) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoeLayer initial path does not support quantized experts.");
  }
  if (params_.use_e_score_correction_bias || params_.apply_weight || params_.num_expert_group != 1 ||
      params_.expert_groups_topk != 1 || params_.num_hash_layers != 0 || params_.swiglu_limit != 0.0f ||
      params_.situ_beta != 0.0f || params_.situ_linear_beta != 0.0f) {
    return Status(RET_NOT_IMPLEMENTED,
                  "DCU MoE does not support grouped/hash routing or nondefault activation options.");
  }
  std::string environment_error;
  if (!InitializeAiterAsmEnvironment(&environment_error)) {
    return Status(RET_INVALID_ARGUMENT, environment_error);
  }
  LogTunedAiterMoeTokenBucketsOnce(params_.expert_hidden_size, params_.expert_inter_size, params_.expert_num_per_node,
                                   params_.expert_topk, rank_, qwen_swiglu);
  KLLM_LOG_INFO << fmt::format("Rank[{}] initialized DCU AITER ASM MoeLayer with {}", rank_, params_.ToString());
  return Status();
}

void MoeLayer::SetExpertParallelManager(std::shared_ptr<ExpertParallelManager> expert_parallel_manager) {
  expert_parallel_manager_ = std::move(expert_parallel_manager);
}

size_t MoeLayer::GetWorkspaceSize() { return 0; }

Status MoeLayer::SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  workspace_buffer_ = workspace_buffer;
  return Status();
}

Status MoeLayer::Preprocess(const LayerCreateInfo&, const RuntimeConfig&) { return Status(); }

Status MoeLayer::PreprocessWeights(Tensor* w1, Tensor* w2) {
  if (weights_shuffled_) return Status();
  const bool bf16 = inter_data_type_ == TYPE_BF16;
  const DataType dtype = bf16 ? TYPE_BF16 : TYPE_FP16;
  if (w1 == nullptr || w2 == nullptr || w1->dtype != dtype || w2->dtype != dtype ||
      w1->shape != std::vector<size_t>{params_.expert_num_per_node, (bf16 ? 2 : 1) * params_.expert_inter_size,
                                       params_.expert_hidden_size} ||
      w2->shape !=
          std::vector<size_t>{params_.expert_num_per_node, params_.expert_hidden_size, params_.expert_inter_size}) {
    return Status(RET_INVALID_ARGUMENT, "DCU MoE received incompatible expert weights");
  }
  if (bf16) {
    weights_shuffled_ = true;  // Canonical Qwen weights need no shuffle.
    return Status();
  }

  std::string error;
  const bool ok = ShuffleAiterAsmGptMoeWeightsFp16(w1->GetPtr<void>(), w2->GetPtr<void>(), params_.expert_hidden_size,
                                                   params_.expert_inter_size, params_.expert_num_per_node, rank_,
                                                   GetComputeStream({}), &error);
  if (!ok) return Status(RET_UNDEFINED_REFERENCE, fmt::format("AITER GPT-MoE weight shuffle failed: {}", error));

  weights_shuffled_ = true;
  KLLM_LOG_INFO << fmt::format(
      "Rank[{}] converted DCU AITER ASM GPT-MoE weights to shuffle layout (hidden={}, inter={}, experts={}).", rank_,
      params_.expert_hidden_size, params_.expert_inter_size, params_.expert_num_per_node);
  return Status();
}

Status MoeLayer::Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias,
                         const Tensor* input_ids, const LayerExecContext& exec_ctx) {
  if (!weights_shuffled_) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoE weights were not prepared.");
  }
  // The public MoE module passes an empty placeholder when no EPLB map is loaded.
  const bool has_eplb_map = eplb_map != nullptr && !eplb_map->shape.empty();
  if (has_eplb_map || e_score_bias != nullptr || input_ids != nullptr) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoE does not support EPLB, score bias, or hash routing.");
  }
  if (hidden_states->dtype != gating_output->dtype || hidden_states->dtype != w1->dtype ||
      hidden_states->dtype != w2->dtype || hidden_states->dtype != output->dtype ||
      (hidden_states->dtype != TYPE_FP16 && hidden_states->dtype != TYPE_BF16)) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoE requires matching fp16 or bf16 tensors.");
  }
  if (hidden_states->shape.size() != 2 || gating_output->shape.size() != 2 || w1->shape.size() != 3 ||
      w2->shape.size() != 3) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoE received incompatible tensor ranks.");
  }
  const size_t token_num = hidden_states->shape[0];
  if (hidden_states->shape[1] != params_.expert_hidden_size || gating_output->shape[0] != token_num ||
      gating_output->shape[1] != params_.expert_num_per_node || w1->shape[0] != params_.expert_num_per_node ||
      w1->shape[1] != (hidden_states->dtype == TYPE_BF16 ? 2 : 1) * params_.expert_inter_size ||
      w1->shape[2] != params_.expert_hidden_size || w2->shape[0] != params_.expert_num_per_node ||
      w2->shape[1] != params_.expert_hidden_size || w2->shape[2] != params_.expert_inter_size) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoE received incompatible tensor shapes.");
  }
  const bool renormalize = params_.norm_topk_prob || params_.moe_scale_norm_mode == MoeScaleNormMode::RE_NORM;
  std::string error;
  const bool ok = hidden_states->dtype == TYPE_BF16
                      ? InvokeAiterAsmQwenMoeBf16(
                            hidden_states->GetPtr<void>(), gating_output->GetPtr<void>(), w1->GetPtr<void>(),
                            w2->GetPtr<void>(), output->GetPtr<void>(), token_num, params_.expert_hidden_size,
                            params_.expert_inter_size, params_.expert_num_per_node, params_.expert_topk, renormalize,
                            params_.routed_scaling_factor, rank_, GetComputeStream(exec_ctx), &error)
                      : InvokeAiterAsmGptMoeFp16(
                            hidden_states->GetPtr<void>(), gating_output->GetPtr<void>(), w1->GetPtr<void>(),
                            w2->GetPtr<void>(), output->GetPtr<void>(), token_num, params_.expert_hidden_size,
                            params_.expert_inter_size, params_.expert_num_per_node, params_.expert_topk, renormalize,
                            params_.routed_scaling_factor, rank_, GetComputeStream(exec_ctx), &error);
  if (!ok) return Status(RET_UNDEFINED_REFERENCE, fmt::format("AITER MoE failed: {}", error));
  if (!g_aiter_asm_moe_invoked.exchange(true)) {
    KLLM_LOG_INFO << fmt::format(
        "Rank[{}] successfully executed DCU AITER ASM MoE (tokens={}, hidden={}, inter={}, experts={}, topk={}).",
        rank_, token_num, params_.expert_hidden_size, params_.expert_inter_size, params_.expert_num_per_node,
        params_.expert_topk);
  }
  output->shape = {token_num, params_.expert_hidden_size};
  output->dtype = hidden_states->dtype;
  return Status();
}

Status MoeLayer::ForwardFusedSharedExpert(const Tensor* hidden_states, const Tensor* gating_output,
                                          const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2,
                                          Tensor* output, Tensor* workspace, const LayerExecContext& exec_ctx) {
  if (!weights_shuffled_) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU AITER MoE weights were not prepared.");
  }
  if (hidden_states == nullptr || gating_output == nullptr || shared_expert_gate == nullptr || w1 == nullptr ||
      w2 == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DCU fused shared MoE received a null tensor.");
  }
  if (hidden_states->dtype != TYPE_BF16 || gating_output->dtype != TYPE_BF16 ||
      shared_expert_gate->dtype != TYPE_BF16 || w1->dtype != TYPE_BF16 || w2->dtype != TYPE_BF16 ||
      output->dtype != TYPE_BF16) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU fused shared MoE requires BF16 tensors.");
  }
  if (params_.expert_num_per_node < 2 || params_.routed_scaling_factor != 1.0f || hidden_states->shape.size() != 2 ||
      gating_output->shape.size() != 2 || shared_expert_gate->shape.size() != 2 || w1->shape.size() != 3 ||
      w2->shape.size() != 3) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU fused shared MoE received an unsupported configuration.");
  }
  const size_t token_num = hidden_states->shape[0];
  const size_t routed_expert_num = params_.expert_num_per_node - 1;
  if (hidden_states->shape[1] != params_.expert_hidden_size ||
      gating_output->shape != std::vector<size_t>{token_num, routed_expert_num} ||
      shared_expert_gate->shape != std::vector<size_t>{token_num, 1} ||
      w1->shape !=
          std::vector<size_t>{params_.expert_num_per_node, 2 * params_.expert_inter_size, params_.expert_hidden_size} ||
      w2->shape !=
          std::vector<size_t>{params_.expert_num_per_node, params_.expert_hidden_size, params_.expert_inter_size}) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU fused shared MoE received incompatible tensor shapes.");
  }

  const bool renormalize = params_.norm_topk_prob || params_.moe_scale_norm_mode == MoeScaleNormMode::RE_NORM;
  std::string error;
  const bool ok = InvokeAiterAsmQwenMoeBf16FusedShared(
      hidden_states->GetPtr<void>(), gating_output->GetPtr<void>(), shared_expert_gate->GetPtr<void>(),
      w1->GetPtr<void>(), w2->GetPtr<void>(), output->GetPtr<void>(), token_num, params_.expert_hidden_size,
      params_.expert_inter_size, routed_expert_num, params_.expert_topk, renormalize, rank_, GetComputeStream(exec_ctx),
      &error);
  if (!ok) return Status(RET_UNDEFINED_REFERENCE, fmt::format("AITER fused shared MoE failed: {}", error));

  static std::atomic<bool> fused_shared_invoked{false};
  if (!fused_shared_invoked.exchange(true)) {
    KLLM_LOG_INFO << fmt::format(
        "Rank[{}] successfully executed DCU AITER fused shared MoE "
        "(tokens={}, routed_experts={}, total_experts={}, routed_topk={}, total_topk={}).",
        rank_, token_num, routed_expert_num, params_.expert_num_per_node, params_.expert_topk, params_.expert_topk + 1);
  }
  output->shape = {token_num, params_.expert_hidden_size};
  output->dtype = hidden_states->dtype;
  return Status();
}

}  // namespace ksana_llm
