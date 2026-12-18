/* Copyright 2026 Tencent Inc. All rights reserved. */
#include <memory>
#include <vector>

#include "device/hygon/graph/graph_executor.h"
#include "kernels/hygon/w8a8_kernel_wrapper.h"
#include "layers/hygon_int8_moe_layer.h"

namespace ksana_llm {
Status DcuInt8MoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                             std::shared_ptr<Context> context, int rank) {
  if (parameters.size() != 1 || parameters[0].type() != typeid(MoeLayerParameters)) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 MoE requires MoeLayerParameters");
  }
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  params_ = std::any_cast<MoeLayerParameters>(parameters[0]);
  const bool supported_expert_count = params_.expert_num_per_node == 256 || params_.expert_num_per_node == 257;
  if (tp_size_ < 1 || params_.tp_size != tp_size_ || params_.expert_hidden_size != 2048 ||
      params_.expert_inter_size * tp_size_ != 512 || !supported_expert_count || params_.expert_topk != 8 ||
      params_.max_token_num == 0 || params_.max_token_num >= (1u << 24) || params_.activation_function != "swiglu" ||
      params_.scoring_func != "softmax" || params_.topk_method != "greedy" || !params_.norm_topk_prob ||
      params_.routed_scaling_factor != 1.f || params_.use_e_score_correction_bias || params_.swiglu_limit != 0 ||
      params_.situ_beta != 0 || params_.num_hash_layers != 0 || params_.apply_weight || params_.num_expert_group != 1 ||
      runtime_config.parallel_basic_config.expert_parallel_size != 1 ||
      runtime_config.parallel_basic_config.expert_world_size != 1) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Unsupported Qwen W8A8 routed MoE configuration");
  }
  workspace_size_ =
      GetQwenW8A8MoeWorkspaceSize(params_.max_token_num, params_.expert_inter_size, params_.expert_num_per_node == 257);
  KLLM_LOG_INFO << "DCU W8A8 MoE backend=AITER ASM, TP=" << tp_size_
                << ", local_intermediate=" << params_.expert_inter_size
                << ", routed_topk=8, total_experts=" << params_.expert_num_per_node << ", rank=" << rank;
  return Status();
}

size_t DcuInt8MoeLayer::GetWorkspaceSize() { return workspace_size_; }

Status DcuInt8MoeLayer::Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1,
                                const Tensor* w2, const Tensor* eplb_map, Tensor* output, Tensor* workspace,
                                const Tensor* e_score_bias, const Tensor* input_ids, const LayerExecContext& exec_ctx) {
  try {
    if (!hidden_states || !gating_output || !w1 || !w2 || !output || (eplb_map && !eplb_map->shape.empty()) ||
        e_score_bias || input_ids || hidden_states->dtype != TYPE_BF16 || hidden_states->shape.size() != 2 ||
        hidden_states->shape[1] != 2048 || gating_output->dtype != TYPE_BF16 || output->dtype != TYPE_BF16) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid Qwen W8A8 MoE inputs");
    }
    const size_t tokens = hidden_states->shape[0];
    output->shape = {tokens, 2048};
    const size_t intermediate = params_.expert_inter_size;
    if (params_.expert_num_per_node != 256 || tokens > params_.max_token_num ||
        gating_output->shape != std::vector<size_t>{tokens, 256} || w1->dtype != TYPE_INT8 || w2->dtype != TYPE_INT8 ||
        w1->shape != std::vector<size_t>{256, intermediate * 2, 2048} ||
        w2->shape != std::vector<size_t>{256, 2048, intermediate} || !w1->weight_scales || !w2->weight_scales ||
        w1->weight_scales->dtype != TYPE_FP32 || w2->weight_scales->dtype != TYPE_FP32 ||
        w1->weight_scales->shape != std::vector<size_t>{256, intermediate * 2, 1} ||
        w2->weight_scales->shape != std::vector<size_t>{256, 2048, 1}) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 MoE shape/scale mismatch");
    }
    if (tokens == 0) return Status();
    // The model's generic scratch argument is not sized for two INT8 stages.
    if (workspace_buffer_) workspace = workspace_buffer_.get();
    if (!workspace || workspace->GetTotalBytes() < GetWorkspaceSize() ||
        reinterpret_cast<uintptr_t>(workspace->GetPtr<void>()) % 256 != 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 MoE workspace is too small");
    }
    const Tensor* buffers[] = {hidden_states,     gating_output,     w1,     w2,
                               w1->weight_scales, w2->weight_scales, output, workspace};
    for (const Tensor* t : buffers) {
      if (t->location != MemoryLocation::LOCATION_DEVICE && t->location != MemoryLocation::LOCATION_DEVICE_IPC) {
        return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 MoE device mismatch");
      }
      if (!GraphCaptureContext::IsCapturing()) {
        hipPointerAttribute_t attrs{};
        if (hipPointerGetAttributes(&attrs, t->GetPtr<void>()) != hipSuccess || attrs.device != rank_) {
          return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 MoE device mismatch");
        }
      }
    }
    for (int i : {6, 7})
      for (int j = 0; j < i; ++j) {
        // Qwen reuses the router buffer for output. Logits are copied to FP32 before any output write.
        if (i == 6 && j == 1) continue;
        const uintptr_t a = reinterpret_cast<uintptr_t>(buffers[i]->GetPtr<void>());
        const uintptr_t b = reinterpret_cast<uintptr_t>(buffers[j]->GetPtr<void>());
        if (a <= b ? b - a < buffers[i]->GetTotalBytes() : a - b < buffers[j]->GetTotalBytes()) {
          return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 MoE output/workspace overlaps input buffers");
        }
      }
    return InvokeQwenW8A8Moe(hidden_states, gating_output, w1, w2, output, workspace, rank_,
                             GetComputeStream(exec_ctx));
  } catch (const std::exception& error) {
    return Status(RetCode::RET_INFER_FAILED, error.what());
  }
}

Status DcuInt8MoeLayer::ForwardFusedSharedExpert(const Tensor* hidden_states, const Tensor* gating_output,
                                                 const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2,
                                                 Tensor* output, Tensor* workspace, const LayerExecContext& exec_ctx) {
  try {
    if (!hidden_states || !gating_output || !shared_expert_gate || !w1 || !w2 || !output ||
        hidden_states->dtype != TYPE_BF16 || gating_output->dtype != TYPE_BF16 ||
        shared_expert_gate->dtype != TYPE_BF16 || output->dtype != TYPE_BF16 || hidden_states->shape.size() != 2 ||
        hidden_states->shape[1] != 2048) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid Qwen W8A8 fused shared MoE inputs");
    }
    const size_t tokens = hidden_states->shape[0];
    const size_t intermediate = params_.expert_inter_size;
    if (params_.expert_num_per_node != 257 || tokens > params_.max_token_num ||
        gating_output->shape != std::vector<size_t>{tokens, 256} ||
        shared_expert_gate->shape != std::vector<size_t>{tokens, 1} || w1->dtype != TYPE_INT8 ||
        w2->dtype != TYPE_INT8 || w1->shape != std::vector<size_t>{257, intermediate * 2, 2048} ||
        w2->shape != std::vector<size_t>{257, 2048, intermediate} || !w1->weight_scales || !w2->weight_scales ||
        w1->weight_scales->dtype != TYPE_FP32 || w2->weight_scales->dtype != TYPE_FP32 ||
        w1->weight_scales->shape != std::vector<size_t>{257, intermediate * 2, 1} ||
        w2->weight_scales->shape != std::vector<size_t>{257, 2048, 1}) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 fused shared MoE shape/scale mismatch");
    }
    output->shape = {tokens, 2048};
    if (tokens == 0) return Status();
    if (workspace_buffer_) workspace = workspace_buffer_.get();
    if (!workspace || workspace->GetTotalBytes() < GetWorkspaceSize() ||
        reinterpret_cast<uintptr_t>(workspace->GetPtr<void>()) % 256 != 0) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 fused shared MoE workspace is too small");
    }
    const Tensor* buffers[] = {hidden_states,     shared_expert_gate, gating_output, w1,       w2,
                               w1->weight_scales, w2->weight_scales,  output,        workspace};
    for (const Tensor* tensor : buffers) {
      if (tensor->location != MemoryLocation::LOCATION_DEVICE &&
          tensor->location != MemoryLocation::LOCATION_DEVICE_IPC) {
        return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 fused shared MoE device mismatch");
      }
      if (!GraphCaptureContext::IsCapturing()) {
        hipPointerAttribute_t attrs{};
        if (hipPointerGetAttributes(&attrs, tensor->GetPtr<void>()) != hipSuccess || attrs.device != rank_) {
          return Status(RetCode::RET_INVALID_ARGUMENT, "Qwen W8A8 fused shared MoE device mismatch");
        }
      }
    }
    return InvokeQwenW8A8MoeFusedShared(hidden_states, gating_output, shared_expert_gate, w1, w2, output, workspace,
                                        rank_, GetComputeStream(exec_ctx));
  } catch (const std::exception& error) {
    return Status(RetCode::RET_INFER_FAILED, error.what());
  }
}

}  // namespace ksana_llm
