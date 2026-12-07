/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_backbone.h"

#include <fmt/format.h>

#include "device/device_utils.h"
#ifdef ENABLE_DCU
#  include "kernels/hygon/dflash_context_kv.h"
#endif
#include "utils/ret_code.h"

namespace ksana_llm {

DFlashBackbone::DFlashBackbone(const DFlashConfig& config, LayerCreationContext& creation_context,
                               ModelCreationConfig& model_creation_config)
    : config_(config) {
  max_token_num_ = creation_context.runtime_config.max_step_token_num;
  tensor_parallel_size_ = creation_context.context->global->GetTensorParallelSize();
  KLLM_CHECK_WITH_INFO(max_token_num_ > 0, "DFlash2 max_step_token_num must be positive");
  KLLM_CHECK_WITH_INFO(tensor_parallel_size_ > 0 && config.intermediate_size % tensor_parallel_size_ == 0,
                       "DFlash2 intermediate size must be divisible by tensor parallel size");
  const size_t delta_columns = 2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size);
  const size_t local_intermediate = config.intermediate_size / tensor_parallel_size_;
  const size_t workspace_columns = 5 * config.hidden_size + delta_columns + 3 * local_intermediate;
  workspace_storage_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_token_num_ * workspace_columns}, nullptr,
                              &creation_context.context->device->GetPrimaryComputeStream(), "dflash_decoder_workspace");

  context_projector_ = std::make_unique<DFlashContextProjector>(config, creation_context);
  candidate_selector_ = std::make_unique<DFlashCandidateSelector>(config, creation_context);
  layers_.reserve(config.num_hidden_layers);
  for (size_t layer_idx = 0; layer_idx < config.num_hidden_layers; ++layer_idx) {
    layers_.emplace_back(
        std::make_unique<DFlashDecoderLayer>(layer_idx, config, creation_context, model_creation_config));
  }
  context_kv_proj_ = std::make_unique<Linear>("context_kv_proj.weight", creation_context,
                                              model_creation_config.attn_config.layer_info.quant_backend);
  context_k_norm_weight_ = creation_context.base_weight->GetModelWeights("context_k_norm.weight");
  final_add_norm_ = std::make_shared<AddNorm>("norm.weight", config.rms_norm_eps, creation_context);
}

DFlashDecoderWorkspace DFlashBackbone::BuildWorkspaceViews() const {
  DFlashDecoderWorkspace workspace;
  size_t offset = 0;
  auto take = [&](size_t columns) {
    Tensor view = workspace_storage_.GetView({max_token_num_, columns}, offset);
    offset += max_token_num_ * columns;
    return view;
  };
  workspace.residual = take(config_.hidden_size);
  workspace.hidden_a = take(config_.hidden_size);
  workspace.hidden_b = take(config_.hidden_size);
  workspace.reduce = take(config_.hidden_size);
  workspace.reduced = take(config_.hidden_size);
  workspace.conv_delta = take(2 * config_.conv_kernel_size * (config_.hidden_size / config_.conv_group_size));
  const size_t local_intermediate = config_.intermediate_size / tensor_parallel_size_;
  workspace.mlp_gate_up = take(2 * local_intermediate);
  workspace.mlp_activated = take(local_intermediate);
  return workspace;
}

Status DFlashBackbone::ProjectTargetHidden(const Tensor& target_hidden, Tensor& projected, Tensor& output) {
  return context_projector_->Forward(target_hidden, projected, output);
}

Status DFlashBackbone::ProjectContextKv(const Tensor& context_hidden, const Tensor& positions, Tensor& stacked_kv,
                                        ForwardingContext& forwarding_context) {
#ifdef ENABLE_DCU
  const size_t local_kv_heads = config_.num_key_value_heads / tensor_parallel_size_;
  const size_t layer_width = 2 * local_kv_heads * config_.head_dim;
  if (context_hidden.dtype != TYPE_BF16 || context_hidden.shape.size() != 2 ||
      context_hidden.shape[1] != config_.hidden_size || positions.dtype != TYPE_INT64 || positions.shape.size() != 1 ||
      positions.shape[0] != context_hidden.shape[0] || stacked_kv.dtype != TYPE_BF16 || stacked_kv.shape.size() != 2 ||
      stacked_kv.shape[0] != context_hidden.shape[0] ||
      stacked_kv.shape[1] != config_.num_hidden_layers * layer_width) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("DFlash2 stacked context KV expects hidden [tokens, {}], int64 "
                                                    "positions [tokens], and BF16 output [tokens, {}]",
                                                    config_.hidden_size, config_.num_hidden_layers * layer_width));
  }
  STATUS_CHECK_RETURN(context_kv_proj_->Forward(context_hidden, stacked_kv));
  const hipError_t error = InvokeDFlashPrepareStackedContextK(
      stacked_kv.GetPtr<void>(), context_k_norm_weight_.GetPtr<void>(), positions.GetPtr<int64_t>(),
      context_hidden.shape[0], config_.num_hidden_layers, local_kv_heads, config_.head_dim, config_.rms_norm_eps,
      config_.rope_theta, forwarding_context.GetContext()->device->GetPrimaryComputeStream().Get());
  if (error != hipSuccess) {
    return Status(RET_RUNTIME_FAILED,
                  fmt::format("DFlash2 context K preparation launch failed: {}", hipGetErrorString(error)));
  }
  return Status();
#else
  static_cast<void>(context_hidden);
  static_cast<void>(positions);
  static_cast<void>(stacked_kv);
  static_cast<void>(forwarding_context);
  return Status(RET_RUNTIME_FAILED, "DFlash2 context KV preparation is currently implemented only for DCU");
#endif
}

Status DFlashBackbone::Forward(const Tensor& input_embeddings, std::vector<Tensor>& output, bool is_multi_token_forward,
                               ForwardingContext& forwarding_context) {
  if (input_embeddings.shape.empty() || input_embeddings.shape[0] > max_token_num_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("DFlash2 token count exceeds workspace capacity {}", max_token_num_));
  }
  DFlashDecoderWorkspace workspace = BuildWorkspaceViews();
  return Forward(input_embeddings, output, workspace, is_multi_token_forward, forwarding_context);
}

Status DFlashBackbone::Forward(const Tensor& input_embeddings, std::vector<Tensor>& output,
                               DFlashDecoderWorkspace& workspace, bool is_multi_token_forward,
                               ForwardingContext& forwarding_context) {
  if (input_embeddings.dtype != TYPE_BF16 || input_embeddings.shape.size() != 2 ||
      input_embeddings.shape[1] != config_.hidden_size || output.empty()) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("DFlash2 backbone expects BF16 input embeddings [tokens, {}] and one output tensor; "
                              "got dtype={}, shape={}, outputs={}",
                              config_.hidden_size, static_cast<int>(input_embeddings.dtype),
                              fmt::join(input_embeddings.shape, "x"), output.size()));
  }
  const size_t token_num = input_embeddings.shape[0];
  const size_t tp_size = forwarding_context.GetContext()->global->GetTensorParallelSize();
  STATUS_CHECK_RETURN(ValidateDFlashDecoderWorkspace(config_, tp_size, token_num, workspace));

  Tensor residual = workspace.residual.GetView({token_num, config_.hidden_size});
  MemcpyAsync(residual.GetPtr<void>(), input_embeddings.GetPtr<void>(), input_embeddings.GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());

  std::vector<Tensor> hidden_states{residual};
  std::vector<Tensor> residual_states{residual};
  for (size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(hidden_states, residual_states, workspace,
                                                    /*add_input_to_residual=*/layer_idx != 0, is_multi_token_forward,
                                                    forwarding_context));
  }

  STATUS_CHECK_RETURN(final_add_norm_->Forward(&hidden_states[0], &residual_states[0], &hidden_states[0]));
  output[0] = hidden_states[0];
  return Status();
}

}  // namespace ksana_llm
