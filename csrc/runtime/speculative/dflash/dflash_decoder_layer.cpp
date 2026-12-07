/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_decoder_layer.h"

#include <fmt/format.h>

#include <algorithm>

#include "runtime/speculative/dflash/dflash_model_config.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

Status CheckCapacity(const Tensor& tensor, size_t elements, const char* name) {
  if (tensor.dtype != TYPE_BF16 || tensor.GetElementNumber() < elements) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("DFlash2 decoder workspace {} needs {} BF16 elements, got {} (dtype={})", name, elements,
                              tensor.GetElementNumber(), static_cast<int>(tensor.dtype)));
  }
  return Status();
}

Tensor View(const Tensor& tensor, size_t rows, size_t columns) { return tensor.GetView({rows, columns}); }

}  // namespace

Status ValidateDFlashDecoderWorkspace(const DFlashConfig& config, size_t tensor_parallel_size, size_t token_num,
                                      const DFlashDecoderWorkspace& workspace) {
  if (tensor_parallel_size == 0 || config.intermediate_size % tensor_parallel_size != 0) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 intermediate size must be divisible by tensor parallel size");
  }
  if (token_num == 0) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 decoder cannot run an empty token batch");
  }
  const size_t hidden_elements = token_num * config.hidden_size;
  const size_t local_intermediate = config.intermediate_size / tensor_parallel_size;
  const size_t intermediate_elements = token_num * local_intermediate;
  const size_t delta_columns = 2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size);
  STATUS_CHECK_RETURN(CheckCapacity(workspace.residual, hidden_elements, "residual"));
  STATUS_CHECK_RETURN(CheckCapacity(workspace.hidden_a, hidden_elements, "hidden_a"));
  STATUS_CHECK_RETURN(CheckCapacity(workspace.hidden_b, hidden_elements, "hidden_b"));
  STATUS_CHECK_RETURN(CheckCapacity(workspace.reduce, hidden_elements, "reduce"));
  STATUS_CHECK_RETURN(CheckCapacity(workspace.reduced, hidden_elements, "reduced"));
  STATUS_CHECK_RETURN(CheckCapacity(workspace.conv_delta, token_num * delta_columns, "conv_delta"));
  STATUS_CHECK_RETURN(CheckCapacity(workspace.mlp_gate_up, 2 * intermediate_elements, "mlp_gate_up"));
  return CheckCapacity(workspace.mlp_activated, intermediate_elements, "mlp_activated");
}

DFlashDecoderLayer::DFlashDecoderLayer(size_t layer_idx, const DFlashConfig& config,
                                       LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config)
    : config_(config),
      layer_idx_(layer_idx),
      hidden_size_(config.hidden_size),
      local_intermediate_size_(config.intermediate_size / creation_context.context->global->GetTensorParallelSize()),
      conv_delta_size_(2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size)),
      local_kv_heads_(model_creation_config.attn_config.layer_info.num_kv_heads_per_tp),
      head_dim_(config.head_dim) {
  const Status attention_config_status = ConfigureDFlashAttentionLayer(config, layer_idx, &model_creation_config);
  KLLM_CHECK_WITH_INFO(attention_config_status.OK(), attention_config_status.GetMessage());

  const std::string prefix = fmt::format("layers.{}", layer_idx);
  input_add_norm_ = std::make_shared<FusePreAttentionAddNorm>(prefix + ".input_layernorm.weight", config.rms_norm_eps,
                                                              creation_context);
  post_attention_add_norm_ =
      std::make_shared<AddNorm>(prefix + ".post_attention_layernorm.weight", config.rms_norm_eps, creation_context);
  attention_ =
      std::make_shared<MultiHeadAttention>(static_cast<int>(layer_idx), /*is_neox=*/true, /*add_qkv_bias=*/false,
                                           /*use_qk_norm=*/true, creation_context, model_creation_config);
  attention_conv_ = std::make_unique<DFlashGroupedConvModule>(prefix + ".attention_conv", config, creation_context);
  mlp_ = std::make_unique<DFlashMlp>(layer_idx, config, creation_context);
  mlp_conv_ = std::make_unique<DFlashGroupedConvModule>(prefix + ".mlp_conv", config, creation_context);
  tp_comm_ = std::make_shared<TpCommunicator>();
}

Status DFlashDecoderLayer::Forward(std::vector<Tensor>& hidden_states, std::vector<Tensor>& residual,
                                   DFlashDecoderWorkspace& workspace, bool add_input_to_residual,
                                   bool is_multi_token_forward, ForwardingContext& forwarding_context) {
  if (hidden_states.empty() || residual.empty() || hidden_states[0].shape.size() != 2 ||
      residual[0].shape.size() != 2 || hidden_states[0].shape[1] != hidden_size_ ||
      residual[0].shape[1] != hidden_size_ || hidden_states[0].shape[0] != residual[0].shape[0]) {
    return Status(
        RET_INVALID_ARGUMENT,
        fmt::format("DFlash2 decoder layer expects matching [tokens, {}] hidden and residual tensors", hidden_size_));
  }
  const size_t token_num = hidden_states[0].shape[0];
  const size_t tp_size = forwarding_context.GetContext()->global->GetTensorParallelSize();
  STATUS_CHECK_RETURN(ValidateDFlashDecoderWorkspace(config_, tp_size, token_num, workspace));

  // Construct exact-size views without shrinking the reusable backing tensors.
  Tensor hidden_a = View(workspace.hidden_a, token_num, hidden_size_);
  Tensor hidden_b = View(workspace.hidden_b, token_num, hidden_size_);
  Tensor reduce = View(workspace.reduce, token_num, hidden_size_);
  Tensor reduced = View(workspace.reduced, token_num, hidden_size_);
  Tensor delta = View(workspace.conv_delta, token_num, conv_delta_size_);
  Tensor gate_up = View(workspace.mlp_gate_up, token_num, 2 * local_intermediate_size_);
  Tensor activated = View(workspace.mlp_activated, token_num, local_intermediate_size_);

  // FusePreAttentionAddNorm is in-place on DCU when it folds the previous
  // layer's MLP output into the residual stream.  Keep a stable in-place
  // buffer and copy the previous layer output into it first.
  if (add_input_to_residual) {
    MemcpyAsync(hidden_a.GetPtr<void>(), hidden_states[0].GetPtr<void>(), hidden_states[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  }
  std::vector<Tensor> normalized{hidden_a};
  STATUS_CHECK_RETURN(input_add_norm_->Forward(normalized, residual, add_input_to_residual));

  STATUS_CHECK_RETURN(attention_conv_->Prepare(normalized[0], delta, hidden_b));
  std::vector<Tensor> attention_states{hidden_b};
  std::vector<Tensor> reduce_tensors{reduce};
  STATUS_CHECK_RETURN(
      attention_->Forward(attention_states, reduce_tensors, is_multi_token_forward, forwarding_context));
  std::vector<Tensor> reduced_tensors{reduced};
  // DFlashRuntime deliberately shares the target ModelCommunicator, including
  // its already initialized AITER IPC handle and registered buffers. Reusing
  // that communicator serially avoids creating a second custom collective and
  // removes twelve small RCCL launches from each six-layer draft step.
  if (auto& communicator = forwarding_context.GetModelCommunicator()) {
    STATUS_CHECK_RETURN(communicator->ReduceSum(reduce_tensors, reduced_tensors, is_multi_token_forward,
                                                /*use_custom=*/true));
  }
  const Tensor& attention_output = forwarding_context.GetModelCommunicator() ? reduced_tensors[0] : attention_states[0];
  STATUS_CHECK_RETURN(attention_conv_->Finish(attention_output, delta, hidden_a));

  STATUS_CHECK_RETURN(post_attention_add_norm_->Forward(&hidden_a, &residual[0], &hidden_a));
  STATUS_CHECK_RETURN(mlp_conv_->Prepare(hidden_a, delta, hidden_b));
  STATUS_CHECK_RETURN(mlp_->Forward(hidden_b, gate_up, activated, reduce));
  reduce_tensors[0] = reduce;
  reduced_tensors[0] = reduced;
  if (auto& communicator = forwarding_context.GetModelCommunicator()) {
    STATUS_CHECK_RETURN(communicator->ReduceSum(reduce_tensors, reduced_tensors, is_multi_token_forward,
                                                /*use_custom=*/true));
  }
  const Tensor& mlp_output = forwarding_context.GetModelCommunicator() ? reduced_tensors[0] : reduce_tensors[0];
  STATUS_CHECK_RETURN(mlp_conv_->Finish(mlp_output, delta, hidden_b));
  hidden_states[0] = hidden_b;
  return Status();
}

}  // namespace ksana_llm
