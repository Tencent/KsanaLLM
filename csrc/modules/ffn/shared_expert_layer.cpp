/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/ffn/shared_expert_layer.h"

#include <algorithm>

#include "models/base/buffer_manager.h"

namespace ksana_llm {

TensorBuffer* SharedExpertLayer::CreateParallelBuffer(BufferManager* buffer_mgr,
                                                      const LayerCreationContext& creation_context,
                                                      const ModelCreationConfig& model_creation_config,
                                                      DataType dtype) {
  size_t inter_per_rank = model_creation_config.attn_config.layer_info.moe->shared_expert_inter_size;
  if (!creation_context.runtime_config.enable_full_shared_expert) {
    inter_per_rank /= creation_context.context->global->GetTensorParallelSize();
  }
  // Down projection produces all hidden columns on every TP rank, so hidden_units is not divided by TP.
  const size_t hidden_units = model_creation_config.attn_config.layer_info.base_cfg->hidden_units;
  // Projection scratch and down output reuse the first region; activation occupies the tail.
  const std::vector<size_t> shape{creation_context.runtime_config.max_step_token_num,
                                  std::max(2 * inter_per_rank, hidden_units) + inter_per_rank};
  auto* buffer = buffer_mgr->CreateBufferTensor("shared_expert_buffer", shape, dtype);
  KLLM_LOG_INFO << "Allocated shared_expert_buffer for shared expert / MoE overlap, shape=" << shape;
  return buffer;
}

SharedExpertLayer::SharedExpertLayer(int layer_idx, LayerCreationContext& creation_context,
                                     ModelCreationConfig& model_creation_config, const std::string& weight_name_format,
                                     TensorBuffer* parallel_buffer)
    : parallel_buffer_(parallel_buffer) {
  // Determine configuration (same logic as TwoLayeredFFN::InitConfig)
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  const std::string up_gate_proj_weights_name =
      fmt::format(fmt::runtime("model.layers.{}" + weight_name_format), layer_idx, "gate_up_proj");

  enable_full_shared_expert_ = creation_context.runtime_config.enable_full_shared_expert;

  if (creation_context.base_weight->GetModelWeights(up_gate_proj_weights_name).GetElementNumber() > 0) {
    fuse_gate_up_proj_ = true;
    // Check if silu_mul can be fused into fp8 group quant before down projection
    const std::string down_proj_weights_name =
        fmt::format(fmt::runtime("model.layers.{}" + weight_name_format), layer_idx, "down_proj");
#ifdef ENABLE_CUDA
    fuse_silu_mul_ = creation_context.base_weight->GetModelWeights(down_proj_weights_name).dtype == TYPE_FP8_E4M3 &&
                     creation_context.base_cfg->quant->method == QUANT_BLOCK_FP8_E4M3;
#elif defined(ENABLE_KUNLUN)
    fuse_silu_mul_ = creation_context.base_weight->GetModelWeights(down_proj_weights_name).dtype == TYPE_INT8 &&
                     creation_context.base_cfg->activation_function != "situ";
#endif
  } else {
    fuse_gate_up_proj_ = false;
  }
  KLLM_LOG_INFO << fmt::format("fuse_silu_mul_: {}, fuse_gate_up_proj_: {}", fuse_silu_mul_, fuse_gate_up_proj_);

  // Use secondary_workspace_mgr for SharedExpert's Linear layers.
  // This ensures their GEMM workspace is independent from the primary stream layers (MoE, Attention),
  // allowing safe parallel execution on SecondaryComputeStream.
  LayerCreationContext ctx = creation_context;
  if (creation_context.secondary_workspace_mgr) {
    ctx.workspace_mgr = creation_context.secondary_workspace_mgr;
  }

  // Create Linear layers (same logic as TwoLayeredFFN::InitLayers)
  LinearComputeBackend linear_compute_backend = model_creation_config.attn_config.layer_info.quant_backend;

  if (fuse_gate_up_proj_) {
    gate_up_proj_ = std::make_shared<Linear>(
        fmt::format(fmt::runtime(layer_prefix + weight_name_format), "gate_up_proj"), ctx, linear_compute_backend);
  } else {
    gate_proj_ = std::make_shared<Linear>(
        fmt::format(fmt::runtime(layer_prefix + weight_name_format), "gate_proj"), ctx, linear_compute_backend);
    up_proj_ = std::make_shared<Linear>(fmt::format(fmt::runtime(layer_prefix + weight_name_format), "up_proj"), ctx,
                                        linear_compute_backend);
  }

  down_proj_ = std::make_shared<Linear>(fmt::format(fmt::runtime(layer_prefix + weight_name_format), "down_proj"), ctx,
                                        linear_compute_backend);

  if (!fuse_silu_mul_) {
    if (creation_context.base_cfg->activation_function == "situ") {
      situ_mul_ = std::make_shared<SituMul>(ctx);
      use_situ_ = true;
    } else {
      silu_mul_ = std::make_shared<SiluMul>(ctx);
    }
  }
}

Status SharedExpertLayer::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                  std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                  ForwardingContext& forwarding_context, const LayerExecContext& exec_ctx) {
  // When exec_ctx has stream override and a buffer is set, use the independent buffer.
  // Otherwise, fall back to shared hidden_buffer_1 from ForwardingBuffers.
  if (exec_ctx.HasStreamOverride() && parallel_buffer_) {
    CREATE_BUFFER_SCOPE(buffer_tensors, parallel_buffer_);
    Tensor& projected = buffer_tensors[0];
    Tensor down_input;

    if (fuse_gate_up_proj_) {
      STATUS_CHECK_RETURN(gate_up_proj_->Forward(hidden_buffer_tensors_0[0], projected, exec_ctx));
      if (!fuse_silu_mul_) {
        const size_t activation_offset =
            std::max(projected.GetElementNumber(), hidden_buffer_tensors_0[0].GetElementNumber());
        std::vector<Tensor> activated{
            projected.GetView({projected.shape[0], projected.shape[1] / 2}, activation_offset)};
        if (use_situ_) {
          STATUS_CHECK_RETURN(situ_mul_->Forward(projected, activated, exec_ctx));
        } else {
          STATUS_CHECK_RETURN(silu_mul_->Forward(projected, activated, exec_ctx));
        }
        down_input = activated[0];
      } else {
        down_input = projected;
      }
    } else {
      STATUS_CHECK_RETURN(up_proj_->Forward(hidden_buffer_tensors_0[0], projected, exec_ctx));
      // Write gate directly into the activation region so split SiLU is in-place.
      std::vector<Tensor> activated{projected.GetView(
          projected.shape, std::max(2 * projected.GetElementNumber(), hidden_buffer_tensors_0[0].GetElementNumber()))};
      STATUS_CHECK_RETURN(gate_proj_->Forward(hidden_buffer_tensors_0[0], activated[0], exec_ctx));
      STATUS_CHECK_RETURN(silu_mul_->Forward(activated[0], projected, activated, exec_ctx));
      down_input = activated[0];
    }

    STATUS_CHECK_RETURN(down_proj_->Forward(down_input, buffer_tensors[0], exec_ctx));
  } else {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);

    if (exec_ctx.preserve_shared_expert_input && fuse_gate_up_proj_ && fuse_silu_mul_ &&
        forwarding_context.GetModelCommunicator() && !enable_full_shared_expert_) {
      // Preserve both hidden_buffer_tensors_0[0] and hidden_buffer_1's handle so the caller
      // can reuse mlp_input without aliasing hidden_buffer_1 to hidden_buffer_0.
      STATUS_CHECK_RETURN(gate_up_proj_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
      STATUS_CHECK_RETURN(down_proj_->Forward(hidden_buffer_tensors_1[0], reduce_buffer_tensors[0]));
      return Status();
    }

    if (fuse_gate_up_proj_) {
      STATUS_CHECK_RETURN(gate_up_proj_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
      std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
      if (!fuse_silu_mul_) {
        if (use_situ_) {
          STATUS_CHECK_RETURN(situ_mul_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1));
        } else {
          STATUS_CHECK_RETURN(silu_mul_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1));
        }
        std::swap(hidden_buffer_tensors_0, hidden_buffer_tensors_1);
      }
    } else {
      auto& gated_buffer_ = reduce_buffer_tensors;
      STATUS_CHECK_RETURN(gate_proj_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
      STATUS_CHECK_RETURN(up_proj_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0]));
      std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
      STATUS_CHECK_RETURN(silu_mul_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], hidden_buffer_tensors_0));
    }

    // down_proj MatMul
    if (forwarding_context.GetModelCommunicator() && !enable_full_shared_expert_) {
      STATUS_CHECK_RETURN(down_proj_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0]));
    } else {
      STATUS_CHECK_RETURN(down_proj_->Forward(hidden_buffer_tensors_0[0], hidden_buffer_tensors_1[0]));
      std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
    }
  }

  return Status();
}

}  // namespace ksana_llm
