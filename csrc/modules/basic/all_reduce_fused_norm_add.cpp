/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/all_reduce_fused_norm_add.h"

#include "layers/all_reduce_residual_add_norm_layer.h"

namespace ksana_llm {

FusedAllReduceNormAdd::FusedAllReduceNormAdd(const std::string& weight_name, float norm_eps,
                                             const LayerCreationContext& creation_context,
                                             const std::string& norm_type_str) {
  if (norm_type_str == "rmsnorm") {
    norm_type_ = NormType::RMSNORM;
  } else if (norm_type_str == "layernorm") {
    norm_type_ = NormType::LAYERNORM;
  } else {
    KLLM_THROW(fmt::format("Unsupported norm function: {}", norm_type_str));
  }
  layernorm_weight_ = creation_context.base_weight->GetModelWeights(weight_name);
  all_reduce_residual_add_norm_layer_ = std::make_shared<AllReduceResidualAddNormLayer>();
  all_reduce_residual_add_norm_layer_->Init({norm_eps, layernorm_weight_, tp_comm_}, creation_context.runtime_config,
                                            creation_context.context, creation_context.rank);
  tp_comm_ = std::make_shared<TpCommunicator>();
  if (weight_name.find("post_attention") != std::string::npos) {
    reduce_fuse_type_ = ReduceFuseType::kPostAttn;
    post_attention_add_norm_ =
        std::make_shared<FusePostAttentionAddNorm>(weight_name, norm_eps, creation_context, norm_type_str);
  } else {
    reduce_fuse_type_ = ReduceFuseType::kPreAttn;
    pre_attention_add_norm_ =
        std::make_shared<FusePreAttentionAddNorm>(weight_name, norm_eps, creation_context, norm_type_str);
  }
  add_ = std::make_shared<Add>(creation_context);
}

FusedAllReduceNormAdd::~FusedAllReduceNormAdd() {}

Status FusedAllReduceNormAdd::Forward(std::vector<Tensor>& reduce_buffer_tensors, std::vector<Tensor>& residual_buffer,
                                      std::vector<Tensor>& output_tensors, const bool is_multi_token_forward,
                                      ForwardingContext& forwarding_context, bool need_add_residual,
                                      bool need_apply_norm) {
  // tokenweave allreduce fusion requires multicast support
  // trtllm allreduce fusion is only beneficial for small message sizes with world size==2

  // This instance's reduce is the attention output's (o_proj/kv_b_proj: sharded on
  // GlobalContext::GetAttentionWeightShardSize()) iff it's the post-attn one -- see the weight_name
  // dispatch in the constructor above. Under CP that weight is sharded on the ATTN_TP sub-group, not
  // the full tp_size, so the reduce must be scoped to NCCLParam::attn_tp_comm (see
  // TpCommunicator::AllReduce's use_attn_tp_scope); the custom/multicast fused paths below have no
  // sub-communicator support at all, so they must be skipped in that case regardless of hardware.
  // DCP does not scope this: it keeps head-sharding/O_PROJ unchanged from the non-DCP case (see
  // GlobalContext::GetAttentionWeightShardSize's doc comment), so its reduce always targets the
  // full, node-wide TP group here, same as when DCP is disabled.
  const auto& model_input = forwarding_context.GetModelInput();
  const bool use_attn_tp_scope =
      reduce_fuse_type_ == ReduceFuseType::kPostAttn && model_input != nullptr && model_input->cp_size_ > 1;

  // Case 1: AllReduce + Residual
  if (!need_apply_norm) {
    if (!use_attn_tp_scope && forwarding_context.GetContext()->device->ext->IsMulticastSupported()) {
      auto* typed = static_cast<AllReduceResidualAddNormLayer*>(all_reduce_residual_add_norm_layer_.get());
      return typed->Forward(&reduce_buffer_tensors[0], &residual_buffer[0]);
    } else {
      tp_comm_->AllReduce(reduce_buffer_tensors, output_tensors, is_multi_token_forward, forwarding_context,
                          use_attn_tp_scope);
      return add_->Forward(output_tensors[0], residual_buffer[0], residual_buffer);
    }
  }

  // Case 2: AllReduce + Residual + Norm
  bool use_custom = !use_attn_tp_scope && forwarding_context.GetContext()->device->ext->IsMulticastSupported();
#ifdef ENABLE_CUDA
  {
    // TRT allreduce one-shot fusion requires message to fit within workspace.
    // TP=2 lamport_comm_size = RoundUp(2*5MB,2MB) = 10MB → max per-message = 5MB.
    // TP=4 lamport_comm_size = RoundUp(4*1MB,2MB) = 4MB  → max per-message = 1MB.
    // Cap the static threshold to avoid workspace overflow on TP≥4.
    size_t effective_threshold = kAllReduceFusionThreshold;  // 1.75MB, safe for TP=2
    if (forwarding_context.GetContext()->global->GetTensorParallelSize() >= 4) {
      effective_threshold = 1024 * 1024;  // 1MB max for TP≥4 TRT workspace
      if (effective_threshold > kAllReduceFusionThreshold) effective_threshold = kAllReduceFusionThreshold;
    }
    if (!use_attn_tp_scope && reduce_buffer_tensors[0].GetTotalBytes() <= effective_threshold &&
        forwarding_context.GetContext()->device->ext->GetTrtAllReduceBuffers().front() != nullptr) {
      use_custom = true;
    }
  }
#endif
  // The custom fused layer (AllReduceResidualAddNormLayer) applies RMSNorm only.
  // Gate it last so every use_custom=true path above is constrained; LayerNorm (and
  // any other norm type) takes the tp_comm + Fuse*AddNorm path below, which supports
  // both norm flavors via AddNormLayer.
  use_custom = use_custom && (norm_type_ == NormType::RMSNORM);
  if (use_custom) {
    auto* typed = static_cast<AllReduceResidualAddNormLayer*>(all_reduce_residual_add_norm_layer_.get());
    STATUS_CHECK_RETURN(typed->Forward(&reduce_buffer_tensors[0], &residual_buffer[0], &output_tensors[0]));
  } else {
    tp_comm_->AllReduce(reduce_buffer_tensors, output_tensors, is_multi_token_forward, forwarding_context,
                        use_attn_tp_scope);
    if (reduce_fuse_type_ == ReduceFuseType::kPreAttn) {
      STATUS_CHECK_RETURN(pre_attention_add_norm_->Forward(output_tensors, residual_buffer, need_add_residual));
    } else {
      STATUS_CHECK_RETURN(post_attention_add_norm_->Forward(output_tensors, residual_buffer));
    }
  }
  return Status();
}

}  // namespace ksana_llm
