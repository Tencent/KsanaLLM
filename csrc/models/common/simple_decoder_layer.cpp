/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/common/simple_decoder_layer.h"

#include <memory>
#include <vector>

#include "device/common_device.h"
#include "fmt/core.h"
#include "runtime/infer_stage.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/request.h"
#include "utils/singleton.h"
#include "utils/string_utils.h"

namespace ksana_llm {

SimpleDecoderLayer::SimpleDecoderLayer(int layer_idx, bool is_neox, bool add_qkv_bias,
                                       LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  adds_ = std::make_shared<Add>(creation_context);

  bool use_qk_norm = model_creation_config.attn_config.layer_info.base_cfg->use_qk_norm;
  mha_ = std::make_shared<MultiHeadAttention>(layer_idx, is_neox, add_qkv_bias, use_qk_norm, creation_context,
                                              model_creation_config);
  mlps_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  tp_comm_ = std::make_shared<TpCommunicator>();

  pre_attention_add_norm_ = std::make_shared<FusePreAttentionAddNorm>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  fused_all_reduce_norm_add_pre_attn_ = std::make_shared<FusedAllReduceNormAdd>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  fused_all_reduce_norm_add_post_attn_ =
      std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".post_attention_layernorm.weight",
                                              model_creation_config.layernorm_config.layernorm_eps, creation_context);

  if (creation_context.weight_type == TYPE_FP16 || creation_context.weight_type == TYPE_BF16) {
    use_fused_add_layernorm_ = true;
    // determine if it is the first layer, if it is not the first layer
    // then we need to add the last residual output of the previous layer
    // to make a fused pre-attetion add_norm
    // MTP/nextn 层 standalone（无跨层 residual 交接）：保持默认
    // before=false / after=true，不参与主 [lower, upper] range 推导
    // （layer_idx=num_layer 在 range 外，两个方向的推导都会误置位）。
    // MTP 关闭时 lower_nextn_layer_idx 保持默认 -1（schedule_config_parser 只在
    // mtp_step_num>0 时赋值），必须把它当"无 nextn 层"处理，否则所有层被误判
    // 为 nextn、need_add_residual_before_attn_ 永不置位，FA 层丢失上一层 MLP 残差。
    const bool is_nextn_layer =
        creation_context.pipeline_config.lower_nextn_layer_idx >= 0 &&
        layer_idx_ >= creation_context.pipeline_config.lower_nextn_layer_idx;
    if (!is_nextn_layer) {
      if (layer_idx_ != creation_context.pipeline_config.lower_layer_idx) {
        need_add_residual_before_attn_ = true;
      }
      // determine if it is the last layer in the pipeline, if it is not the last layer
      // then we skip the last layer add operation and add the residual of the last layer
      // to the start of the next layer
      if (layer_idx_ != creation_context.pipeline_config.upper_layer_idx) {
        need_add_residual_after_mlp_ = false;
      }
    }
  }
}

Status SimpleDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                   ForwardingContext& forwarding_context) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  if (need_add_residual_before_attn_) {
    // AllReduce Fused Norm Add
    STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
        reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
        need_add_residual_before_attn_));
  } else {
    // Fused Norm Add
    STATUS_CHECK_RETURN(
        pre_attention_add_norm_->Forward(hidden_buffer_tensors_0, residual_buffer, need_add_residual_before_attn_));
  }

  // MultiHeadAttention
  {
    PROFILE_EVENT_SCOPE(attn, "attn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
    STATUS_CHECK_RETURN(
        mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);
  }

  // AllReduce Fused Norm Add
  STATUS_CHECK_RETURN(fused_all_reduce_norm_add_post_attn_->Forward(
      reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
      /*need_add_residual*/ true));

  // Common mlp
  {
    PROFILE_EVENT_SCOPE(ffn, "ffn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
    STATUS_CHECK_RETURN(
        mlps_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);
  }

  if (need_add_residual_after_mlp_) {
    // AllReduce Fused Add
    STATUS_CHECK_RETURN(fused_all_reduce_norm_add_pre_attn_->Forward(
        reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
        /*need_add_residual*/ true, /*need_apply_norm*/ false));
  }
  return Status();
}

}  // namespace ksana_llm
