/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/norm_type.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/tp_communicator.h"
#include "modules/basic/fuse_post_attention_add_norm.h"
#include "modules/basic/fuse_pre_attention_add_norm.h"

namespace ksana_llm {

enum class ReduceFuseType { kPreAttn, kPostAttn };

/**
 * Fused the next three steps into one kernel operation for dtype: fp16, bf16
 * Step 1: tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0)
 * Step 2: add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer)
 * Step 3 (optional): layernorm_layer_->Forward(residual_buffer, hidden_buffer_tensors_0)
 *                    (pre_attention_add_norm/post_attention_add_norm)
 */
class FusedAllReduceNormAdd {
 public:
  FusedAllReduceNormAdd(const std::string& weight_name, float norm_eps, const LayerCreationContext& creation_context,
                        const std::string& norm_type_str = "rmsnorm");

  ~FusedAllReduceNormAdd();

  Status Forward(std::vector<Tensor>& reduce_buffer_tensors, std::vector<Tensor>& residual_buffer,
                 std::vector<Tensor>& output_tensors, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, bool need_add_residual = true, bool need_apply_norm = true);

 private:
  Tensor layernorm_weight_;
  std::shared_ptr<BaseLayer> all_reduce_residual_add_norm_layer_;
  std::shared_ptr<TpCommunicator> tp_comm_;
  std::shared_ptr<Add> add_;
  std::shared_ptr<FusePreAttentionAddNorm> pre_attention_add_norm_;
  std::shared_ptr<FusePostAttentionAddNorm> post_attention_add_norm_;
  ReduceFuseType reduce_fuse_type_ = ReduceFuseType::kPostAttn;
  NormType norm_type_ = NormType::RMSNORM;

  // Message size below this threshold is tested to have good performance gain
  const size_t kAllReduceFusionThreshold = 128 * 7168 * 2;
};

}  // namespace ksana_llm
