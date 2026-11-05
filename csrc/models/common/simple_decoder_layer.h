/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <optional>

#include "runtime/forward_request.h"

#include "models/communicator/tp_communicator.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/add.h"
#include "modules/basic/add_norm.h"
#include "modules/basic/all_reduce_fused_norm_add.h"
#include "modules/basic/fuse_post_attention_add_norm.h"
#include "modules/basic/fuse_pre_attention_add_norm.h"
#include "modules/basic/layernorm.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

/*
 * This decoder layer is defined according to Llama with config support on
 * is_neox, add_qkv_bias
 * layernorm_position = LayerNormPosition::PRE_NORM
 * */

class SimpleDecoderLayer {
 public:
  SimpleDecoderLayer(int layer_idx, bool is_neox, bool add_qkv_bias, LayerCreationContext& creation_context,
                     ModelCreationConfig& model_creation_config);
  ~SimpleDecoderLayer() {}

  // Optional per-call overrides of the residual hand-off; unset keeps the constructor defaults.
  // Only honored on the fused add+norm path, where a layer may defer its residual to the next layer.
  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, std::optional<bool> before_attn_override = std::nullopt,
                 std::optional<bool> after_mlp_override = std::nullopt);

 private:
  int layer_idx_;
  std::shared_ptr<MultiHeadAttention> mha_;
  std::shared_ptr<TwoLayeredFFN> mlps_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  int cp_size_{1};
  int cp_rank_{0};

  std::shared_ptr<Add> adds_;
  std::shared_ptr<FusePreAttentionAddNorm> pre_attention_add_norm_;
  std::shared_ptr<FusePostAttentionAddNorm> post_attention_add_norm_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_pre_attn_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_post_attn_;

  bool need_add_residual_before_attn_ = false;
  bool need_add_residual_after_mlp_ = true;
  bool use_fused_add_layernorm_ = false;
};

}  // namespace ksana_llm
