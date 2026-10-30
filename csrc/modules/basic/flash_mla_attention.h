/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/flash_mla_attention_layer.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "models/base/attention_forward_context.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/cp_communicator.h"
#include "modules/basic/linear.h"

namespace ksana_llm {

class FlashMlaAttention {
 public:
  // Disable a default constructor
  FlashMlaAttention(const size_t layer_idx, bool is_neox, const LayerCreationContext& creation_context,
                    const AttentionCreationConfig& attn_config);

  ~FlashMlaAttention() = default;

  Status Forward(const std::shared_ptr<ModelInput>& model_input, const AttentionForwardContext& attn_ctx,
                 std::vector<Tensor>& k_buffer, std::vector<Tensor>& v_buffer, Tensor& context_q_nope_rope_tensor,
                 Tensor& context_q_nope_tensor, Tensor& context_q_rope_tensor, Tensor& kv_buffer_tensor,
                 Tensor& k_rope_buffer_tensor, Tensor& indices_tensor, std::vector<Tensor>& output_tensors,
                 std::shared_ptr<CpCommunicator> cp_communicator, Tensor& cp_full_kv_buffer,
                 Tensor& cp_full_k_rope_buffer, Tensor& cp_full_k_nope_buffer, Tensor& cp_full_v_buffer);

 protected:
  std::shared_ptr<Linear> kv_b_nope_proj_;
  std::shared_ptr<Linear> v_head_proj_;
  std::shared_ptr<FlashMlaAttentionLayer> flash_mla_attention_layer_;
  std::shared_ptr<FlashSparseMlaAttentionLayer> flash_sparse_mla_attention_layer_;

  Tensor kv_b_nope_proj_weight_;
  Tensor v_head_proj_weight_;

#ifdef ENABLE_KUNLUN
  // Kunlun optimization: concat kv_b_nope_proj + v_head_proj into single matmul
  std::shared_ptr<Linear> kv_b_proj_combined_;
  Tensor kv_b_proj_combined_weight_;
  // Output dim of kv_b_proj_combined: head_num_per_tp * (qk_nope_head_dim + v_head_dim)
  size_t kv_b_proj_output_dim_ = 0;
#endif
};

}  // namespace ksana_llm
