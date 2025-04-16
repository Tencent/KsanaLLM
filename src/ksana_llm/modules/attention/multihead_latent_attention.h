/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common/common_model.h"
#include "ksana_llm/models/common/common_weight.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/utils.h"

#include "ksana_llm/models/communicator/tp_communicator.h"
#include "ksana_llm/modules/basic/flash_mla_attention.h"
#include "ksana_llm/modules/basic/linear.h"
#include "ksana_llm/modules/basic/paged_mla_attention.h"

namespace ksana_llm {

// Buffers used in mla.
// TODO(robertyuan): Some maybe reused with other modules
struct MlaBuffers {
  TensorBuffer* q_buffer_;
  TensorBuffer* q_rope_buffer_;
  TensorBuffer* kv_buffer_;
  TensorBuffer* k_rope_buffer_;

  // The tensor buffer used for flash attn, used to store qkv data with prefix part.
  TensorBuffer* prefix_k_buffer_;
  TensorBuffer* prefix_v_buffer_;
  TensorBuffer* prefix_o_buffer_;
  TensorBuffer* prefix_kv_buffer_;
  TensorBuffer* prefix_k_up_buffer_;
  TensorBuffer* prefix_v_up_buffer_;
};

template <typename T>
class MultiHeadLatentAttention {
 public:
  MultiHeadLatentAttention(int layer_idx, bool is_neox, LayerCreationContext<T>& creation_context,
                           ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers);

  Status Forward(std::vector<Tensor>& hidden_buffer_0_, std::vector<Tensor>& reduce_buffer_,
                 ForwardingContext<T>& forwarding_context_);

  static Status CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                              MlaBuffers& mla_buffers);

 private:
  Status FlashAttentionForward(std::vector<Tensor>& hidden_buffer_0_, std::vector<Tensor>& hidden_buffer_1_,
                               std::vector<Tensor>& reduce_buffer_, Tensor& prefill_q_buffer_, Tensor& q_rope_buffer_,
                               Tensor& kv_buffer_, Tensor& k_rope_buffer_, ForwardingContext<T>& forwarding_context_);

  Status PagedAttentionForward(std::vector<Tensor>& hidden_buffer_0_, std::vector<Tensor>& hidden_buffer_1_,
                               std::vector<Tensor>& reduce_buffer_, Tensor& decode_q_buffer_, Tensor& q_rope_buffer_,
                               Tensor& kv_buffer_, Tensor& k_rope_buffer_, ForwardingContext<T>& forwarding_context_);

 private:
  int layer_idx_;
  MlaBuffers& mla_buffers_;

 protected:
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::shared_ptr<BaseLayer> set_torch_stream_layers_;
#endif

  bool use_q_lora_ = false;

  std::shared_ptr<Linear<T>> attn_q_a_projs_;
  std::shared_ptr<Linear<T>> attn_kv_a_lora_projs_;
  std::shared_ptr<Linear<T>> attn_kv_a_ropes_;
  std::shared_ptr<Linear<T>> attn_q_b_lora_projs_;
  std::shared_ptr<Linear<T>> attn_q_b_rope_projs_;
  std::shared_ptr<Linear<T>> attn_kv_b_nope_projs_;
  std::shared_ptr<Linear<T>> attn_v_head_projs_;
  std::shared_ptr<Linear<T>> attn_w_q_uks_;
  std::shared_ptr<FlashMlaAttention<T>> flash_mla_attention_layers_;
  std::shared_ptr<PagedMlaAttention<T>> paged_mla_attention_layers_;
  static uint32_t qk_nope_head_dim_;
  static int head_num_per_tp_;

  std::shared_ptr<Layernorm<T>> kv_a_layernorms_;
  std::shared_ptr<Layernorm<T>> q_a_layernorms_;

  bool enable_compressed_kv_;
};

}  // namespace ksana_llm
