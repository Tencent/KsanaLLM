/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/layers_pt/add.h"
#include "ksana_llm/layers_pt/flash_attention.h"
#include "ksana_llm/layers_pt/linear.h"
#include "ksana_llm/layers_pt/paged_attention.h"
#include "ksana_llm/layers_pt/silu_mul.h"

#include "ksana_llm/models_new/common/forwarding_context.h"
#include "ksana_llm/models_new/common/new_common_model.h"

namespace ksana_llm {

template <typename T>
class CommonAttention {
 public:
  CommonAttention(int layer_idx, bool qkv_add_bais, bool is_neox, LayerCreationContext<T>& creation_context,
                  ModelCreationConfig& model_creation_config);

  Status Forward(const std::vector<Tensor>& attention_input, const bool is_multi_token_forward,
                 ForwardingContext<T>& forwarding_context_);

 private:
  Status FlashAttentionForward(ForwardingContext<T>& forwarding_context_);

  Status PagedAttentionForward(ForwardingContext<T>& forwarding_context_);

  Status CommonAttnOut(ForwardingContext<T>& forwarding_context_);

 private:
  int layer_idx_;
  std::shared_ptr<FlashAttention<T>> flash_attentions_;
  std::shared_ptr<PagedAttention<T>> paged_attentions_;

  bool add_qkv_bais_;
  Tensor qkv_bais_;

  std::shared_ptr<Add<T>> adds_;
  std::shared_ptr<SiluMul<T>> silu_muls_;

  std::shared_ptr<Linear<T>> attn_qkv_projs_;
  std::shared_ptr<Linear<T>> attn_o_projs_;
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::shared_ptr<BaseLayer> set_torch_stream_layer_;
#endif
};  // namespace ksana_llm

}  // namespace ksana_llm
