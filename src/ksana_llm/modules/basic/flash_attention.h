/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "ksana_llm/models/base/layer_creation_context.h"

namespace ksana_llm {

template <typename T>
class FlashAttention {
 public:
  // Disable a default constructor
  FlashAttention(bool is_neox, const LayerCreationContext<T>& creation_context,
                 const AttentionCreationConfig& attn_config);

  ~FlashAttention();

  // TODO(robertyuan): param after output tensor should be removed
  Status Forward(std::vector<Tensor>& input_tensors, std::shared_ptr<ModelInput>& model_input,
                 std::vector<Tensor>& output_tensors, std::vector<Tensor>& shared_buffer_,
                 const AttentionForwardContext& forward_context, Tensor query_layernorm_weight,
                 Tensor key_layernorm_weight);

 private:
  Status AddAttentionPrefixCache(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                                 std::vector<Tensor>& hidden_buffer_1_, std::vector<Tensor>& shared_buffer_);

  Status RemoveAttentionPrefixCache(std::vector<Tensor>& hidden_buffer_0_, std::shared_ptr<ModelInput>& model_input_,
                                    std::vector<Tensor>& hidden_buffer_1_, std::vector<Tensor>& shared_buffer_);

 protected:
  std::shared_ptr<BaseLayer> flash_attention_layer_;
  bool reuse_prefix_caching_;
  std::shared_ptr<Context> context_;
  int rank_;
};
}  // namespace ksana_llm
