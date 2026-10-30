/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/paged_mla_attention_layer.h"
#include "layers/paged_sparse_mla_attention_layer.h"
#include "models/base/attention_forward_context.h"
#include "models/base/layer_creation_context.h"

namespace ksana_llm {

class DcpCommunicator;

class PagedMlaAttention {
 public:
  // Disable a default constructor
  PagedMlaAttention(const size_t layer_idx, bool is_neox, const LayerCreationContext& creation_context,
                    const AttentionCreationConfig& attn_config);

  ~PagedMlaAttention() = default;

  // dcp_communicator: non-null only when dcp_size > 1 -- see PagedMlaAttentionInputs::dcp_communicator.
  Status Forward(const std::shared_ptr<ModelInput>& model_input, PagedAttentionMeta& page_meta,
                 const AttentionForwardContext& attn_ctx, std::vector<Tensor>& hidden_buffer_tensors_1,
                 Tensor& decode_q_buffer_tensor, Tensor& q_rope_buffer_tensor, Tensor& kv_buffer_tensor,
                 Tensor& k_rope_buffer_tensor, Tensor& indices_tensor, std::vector<Tensor>& output_tensors,
                 DcpCommunicator* dcp_communicator = nullptr);

 protected:
  std::shared_ptr<PagedMlaAttentionLayer> paged_mla_layer_;
  std::shared_ptr<PagedSparseMlaAttentionLayer> paged_sparse_mla_layer_;
};
}  // namespace ksana_llm
