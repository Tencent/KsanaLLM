/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/layers/moe_layer.h"
#include "ksana_llm/models/common/common_model.h"
#include "ksana_llm/models/common/common_weight.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/utils.h"

namespace ksana_llm {

template <typename T>
class __attribute__((visibility("hidden"))) CommonMlaModel : virtual public CommonModel<T> {
 public:
  CommonMlaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context);
  // Initialize the run config.
  void InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight);

 protected:
  Status CreateProjLayer(std::shared_ptr<BaseWeight>& base_weight);
  virtual Status CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                 const std::vector<Tensor>& attention_input,
                                 const bool is_multi_token_forward) override;

  virtual Status FlashAttentionForward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight, const int layer_idx);

  virtual Status PagedAttentionForward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight, const int layer_idx);

 protected:
  using CommonModel<T>::context_;
  using CommonModel<T>::rank_;

  using CommonModel<T>::model_config_;
  using CommonModel<T>::pipeline_config_;
  using CommonModel<T>::layer_num_on_node_;
  using CommonModel<T>::silu_mul_layer_;
  using CommonModel<T>::model_output_;
  using CommonModel<T>::model_communicator_;
  using CommonModel<T>::cos_sin_cache_tensor_;
  using CommonModel<T>::vocab_size_;
  using CommonModel<T>::vocab_size_pad_;
  using CommonModel<T>::model_run_config_;
  using CommonModel<T>::model_input_;
  using CommonModel<T>::prefix_caching_enabled_;
  using CommonModel<T>::forward_shape_;
  using CommonModel<T>::query_layernorm_weight_;
  using CommonModel<T>::key_layernorm_weight_;
  using CommonModel<T>::flag_tensor_;

  using CommonModel<T>::matmul_layer_factory_;
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  using CommonModel<T>::set_torch_stream_layer_;
#endif

  using CommonModel<T>::hidden_buffer_0_;
  using CommonModel<T>::hidden_buffer_1_;
  using CommonModel<T>::shared_buffer_;
  using CommonModel<T>::gated_buffer_;
  using CommonModel<T>::reduce_buffer_;
  using CommonModel<T>::paged_buffer_;
  std::vector<Tensor> q_buffer_{1};
  std::vector<Tensor> q_rope_buffer_{1};
  std::vector<Tensor> kv_buffer_{1};

  // The tensor buffer used for flash attn, used to store qkv data with prefix part.
  Tensor prefix_q_buffer_;
  Tensor prefix_k_buffer_;
  Tensor prefix_v_buffer_;
  Tensor prefix_o_buffer_;
  Tensor prefix_kv_buffer_;
  Tensor prefix_k_up_buffer_;
  Tensor prefix_v_up_buffer_;

  std::vector<Tensor> k_rope_buffer_{1};
  std::vector<Tensor> prefill_q_buffer_{1};
  std::vector<Tensor> decode_q_buffer_{1};
  std::shared_ptr<BaseLayer> attn_q_lora_proj_layer_;
  std::shared_ptr<BaseLayer> attn_q_rope_proj_layer_;
  std::shared_ptr<BaseLayer> attn_q_a_proj_layer_;
  std::shared_ptr<BaseLayer> attn_kv_a_lora_proj_layer_;
  std::shared_ptr<BaseLayer> attn_kv_a_rope_layer_;
  std::shared_ptr<BaseLayer> attn_q_b_lora_proj_layer_;
  std::shared_ptr<BaseLayer> attn_q_b_rope_proj_layer_;
  std::shared_ptr<BaseLayer> attn_kv_b_nope_proj_layer_;
  std::shared_ptr<BaseLayer> attn_v_head_proj_layer_;
  std::shared_ptr<BaseLayer> attn_w_q_uk_layer_;
  std::vector<std::shared_ptr<BaseLayer>> flash_mla_attention_layers_;
  std::vector<std::shared_ptr<BaseLayer>> paged_mla_attention_layers_;
  uint32_t qk_nope_head_dim_ = 0;
  int head_num_per_tp_ = 0;
};

}  // namespace ksana_llm
