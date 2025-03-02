/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common_moe/common_moe_model.h"
#include "ksana_llm/models/common_moe/common_moe_weight.h"

namespace ksana_llm {

template <typename T>
class __attribute__((visibility("hidden"))) HunyuanLargeModel : public CommonMoeModel<T> {
 public:
  HunyuanLargeModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                    std::shared_ptr<BaseWeight> base_weight);

  // Initialize the run config.
  void InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight);

 protected:
  Status CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                         const std::vector<Tensor>& attention_input, const bool is_multi_token_forward) override;

  Status CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                   const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward) override;

 private:
  Status QKVClaBufferCopy(const int layer_idx);

 protected:
  using CommonModel<T>::context_;
  using CommonModel<T>::rank_;

  using CommonModel<T>::model_config_;
  using CommonModel<T>::model_input_;
  using CommonModel<T>::model_output_;
  using CommonModel<T>::is_cudagraph_enabled;
  using CommonModel<T>::model_communicator_;
  using CommonModel<T>::cuda_graph_input_;
  using CommonModel<T>::cuda_graph_output_;

  using CommonModel<T>::add_layer_;
  using CommonModel<T>::attn_qkv_proj_layer_;
  using CommonModel<T>::attn_o_proj_layer_;
  using CommonModel<T>::flash_attention_layers_;
  using CommonModel<T>::paged_attention_layers_;

  using CommonModel<T>::hidden_buffer_0_;
  using CommonModel<T>::hidden_buffer_1_;
  using CommonModel<T>::reduce_buffer_;
  using CommonModel<T>::gated_buffer_;

  using CommonModel<T>::qkv_pitch_;
  using CommonModel<T>::q_pitch_;
  using CommonModel<T>::kv_pitch_;
  // for q k norm
  using CommonModel<T>::query_layernorm_weight_;
  using CommonModel<T>::key_layernorm_weight_;

  using CommonMoeModel<T>::moe_buffer_;
  using CommonMoeModel<T>::moe_layer_;
  using CommonMoeModel<T>::expert_gating_layer_;
  using CommonMoeModel<T>::share_expert_gate_proj_layer_;
  using CommonMoeModel<T>::share_expert_up_proj_layer_;
  using CommonMoeModel<T>::share_expert_down_proj_layer_;
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  using CommonMoeModel<T>::set_torch_stream_layer_;
#endif

 private:
  // for cla (if the model not use cross of attention, default nullptr)
  std::vector<Tensor> cla_k_buffer_{1};
  std::vector<Tensor> cla_v_buffer_{1};
};

}  // namespace ksana_llm
