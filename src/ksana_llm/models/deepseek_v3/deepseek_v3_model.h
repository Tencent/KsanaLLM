/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/layers/activation_layer.h"
#include "ksana_llm/layers/mul_layer.h"

#include "ksana_llm/models/common/common_model.h"
#include "ksana_llm/modules/attention/multihead_latent_attention.h"

#include "ksana_llm/modules/basic/layernorm.h"
#include "ksana_llm/modules/basic/linear.h"
#include "ksana_llm/modules/basic/moe.h"
#include "ksana_llm/modules/ffn/two_layered_ffn.h"

namespace ksana_llm {
template <typename T>
class DeepSeekV3DecoderLayer {
 public:
  DeepSeekV3DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext<T>& creation_context,
                         ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers, TensorBuffer* moe_buffer);

  ~DeepSeekV3DecoderLayer() = default;
  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext<T>& forwarding_context);

 private:
  Status CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                   const bool is_multi_token_forward, ForwardingContext<T>& forwarding_context);

  Status PrepareAttnDataParallelInput(std::vector<Tensor>& dp_input_buffer_tensors,
                                      std::vector<Tensor>& hidden_buffer_tensors_0,
                                      ForwardingContext<T>& forwarding_context);

  Status ReorderAttnDataParallelOutput(std::vector<Tensor>& reduce_buffer_tensors,
                                       std::vector<Tensor>& hidden_buffer_tensors_0,
                                       std::vector<Tensor>& dp_input_buffer_tensors,
                                       ForwardingContext<T>& forwarding_context);

 private:
  std::shared_ptr<Layernorm<T>> input_layernorm_;
  std::shared_ptr<Layernorm<T>> post_attention_layernorm_;
  std::shared_ptr<Add<T>> add_;
  std::shared_ptr<TpCommunicator<T>> tp_comm_;

  std::shared_ptr<MultiHeadLatentAttention<T>> mla_;

  bool is_moe_;

  std::shared_ptr<TwoLayeredFFN<T>> mlp_;

  std::shared_ptr<TwoLayeredFFN<T>> shared_mlp_;
  std::shared_ptr<Linear<T>> expert_gate_;
  std::shared_ptr<MoE<T>> moe_;

  MlaBuffers& mla_buffers_;
  TensorBuffer* moe_buffer_;
};

template <typename T>
class DeepSeekV3MtpLayer {
 public:
  DeepSeekV3MtpLayer(const int layer_idx, LayerCreationContext<T>& creation_context,
                     ModelCreationConfig& model_creation_config,
                     std::shared_ptr<DeepSeekV3DecoderLayer<T>> decoder_layer);

  ~DeepSeekV3MtpLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context);

 private:
  std::shared_ptr<Layernorm<T>> enorm_;
  std::shared_ptr<Layernorm<T>> hnorm_;
  std::shared_ptr<BaseLayer> concat_layer_;
  std::shared_ptr<Linear<T>> eh_proj_;
  std::shared_ptr<BaseLayer> gather_layer_;
  std::shared_ptr<BaseLayer> emb_lookup_layer_;
  std::shared_ptr<DeepSeekV3DecoderLayer<T>> decoder_layer_;

  std::shared_ptr<TpCommunicator<T>> tp_comm_;
};

template <typename T>
class DeepSeekV3Model : public CommonModel<T> {
 public:
  DeepSeekV3Model(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                  std::shared_ptr<BaseWeight> base_weight);

  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) override;

  Status LayerForward(ForwardingContext<T>& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

 protected:
  using CommonModel<T>::GetHiddenUnitBuffer;
  using CommonModel<T>::SetHiddenUnitBuffer;

  std::map<int, std::shared_ptr<DeepSeekV3DecoderLayer<T>>> layers_;
  std::map<int, std::shared_ptr<DeepSeekV3MtpLayer<T>>> nextn_layers_;

  int first_k_dense_replace_;
  MlaBuffers mla_buffers_;
  TensorBuffer* moe_buffer_;
};
}  // namespace ksana_llm
