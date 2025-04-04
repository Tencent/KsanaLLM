/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models_new/common/new_common_model.h"

#include "ksana_llm/models_new/communicator/tp_communicator.h"
#include "ksana_llm/modules/attention/cross_layer_attention.h"
#include "ksana_llm/modules/ffn/two_layered_ffn.h"

#include "ksana_llm/modules/basic/moe.h"

namespace ksana_llm {

template <typename T>
class HunyuanDecoderLayer {
 public:
  HunyuanDecoderLayer(int layer_idx, std::vector<Tensor>& moe_buffer, int cla_share_factor, ClaBuffers& cla_buffers,
                      LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config);
  ~HunyuanDecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext<T>& forwarding_context_);

 private:
  Status ForwardMlp(const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward,
                    ForwardingContext<T>& forwarding_context_);

 private:
  int layer_idx_;
  std::shared_ptr<Add<T>> adds_;
  std::shared_ptr<Layernorm<T>> input_layernorms_;
  std::shared_ptr<Layernorm<T>> post_attention_layernorms_;

  std::shared_ptr<CrossLayerAttention<T>> cla_;

  std::shared_ptr<TwoLayeredFFN<T>> shared_mlps_;
  std::shared_ptr<MoE<T>> moes_;
  std::shared_ptr<Linear<T>> expert_gates_;
  std::shared_ptr<TpCommunicator<T>> tp_comm_;

  std::vector<Tensor>& moe_buffer_;
};

template <typename T>
class __attribute__((visibility("hidden"))) NewHunyuanLargeModel : public NewCommonModel<T> {
 public:
  NewHunyuanLargeModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                       std::shared_ptr<BaseWeight> base_weight);

 private:
  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) override;

  // Execute the forward of specific layers.
  Status LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode = RunMode::kMain) override;

 protected:
  using NewCommonModel<T>::GetHiddenUnitBuffer;
  using NewCommonModel<T>::SetHiddenUnitBuffer;

 private:
  // for cla (if the model not use cross of attention, default nullptr)
  int cla_share_factor_;
  ClaBuffers cla_buffers_;
  std::vector<Tensor> moe_buffer_{1};

  std::map<int, std::shared_ptr<HunyuanDecoderLayer<T>>> decoder_layers_;
};

}  // namespace ksana_llm
