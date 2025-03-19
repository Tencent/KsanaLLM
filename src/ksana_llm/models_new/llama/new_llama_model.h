/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/common/common_weight.h"
#include "ksana_llm/models_new/common/new_common_model.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/status.h"
#include "ksana_llm/utils/utils.h"

#include "ksana_llm/layers_pt/add.h"

#include "ksana_llm/models_new/common/blocks/common_attention.h"
#include "ksana_llm/models_new/common/blocks/common_mlp.h"
#include "ksana_llm/models_new/communicator/tp_communicator.h"

namespace ksana_llm {

template <typename T>
class LlamaDecoderLayer {
 public:
  LlamaDecoderLayer<T>(int layer_idx, LayerCreationContext<T>& creation_context,
                       ModelCreationConfig& model_creation_config);
  ~LlamaDecoderLayer() {}
  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext<T>& forwarding_context_);

 private:
  int layer_idx_;
  std::shared_ptr<CommonAttention<T>> attentions_;
  std::shared_ptr<CommonMLP<T>> mlps_;
  std::shared_ptr<TpCommunicator<T>> tp_comm_;

  std::shared_ptr<Add<T>> adds_;

  bool add_qkv_bais_;
  Tensor qkv_bais_;
  std::shared_ptr<Linear<T>> attn_qkv_projs_;

  std::shared_ptr<Layernorm<T>> input_layernorms_;
  std::shared_ptr<Layernorm<T>> post_attention_layernorms_;
};

template <typename T>
class __attribute__((visibility("hidden"))) NewLlamaModel : public NewCommonModel<T> {
 public:
  NewLlamaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                std::shared_ptr<BaseWeight> base_weight);
  ~NewLlamaModel() {}

 private:
  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config);

  // Execute the forward of specific layers.
  Status LayerForward(ForwardingContext<T>& forwarding_context_);

 protected:
  using NewCommonModel<T>::GetHiddenUnitBuffer;
  using NewCommonModel<T>::SetHiddenUnitBuffer;

 private:
  std::map<int, std::shared_ptr<LlamaDecoderLayer<T>>> decoder_layers_;
};

}  // namespace ksana_llm
