/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models_new/common/model_interface.h"
#include "ksana_llm/models_new/common/simple_decoder_layer.h"

namespace ksana_llm {

template <typename T>
class Baichuan : public ModelInterface<T> {
 public:
  Baichuan() {}
  ~Baichuan() = default;

  Status GetModelRunConfig(NewModelRunConfig& model_run_config, const ModelConfig& model_config) override;
  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) override;
  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context_) override;

 private:
  std::map<int, std::shared_ptr<SimpleDecoderLayer<T>>> decoder_layers_;
};

template <typename T>
class NewBaichuanModel : public NewCommonModel<T> {
 public:
  NewBaichuanModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                   std::shared_ptr<BaseWeight> base_weight);
  ~NewBaichuanModel() = default;

 private:
  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) override;
  Status LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode = RunMode::kMain) override;

 protected:
  using NewCommonModel<T>::GetHiddenUnitBuffer;
  using NewCommonModel<T>::SetHiddenUnitBuffer;

 private:
  Baichuan<T> baichuan_;
};

}  // namespace ksana_llm
