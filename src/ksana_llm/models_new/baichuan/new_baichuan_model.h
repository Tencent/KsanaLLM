/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models_new/common/new_common_model.h"
#include "ksana_llm/models_new/common/simple_decoder_layer.h"

namespace ksana_llm {
template <typename T>
class __attribute__((visibility("hidden"))) NewBaichuanModel : public NewCommonModel<T> {
 public:
  NewBaichuanModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                   std::shared_ptr<BaseWeight> base_weight);
  ~NewBaichuanModel() {}

 private:
  Status CreateLayers(LayerCreationContext<T>& creation_context, ModelCreationConfig& model_creation_config) override;

  // Execute the forward of specific layers.
  Status LayerForward(ForwardingContext<T>& forwarding_context_, const RunMode run_mode = RunMode::kMain) override;

 protected:
  using NewCommonModel<T>::GetHiddenUnitBuffer;
  using NewCommonModel<T>::SetHiddenUnitBuffer;

 private:
  std::map<int, std::shared_ptr<SimpleDecoderLayer<T>>> decoder_layers_;
};

}  // namespace ksana_llm
