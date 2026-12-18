/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <unordered_map>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "models/common/model_interface.h"
#include "models/common/simple_decoder_layer.h"
#include "models/eagle3/eagle3_draft_runtime.h"
#include "modules/basic/add.h"

namespace ksana_llm {

class Qwen : public ModelInterface {
 public:
  Qwen() {}
  ~Qwen() = default;

  Status GetModelRunConfig(ModelRunConfig& model_run_config) override;
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;
  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override;
  Status InjectDeepstack(std::vector<Tensor>& residual_buffer, const ModelInput::DeepstackData& deepstack,
                         int layer_idx);

  // Borrowed from QwenModel; lets the main forward capture aux hidden states between decoder layers.
  void SetEagle3Draft(Eagle3DraftRuntime* eagle3_draft) { eagle3_draft_ = eagle3_draft; }

  // Add module for DeepStack injection (Qwen3-VL).
  std::shared_ptr<Add> deepstack_add_;

 private:
  std::unordered_map<int, std::shared_ptr<SimpleDecoderLayer>> decoder_layers_;
  // Non-owning: QwenModel owns the EAGLE3 draft runtime for the lifetime of this model.
  Eagle3DraftRuntime* eagle3_draft_ = nullptr;
};

class QwenModel : public CommonModel {
 public:
  QwenModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
            std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~QwenModel() = default;

  // EAGLE3/KUNLUN sub-forward staging (no-ops without a draft runtime): forward the BaseModel /
  // ModelDelegate hook overrides to the runtime.
  void SetDraftRowOffset(size_t row_offset) override {
    if (eagle3_draft_) eagle3_draft_->SetRowOffset(row_offset);
  }
  void SetDraftConsumesAux(bool consumes_aux) override {
    if (eagle3_draft_) eagle3_draft_->SetConsumesAux(consumes_aux);
  }

 private:
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;
  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;

 private:
  Qwen qwen_;
  // EAGLE3 owns its auxiliary/chain hidden state inside the target model because it is produced and consumed
  // across the main and draft forwards. Null unless eagle3_step_num > 0.
  std::unique_ptr<Eagle3DraftRuntime> eagle3_draft_;
};

}  // namespace ksana_llm
