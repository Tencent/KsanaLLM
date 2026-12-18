/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/common/model_interface.h"

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "models/communicator/tp_communicator.h"
#include "models/eagle3/eagle3_draft_runtime.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/moe.h"
#include "modules/basic/mul.h"
#include "modules/basic/sigmoid.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

class Qwen3MoeDecoderLayer {
 public:
  Qwen3MoeDecoderLayer(int layer_idx, TensorBuffer* moe_buffer, LayerCreationContext& creation_context,
                       ModelCreationConfig& model_creation_config);
  ~Qwen3MoeDecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

 private:
  int layer_idx_;
  std::shared_ptr<Add> adds_;
  std::shared_ptr<Layernorm> input_layernorms_;
  std::shared_ptr<Layernorm> post_attention_layernorms_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  std::shared_ptr<MultiHeadAttention> mha_;
  std::shared_ptr<MoE> moes_;
  std::shared_ptr<Linear> expert_gates_;

  TensorBuffer* moe_buffer_;
};

class Qwen3Moe : public ModelInterface {
 public:
  Qwen3Moe() {}
  ~Qwen3Moe() = default;

  Status GetModelRunConfig(ModelRunConfig& model_run_config) override;
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;
  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override;

  // Borrowed from Qwen3MoeModel; lets the main forward capture aux hidden states between decoder layers.
  void SetEagle3Draft(Eagle3DraftRuntime* eagle3_draft) { eagle3_draft_ = eagle3_draft; }

 private:
  TensorBuffer* moe_buffer_;

  std::map<int, std::shared_ptr<Qwen3MoeDecoderLayer>> decoder_layers_;

  Eagle3DraftRuntime* eagle3_draft_ = nullptr;
};

class Qwen3MoeModel : public CommonModel {
 public:
  Qwen3MoeModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~Qwen3MoeModel() = default;

  // EAGLE3 sub-forward staging; no-ops without a draft runtime.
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
  Qwen3Moe qwen3moe_;
  std::unique_ptr<Eagle3DraftRuntime> eagle3_draft_;
};

}  // namespace ksana_llm
