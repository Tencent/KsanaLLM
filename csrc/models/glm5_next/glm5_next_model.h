/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/concat_layer.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/common/common_model.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta_creator.h"
#include "modules/attention/kimi_delta_attention.h"
#include "modules/attention/multihead_latent_attention.h"
#include "modules/basic/add.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/basic/mhc.h"
#include "modules/basic/moe.h"
#include "modules/ffn/shared_expert_layer.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

class SpCommunicator;

class Glm5NextDecoderLayer {
 public:
  Glm5NextDecoderLayer(int layer_idx, LayerCreationContext& creation_context,
                       ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers, MlaBuffers& mla_buffers,
                       TensorBuffer* moe_buffer, TensorBuffer* shared_expert_buffer = nullptr,
                       SpCommunicator* sp_communicator = nullptr);

  ~Glm5NextDecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

 private:
#ifdef ENABLE_KUNLUN
  Status ForwardSequenceParallel(const bool is_multi_token_forward, ForwardingContext& forwarding_context);
#endif

  // Dispatches to MLA or KDA depending on this layer's type.
  Status CommonAttn(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                    const bool is_multi_token_forward, ForwardingContext& forwarding_context);

  Status CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                   const bool is_multi_token_forward, ForwardingContext& forwarding_context);

 private:
  std::unique_ptr<Mhc> pre_attention_mhc_;
  std::unique_ptr<Mhc> post_attention_mhc_;
  std::unique_ptr<Layernorm> input_layernorm_;
  std::unique_ptr<Layernorm> post_attention_layernorm_;
  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  // Backbone follows kimi_linear_config.kda_layers; NextN always uses MLA.
  std::unique_ptr<MultiHeadLatentAttention> mla_;
  std::unique_ptr<KimiDeltaAttention> kda_;

  int layer_idx_;
  int rank_;
  bool enable_full_shared_expert_ = false;

  std::shared_ptr<TwoLayeredFFN> mlp_;
  std::shared_ptr<SharedExpertLayer> shared_expert_;
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;

  TensorBuffer* const moe_buffer_;
  TensorBuffer* const shared_expert_buffer_;
  SpCommunicator* const sp_communicator_;
};

class Glm5NextMtpLayer {
 public:
  Glm5NextMtpLayer(int layer_idx, LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config,
                   std::shared_ptr<Glm5NextDecoderLayer> decoder_layer);

  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context);

 private:
  std::unique_ptr<Layernorm> eh_norm_;
  std::unique_ptr<Linear> eh_proj_;
  std::unique_ptr<AssembleTokensHiddenLayer> gather_layer_;
  std::unique_ptr<ConcatLayer> concat_layer_;
  std::shared_ptr<TpCommunicator> tp_comm_;
  std::shared_ptr<Glm5NextDecoderLayer> decoder_layer_;
  bool eh_proj_sharded_{true};
};

class Glm5NextModel : public CommonModel {
 public:
  Glm5NextModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~Glm5NextModel() override;

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;

  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

  void RegisterInflightResources(InflightResourceManager& mgr) override;
#ifdef ENABLE_KUNLUN
  void SetDraftRowOffset(size_t row_offset) override;
#endif

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;
  using CommonModel::mhc_buffers_;

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<Glm5NextAttentionMetaCreator>(config);
  }

  std::unordered_map<int, std::shared_ptr<Glm5NextDecoderLayer>> layers_;
  std::unordered_map<int, std::shared_ptr<Glm5NextMtpLayer>> nextn_layers_;
  std::vector<Tensor> next_step_hidden_tensors_;

  MlaBuffers mla_buffers_;
  TensorBuffer* moe_buffer_;
  TensorBuffer* shared_expert_buffer_{nullptr};
#ifdef ENABLE_KUNLUN
  std::unique_ptr<SpCommunicator> sp_communicator_;
#endif
};

}  // namespace ksana_llm
