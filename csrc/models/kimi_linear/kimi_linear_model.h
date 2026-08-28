/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/common/common_model.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_creator.h"
#include "modules/attention/kimi_delta_attention.h"
#include "modules/attention/multihead_latent_attention.h"
#include "modules/basic/add.h"
#include "modules/basic/all_reduce_fused_norm_add.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/basic/moe.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

// One hybrid decoder layer. KDA vs MLA and dense vs MoE come from config + layer_idx.
class KimiLinearDecoderLayer {
 public:
  KimiLinearDecoderLayer(int layer_idx, LayerCreationContext& creation_context,
                         ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers,
                         TensorBuffer* moe_buffer);

  ~KimiLinearDecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, bool need_add_residual_before_attn,
                 bool need_add_residual_after_mlp);

 private:
  Status CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                   bool is_multi_token_forward, ForwardingContext& forwarding_context);

  bool is_kda_ = false;
  std::shared_ptr<Layernorm> input_layernorm_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_pre_attn_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_post_attn_;
  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;
  std::shared_ptr<MultiHeadLatentAttention> mla_;
  std::shared_ptr<KimiDeltaAttention> kda_;
  std::shared_ptr<TwoLayeredFFN> mlp_;
  std::shared_ptr<TwoLayeredFFN> shared_mlp_;
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;
  TensorBuffer* moe_buffer_ = nullptr;
};

class KimiLinearModel : public CommonModel {
 public:
  KimiLinearModel(const ModelConfig& model_config, const RuntimeConfig& runtime_config, int rank,
                  std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> base_weight,
                  std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;
  Status LayerForward(ForwardingContext& forwarding_context, RunMode run_mode = RunMode::kMain) override;

  void RegisterInflightResources(InflightResourceManager& mgr) override;

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<KimiK3AttentionMetaCreator>(config);
  }

  std::unordered_map<int, std::shared_ptr<KimiLinearDecoderLayer>> linear_layers_;
  MlaBuffers mla_buffers_;
  TensorBuffer* moe_buffer_ = nullptr;
};

}  // namespace ksana_llm
