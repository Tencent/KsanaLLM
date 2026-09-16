/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/common/model_interface.h"

#include "models/communicator/tp_communicator.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/add.h"
#include "modules/basic/all_reduce_fused_norm_add.h"
#include "modules/basic/fuse_pre_attention_add_norm.h"
#include "modules/basic/linear.h"
#include "modules/basic/moe.h"

namespace ksana_llm {

class GptMoeDecoderLayer {
 public:
  GptMoeDecoderLayer(int layer_idx, LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config);
  ~GptMoeDecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

 private:
  int layer_idx_;
  std::unique_ptr<Add> adds_;
  std::unique_ptr<MultiHeadAttention> mha_;
  std::unique_ptr<MoE> moes_;
  std::unique_ptr<Linear> expert_gates_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  std::unique_ptr<FusePreAttentionAddNorm> pre_attention_add_norm_;
  std::unique_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_pre_attn_;
  std::unique_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_post_attn_;

  // Cross-layer residual handoff, mirroring SimpleDecoderLayer: with fusion-supported
  // dtypes (fp16/bf16), non-first layers fold the previous layer's MoE output into the
  // fused pre-attention add+norm, and non-last layers defer the MoE residual add to
  // the next layer.
  bool need_add_residual_before_attn_ = false;
  bool need_add_residual_after_mlp_ = true;
};

class GptMoe : public ModelInterface {
 public:
  GptMoe() {}
  ~GptMoe() = default;

  Status GetModelRunConfig(ModelRunConfig& model_run_config) override;
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;
  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override;

 private:
  std::unordered_map<int, std::unique_ptr<GptMoeDecoderLayer>> decoder_layers_;
};

class GptMoeModel : public CommonModel {
 public:
  GptMoeModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
              std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~GptMoeModel() = default;

 private:
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config);
  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;

 private:
  GptMoe gptmoe_;
};

}  // namespace ksana_llm
