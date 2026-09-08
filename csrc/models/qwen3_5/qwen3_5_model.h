/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "layers/gated_deltanet_layer.h"
#include "models/base/draft_model_interface.h"
#include "models/common/common_model.h"
#include "models/common/simple_decoder_layer.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_mtp_layer.h"
#include "modules/attention/gated_deltanet_attention.h"
#include "modules/basic/all_reduce_fused_norm_add.h"
#include "modules/basic/fuse_pre_attention_add_norm.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

// Single decoder layer for the Qwen3.5/3.6 hybrid backbone: dispatched on its
// `layer_types[i]` tag — "linear_attention" → GatedDeltaNetAttention + norm/residual/MLP,
// "full_attention" → SimpleDecoderLayer (standard GQA + SwiGLU MLP).
class Qwen3_5DecoderLayer {
 public:
  Qwen3_5DecoderLayer(int layer_idx, bool is_full_attn, LayerCreationContext& creation_context,
                      ModelCreationConfig& model_creation_config);
  ~Qwen3_5DecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, Qwen3_5SharedAttentionMeta& shared,
                 Qwen3_5FlashAttentionMeta& flash);

 private:
  int layer_idx_;
  bool is_full_attn_;

  // DeltaNet path: norm / residual / MLP module set mirrors SimpleDecoderLayer;
  // MultiHeadAttention is replaced by GatedDeltaNetAttention（state 寻址每
  // forward 经 GdnForwardMeta 从 shared meta 注入，模型无装配状态）。
  std::shared_ptr<GatedDeltaNetAttention> deltanet_;
  std::shared_ptr<TwoLayeredFFN> mlp_;
  std::shared_ptr<FusePreAttentionAddNorm> pre_attn_norm_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_pre_attn_norm_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_post_attn_norm_;
  bool need_add_residual_before_attn_ = false;
  bool need_add_residual_after_mlp_ = true;

  // Full-attention path (standard GQA + SwiGLU MLP).
  std::shared_ptr<SimpleDecoderLayer> full_attention_;
};

// Qwen3_5Model — text backbone for Qwen3.5 / Qwen3.6 (model_type == "qwen3_5").
// Hybrid architecture: each layer dispatched on its `layer_types[i]` tag —
//   "linear_attention" → Qwen3_5DecoderLayer (DeltaNet path)
//   "full_attention"   → Qwen3_5DecoderLayer (SimpleDecoderLayer path)
class Qwen3_5Model : public CommonModel {
 public:
  Qwen3_5Model(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
               std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~Qwen3_5Model() = default;

 private:
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;
  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

  // GDN state slot 池（KimiK3/KimiLinear 同款，复用通用 CompressorSlotResource）。
  void RegisterInflightResources(InflightResourceManager& mgr) override;

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;

  // GDN 专属 meta（slot / cu_seqlens / spec / prefill kernel 元数据）。
  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override;

 private:
  std::vector<std::shared_ptr<Qwen3_5DecoderLayer>> layers_;

  int num_layers_ = 0;

  // MTP (multi-token prediction) layer; one per num_nextn_predict_layers. Built
  // when lower_nextn_layer_idx >= num_layer. MtpDecoder drives it via
  // draft_model_ (DraftModelInterface); the draft tokens are verified on the
  // next kMain step, which feeds [t0, d1] into the main GDN spec-decode path.
  std::unordered_map<int, std::shared_ptr<Qwen3_5MtpLayer<SimpleDecoderLayer>>> nextn_layers_;

  // Next-step hidden buffer for MTP (owned by the model; injected into the
  // forwarding buffers so the main LmHead saves the last-token hidden).
  std::vector<Tensor> next_step_hidden_tensors_;
};

}  // namespace ksana_llm
