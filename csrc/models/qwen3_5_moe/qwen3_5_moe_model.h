/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/base/draft_model_interface.h"
#include "models/common/common_model.h"
#include "models/communicator/tp_communicator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_mtp_layer.h"
#include "modules/attention/gated_deltanet_attention.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/add.h"
#include "modules/basic/add_norm.h"
#include "modules/basic/fuse_pre_attention_add_norm.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/basic/moe.h"
#include "modules/basic/mul.h"
#include "modules/basic/sigmoid.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

class Qwen35MoeDecoderLayer {
 public:
  Qwen35MoeDecoderLayer(int layer_idx, bool is_full_attn, TensorBuffer* moe_buffer, TensorBuffer* share_gating_buffer,
                        LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config);
  ~Qwen35MoeDecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                 Qwen35FlashAttentionMeta& flash, bool need_add_residual_before_attn = false,
                 bool need_add_residual_after_mlp = true, Tensor* dflash_target_hidden = nullptr,
                 size_t dflash_capture_slot = 0, size_t dflash_capture_count = 0);

 private:
  int layer_idx_;
  bool is_full_attn_;

  // Common blocks.
  // Residual add: attention / MoE outputs folded back into the residual stream.
  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  // Norms.
  std::shared_ptr<FusePreAttentionAddNorm> pre_attention_add_norm_;
  std::shared_ptr<AddNorm> post_attention_add_norm_;
  bool enable_delayed_mlp_residual_ = false;

  // Attention: GDN or FA.
  std::shared_ptr<GatedDeltaNetAttention> deltanet_;
  std::shared_ptr<MultiHeadAttention> mha_;

  // MoE blocks.
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;
  std::shared_ptr<TwoLayeredFFN> shared_mlp_;
  std::shared_ptr<Linear> shared_expert_gate_;
  std::shared_ptr<Sigmoid> sigmoid_;
  // Shared-expert gating: sigmoid(gate) * shared_expert_out.
  std::shared_ptr<Mul> mul_;
  bool enable_shared_expert_fusion_ = false;

  TensorBuffer* moe_buffer_;
  TensorBuffer* share_gating_buffer_;
};

class Qwen35MoeModel : public CommonModel {
 public:
  Qwen35MoeModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                 std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~Qwen35MoeModel() = default;

  Tensor* GetDFlashTargetHiddenStates() override {
    return dflash_target_hidden_tensors_.empty() ? nullptr : &dflash_target_hidden_tensors_[0];
  }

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
  std::vector<std::shared_ptr<Qwen35MoeDecoderLayer>> layers_;
  TensorBuffer* moe_buffer_ = nullptr;
  TensorBuffer* share_gating_buffer_ = nullptr;
  int num_layers_ = 0;

  // MTP layer (kNextN path via MtpDecoder / DraftModelInterface). kNextN runs
  // only this FA+MoE layer, skipping the main GDN backbone. Draft verification
  // on the next kMain feeds draft tokens into the main GDN spec-decode path.
  std::unordered_map<int, std::shared_ptr<Qwen35MtpLayer<Qwen35MoeDecoderLayer>>> nextn_layers_;

  // Next-step hidden buffer for MTP (owned by the model; injected into the
  // forwarding buffers so the main LmHead saves the last-token hidden).
  std::vector<Tensor> next_step_hidden_tensors_;

  // DFlash2 target features packed as [tokens, K * hidden]. target_layer_ids
  // are capture-boundary ids for Qwen3.5: capture id i is materialized by the
  // fused residual add at the entrance of decoder layer i. This matches the
  // SGLang Qwen3.5 DFlash implementation and the exported checkpoint contract.
  std::vector<Tensor> dflash_target_hidden_tensors_;
  std::unordered_map<int, size_t> dflash_capture_slots_;
  size_t dflash_hidden_size_ = 0;
};

}  // namespace ksana_llm
