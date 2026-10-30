/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/common/common_model.h"
#include "models/communicator/cp_communicator.h"
#include "models/communicator/dcp_communicator.h"
#include "models/deepseek_v3/attention_meta/deepseek_v3_attention_meta_creator.h"
#include "models/eagle3/eagle3_draft_runtime.h"
#include "modules/attention/multihead_latent_attention.h"
#include "modules/attention/sparse_mla_indexer.h"
#include "modules/basic/add_norm.h"
#include "modules/basic/all_reduce_fused_norm_add.h"
#include "modules/basic/linear.h"
#include "modules/basic/moe.h"
#include "modules/ffn/shared_expert_layer.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {
class DeepSeekV3DecoderLayer {
 public:
  DeepSeekV3DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext& creation_context,
                         ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers, TensorBuffer* moe_buffer,
                         TensorBuffer* shared_expert_inter_buffer = nullptr,
                         TensorBuffer* shared_expert_output_buffer = nullptr);

  ~DeepSeekV3DecoderLayer() = default;
  // The *previous* layer's deferred-FFN predicate, consumed in this layer's pre-attention
  // step; this layer's own predicate is wrong at the dense/MoE boundary.
  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, bool need_add_residual_before_attn,
                 bool need_add_residual_after_mlp, bool need_allreduce_before_attn);

  // 层边界的 TP AllReduce 能否跳过。这次 AllReduce 只在开启 TP 时才有。
  // 未开 enable_full_shared_expert：权重按 TP 切，输出仍是分片。
  // dense 且开了 enable_full_shared_expert：权重不切 TP，输出已完整。
  // 多机 EP 下 routed 已完整，与 DP 无关；token 分片只决定是否需要 AllGather。
  bool IsFfnOutputTpComplete() const {
    if (!enable_full_shared_expert_) {
      return false;
    }
    if (!is_moe_) {
      return true;
    }
    return is_routed_output_tp_complete_;
  }

 private:
  Status CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                   const bool is_multi_token_forward, ForwardingContext& forwarding_context);

  // Whether the shared expert splits tokens like the routed experts (same chunk layout,
  // keyed off the MoE's own condition so the two can never disagree).
  bool IsSharedTokenParallel() const {
    return enable_full_shared_expert_ && moe_->IsTokenParallelMoeEnabled();
  }

  void AcquireMoeBuffers(ForwardingContext& forwarding_context);
  void ReleaseMoeBuffers();

 private:
  bool is_moe_;

  std::shared_ptr<Layernorm> input_layernorm_;
  std::shared_ptr<AddNorm> pre_attention_add_norm_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_pre_attn_;
  std::shared_ptr<FusedAllReduceNormAdd> fused_all_reduce_norm_add_post_attn_;
  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  std::shared_ptr<MultiHeadLatentAttention> mla_;

  // Context parallelism (prefill): AllGatherKv inside the attention layer reconstructs full KV from each
  // rank's local zigzag shard; hidden_states stay CP-local through the rest of the layer, so no separate
  // full-hidden-state buffer is needed here.
  int cp_size_{1};
  int cp_rank_{0};
  std::shared_ptr<CpCommunicator> cp_communicator_;

  // Decode context parallelism: CombineDcpAttention inside the paged attention layer merges each
  // rank's partial decode attention output+LSE; hidden_states never need a separate DCP-local
  // buffer here (unlike PCP's cp_local_hidden_buffer), since DCP shards KV storage, not the batch.
  int dcp_size_{1};
  int dcp_rank_{0};
  std::shared_ptr<DcpCommunicator> dcp_communicator_;

  const bool enable_full_shared_expert_;
  int layer_idx_;
  int rank_;

  std::shared_ptr<TwoLayeredFFN> mlp_;
  // SBO: shared_expert_ is now a std::shared_ptr<SharedExpertLayer>
  std::shared_ptr<SharedExpertLayer> shared_expert_;
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;

  // ─── SBO Dispatch-Overlap state ────────────────────────────────────────────────
  bool using_deepep_runtime_ = false;
  bool is_routed_output_tp_complete_ = false;
  const bool enable_shared_expert_moe_dispatch_overlap_;
  const bool enable_shared_expert_moe_overlap_;

  MlaBuffers& mla_buffers_;
  TensorBuffer* const moe_buffer_;

  std::vector<Tensor> distributed_device_buffer_;
  std::vector<Tensor> distributed_device_buffer_prefill_;

  // Store the moe-computing-tasks from remote expert parallel nodes.
  std::vector<std::vector<Tensor>> moe_queue_in_;
};

class DeepSeekV3MtpLayer {
 public:
  DeepSeekV3MtpLayer(const int layer_idx, LayerCreationContext& creation_context,
                     ModelCreationConfig& model_creation_config, std::shared_ptr<DeepSeekV3DecoderLayer> decoder_layer);

  ~DeepSeekV3MtpLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context);

 private:
  std::shared_ptr<Layernorm> eh_norm_;
  std::shared_ptr<BaseLayer> concat_layer_;
  std::shared_ptr<Linear> eh_proj_;
  std::shared_ptr<BaseLayer> gather_layer_;
  std::shared_ptr<BaseLayer> emb_lookup_layer_;
  std::shared_ptr<DeepSeekV3DecoderLayer> decoder_layer_;

  std::shared_ptr<TpCommunicator> tp_comm_;
};

class DeepSeekV3Model : public CommonModel {
 public:
  DeepSeekV3Model(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                  std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;

  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

  // EAGLE3/KUNLUN sub-forward staging (no-ops without a draft runtime). SetDraftRowOffset overrides the
  // BaseModel hook (ModelExecutor stages the kContext/kDecode row base); SetDraftConsumesAux overrides the
  // ModelDelegate hook (the decoder marks draft step 0). Both simply forward to the runtime.
  void SetDraftRowOffset(size_t row_offset) override {
    if (eagle3_draft_) eagle3_draft_->SetRowOffset(row_offset);
  }
  void SetDraftConsumesAux(bool consumes_aux) override {
    if (eagle3_draft_) eagle3_draft_->SetConsumesAux(consumes_aux);
  }

  // Every decoder layer already delivers a TP-complete hidden state (skip or do the boundary
  // AllReduce), so the base-class ReduceSum would multiply it by TP.
  bool NeedAllReduceBeforeLmHead() const override { return false; }

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV3AttentionMetaCreator>(config);
  }

  std::unordered_map<int, std::shared_ptr<DeepSeekV3DecoderLayer>> layers_;
  std::unordered_map<int, std::shared_ptr<DeepSeekV3MtpLayer>> nextn_layers_;
  static constexpr size_t kNextnDecoderLayerNum = 1;  // Each token generated by MTP use 1 decoder layer
  int16_t nextn_layer_idx_;                           // Record the index of MTP layers used in this forward pass.

  // next-step hidden buffer for MTP (owned by model, injected into ForwardingBuffers).
  std::vector<Tensor> next_step_hidden_tensors_;
  // EAGLE3 owns its auxiliary/chain hidden state inside the target model because it is produced and consumed
  // across the main and draft forwards; configuration guarantees that this runtime and MTP are mutually exclusive.
  std::unique_ptr<Eagle3DraftRuntime> eagle3_draft_;

  const int first_k_dense_replace_;
  MlaBuffers mla_buffers_;
  TensorBuffer* moe_buffer_;

  // SBO: independent buffers shared across all DSv3 MoE decoder layers.
  // Allocated only when SHARED_EXPERT_PARALLEL=1 or SHARED_EXPERT_DISPATCH_OVERLAP=1.
  TensorBuffer* shared_expert_inter_buffer_ = nullptr;
  TensorBuffer* shared_expert_output_buffer_ = nullptr;
};
}  // namespace ksana_llm
