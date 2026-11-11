/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/dspark_layer.h"
#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/common/common_model.h"
#include "models/communicator/cp_communicator.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_creator.h"
#include "modules/attention/dsv4_mqa.h"
#include "modules/basic/add.h"
#include "modules/basic/dspark_markov_head.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/basic/mhc.h"
#include "modules/basic/moe.h"
#include "modules/ffn/shared_expert_layer.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {
class DeepSeekV4DecoderLayer {
 public:
  DeepSeekV4DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext& creation_context,
                         ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers,
                         Dsv4AttnBuffer& dsv4_attn_buffer, TensorBuffer* moe_buffer,
                         TensorBuffer* shared_expert_buffer = nullptr,
                         std::shared_ptr<CpCommunicator> cp_communicator = nullptr,
                         std::shared_ptr<DcpCommunicator> dcp_communicator = nullptr);

  ~DeepSeekV4DecoderLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

 private:
  Status CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                   const bool is_multi_token_forward, ForwardingContext& forwarding_context);

  // Whether the shared expert splits tokens like the routed experts (same chunk layout,
  // keyed off the MoE's own condition so the two can never disagree).
  bool IsSharedTokenParallel() const { return enable_full_shared_expert_ && moe_->IsTokenParallelMoeEnabled(); }

  // 层边界的 TP AllReduce 能否跳过。这次 AllReduce 只在开启 TP 时才有。
  // 未开 enable_full_shared_expert：权重按 TP 切，输出仍是分片。
  // dense 且开了 enable_full_shared_expert：权重不切 TP，输出已完整。
  // MoE 还要求 routed 输出完整（DeepEP combine 后已完整，包括 DP>1）。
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
  bool is_moe_;

  std::unique_ptr<Mhc> pre_attention_mhc_;
  std::unique_ptr<Mhc> post_attention_mhc_;
  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  std::shared_ptr<Dsv4Mqa> mqa_;

  // PCP (prefill context parallelism): only constructed when cp_size_ > 1 -- see Forward's
  // cp_active_this_step branch, which mirrors DeepSeekV3DecoderLayer::Forward's scatter-before/
  // gather-after dance around the attention call (see that class's comment for why the trunk
  // hidden/residual stay full-sequence everywhere except across the attention call itself).
  int cp_size_ = 1;
  int cp_rank_ = 0;
  std::shared_ptr<CpCommunicator> cp_communicator_;
  int dcp_size_ = 1;
  int dcp_rank_ = 0;
  std::shared_ptr<DcpCommunicator> dcp_communicator_;
  // Reference to the model-owned Dsv4AttnBuffer (also passed to mqa_'s constructor) -- Forward's CP
  // branch reuses its cp_local_hidden_buffer/cp_full_attn_output_buffer scratch for the decoder-layer
  // level scatter/gather dance, kept alongside Dsv4Mqa's own CP scratch since both are allocated at
  // the same model-construction scope (see Dsv4AttnBuffer's comment in dsv4_mqa.h).
  Dsv4AttnBuffer& dsv4_attn_buffer_;

  const bool enable_full_shared_expert_;
  int layer_idx_;
  int rank_;
  bool skip_attn_allreduce_ = false;  // attn_tensor_para_size==1 (single card): no O_PROJ reduce
  // KLLM_PCP_OPT_8CARD_DP: decode attention is routed into tp/cp routing groups, so each rank's
  // post-attn hidden only fills its own group's token range; a cp_comm reduce (sum) merges the two
  // groups' ranges back to the full token set before the residual add / global MoE (X-1).
  bool dp_grouping_active_ = false;
  uint32_t num_hash_layers_ = 0;

  std::shared_ptr<TwoLayeredFFN> mlp_;
  std::shared_ptr<SharedExpertLayer> shared_expert_;
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;

  // 以实际通信模式决定是否启用 DeepEP dispatch overlap。
  bool using_deepep_runtime_ = false;
  bool is_routed_output_tp_complete_ = false;
  const bool enable_shared_expert_moe_dispatch_overlap_;
  const bool enable_shared_expert_moe_overlap_;

  MhcBuffers& mhc_buffers_;
  TensorBuffer* const moe_buffer_;
  TensorBuffer* const shared_expert_buffer_;
};

class DeepSeekV4MtpLayer {
 public:
  DeepSeekV4MtpLayer(const int layer_idx, LayerCreationContext& creation_context,
                     ModelCreationConfig& model_creation_config, std::shared_ptr<DeepSeekV4DecoderLayer> decoder_layer);

  ~DeepSeekV4MtpLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context);

 private:
  const size_t hc_mult;
  const size_t hidden_dim;

  std::unique_ptr<Layernorm> enorm_;
  std::unique_ptr<Layernorm> hnorm_;
  std::unique_ptr<Linear> e_proj_;
  std::unique_ptr<Linear> h_proj_;
  std::unique_ptr<BaseLayer> gather_layer_;
  std::unique_ptr<Add> add_;

  std::shared_ptr<DeepSeekV4DecoderLayer> decoder_layer_;
};

// DSpark speculative layer forward declaration.
class DeepSeekV4DSparkLayer;

class DeepSeekV4Model : public CommonModel {
 public:
  DeepSeekV4Model(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                  std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;

  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

  Status ForwardHead(std::vector<ForwardRequest>& forward_reqs, size_t step_index,
                     const uint32_t* prev_step_tokens_dev = nullptr) override;

  const Tensor* GetDraftScore() const override {
    return runtime_config_.enable_adaptive_mtp ? &dspark_confidence_host_ : nullptr;
  }

  // DSpark step: return current step's [B, V] row base when set by ForwardHead;
  // otherwise fall back to the model's whole logits base.
  float* GetLogitsPtr() override {
    return dspark_step_logits_ptr_ ? dspark_step_logits_ptr_ : CommonModel::GetLogitsPtr();
  }

  // Register compressor slot resource (and any future DSv4 inflight resources).
  void RegisterInflightResources(InflightResourceManager& mgr) override;

  // Every decoder layer already delivers a TP-complete hidden state (skip or do the boundary
  // AllReduce), so the base-class ReduceSum would multiply it by TP.
  bool NeedAllReduceBeforeLmHead() const override { return false; }

 protected:
  using CommonModel::GetHiddenUnitBufferTensors;
  using CommonModel::mhc_buffers_;

  HiddenStateSaveConfig GetHiddenStateSaveConfig(ForwardingContext& forwarding_context, RunMode run_mode) override {
    if (run_mode == RunMode::kDSpark && runtime_config_.enable_adaptive_mtp) {
      return {&next_step_hidden_tensors_[0], HiddenStateSaveStage::kBeforeHeadNorm, true};
    }
    return CommonModel::GetHiddenStateSaveConfig(forwarding_context, run_mode);
  }

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override {
    return std::make_unique<DeepSeekV4AttentionMetaCreator>(config);
  }

  std::unordered_map<int, std::shared_ptr<DeepSeekV4DecoderLayer>> layers_;
  std::unordered_map<int, std::shared_ptr<DeepSeekV4MtpLayer>> nextn_layers_;
  std::unordered_map<int, std::shared_ptr<DeepSeekV4DSparkLayer>> dspark_layers_;

  // DSpark markov bias generator.
  std::unique_ptr<DSparkMarkovHead> dspark_markov_head_;

  // DSpark kernel wrapper.
  std::unique_ptr<DSparkLayer> dspark_layer_;

  // DSpark single-step markov input.
  Tensor dspark_step_token_ids_;
  std::vector<uint32_t> dspark_step_token_ids_host_;
  // DSpark cross-layer hidden state capture buffer.
  Tensor dspark_hidden_tensor_;
  // Confidence scores in [request, step] order.
  Tensor dspark_confidence_tensor_;
  Tensor dspark_confidence_host_;
  // Hidden saved for the next MTP step or DSpark confidence.
  std::vector<Tensor> next_step_hidden_tensors_;
  size_t dspark_block_size_ = 0;

  // Base address of the current step's [batch_size, V] logits row within logits_tensor.
  float* dspark_step_logits_ptr_ = nullptr;

 public:
  static constexpr int kNextnDecoderLayerNum = 1;  // Each token generated by MTP use 1 decoder layer
  int16_t nextn_layer_idx_;                        // Record the index of MTP layers used in this forward pass.

  const int first_k_dense_replace_;

  // Shared pre-allocated attention buffers for DSV4 MQA (kv_compressed_output, topk_indices).
  Dsv4AttnBuffer dsv4_attn_buffer_;

  // Model-wide PCP/DCP communicators, constructed and Reserve()'d exactly once in CreateLayers
  // and handed to every DeepSeekV4DecoderLayer (including the NextN/MTP set) by shared_ptr.
  // CpCommunicator::Reserve/DcpCommunicator::Reserve each allocate scratch sized by
  // cp_size/dcp_size * (max_chunked_kv_tokens or max_step_token_num) -- a per-layer private
  // instance (the original design) multiplies that by the model's full layer count for no
  // reason, since every layer's CP/DCP collective within one forward step runs strictly
  // sequentially and can safely share one scratch region. At tp8/attn_cp_size=4 with
  // max_chunked_kv_tokens=40000 (needed so a single long-prompt request still fits in one
  // chunk -- see schedule_config_parser.cpp's "must be at least max_token_len" invariant),
  // the per-layer version was large enough per layer to blow the device OOM budget once
  // multiplied across ~46 layers; sharing one instance makes the cost independent of layer
  // count, matching dsv4_attn_buffer_'s existing model-wide-allocation precedent above.
  // nullptr when cp_size_/dcp_size_ <= 1 for every layer (the common case).
  std::shared_ptr<CpCommunicator> cp_communicator_;
  std::shared_ptr<DcpCommunicator> dcp_communicator_;

  TensorBuffer* moe_buffer_;

  // Independent buffer for shared expert multi-stream parallel execution.
  // Shared across all layers (layers execute sequentially).
  TensorBuffer* shared_expert_buffer_ = nullptr;
};
}  // namespace ksana_llm
