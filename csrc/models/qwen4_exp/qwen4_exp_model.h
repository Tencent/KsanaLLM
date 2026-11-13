/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "layers/hyper_connection_layer.h"
#include "layers/ple_layer.h"
#include "models/base/buffer_manager.h"
#include "models/common/common_model.h"
#include "models/communicator/tp_communicator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "models/qwen4_exp/qwen4_exp_config.h"
#include "modules/attention/gated_deltanet_attention.h"
#include "modules/attention/qsa_attention.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/add.h"
#include "modules/basic/linear.h"
#include "modules/basic/moe.h"
#include "modules/basic/mul.h"
#include "modules/basic/sigmoid.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

class Qwen4ExpModel;

// Per-forward PLE runtime context: checkpoint tensors (bound once at
// CreateLayers), persistent state pools, per-forward batch metadata and
// compute scratch.  Assembled by Qwen4ExpModel::BuildPleContext before the
// layer loop and consumed by the PLE decoder layer (sglang _prepare_ple_batch
// equivalent; the history commit runs inside PleLayer::ForwardEmbedding).
struct Qwen4ExpPleContext {
  PleWeights weights;  // bound from model.layers.<ple_layer>.ple.*
  PleBatch batch;      // token_ids/req_starts/state_slot refreshed per forward
  PleScratch scratch;  // per-forward compute scratch (model-owned, max budget)

  Tensor history_pool;  // int64 [slots, 2] persistent ngram histories (EOS-filled)
  Tensor conv_state;    // T [slots, 9, hc*hs] persistent short-conv state (zero-filled)
  Tensor ple_output;    // T [max_tokens, hc*hs] stage-B output scratch
  Tensor eos_pair;      // int64 [2] = {eos, eos} device source for fresh-slot resets

  int64_t table_row_base = 0;  // this rank's global ngram-table slice start row
  int64_t table_rows = 0;      // local slice rows
  // Allocation capacities of batch.token_ids_i64 / batch.req_history.  The
  // batch tensors' .shape are mutated per forward to the actual rows/reqs
  // view, so the capacity guard must use these, not the (stale) view shape.
  size_t rows_cap = 0;
  size_t req_cap = 0;
  size_t reqs = 0;
  size_t rows = 0;
  size_t prefill_token_count = 0;   // flash-side prefill tokens in the chunk
  size_t decode_request_count = 0;  // decode requests in the chunk
  bool valid = false;               // true only for a plain prefill|decode chunk
};

// One Qwen4-Exp decoder layer.  Replaces the Qwen35-MoE decoder's
// input/post-attention layernorms with two HyperConnectionLayer mix/combine
// pairs (sglang GatedResidual); the residual stream is a [rows, hc*hs] bank:
//
//   [PLE layer only] bank += ple(bank)            (sglang _prepare_qwen4_exp_attn)
//   mixed, normed  = attn_hc.mix(bank)
//   attn_out        = attention(mixed)            (GDN or FA, FA→QSA in Phase C3)
//   bank            = attn_hc.combine(attn_out, bank, normed)
//   mixed, normed   = mlp_hc.mix(bank)
//   moe_out         = routed + sigmoid(gate)*shared(mixed)
//   bank            = mlp_hc.combine(moe_out, bank, normed)
//
// TP semantics follow Qwen35MoeDecoderLayer: attention/MoE partial outputs
// are all-reduced before the corresponding combine folds them into the bank.
class Qwen4ExpDecoderLayer {
 public:
  // `qsa_buffers` is null when QSA is disabled or this is not a full-attention
  // layer; `qsa_fa_local_idx` is this layer's slot in the FA-dense pools.
  Qwen4ExpDecoderLayer(int layer_idx, bool is_full_attn, bool is_ple_layer, TensorBuffer* moe_buffer,
                       TensorBuffer* share_gating_buffer, TensorBuffer* hc_normed_buffer,
                       LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config,
                       const Qwen4ExpConfig& qwen4_config, QsaBuffers* qsa_buffers, int qsa_fa_local_idx);
  ~Qwen4ExpDecoderLayer() = default;

  // residual_buffer[0] carries the [rows, hc*hs] bank in and out.  On the PLE
  // layer `ple_ctx` is *expected* to be non-null and valid, but nothing enforces
  // it: a null ctx drops the PLE contribution silently, and an invalid ctx only
  // logs kPleChunkWarn. Ignored on non-PLE layers.
  Status Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                 ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                 Qwen35FlashAttentionMeta& flash, Qwen4ExpPleContext* ple_ctx);

 private:
  bool is_full_attn_;
  bool is_ple_layer_;

  std::shared_ptr<Add> add_;
  std::shared_ptr<TpCommunicator> tp_comm_;

  // Attention-side hyper connection (model.layers.<n>.attn_hyper_connection.*).
  std::shared_ptr<HyperConnectionLayer> attn_hyper_connection_;
  Tensor attn_hc_norm_w_;  // [hc*hs]
  Tensor attn_w_down_;     // [lowrank, hc*hs]
  Tensor attn_w_up_;       // [hc*hs, lowrank]
  Tensor attn_inject_w_;   // [hc, hc*hs]

  // MLP-side hyper connection (model.layers.<n>.mlp_hyper_connection.*).
  std::shared_ptr<HyperConnectionLayer> mlp_hyper_connection_;
  Tensor mlp_hc_norm_w_;
  Tensor mlp_w_down_;
  Tensor mlp_w_up_;
  Tensor mlp_inject_w_;

  // Model-level [max_tokens, hc*hs] scratch shared by both mixes (the normed
  // residual consumed by the matching combine later in the same forward).
  TensorBuffer* hc_normed_buffer_;

  std::shared_ptr<PleLayer> ple_layer_;

  // Attention: GDN linear attention, or FA through the sparse-QSA path when
  // the checkpoint enables it (dense MHA otherwise).
  std::shared_ptr<GatedDeltaNetAttention> deltanet_;
  std::shared_ptr<MultiHeadAttention> mha_;
  std::shared_ptr<Qwen4ExpQsaAttention> qsa_;

  // MoE blocks (Qwen35-MoE pattern).
  std::shared_ptr<Linear> expert_gate_;
  std::shared_ptr<MoE> moe_;
  std::shared_ptr<TwoLayeredFFN> shared_mlp_;
  std::shared_ptr<Linear> shared_expert_gate_;
  std::shared_ptr<Sigmoid> sigmoid_;
  std::shared_ptr<Mul> mul_;

  TensorBuffer* moe_buffer_;
  TensorBuffer* share_gating_buffer_;
};

// Qwen4-Exp / Qwen3.8-Flash-Next-FP8 model.
//
// Backbone = GDN linear-attn layers + FA layers + MoE + shared expert (reuses
// the Qwen35-MoE modules), wrapped in per-layer hyper connections with a
// [tokens, hc*hs] residual bank.  Qwen4-Exp specifics:
//   * POST_NORM — no model.norm.weight; the final `hyper_connection_mixer`
//     mix (no combine) squeezes the bank back to [tokens, hs] inside LmHead.
//   * PLE layer fires at ple_layer_ids (HF one-based, [2] → layer 1); its
//     output is added to the bank before the attention mix.
//   * MTP draft: fc_embedding/fc_hidden residual fusion (hc>1 path) feeding a
//     bank-mode FA decoder layer at model.layers.{num_layer}.*, then the mtp
//     hyper_connection_mixer mix.  MTP hc == hc (4), not +1 (checkpoint).
class Qwen4ExpModel : public CommonModel {
 public:
  Qwen4ExpModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                std::shared_ptr<BaseWeight> base_weight, std::shared_ptr<BaseModelCacheLayout> block_cache_layout);
  ~Qwen4ExpModel() = default;

 private:
  Status CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) override;

  Status LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode = RunMode::kMain) override;

  // Bank-aware lm head: saves the bank for the next MTP step, squeezes it
  // through the (main or mtp) hyper_connection_mixer into [tokens, hs], then
  // runs the normless CommonModel::LmHead.
  Status LmHead(ForwardingContext& forwarding_context, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) override;

  void RegisterInflightResources(InflightResourceManager& mgr) override;

  using CommonModel::GetHiddenUnitBufferTensors;

  std::unique_ptr<AttentionMetaCreator> CreateCustomAttentionMetaCreator(
      const AttentionMetaCreator::Config& config) override;

 private:
  // Assembles the per-forward PLE batch (req boundaries, slot view, fresh-slot
  // resets) into ple_ctx_.  No-op (valid=false) on empty batches.
  Status BuildPleContext(ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                         Qwen35FlashAttentionMeta& flash);

  // Shared tail of the kMain/kNextN LmHead override.
  Status MixAndRunBaseLmHead(ForwardingContext& forwarding_context, std::shared_ptr<BaseWeight>& base_weight,
                             std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                             HyperConnectionLayer* mixer, const Tensor* hc_norm_w, const Tensor* w_down,
                             const Tensor* w_up);

  std::vector<std::shared_ptr<Qwen4ExpDecoderLayer>> layers_;
  TensorBuffer* moe_buffer_ = nullptr;
  TensorBuffer* share_gating_buffer_ = nullptr;
  // Shared mix scratch [max_tokens, hc*hs] (per-layer mixes + mixer + mtp mixer).
  TensorBuffer* hc_normed_buffer_ = nullptr;
  int num_layers_ = 0;
  uint32_t hc_count_ = 0;
  uint32_t hidden_size_ = 0;

  // PLE (single PLE layer in this checkpoint; checked at CreateLayers).
  std::vector<uint32_t> ple_layer_ids_zero_based_;
  bool has_ple_layer_ = false;
  Qwen4ExpPleContext ple_ctx_;

  // QSA (sparse attention on the FA layers; disabled when the checkpoint has
  // no indexer config).  The pools live here; layers hold a shared_ptr-free
  // reference and their own FA-dense pool slot.
  QsaBuffers qsa_buffers_;
  bool use_qsa_ = false;

  // Final mixer: model.hyper_connection_mixer.* (use_combine=False).
  std::shared_ptr<HyperConnectionLayer> mixer_;
  Tensor mixer_hc_norm_w_;
  Tensor mixer_w_down_;
  Tensor mixer_w_up_;

  // MTP (kNextN path via MtpDecoder / DraftModelInterface).
  std::unordered_map<int, std::shared_ptr<class Qwen4ExpMtpLayer>> nextn_layers_;
  std::vector<Tensor> next_step_hidden_tensors_;
  // mtp.hyper_connection_mixer.* (hc == main hc for this checkpoint).
  std::shared_ptr<HyperConnectionLayer> mtp_mixer_;
  Tensor mtp_mixer_hc_norm_w_;
  Tensor mtp_mixer_w_down_;
  Tensor mtp_mixer_w_up_;

  // Cache-layout handle for PLE pool sizing ("mamba-state" GdnBlockLayout).
  std::shared_ptr<BaseModelCacheLayout> block_cache_layout_;
};

}  // namespace ksana_llm
