/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen4_exp/qwen4_exp_model.h"

#include <algorithm>
#include <any>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "configure/environment.h"
#include "device/device_types.h"
#include "device/device_utils.h"
#include "executor/inflight_resource.h"
#include "layers/layer_workspace_manager.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_compressor_slot_resource.h"
#include "models/qwen4_exp/qwen4_exp_mtp_draft_model.h"
#include "models/qwen4_exp/qwen4_exp_mtp_layer.h"
#include "utils/logger.h"
#include "utils/singleton.h"
#include "utils/ret_code.h"

namespace ksana_llm {

namespace {

// PLE short-conv state columns (kPleConvStateLen in ple_kernels.h: the PLE
// conv is dilated-causal with kernel 4 / dilation 3, so 9 state columns).
constexpr int64_t kPleStateLen = 9;

// NOTE: continuation lines are flush-left to satisfy cpplint whitespace/indent_namespace.
constexpr char kPleChunkWarn[] =
"Qwen4-Exp PLE skipped for this forward: token row layout is not a plain "
"prefill|decode chunk (rows {}, prefill tokens {}, decode requests {}). "
"Multi-token spec decode is not wired into PLE yet.";

}  // namespace

// ---------------------------------------------------------------------------
// Qwen4ExpDecoderLayer
// ---------------------------------------------------------------------------

Qwen4ExpDecoderLayer::Qwen4ExpDecoderLayer(int layer_idx, bool is_full_attn, bool is_ple_layer,
                                           TensorBuffer* moe_buffer, TensorBuffer* share_gating_buffer,
                                           TensorBuffer* hc_normed_buffer, LayerCreationContext& creation_context,
                                           ModelCreationConfig& model_creation_config,
                                           const Qwen4ExpConfig& qwen4_config, QsaBuffers* qsa_buffers,
                                           int qsa_fa_local_idx)
    : is_full_attn_(is_full_attn),
      is_ple_layer_(is_ple_layer),
      hc_normed_buffer_(hc_normed_buffer),
      moe_buffer_(moe_buffer),
      share_gating_buffer_(share_gating_buffer) {
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  const RuntimeConfig& runtime_config = creation_context.runtime_config;
  const auto& hc_config = qwen4_config.hyper_connection_config;

  add_ = std::make_shared<Add>(creation_context);
  tp_comm_ = std::make_shared<TpCommunicator>();

  // Hyper-connection gates (replicated weights; same fused/unfused geometry as
  // the standalone-layer work: hc=4 / hs=2560 / lowrank=320 hits the fused
  // path, whose workspace must be set).
  const std::vector<std::any> hc_params = {static_cast<uint32_t>(hc_config.hc_count),
                                           static_cast<uint32_t>(qwen4_config.hidden_units),
                                           static_cast<uint32_t>(hc_config.hc_lowrank),
                                           qwen4_config.layernorm_eps};
  attn_hyper_connection_ = std::make_shared<HyperConnectionLayer>();
  attn_hyper_connection_->Init(hc_params, runtime_config, creation_context.context, creation_context.rank);
  attn_hyper_connection_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(attn_hyper_connection_->GetWorkspaceSize()));
  mlp_hyper_connection_ = std::make_shared<HyperConnectionLayer>();
  mlp_hyper_connection_->Init(hc_params, runtime_config, creation_context.context, creation_context.rank);
  mlp_hyper_connection_->SetWorkspaceBuffer(
      creation_context.workspace_mgr->GetWorkspace(mlp_hyper_connection_->GetWorkspaceSize()));

  // Bind hyper-connection weights once (replicated per rank, canonical names).
  const std::string attn_hc_prefix = layer_prefix + ".attn_hyper_connection.";
  attn_hc_norm_w_ = creation_context.base_weight->GetModelWeights(attn_hc_prefix + "hc_norm.weight");
  attn_w_down_ = creation_context.base_weight->GetModelWeights(attn_hc_prefix + "input_mix_weight_down.weight");
  attn_w_up_ = creation_context.base_weight->GetModelWeights(attn_hc_prefix + "input_mix_weight_up.weight");
  attn_inject_w_ = creation_context.base_weight->GetModelWeights(attn_hc_prefix + "block_inject_weight.weight");
  const std::string mlp_hc_prefix = layer_prefix + ".mlp_hyper_connection.";
  mlp_hc_norm_w_ = creation_context.base_weight->GetModelWeights(mlp_hc_prefix + "hc_norm.weight");
  mlp_w_down_ = creation_context.base_weight->GetModelWeights(mlp_hc_prefix + "input_mix_weight_down.weight");
  mlp_w_up_ = creation_context.base_weight->GetModelWeights(mlp_hc_prefix + "input_mix_weight_up.weight");
  mlp_inject_w_ = creation_context.base_weight->GetModelWeights(mlp_hc_prefix + "block_inject_weight.weight");

  // Attention: GDN linear attention on GDN layers; FA layers run the sparse
  // QSA path when the checkpoint carries the indexer config, dense MHA
  // otherwise.
  if (is_full_attn_) {
    if (qsa_buffers != nullptr) {
      qsa_ = std::make_shared<Qwen4ExpQsaAttention>(layer_idx, qsa_fa_local_idx, /*is_neox=*/true,
                                                    qwen4_config.qsa_config, creation_context,
                                                    model_creation_config, *qsa_buffers);
    } else {
      mha_ = std::make_shared<MultiHeadAttention>(layer_idx, /*is_neox=*/true, /*add_qkv_bias=*/false,
                                                  /*use_qk_norm=*/false, creation_context, model_creation_config);
    }
  } else {
    deltanet_ = std::make_shared<GatedDeltaNetAttention>(layer_idx, creation_context, model_creation_config);
  }

  // MoE + shared-expert MLP (Qwen2Moe pattern, mirrored from Qwen35-MoE).
  expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                          model_creation_config.attn_config.layer_info.quant_backend);
  moe_ = std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                               layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                               MoeScaleNormMode::RE_NORM);
  shared_expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.shared_expert_gate.weight", creation_context,
                                                 model_creation_config.attn_config.layer_info.quant_backend);
  shared_mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config,
                                                ".mlp.shared_expert.{}.weight");
  sigmoid_ = std::make_shared<Sigmoid>(creation_context);
  mul_ = std::make_shared<Mul>(creation_context);

  if (is_ple_layer_) {
    const auto& ple_cfg = qwen4_config.ple_config;
    // The trailing three are geometry only: PleLayer::Init compares them against
    // the kernels' baked kPle* constants and fails loud on any mismatch.
    const std::vector<std::any> ple_params = {
        static_cast<uint32_t>(hc_config.hc_count), static_cast<uint32_t>(qwen4_config.hidden_units),
        static_cast<uint32_t>(ple_cfg.ple_embed_dim), static_cast<uint32_t>(ple_cfg.ngram_heads),
        qwen4_config.layernorm_eps, static_cast<int64_t>(ple_cfg.eos_token_id),
        static_cast<uint32_t>(ple_cfg.ngram_size), static_cast<uint32_t>(ple_cfg.heads_per_ngram),
        static_cast<uint32_t>(ple_cfg.ple_conv_kernel_size)};
    ple_layer_ = std::make_shared<PleLayer>();
    ple_layer_->Init(ple_params, runtime_config, creation_context.context, creation_context.rank);
  }
}

Status Qwen4ExpDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                     ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                     Qwen35FlashAttentionMeta& flash, Qwen4ExpPleContext* ple_ctx) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);
  CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
  CREATE_BUFFER_SCOPE(share_gating_buffer_tensors, share_gating_buffer_);
  // Model-owned full-width normed-residual scratch: this layer's attn mix
  // writes it, the attn combine consumes it, then the mlp mix overwrites and
  // the mlp combine consumes — one buffer, sequential reuse per forward.
  CREATE_BUFFER_SCOPE(hc_normed_buffer_tensors, hc_normed_buffer_);

  // --- PLE (fires before the attention mix of the PLE layer) ---
  if (is_ple_layer_ && ple_ctx != nullptr) {
    if (!ple_ctx->valid) {
      KLLM_LOG_WARNING << fmt::format(kPleChunkWarn, ple_ctx->rows, ple_ctx->prefill_token_count,
                                      ple_ctx->decode_request_count);
    } else {
      // Stage A: history gather -> ngram contexts -> hash -> fp8 table row
      // gather (partial under TP: ids outside this rank's table slice read
      // zero).
      const int64_t rows = static_cast<int64_t>(ple_ctx->rows);
      STATUS_CHECK_RETURN(ple_layer_->ForwardEmbedding(&residual_buffer[0], ple_ctx->weights, ple_ctx->batch,
                                                       &ple_ctx->history_pool, ple_ctx->table_row_base,
                                                       ple_ctx->table_rows, &ple_ctx->scratch));

      Tensor* embeddings_src = &ple_ctx->scratch.embeddings;
      if (forwarding_context.GetModelCommunicator()) {
        // All-reduce the partial gathers (sglang embedding reduce()).  Output
        // goes into the ple_output scratch prefix (its [rows, embed_dim] view);
        // the stage-B projections consume it before the short conv overwrites
        // the full [rows, hc*hs] region of the same buffer.
        ple_ctx->ple_output.shape = {static_cast<size_t>(rows), ple_ctx->scratch.embeddings.shape[1]};
        ple_ctx->ple_output.dtype = ple_ctx->scratch.embeddings.dtype;
        std::vector<Tensor> ar_in{ple_ctx->scratch.embeddings};
        std::vector<Tensor> ar_out{ple_ctx->ple_output};
        // use_custom_allreduce=false: neither scratch.embeddings nor ple_output
        // is the single buffer registered with the custom all-reduce, so the
        // custom path would throw "buffer address ... is not registered!".
        // (At TP=2 this call happened to be absorbed by the TRT layer, whose
        // threshold is 5MB and which accepts arbitrary buffers; at TP>=8 the
        // TRT layer is not armed, so the dispatch falls through to custom.)
        tp_comm_->AllReduce(ar_in, ar_out, is_multi_token_forward, forwarding_context,
                            /*use_attn_tp_scope*/ false, /*use_custom_allreduce*/ false);
        embeddings_src = &ple_ctx->ple_output;
      }

      // Stage B: key/value projections -> grouped norms -> gate chain -> short
      // conv (advances conv state in-place); output region = ple_output (key
      // scratch is dead after stage B's norms).
      Tensor& ple_output = ple_ctx->ple_output;
      STATUS_CHECK_RETURN(ple_layer_->ForwardProjection(&residual_buffer[0], ple_ctx->weights, ple_ctx->batch,
                                                        embeddings_src, &ple_ctx->conv_state, &ple_ctx->scratch,
                                                        &ple_output));
      // hidden_states = hidden_states + ple_output (sglang add; in-place on the
      // bank through the Add module's out alias).
      STATUS_CHECK_RETURN(add_->Forward(ple_output, residual_buffer[0], residual_buffer));
    }
  }

  // --- Attention block: mix -> attention -> TP all-reduce -> combine ---
  STATUS_CHECK_RETURN(attn_hyper_connection_->ForwardMix(
      &residual_buffer[0], &attn_hc_norm_w_, &attn_w_down_, &attn_w_up_, &hc_normed_buffer_tensors[0],
      &hidden_buffer_tensors_0[0]));
  if (is_full_attn_) {
    if (qsa_) {
      STATUS_CHECK_RETURN(qsa_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                        forwarding_context, shared, flash));
    } else {
      STATUS_CHECK_RETURN(mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                        forwarding_context));
    }
  } else {
    STATUS_CHECK_RETURN(deltanet_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context,
                                           shared, flash));
  }
  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  STATUS_CHECK_RETURN(attn_hyper_connection_->ForwardCombine(&hidden_buffer_tensors_0[0], &residual_buffer[0],
                                                             &hc_normed_buffer_tensors[0], &attn_inject_w_,
                                                             &residual_buffer[0]));

  // --- MoE MLP block: mix -> gate/router/shared-expert -> combine ---
  STATUS_CHECK_RETURN(mlp_hyper_connection_->ForwardMix(
      &residual_buffer[0], &mlp_hc_norm_w_, &mlp_w_down_, &mlp_w_up_, &hc_normed_buffer_tensors[0],
      &hidden_buffer_tensors_0[0]));

  // Router: reduce_buffer_tensors doubles as the gating-output temporary.
  STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0]));
  // Routed experts -> moe_buffer_tensors.
  STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0], reduce_buffer_tensors[0],
                                    moe_buffer_tensors));
  // Shared-expert gate + MLP.
  STATUS_CHECK_RETURN(shared_expert_gate_->Forward(hidden_buffer_tensors_0[0], share_gating_buffer_tensors[0]));
  STATUS_CHECK_RETURN(
      shared_mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  STATUS_CHECK_RETURN(sigmoid_->Forward(share_gating_buffer_tensors, share_gating_buffer_tensors));

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);

  if (forwarding_context.GetModelCommunicator()) {
    // TP>1: shared-MLP output sits in reduce_buffer_tensors.
    // sigmoid(gate) * shared_expert_out -> hidden_buffer_tensors_1
    STATUS_CHECK_RETURN(
        mul_->Forward(share_gating_buffer_tensors[0], reduce_buffer_tensors[0], hidden_buffer_tensors_1));
    // + routed-expert output -> reduce_buffer_tensors
    STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_1[0], moe_buffer_tensors[0], reduce_buffer_tensors));
  } else {
    // TP=1: TwoLayeredFFN::Forward swaps hidden_buffer_tensors_0 <->
    // hidden_buffer_tensors_1 internally, so after the call
    // hidden_buffer_tensors_0 holds the shared-MLP output.
    // sigmoid(gate) * shared_expert_out -> hidden_buffer_tensors_1
    STATUS_CHECK_RETURN(
        mul_->Forward(share_gating_buffer_tensors[0], hidden_buffer_tensors_0[0], hidden_buffer_tensors_1));
    // + routed-expert output -> hidden_buffer_tensors_0
    STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_1[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
  }

  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  STATUS_CHECK_RETURN(mlp_hyper_connection_->ForwardCombine(&hidden_buffer_tensors_0[0], &residual_buffer[0],
                                                            &hc_normed_buffer_tensors[0], &mlp_inject_w_,
                                                            &residual_buffer[0]));

  return Status();
}

// ---------------------------------------------------------------------------
// Qwen4ExpModel
// ---------------------------------------------------------------------------

Qwen4ExpModel::Qwen4ExpModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                             std::shared_ptr<BaseWeight> base_weight,
                             std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context), block_cache_layout_(std::move(block_cache_layout)) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  // No final norm on Qwen4-Exp: the tail hyper_connection_mixer mix squeezes
  // the bank into the lm_head input (model.norm.* does not exist).
  model_run_config.layernorm_position = LayerNormPosition::POST_NORM;
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout_);
}

void Qwen4ExpModel::RegisterInflightResources(InflightResourceManager& mgr) {
  // Qwen4-Exp reuses Qwen35AttentionMetaCreator, so it must satisfy the same
  // contract: the creator's WireInflightResources looks the resource up as
  // Qwen35CompressorSlotResource (qwen3_5_attention_meta_creator.cpp) and the
  // shared builder calls TakeFirstForward() on it. Registering the base class
  // makes that dynamic_cast return null and aborts model creation.
  auto slot_res = std::make_shared<Qwen35CompressorSlotResource>();
  slot_res->Init(runtime_config_);
  mgr.RegisterResource("mamba_slot", std::move(slot_res));
}

std::unique_ptr<AttentionMetaCreator> Qwen4ExpModel::CreateCustomAttentionMetaCreator(
    const AttentionMetaCreator::Config& config) {
  return std::make_unique<Qwen35AttentionMetaCreator>(config);
}

Status Qwen4ExpModel::CreateLayers(LayerCreationContext& creation_context,
                                   ModelCreationConfig& model_creation_config) {
  auto& model_config = *model_creation_config.attn_config.layer_info.base_cfg;
  const auto* qwen4_config = dynamic_cast<const Qwen4ExpConfig*>(&model_config);
  KLLM_CHECK_WITH_INFO(qwen4_config != nullptr, "Qwen4ExpModel::CreateLayers requires Qwen4ExpConfig");
  num_layers_ = model_config.num_layer;

  // MTP consistency check (the assembly block at the end of this function
  // builds the draft when a nextn range is configured; the scheduler only
  // sets the nextn range when mtp_step_num > 0).
  const int mtp_step_num = static_cast<int>(creation_context.runtime_config.mtp_step_num);
  if (creation_context.pipeline_config.lower_nextn_layer_idx >= num_layers_) {
    KLLM_CHECK_WITH_INFO(mtp_step_num > 0, "Qwen4ExpModel: nextn range configured but mtp_step_num == 0.");
  }

  // GDN config is mandatory (mixed GDN/full-attention schedule).
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "Qwen4ExpModel: BaseModelConfig::gdn is not bound (qwen4_exp parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));

  // Allocate MoE buffers (same pattern as Qwen35-MoE).
  const DataType weight_type = model_config.weight_data_type;
  const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  const size_t moe_buffer_size = max_token_num * model_config.hidden_units;
  moe_buffer_ = creation_context.buffer_mgr_->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);
  share_gating_buffer_ =
      creation_context.buffer_mgr_->CreateBufferTensor("share_gating_buffer_", {max_token_num, 1}, weight_type);

  // Model-owned full-width normed-residual scratch: every layer's hyper
  // mix/combine pair and the final mixer reuse it (one buffer, sequential per
  // forward).
  const auto& hc_cfg = qwen4_config->hyper_connection_config;
  const size_t row_size = static_cast<size_t>(hc_cfg.hc_count) * model_config.hidden_units;
  const DataType inter_type = creation_context.runtime_config.inter_data_type;
  hc_normed_buffer_ =
      creation_context.buffer_mgr_->CreateBufferTensor("qwen4_hc_normed_buffer_", {max_token_num * row_size},
                                                       inter_type);
  hc_count_ = hc_cfg.hc_count;
  hidden_size_ = model_config.hidden_units;

  // PLE layer ids (HF one-based -> zero-based HF layer index).
  ple_layer_ids_zero_based_.clear();
  ple_layer_ids_zero_based_.reserve(qwen4_config->ple_config.layer_ids.size());
  for (const uint32_t one_based : qwen4_config->ple_config.layer_ids) {
    if (one_based > 0) ple_layer_ids_zero_based_.push_back(one_based - 1u);
  }
  // This checkpoint carries a single PLE layer; the model keeps one PLE
  // context (pools/scratch) shared with whichever layer fires it.
  KLLM_CHECK_WITH_INFO(ple_layer_ids_zero_based_.size() <= 1,
                       "Qwen4ExpModel: only a single PLE layer is supported (checkpoint has "
                           + std::to_string(ple_layer_ids_zero_based_.size()) + ")");
  has_ple_layer_ = !ple_layer_ids_zero_based_.empty();

  // Allocate PLE pools + scratch when the PLE layer lives on this node.
  if (has_ple_layer_) {
    const uint32_t ple_layer_idx = ple_layer_ids_zero_based_.front();
    const bool ple_in_range =
        ple_layer_idx >= static_cast<uint32_t>(creation_context.pipeline_config.lower_layer_idx) &&
        ple_layer_idx <= static_cast<uint32_t>(creation_context.pipeline_config.upper_layer_idx);
    if (ple_in_range) {
      const auto& ple_cfg = qwen4_config->ple_config;
      Qwen4ExpPleContext& ctx = ple_ctx_;
      ctx.valid = false;
      ctx.reqs = 0;
      ctx.rows = 0;

      // Checkpoint tensors, bound once (replicated per rank; the loader already
      // transposed key/value proj to [k, n] and reshaped conv1d to [channels, 4]
      // in PostProcessModelWeights).
      const std::string ple_prefix = fmt::format("model.layers.{}.ple", ple_layer_idx);
      const std::string ple_emb_prefix = ple_prefix + ".ple_embedding.";
      PleWeights& w = ctx.weights;
      w.ngram_table = creation_context.base_weight->GetModelWeights(ple_emb_prefix + "ngram_embedding.weight");
      w.weight_scale = creation_context.base_weight->GetModelWeights(ple_emb_prefix + "ngram_embedding.weight_scale");
      w.ngram_multipliers = creation_context.base_weight->GetModelWeights(ple_emb_prefix + "layer_multipliers");
      w.ngram_vocab_sizes = creation_context.base_weight->GetModelWeights(ple_emb_prefix + "ngram_heads_vocab_sizes");
      w.ngram_offsets = creation_context.base_weight->GetModelWeights(ple_emb_prefix + "ngram_heads_offsets");
      w.key_proj = creation_context.base_weight->GetModelWeights(ple_prefix + ".key_proj.weight");
      w.value_proj = creation_context.base_weight->GetModelWeights(ple_prefix + ".value_proj.weight");
      w.norm_key = creation_context.base_weight->GetModelWeights(ple_prefix + ".norm_key.weight");
      w.norm_query = creation_context.base_weight->GetModelWeights(ple_prefix + ".norm_query.weight");
      w.norm_conv = creation_context.base_weight->GetModelWeights(ple_prefix + ".norm_conv.weight");
      w.conv1d = creation_context.base_weight->GetModelWeights(ple_prefix + ".conv1d.weight");

      // This rank's global ngram-table slice (loader MergePleShards rows).
      const int tp_size = creation_context.context->global->GetTensorParallelSize();
      KLLM_CHECK_WITH_INFO(tp_size > 0 && creation_context.rank >= 0,
                           "Qwen4-Exp PLE requires a positive TP size and nonnegative rank");
      const int tp_rank = creation_context.rank % tp_size;
      ctx.table_row_base = static_cast<int64_t>(tp_rank) * static_cast<int64_t>(w.ngram_table.shape[0]);
      ctx.table_rows = static_cast<int64_t>(w.ngram_table.shape[0]);

      // Pools sized from the GDN slot budget: max_batch_size * max_pp_batch_num
      // slots + slot 0 (NULL sentinel), same formula as the GDN block layout.
      const size_t num_slots = static_cast<size_t>(creation_context.runtime_config.max_batch_size) *
                                   std::max<size_t>(creation_context.runtime_config.max_pp_batch_num, 1) +
                               1;
      const size_t rows_cap = std::max<size_t>(creation_context.runtime_config.max_step_token_num,
                                               static_cast<size_t>(creation_context.runtime_config.max_batch_size));
      const size_t req_cap = std::max<size_t>(creation_context.runtime_config.max_batch_size, 1);
      ctx.rows_cap = rows_cap;  // allocation caps; the batch tensors' .shape are
      ctx.req_cap = req_cap;    // per-forward views and must not be used as caps
      const size_t ple_row_size = static_cast<size_t>(hc_count_) * hidden_size_;
      const size_t embed_dim = ple_cfg.ple_embed_dim;

      ctx.history_pool = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {num_slots, 2},
                                "qwen4_ple_history_pool");
      ctx.conv_state = Tensor(MemoryLocation::LOCATION_DEVICE, inter_type,
                              {num_slots, static_cast<size_t>(kPleStateLen), ple_row_size}, "qwen4_ple_conv_state");
      ctx.ple_output = Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, ple_row_size},
                              "qwen4_ple_output");
      ctx.eos_pair = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {2}, "qwen4_ple_eos_pair");

      // Per-request token boundaries -> device (H2D per forward).
      ctx.batch.token_ids_i64 =
          Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {rows_cap}, "qwen4_ple_token_ids_i64");
      ctx.batch.req_history = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {req_cap, 2},
                                     "qwen4_ple_req_history");
      ctx.batch.req_starts = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {req_cap + 1},
                                    "qwen4_ple_req_starts_dev");

      // Stage scratch (rows-cap budgets).
      PleScratch& sc = ctx.scratch;
      sc.contexts = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {rows_cap, 3}, "qwen4_ple_contexts");
      sc.ngram_ids =
          Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT64, {rows_cap * ple_cfg.ngram_heads},
                 "qwen4_ple_ngram_ids");
      sc.embeddings =
          Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, embed_dim}, "qwen4_ple_embeddings");
      sc.key = Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, ple_row_size}, "qwen4_ple_key");
      sc.value = Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, hidden_size_}, "qwen4_ple_value");
      sc.key_normed =
          Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, ple_row_size}, "qwen4_ple_key_normed");
      sc.query_normed =
          Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, ple_row_size}, "qwen4_ple_query_normed");
      sc.gate = Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap * hc_count_}, "qwen4_ple_gate");
      sc.gated = Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, ple_row_size}, "qwen4_ple_gated");
      sc.gated_normed =
          Tensor(MemoryLocation::LOCATION_DEVICE, inter_type, {rows_cap, ple_row_size}, "qwen4_ple_gated_normed");

      // eos_pair {eos, eos}: source for fresh-slot history resets.
      const int64_t eos_pair_host[2] = {static_cast<int64_t>(ple_cfg.eos_token_id),
                                        static_cast<int64_t>(ple_cfg.eos_token_id)};
      MemcpyAsync(ctx.eos_pair.GetPtr<void>(), eos_pair_host, 2ull * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                  creation_context.context->device->GetMemoryManageStream());

      KLLM_LOG_INFO << fmt::format(
          "Qwen4ExpModel PLE ctx: layer={} slots={} rows_cap={} req_cap={} table=[{}x{}, base={}] conv_state={:.1f}MB "
          "history={:.1f}MB",
          ple_layer_idx, num_slots, rows_cap, req_cap, ctx.table_rows, w.ngram_table.shape[1], ctx.table_row_base,
          ctx.conv_state.GetTotalBytes() / 1048576.0, ctx.history_pool.GetTotalBytes() / 1048576.0);
    }
  }

  // Final `hyper_connection_mixer` (model-level tail gate): Mix()es the last
  // layer's bank into the dense lm_head input.  Only the sampling node squeezes
  // (LmHead override).
  if (context_->global->IsSamplingNode()) {
    const std::vector<std::any> hc_params = {static_cast<uint32_t>(hc_cfg.hc_count),
                                             static_cast<uint32_t>(model_config.hidden_units),
                                             static_cast<uint32_t>(hc_cfg.hc_lowrank), model_config.layernorm_eps};
    mixer_ = std::make_shared<HyperConnectionLayer>();
    mixer_->Init(hc_params, creation_context.runtime_config, creation_context.context, creation_context.rank);
    mixer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(mixer_->GetWorkspaceSize()));
    const std::string mixer_prefix = "model.hyper_connection_mixer.";
    mixer_hc_norm_w_ = creation_context.base_weight->GetModelWeights(mixer_prefix + "hc_norm.weight");
    mixer_w_down_ = creation_context.base_weight->GetModelWeights(mixer_prefix + "input_mix_weight_down.weight");
    mixer_w_up_ = creation_context.base_weight->GetModelWeights(mixer_prefix + "input_mix_weight_up.weight");
  }

  // Decoder layers (GDN linear-attn layers + FA layers; the FA layers run
  // sparse QSA when the checkpoint carries the indexer config).
  const int lower = creation_context.pipeline_config.lower_layer_idx;
  const int upper = creation_context.pipeline_config.upper_layer_idx;

  // QSA pools: allocated once, sliced per node-local FA layer.  num_blocks
  // must match the attention KV cache allocator exactly — the compressed-K
  // pool addresses its slots as (block_id + 1) * comp_page + in-block group,
  // so block ids must land inside it.  max_blocks_per_req follows the same
  // ceil(max_seq_len / block_token_num) the block tables are built with.
  int num_fa_layers = 0;
  for (int layer_idx = lower; layer_idx <= upper; ++layer_idx) {
    if (gdn.IsFullAttentionLayer(layer_idx)) ++num_fa_layers;
  }
  use_qsa_ = qwen4_config->qsa_config.enable && num_fa_layers > 0;
  int fa_local_idx = 0;
  if (use_qsa_) {
    // The allocator's real block count is only derived after the post-load free-memory probe,
    // so GetTotalDeviceBlockNum() still reports the pre-probe default at layer-creation time.
    // The compressed-K pool is addressed by global block id, so it has to cover every id the
    // allocator can hand out. KLLM_MAX_DEVICE_BLOCKS pins that count up front (the parser caps
    // the derived count with it), so take it as the pool's upper bound when it is set.
    size_t num_blocks = Singleton<Environment>::GetInstance()->GetTotalDeviceBlockNum();
    const char* max_device_blocks_env = std::getenv("KLLM_MAX_DEVICE_BLOCKS");
    if (max_device_blocks_env != nullptr) {
      try {
        const size_t pinned_blocks = std::stoull(max_device_blocks_env);
        if (pinned_blocks >= 1) num_blocks = std::max(num_blocks, pinned_blocks);
      } catch (const std::exception& e) {
        KLLM_LOG_WARNING << "KLLM_MAX_DEVICE_BLOCKS is not a valid number, QSA pools keep " << num_blocks
                         << " blocks";
      }
    }
    const size_t block_token_num =
        std::max<size_t>(creation_context.runtime_config.attn_backend_config.block_token_num, 1);
    const size_t max_blocks_per_req =
        (creation_context.runtime_config.max_seq_len + block_token_num - 1) / block_token_num;
    STATUS_CHECK_RETURN(Qwen4ExpQsaAttention::CreateBuffers(creation_context.buffer_mgr_, creation_context,
                                                            creation_context.runtime_config,
                                                            model_creation_config.attn_config,
                                                            qwen4_config->qsa_config,
                                                            static_cast<size_t>(num_fa_layers), num_blocks,
                                                            max_blocks_per_req, qsa_buffers_));
    KLLM_LOG_INFO << fmt::format("Qwen4ExpModel QSA enabled: fa_layers={} num_blocks={} max_blocks_per_req={}",
                                 num_fa_layers, num_blocks, max_blocks_per_req);
  }

  layers_.resize(num_layers_);
  for (int layer_idx = lower; layer_idx <= upper; ++layer_idx) {
    const bool is_full_attn = gdn.IsFullAttentionLayer(layer_idx);
    const bool is_ple = std::find(ple_layer_ids_zero_based_.begin(), ple_layer_ids_zero_based_.end(),
                                  static_cast<uint32_t>(layer_idx)) != ple_layer_ids_zero_based_.end();
    const int layer_fa_idx = is_full_attn && use_qsa_ ? fa_local_idx++ : -1;
    layers_[layer_idx] = std::make_shared<Qwen4ExpDecoderLayer>(
        layer_idx, is_full_attn, is_ple, moe_buffer_, share_gating_buffer_, hc_normed_buffer_, creation_context,
        model_creation_config, *qwen4_config, is_full_attn && use_qsa_ ? &qsa_buffers_ : nullptr, layer_fa_idx);
  }

  // MTP layer (kNextN path via MtpDecoder / DraftModelInterface). The MTP
  // decoder layer is a bank-mode Qwen4ExpDecoderLayer with is_full_attn=true
  // at layer_idx = num_layers_ (mtp.layers.0.* weights were remapped to
  // model.layers.{num_layers_}.* by the loader, incl. both hyper connections,
  // the FA self_attn and the MoE experts).  The fc_embedding/fc_hidden
  // residual fusion runs in Qwen4ExpMtpLayer; the tail squeeze through
  // mtp.hyper_connection_mixer (mix-only, hc == main hc for this checkpoint)
  // in Qwen4ExpMtpDraftModel / LmHead(kNextN).  No mtp.norm.weight (POST_NORM)
  // and no PLE (sglang clears ple_layer_ids for the MTP config).
  if (creation_context.pipeline_config.lower_nextn_layer_idx >= num_layers_) {
    const int mtp_idx = creation_context.pipeline_config.lower_nextn_layer_idx;
    // The draft FA layer stays dense MHA: QSA wiring for the MTP path is not
    // in scope (the scheduler never runs the draft when mtp_step_num == 0).
    auto mtp_decoder =
        std::make_shared<Qwen4ExpDecoderLayer>(mtp_idx, /*is_full_attn=*/true, /*is_ple_layer=*/false, moe_buffer_,
                                               share_gating_buffer_, hc_normed_buffer_, creation_context,
                                               model_creation_config, *qwen4_config,
                                               /*qsa_buffers=*/nullptr, /*qsa_fa_local_idx=*/-1);
    nextn_layers_[mtp_idx] = std::make_shared<Qwen4ExpMtpLayer>(creation_context, model_creation_config, mtp_decoder,
                                                                static_cast<uint32_t>(hc_cfg.hc_count));

    // mtp.hyper_connection_mixer.* — the draft tail squeeze (sampling node).
    if (context_->global->IsSamplingNode()) {
      const std::vector<std::any> mtp_hc_params = {static_cast<uint32_t>(hc_cfg.hc_count),
                                                   static_cast<uint32_t>(model_config.hidden_units),
                                                   static_cast<uint32_t>(hc_cfg.hc_lowrank),
                                                   model_config.layernorm_eps};
      mtp_mixer_ = std::make_shared<HyperConnectionLayer>();
      mtp_mixer_->Init(mtp_hc_params, creation_context.runtime_config, creation_context.context, creation_context.rank);
      mtp_mixer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(mtp_mixer_->GetWorkspaceSize()));
      const std::string mtp_mixer_prefix = "mtp.hyper_connection_mixer.";
      mtp_mixer_hc_norm_w_ = creation_context.base_weight->GetModelWeights(mtp_mixer_prefix + "hc_norm.weight");
      mtp_mixer_w_down_ =
          creation_context.base_weight->GetModelWeights(mtp_mixer_prefix + "input_mix_weight_down.weight");
      mtp_mixer_w_up_ = creation_context.base_weight->GetModelWeights(mtp_mixer_prefix + "input_mix_weight_up.weight");
    }

    // Next-step hidden buffer carries the full [T, hc*hs] BANK (the MTP
    // fusion input), not a dense hidden: max_token_num * hc * hidden_units.
    // The main LmHead stages+restores the bank around the mixer squeeze, and
    // MtpDecoder Step 3 re-saves the draft output bank between draft steps.
    const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
    next_step_hidden_tensors_ = {Tensor(
        MemoryLocation::LOCATION_DEVICE, model_config.weight_data_type,
        {max_token_num * static_cast<size_t>(hc_cfg.hc_count) * model_config.hidden_units})};
    forwarding_context_->GetForwardingBuffers()->SetExternalNextStepHiddenBuffer(&next_step_hidden_tensors_);

    draft_model_ = std::make_unique<Qwen4ExpMtpDraftModel>(
        &nextn_layers_, static_cast<int16_t>(creation_context.pipeline_config.lower_nextn_layer_idx),
        static_cast<int16_t>(creation_context.pipeline_config.upper_nextn_layer_idx), mtp_mixer_,
        &mtp_mixer_hc_norm_w_, &mtp_mixer_w_down_, &mtp_mixer_w_up_, hc_normed_buffer_);

    // 观测点：MTP 装配成功信号——nextn 层、bank 宽 next-step hidden 注入。
    KLLM_LOG_INFO << fmt::format(
        "Qwen4ExpModel MTP assembled: mtp_step_num={} nextn_idx={} hc={} nextn_layers={} "
        "next_step_hidden_bytes={}",
        mtp_step_num, mtp_idx, hc_cfg.hc_count, nextn_layers_.size(),
        next_step_hidden_tensors_[0].GetTotalBytes());
  }
  KLLM_LOG_INFO << "Qwen4ExpModel::CreateLayers DONE, created " << layers_.size() << " layers";
  return Status();
}

Status Qwen4ExpModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  // kNextN runs only the draft layer: the MTP layer fuses the dense embeds
  // with the gathered main-model bank itself (no first-stage bank expansion,
  // no PLE — sglang clears ple_layer_ids for the MTP config).
  if (run_mode == RunMode::kNextN) {
    if (nextn_layers_.empty()) {
      return Status();
    }
    forwarding_context.SetIsForwardingLayers(false);
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    return draft_model_->ForwardLayer(residual_buffer, forwarding_context);
  }

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;
  const PipelineConfig& pipeline_config = forwarding_context.GetPipelineConfig();

  // First pipeline stage: the embedding lookup left a dense [rows, hidden]
  // tensor at the buffer base — expand it into the hc-replicated residual bank
  // [rows, hc*hidden] (later stages receive the full-width bank over PP).
  if (pipeline_config.lower_layer_idx == 0) {
    const int64_t rows = static_cast<int64_t>(residual_buffer[0].shape[0]);
    const int64_t dense_width = static_cast<int64_t>(residual_buffer[0].shape[1]);
    KLLM_CHECK_WITH_INFO(hc_count_ > 0, "Qwen4ExpModel requires hc_count_ (CreateLayers) for the bank expansion");
    const int64_t row_size = dense_width * static_cast<int64_t>(hc_count_);

    auto ctx = forwarding_context.GetContext();
    Stream& stream = ctx->device->GetPrimaryComputeStream();
    const size_t elem_size = GetTypeSize(residual_buffer[0].dtype);
    const size_t dense_bytes = static_cast<size_t>(rows) * static_cast<size_t>(dense_width) * elem_size;

    // Stage the dense block, then pitch-copy each of the hc branch slices into
    // the bank (same pattern as the Mhc initial staging: src rows contiguous,
    // dst rows strided by the full bank width).
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    MemcpyAsync(hidden_buffer_tensors_1[0].GetPtr<void>(), residual_buffer[0].GetPtr<void>(), dense_bytes,
                MEMCPY_DEVICE_TO_DEVICE, stream);
    hidden_buffer_tensors_1[0].shape = residual_buffer[0].shape;
    hidden_buffer_tensors_1[0].dtype = residual_buffer[0].dtype;

    for (int64_t h = 0; h < hc_count_; ++h) {
      Memcpy2DAsync(residual_buffer[0].GetPtr<uint8_t>() + static_cast<size_t>(h * dense_width) * elem_size,
                    static_cast<size_t>(row_size) * elem_size, hidden_buffer_tensors_1[0].GetPtr<void>(),
                    static_cast<size_t>(dense_width) * elem_size, static_cast<size_t>(dense_width) * elem_size,
                    static_cast<size_t>(rows), MEMCPY_DEVICE_TO_DEVICE, stream);
    }
    residual_buffer[0].shape = {static_cast<size_t>(rows), static_cast<size_t>(row_size)};
  }

  // PLE batch metadata refresh (row boundaries, slot view, fresh-slot resets).
  if (has_ple_layer_ && !ple_layer_ids_zero_based_.empty() &&
      ple_layer_ids_zero_based_.front() >= static_cast<uint32_t>(pipeline_config.lower_layer_idx) &&
      ple_layer_ids_zero_based_.front() <= static_cast<uint32_t>(pipeline_config.upper_layer_idx)) {
    auto* shared_meta =
        static_cast<Qwen35SharedAttentionMeta*>(forwarding_context.GetModelInput()->shared_attention_meta.get());
    auto* flash_meta =
        static_cast<Qwen35FlashAttentionMeta*>(forwarding_context.GetModelInput()->flash_meta.get());
    STATUS_CHECK_RETURN(BuildPleContext(forwarding_context, *shared_meta, *flash_meta));
  }

  auto* shared_meta =
      static_cast<Qwen35SharedAttentionMeta*>(forwarding_context.GetModelInput()->shared_attention_meta.get());
  auto* flash_meta = static_cast<Qwen35FlashAttentionMeta*>(forwarding_context.GetModelInput()->flash_meta.get());

  // One shared per-forward metadata build: the first QSA layer to see the new
  // epoch rebuilds it (BuildMeta), later layers consume it.
  if (use_qsa_) {
    ++qsa_buffers_.forward_epoch;
  }

  for (int layer_idx = pipeline_config.lower_layer_idx; layer_idx <= pipeline_config.upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context,
                                                    *shared_meta, *flash_meta, (has_ple_layer_ ? &ple_ctx_ : nullptr)));
  }
  return Status();
}

Status Qwen4ExpModel::BuildPleContext(ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                      Qwen35FlashAttentionMeta& flash) {
  Qwen4ExpPleContext& ctx = ple_ctx_;
  ctx.valid = false;

  const int64_t np = static_cast<int64_t>(flash.prefill_request_count);
  const int64_t nd = static_cast<int64_t>(shared.decode_request_count);
  const int64_t ptok = static_cast<int64_t>(flash.prefill_token_count);
  auto model_input = forwarding_context.GetModelInput();
  const int64_t rows = static_cast<int64_t>(model_input->input_ids.shape[0]);

  // Row layout guard: this PLE forward only consumes a plain chunk whose token
  // rows are [prefill rows][decode rows, one per request].  Anything else
  // (multi-token spec decode) leaves ple_ctx_ invalid -> PLE skips this step.
  const int64_t reqs = np + nd;
  if (rows == 0 || reqs == 0 || rows != ptok + nd) {
    return Status();
  }
  // Capacities are the allocation-time values (ctx.rows_cap/req_cap); the
  // batch tensors' .shape hold the PREVIOUS forward's view (BuildPleContext
  // mutates them below), so reading them here would poison every forward
  // after a small one (PLE silently skipped for any larger prefill).
  const size_t rows_cap = ctx.rows_cap;
  const size_t req_cap = ctx.req_cap;
  if (static_cast<size_t>(rows) > rows_cap || static_cast<size_t>(reqs) > req_cap) {
    KLLM_LOG_WARNING << fmt::format(kPleChunkWarn, rows, ptok, nd) << fmt::format(
        " (rows {} > cap {} or reqs {} > cap {})", rows, rows_cap, reqs, req_cap);
    return Status();
  }

  auto fwd_ctx = forwarding_context.GetContext();
  Stream& stream = fwd_ctx->device->GetPrimaryComputeStream();

  // Per-request token-row boundaries: prefill requests from the flash
  // cu_seqlens diffs, decode requests are single rows appended after.
  std::vector<int32_t> req_starts;
  req_starts.reserve(reqs + 1);
  req_starts.push_back(0);
  if (flash.host_cu_seqlens.size() == static_cast<size_t>(np) + 1 && flash.host_cu_seqlens.back() == ptok) {
    for (int64_t i = 1; i <= np; ++i) {
      req_starts.push_back(flash.host_cu_seqlens[i]);
    }
  } else if (np > 0) {
    KLLM_LOG_WARNING << fmt::format(kPleChunkWarn, rows, ptok, nd) << fmt::format(
        " (host_cu_seqlens size {} back {} vs np {} ptok {})", flash.host_cu_seqlens.size(),
        (flash.host_cu_seqlens.empty() ? -1 : flash.host_cu_seqlens.back()), np, ptok);
    return Status();
  }
  for (int64_t i = 0; i < nd; ++i) {
    req_starts.push_back(static_cast<int32_t>(ptok + i + 1));
  }
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(req_starts.size()) == static_cast<size_t>(reqs) + 1 &&
                           req_starts.back() == rows,
                       "Qwen4-Exp PLE req_starts does not cover the token rows");
  MemcpyAsync(ctx.batch.req_starts.GetPtr<void>(), req_starts.data(), req_starts.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, stream);

  // Fresh prefill slots: reset conv state to zero and history to {eos, eos}
  // (an EOS boundary makes the ngram-hash kernel replace shift sources with
  // eos, i.e. "no prior context" — the sglang fresh-slot semantics).  Decode
  // slots persist (they were reset at their own prefill) — never re-zeroed.
  const size_t conv_slot_bytes =
      static_cast<size_t>(kPleStateLen) * static_cast<size_t>(hc_count_) * hidden_size_ *
      GetTypeSize(ctx.conv_state.dtype);
  for (const int32_t slot : flash.host_slots) {
    if (slot <= 0) continue;
    MemsetAsync(ctx.conv_state.GetPtr<uint8_t>() + static_cast<size_t>(slot) * conv_slot_bytes, 0, conv_slot_bytes,
                stream);
    MemcpyAsync(ctx.history_pool.GetPtr<uint8_t>() + static_cast<size_t>(slot) * 2ull * sizeof(int64_t),
                ctx.eos_pair.GetPtr<void>(), 2ull * sizeof(int64_t), MEMCPY_DEVICE_TO_DEVICE, stream);
  }

  // Per-request batch metadata (device tensors).
  ctx.batch.token_ids = model_input->input_ids;  // raw int32 ids (rows == chunk rows)
  ctx.batch.token_ids.shape = {static_cast<size_t>(rows)};
  ctx.batch.token_ids_i64.shape = {static_cast<size_t>(rows)};
  ctx.batch.req_starts.shape = {static_cast<size_t>(reqs) + 1};
  ctx.batch.state_slot = shared.slot_indices_buf;  // device int32 1-based slot ids, [prefill | decode] order
  ctx.batch.state_slot.shape = {static_cast<size_t>(reqs)};
  ctx.batch.req_history.shape = {static_cast<size_t>(reqs), 2};

  ctx.reqs = static_cast<size_t>(reqs);
  ctx.rows = static_cast<size_t>(rows);
  ctx.prefill_token_count = static_cast<size_t>(ptok);
  ctx.decode_request_count = static_cast<size_t>(nd);
  ctx.valid = true;
  return Status();
}

Status Qwen4ExpModel::LmHead(ForwardingContext& forwarding_context, std::shared_ptr<BaseWeight>& base_weight,
                             std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  // kMain squeezes through model.hyper_connection_mixer; kNextN (engine spec
  // path) through mtp.hyper_connection_mixer.  Both enter with a [rows, hc*hs]
  // bank in the residual and exit through the normless base LmHead.
  const bool is_main = (run_mode == RunMode::kMain);
  HyperConnectionLayer* mixer = is_main ? mixer_.get() : mtp_mixer_.get();
  const Tensor* hc_norm_w = is_main ? &mixer_hc_norm_w_ : &mtp_mixer_hc_norm_w_;
  const Tensor* w_down = is_main ? &mixer_w_down_ : &mtp_mixer_w_down_;
  const Tensor* w_up = is_main ? &mixer_w_up_ : &mtp_mixer_w_up_;
  KLLM_CHECK_WITH_INFO(mixer != nullptr, "Qwen4ExpModel mixer is not bound (sampling node required)");

  // Next-step speculative decode (MTP) consumes the FULL [rows, hc*hs] bank
  // through mtp.fc_hidden.  Stage it in the model's full-width scratch first:
  // the squeeze below overwrites the dense bank prefix, and the base LmHead
  // re-saves its own dense view into the next-step buffer, so the bank copy is
  // restored from staging after the base head has run.
  const bool save_next_step_hidden = forwarding_context.GetForwardingBuffers()->HasExternalNextStepHiddenBuffer();
  if (save_next_step_hidden) {
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    Stream& stream = context_->device->GetPrimaryComputeStream();
    CREATE_BUFFER_SCOPE(hc_normed_buffer_tensors, hc_normed_buffer_);
    hc_normed_buffer_tensors[0].shape = residual_buffer[0].shape;
    hc_normed_buffer_tensors[0].dtype = residual_buffer[0].dtype;
    MemcpyAsync(hc_normed_buffer_tensors[0].GetPtr<void>(), residual_buffer[0].GetPtr<void>(),
                residual_buffer[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
  }

  // Squeeze the [rows, hc*hs] bank into the dense [rows, hs] lm_head input,
  // then hand the normless CommonModel::LmHead the dense tensor.
  STATUS_CHECK_RETURN(
      MixAndRunBaseLmHead(forwarding_context, base_weight, forward_reqs, run_mode, mixer, hc_norm_w, w_down, w_up));

  if (save_next_step_hidden) {
    Stream& stream = context_->device->GetPrimaryComputeStream();
    CREATE_BUFFER_SCOPE(hc_normed_buffer_tensors, hc_normed_buffer_);
    auto& next_step_hidden_tensor = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer()[0];
    next_step_hidden_tensor.shape = hc_normed_buffer_tensors[0].shape;
    next_step_hidden_tensor.dtype = hc_normed_buffer_tensors[0].dtype;
    MemcpyAsync(next_step_hidden_tensor.GetPtr<void>(), hc_normed_buffer_tensors[0].GetPtr<void>(),
                hc_normed_buffer_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
  }
  return Status();
}

Status Qwen4ExpModel::MixAndRunBaseLmHead(ForwardingContext& forwarding_context,
                                          std::shared_ptr<BaseWeight>& base_weight,
                                          std::vector<ForwardRequest>& forward_reqs, RunMode run_mode,
                                          HyperConnectionLayer* mixer, const Tensor* hc_norm_w, const Tensor* w_down,
                                          const Tensor* w_up) {
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  KLLM_CHECK_WITH_INFO(mixer != nullptr, "Qwen4ExpModel mixer is not bound (sampling node required)");
  auto ctx = forwarding_context.GetContext();
  Stream& stream = ctx->device->GetPrimaryComputeStream();

  CREATE_BUFFER_SCOPE(hc_normed_buffer_tensors, hc_normed_buffer_);
  // hidden_buffer_0 must be released before CommonModel::LmHead below, which
  // acquires the same buffer itself (TensorBufferScope rejects nesting).
  {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);

    // Mix the bank into the dense lm_head input (no final norm: POST_NORM).
    STATUS_CHECK_RETURN(mixer->ForwardMix(&residual_buffer[0], hc_norm_w, w_down, w_up, &hc_normed_buffer_tensors[0],
                                          &hidden_buffer_tensors_0[0]));
    // Fold the mixer output into the buffer base as a contiguous [rows, hidden]
    // tensor: the bank content beyond the dense prefix is dead from here on and
    // the base LmHead reads residual as dense rows.
    const int64_t rows = static_cast<int64_t>(residual_buffer[0].shape[0]);
    const size_t elem_size = GetTypeSize(hidden_buffer_tensors_0[0].dtype);
    const size_t dense_width = static_cast<size_t>(hidden_buffer_tensors_0[0].shape[1]);
    MemcpyAsync(residual_buffer[0].GetPtr<void>(), hidden_buffer_tensors_0[0].GetPtr<void>(),
                static_cast<size_t>(rows) * dense_width * elem_size, MEMCPY_DEVICE_TO_DEVICE, stream);
    residual_buffer[0].shape = {static_cast<size_t>(rows), dense_width};
    residual_buffer[0].dtype = hidden_buffer_tensors_0[0].dtype;
  }
  return CommonModel::LmHead(forwarding_context, base_weight, forward_reqs, run_mode);
}

}  // namespace ksana_llm
