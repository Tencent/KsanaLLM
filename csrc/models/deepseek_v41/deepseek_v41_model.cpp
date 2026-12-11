/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_model.h"

#include <algorithm>
#include <filesystem>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>

#ifdef ENABLE_CUDA
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gather/gather.h"
#  include "device/nvidia/cuda_utils.h"
#endif
#include "configure/environment.h"
#include "device/device_utils.h"
#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/copy_layer.h"
#include "layers/emb_lookup_layer.h"
#include "models/base/model_input.h"
#include "models/base/utils.h"
#ifdef ENABLE_KUNLUN
#  include "models/communicator/sp_communicator.h"
#endif
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/deepseek_v41_config_parser.h"
#include "models/deepseek_v41/deepseek_v41_dspark.h"
#include "models/deepseek_v41/deepseek_v41_mtp_draft_model.h"
#include "modules/engram/engram_hash.h"
#include "profiler/profile_event.h"
#include "runtime/profile_metrics.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"
#include "utils/status.h"
#include "utils/utils.h"

namespace ksana_llm {

/**************************************************************************
 * DeepSeekV41DecoderLayer
 **************************************************************************/

DeepSeekV41DecoderLayer::DeepSeekV41DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext& creation_context,
                                                 ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers,
                                                 Dsv41AttnBuffer& dsv41_attn_buffer, TensorBuffer* moe_buffer,
                                                 TensorBuffer* shared_expert_buffer,
                                                 std::shared_ptr<CpCommunicator> cp_communicator,
                                                 SpCommunicator* sp_communicator)
    : layer_idx_(layer_idx),
      rank_(creation_context.rank),
      is_moe_(is_moe),
      is_first_global_sublayer_(layer_idx == 0),
      enable_full_shared_expert_(creation_context.runtime_config.enable_full_shared_expert),
      enable_decode_moe_residual_fusion_(ResolveDecodeMoeResidualFusion(creation_context.runtime_config)),
      cp_communicator_(cp_communicator),
      sp_communicator_(sp_communicator),
      dsv41_attn_buffer_(dsv41_attn_buffer),
      moe_buffer_(moe_buffer),
      shared_expert_buffer_(shared_expert_buffer) {
  const auto* v41_config = dynamic_cast<const DeepSeekV41Config*>(creation_context.base_cfg);
  KLLM_CHECK_WITH_INFO(v41_config != nullptr, "DeepSeekV41DecoderLayer requires DeepSeekV41Config");
  image_token_id_ = v41_config->image_token_id;
  vision_enabled_ = v41_config->vision_enabled;
  MoeScaleNormMode moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  // Shift-mHC: the pre coefficients of this sublayer are published for the *next* one, so
  // the fold-in of layer 0's attention uses the one-hot identity mix (is_first_sublayer).
  pre_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_attn", creation_context, mhc_buffers,
                                             layer_prefix + ".input_layernorm.weight");
  post_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_ffn", creation_context, mhc_buffers,
                                              layer_prefix + ".post_attention_layernorm.weight");

  add_ = std::make_shared<Add>(creation_context);

  if (is_moe) {
    shared_expert_ = std::make_shared<SharedExpertLayer>(layer_idx, creation_context, model_creation_config,
                                                         ".mlp.shared_expert.{}.weight", shared_expert_buffer);
#ifdef ENABLE_KUNLUN
    if (shared_expert_buffer) {
      // SharedExpertLayer uses an independent workspace on the secondary stream.
      KLLM_CHECK_WITH_INFO(creation_context.secondary_workspace_mgr &&
                               creation_context.secondary_workspace_mgr != creation_context.workspace_mgr,
                           "DeepSeekV41 MoE overlap requires independent shared-expert workspace");
      // Create the side-stream SDK context before serving requests.
      creation_context.context->device->ext->GetXdnnContext(
          creation_context.context->device->GetSecondaryComputeStream().Get());
    }
#endif
    expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                            model_creation_config.attn_config.layer_info.quant_backend);

    // DeepSeek-V4.1 gates every layer with a learned router plus a per-layer correction bias.
    // For image-span tokens the VL checkpoint supplies a second bias. TopK selects experts from
    // scores + selected_bias, while routing weights still come from the unbiased scores.
    // `image_token_id` and the aligned input-id view select the bias per token downstream.
    //
    // TODO(winminkong): the DSv4 hash-routing variant (`mlp.gate.tid2eid` +
    // `input_ids`-driven expert lookup) is not ported: the v41 config parser forces
    // num_hash_layers to 0 and the checkpoint ships no tid2eid tensor.
    KLLM_CHECK_WITH_INFO(model_creation_config.attn_config.layer_info.moe != nullptr,
                         "DeepSeekV41 MoE layer requires a non-null moe config");
    if (model_creation_config.attn_config.layer_info.moe->use_e_score_correction_bias) {
      if (vision_enabled_) {
        moe_ = std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                     layer_prefix + ".mlp.experts.down_proj.weight",
                                     layer_prefix + ".mlp.gate.e_score_correction_bias",
                                     layer_prefix + ".mlp.gate.e_score_correction_bias_vl", image_token_id_,
                                     creation_context, moe_scale_norm_mode);
      } else {
        moe_ = std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                     layer_prefix + ".mlp.experts.down_proj.weight",
                                     layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context,
                                     moe_scale_norm_mode);
      }
    } else {
      KLLM_LOG_WARNING << "DeepSeekV41 layer " << layer_idx
                       << ": use_e_score_correction_bias is off; the checkpoint always ships gate.bias";
      moe_ =
          std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                layer_prefix + ".mlp.experts.down_proj.weight", creation_context, moe_scale_norm_mode);
    }
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  }

  mqa_ = std::make_shared<Dsv41Mqa>(layer_idx, /*is_neox*/ false, creation_context, model_creation_config,
                                    dsv41_attn_buffer);

  tp_comm_ = std::make_shared<TpCommunicator>();
  // PCP: model-wide instance, threaded from CreateLayers (see the header). cp_size is recorded
  // for Forward's cp_active_this_step decision and the AllReduce scope.
  cp_copy_layer_ = std::make_unique<CopyLayer>();
  cp_copy_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
  cp_size_ = model_creation_config.attn_config.layer_info.cp_size;
  dp_grouping_active_ = creation_context.runtime_config.parallel_basic_config.IsAddCardDpGrouping();
  if (cp_size_ > 1) {
    KLLM_LOG_INFO << fmt::format("DeepSeekV41DecoderLayer[{}]: PCP enabled, cp_size={}", layer_idx, cp_size_);
  }
}

Status DeepSeekV41DecoderLayer::MergeDecodeOutputs(const Tensor& local, Tensor& full,
                                                   ForwardingContext& forwarding_context) {
  const auto& shared = *forwarding_context.GetModelInput()->GetSharedAttentionMeta().GetStandard();
  KLLM_CHECK_WITH_INFO(shared.decode_group_reverse_index.GetElementNumber() == full.shape[0],
                       "Decode merge metadata must cover the full decode output");
  KLLM_CHECK_WITH_INFO(shared.decode_group_max_tokens > 0 && local.shape[0] <= shared.decode_group_max_tokens,
                       "Decode merge local rows exceed the prepared group width");
  return cp_communicator_->AllGatherKv(local, full, shared.decode_group_reverse_index, shared.decode_group_max_tokens);
}

#ifdef ENABLE_KUNLUN
Status DeepSeekV41DecoderLayer::ForwardSequenceParallel(bool multi_token, ForwardingContext& ctx, bool apply_prev_post,
                                                        bool defer_post, bool skip_vl_correction_bias) {
  auto& sp = *sp_communicator_;
  const size_t rows = sp.Rows();
  const size_t valid_rows = sp.ValidRows();
  Tensor local_input = sp.InputBuffer();
  Tensor local_output = sp.OutputBuffer();

  // mHC uses valid rows; collectives use the padded shard views.
  std::vector<Tensor> local_residual{local_input.GetView({valid_rows, local_input.shape[1]})};
  std::vector<Tensor> local_hidden{local_output.GetView({valid_rows, local_output.shape[1]})};

  PROFILE_EVENT_SCOPE(decoder_layer_forward, fmt::format("dsv41_decoder_layer{}_mhc_sp_seq{}", layer_idx_, valid_rows),
                      rank_);

  CREATE_BUFFER_SCOPE(full_hidden, ctx.GetForwardingBuffers()->hidden_buffer_0);
  TensorBuffer* partial_buffer = ctx.GetForwardingBuffers()->dp_reduce_buffer;
  if (!partial_buffer) partial_buffer = ctx.GetForwardingBuffers()->shared_buffer;
  CREATE_BUFFER_SCOPE(partial, partial_buffer);

  // Prepare local attention input, applying the previous FFN post if it was deferred.
  if (valid_rows) {
    if (apply_prev_post) {
      STATUS_CHECK_RETURN(pre_attention_mhc_->PostPreShiftForwardWithNorm(local_hidden, local_residual));
    } else {
      STATUS_CHECK_RETURN(
          pre_attention_mhc_->PreShiftForwardWithNorm(local_residual, local_hidden, is_first_global_sublayer_));
    }
  }

  {
    PROFILE_EVENT_SCOPE(attn, "attn", ctx.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(ctx.current_forward_metrics, attn_t);
    // MQA gathers local input projections internally; ReduceScatter sums TP outputs into this rank's shard.
    full_hidden[0].shape = {rows, local_output.shape[1]};
    if (cp_size_ > 1 && (ctx.GetModelInput()->dp_context_tokens > 0 || dp_grouping_active_)) {
      // SP owns contiguous residual/coefficient rows; PCP owns zigzag attention
      // rows. Cross domains only with normed hidden, never with HC coefficients.
      // ForwardAttention returns already-reduced, full-order attention output,
      // including replicated decode rows. Scatter (NOT ReduceScatter) avoids
      // summing CP head contributions a second time.
      if (!dp_grouping_active_ && !ctx.GetModelInput()->IsLateLayerTailActive() && mqa_->SupportsPcpSp()) {
        STATUS_CHECK_RETURN(mqa_->ForwardWithPcpSp(full_hidden, partial, ctx, cp_communicator_, sp));
        const auto& flash = ctx.GetModelInput()->GetFlashMeta();
        STATUS_CHECK_RETURN(cp_communicator_->AllGatherKvToTokenShard(
            partial[0], local_output, flash.token_reverse_index, flash.cp_max_rank_tokens,
            flash.local_abs_positions.size(), sp.RowOffset(), sp.ValidRows()));
      } else {
        STATUS_CHECK_RETURN(sp.AllGather(local_output, full_hidden[0]));
        STATUS_CHECK_RETURN(ForwardAttention(full_hidden, partial, multi_token, ctx));
        STATUS_CHECK_RETURN(sp.ScatterToLocal(full_hidden[0], local_output));
      }
    } else {
      // Pure paged decode can gather narrow projected/normed fields directly,
      // including CP4 head-TP. MQA leaves head partials for ReduceScatter below.
      STATUS_CHECK_RETURN(
          mqa_->Forward(full_hidden, partial, ctx, nullptr, /*cp_collective_active=*/false, sp_communicator_));
      STATUS_CHECK_RETURN(sp.ReduceScatter(partial[0], local_output));
    }
    MODEL_PERF_OP_END(ctx.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);
  }

  // Apply attention post and prepare FFN input locally.
  if (valid_rows) STATUS_CHECK_RETURN(post_attention_mhc_->PostPreShiftForwardWithNorm(local_hidden, local_residual));

  {
    PROFILE_EVENT_SCOPE(ffn_scope, "ffn", ctx.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(ctx.current_forward_metrics, ffn_t);
    STATUS_CHECK_RETURN(sp.AllGather(local_output, full_hidden[0]));
    STATUS_CHECK_RETURN(CommonMlp(full_hidden, partial, multi_token, ctx, skip_vl_correction_bias));
    STATUS_CHECK_RETURN(sp.ReduceScatter(partial[0], local_output));
    MODEL_PERF_OP_END(ctx.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);
  }

  // Keep the FFN output in local_hidden if its post will be fused into the next layer's pre.
  if (!defer_post && valid_rows) STATUS_CHECK_RETURN(post_attention_mhc_->PostForward(local_hidden, local_residual));

  return Status();
}

#endif

Status DeepSeekV41DecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                        ForwardingContext& forwarding_context, bool apply_prev_post, bool defer_post,
                                        const std::function<Status()>& before_ffn, bool skip_vl_correction_bias) {
#ifdef ENABLE_KUNLUN
  if (sp_communicator_ && sp_communicator_->IsActive()) {
    return ForwardSequenceParallel(is_multi_token_forward, forwarding_context, apply_prev_post, defer_post,
                                   skip_vl_correction_bias);
  }
#endif
  PROFILE_EVENT_SCOPE(decoder_layer_forward,
                      fmt::format("dsv41_decoder_layer{}_seq{}", layer_idx_, residual_buffer[0].shape[0]), rank_);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  // attention-DP：dp_reduce_buffer 是 per-rank 私有设备内存（shared_buffer 是 multicast/IPC 共享的，
  // 各 DP 组往里写自己的行会互相踩）。
  // 判据只用 buffer 本身是否已分配 —— 它由 ForwardingBuffers::CalculateBuffersShape 用
  // AttentionDpGroupCount(tp, attn_tp) 决定，和 ModelInput::attn_dp_group_size_ 是同一个量；
  // 不要再用后者反推，add-card CP 下两者会分叉（attn_data_para_size 被强留为 1）而拿到 nullptr。
  TensorBuffer* dp_reduce_buffer = forwarding_context.GetForwardingBuffers()->dp_reduce_buffer;
  TensorBuffer* reduce_buffer =
      dp_reduce_buffer != nullptr ? dp_reduce_buffer : forwarding_context.GetForwardingBuffers()->shared_buffer;
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, reduce_buffer);

  // ==================== ATTN block start ====================
  // The previous FFN output remains in hidden_buffer_0 until post is applied.
  if (apply_prev_post) {
    KLLM_CHECK_WITH_INFO(!is_first_global_sublayer_, "The first V4.1 sublayer has no previous post");
    STATUS_CHECK_RETURN(pre_attention_mhc_->PostPreShiftForwardWithNorm(hidden_buffer_tensors_0, residual_buffer));
  } else {
    STATUS_CHECK_RETURN(pre_attention_mhc_->PreShiftForwardWithNorm(residual_buffer, hidden_buffer_tensors_0,
                                                                    is_first_global_sublayer_));
  }

  {
    PROFILE_EVENT_SCOPE(attn, "attn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
    STATUS_CHECK_RETURN(
        ForwardAttention(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);
  }

  // ==================== ATTN block end ======================

  // ==================== FFN block start ====================
  // Attention post + FFN pre/norm.
  if (before_ffn) {
    // Complete the full attention residual before selecting tail rows and preparing FFN coefficients.
    STATUS_CHECK_RETURN(post_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer));
    STATUS_CHECK_RETURN(before_ffn());
    STATUS_CHECK_RETURN(post_attention_mhc_->PreShiftForwardWithNorm(residual_buffer, hidden_buffer_tensors_0, false));
  } else {
    STATUS_CHECK_RETURN(post_attention_mhc_->PostPreShiftForwardWithNorm(hidden_buffer_tensors_0, residual_buffer));
  }

  const size_t dp_group_id = forwarding_context.GetModelInput()->attn_dp_group_id_;
  const int dp_token_offset = forwarding_context.GetModelInput()->attn_dp_group_offsets_[dp_group_id];
  const size_t dp_context_tokens = forwarding_context.GetModelInput()->dp_context_tokens;
  const size_t dp_decode_tokens = forwarding_context.GetModelInput()->dp_decode_tokens;
  const size_t dp_token_size = std::max(dp_context_tokens + dp_decode_tokens, 1ul);
  // 下面那个 EP+DP memcpy 搬的是 hidden_buffer_0 / dp_reduce_buffer 的行，宽度是 hidden_units；
  // 而 residual_buffer 的行宽是 hc_mult * hidden_units（shift-mHC）。两者不能混用同一个步长：
  // 用 residual 的步长会给 dp_reduce_buffer 算出超出其分配容量的偏移（buffer 已按
  // (max_token_num + tp) * hidden_units 分配，见 ComputeDpReduceBufferElements）。
  const size_t hidden_row_bytes =
      forwarding_context.GetForwardingBuffers()->base_cfg->hidden_units * hidden_buffer_tensors_0[0].GetDTypeSize();
  const size_t dp_bytes_offset = dp_token_offset * hidden_row_bytes;
  const size_t dp_bytes = dp_token_size * hidden_row_bytes;

  KLLM_LOG_DEBUG << fmt::format(
      "rank: {}, dp_group_id: {}, dp_token_offset: {}, dp_context_tokens: {}, dp_decode_tokens: {}, dp_token_size: {}, "
      "dp_bytes_offset: {}, dp_bytes: {}",
      forwarding_context.GetCurrentRank(), dp_group_id, dp_token_offset, dp_context_tokens, dp_decode_tokens,
      dp_token_size, dp_bytes_offset, dp_bytes);

  // EP + DP data exchange: with expert parallelism the MoE only sees this DP group's tokens,
  // so the slice has to be moved in before the FFN and restored after it. This is a
  // correctness requirement of EP+DP; overlap uses the resulting local input slice.
  const bool ep_dp_memcpy_active = forwarding_context.GetModelCommunicator() && enable_full_shared_expert_;
  if (ep_dp_memcpy_active) {
    // 仅在这个分支里检查：上面算出的 dp_bytes_offset 只被它消费，其他配置下
    // （如 warmup 的小 batch）dp_token_offset 等于实际行数，偏移会等于容量而不是越界。
    KLLM_CHECK_WITH_INFO(
        hidden_buffer_tensors_0[0].GetTotalBytes() >= dp_bytes,
        fmt::format("V4.1 EP+DP slice out of range: hidden row bytes={}, bytes={}, hidden_buffer_0={}B",
                    hidden_row_bytes, dp_bytes, hidden_buffer_tensors_0[0].GetTotalBytes()));
    KLLM_CHECK_WITH_INFO(
        reduce_buffer_tensors[0].GetTotalBytes() >= dp_bytes_offset + dp_bytes,
        fmt::format("V4.1 EP+DP slice out of range: offset={}, bytes={}, reduce_buffer={}B ("
                    "dp_token_offset={} must leave room for the own-group rows)",
                    dp_bytes_offset, dp_bytes, reduce_buffer_tensors[0].GetTotalBytes(), dp_token_offset));
    PROFILE_EVENT_SCOPE(Dsv41LayerForward, fmt::format("Dsv41LayerForward_Memcpy_seq{}", residual_buffer[0].shape[0]),
                        rank_);
    std::swap(reduce_buffer_tensors, hidden_buffer_tensors_0);
    Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
    MemcpyAsync(hidden_buffer_tensors_0[0].GetPtr<void>(), reduce_buffer_tensors[0].GetPtr<uint8_t>() + dp_bytes_offset,
                dp_bytes, MEMCPY_DEVICE_TO_DEVICE, stream);
    hidden_buffer_tensors_0[0].shape = {dp_token_size, reduce_buffer_tensors[0].shape[1]};
    reduce_buffer_tensors[0].shape = hidden_buffer_tensors_0[0].shape;
  }

  // FFN core — routed-expert gating + MoE + shared MLP + fusion add.
  {
    PROFILE_EVENT_SCOPE(ffn, "ffn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
    STATUS_CHECK_RETURN(CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                  forwarding_context, skip_vl_correction_bias));

    if (ep_dp_memcpy_active) {
      PROFILE_EVENT_SCOPE(Dsv41LayerForward, fmt::format("Dsv41LayerForward_Memcpy_seq{}", residual_buffer[0].shape[0]),
                          rank_);
      std::swap(reduce_buffer_tensors, hidden_buffer_tensors_0);
      Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
      MemcpyAsync(hidden_buffer_tensors_0[0].GetPtr<uint8_t>() + dp_bytes_offset,
                  reduce_buffer_tensors[0].GetPtr<void>(), dp_bytes, MEMCPY_DEVICE_TO_DEVICE, stream);
      hidden_buffer_tensors_0[0].shape = {residual_buffer[0].shape[0], reduce_buffer_tensors[0].shape[1]};
      reduce_buffer_tensors[0].shape = hidden_buffer_tensors_0[0].shape;
    }

    STATUS_CHECK_RETURN(tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward,
                                            forwarding_context));
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);
  }

  // FFN mhc post
  if (!defer_post) {
    STATUS_CHECK_RETURN(post_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer));
  }
  // ==================== FFN block end ====================
  return Status();
}

Status DeepSeekV41DecoderLayer::ForwardAttention(std::vector<Tensor>& hidden_buffer_tensors_0,
                                                 std::vector<Tensor>& reduce_buffer_tensors,
                                                 bool is_multi_token_forward, ForwardingContext& forwarding_context) {
  // PCP: the trunk (hidden_buffer_tensors_0 here) carries the full sequence on every rank; only
  // the attention module's compute is reduced to this cp_rank's local zigzag chunk. Only the
  // PREFILL row range [0, dp_context_tokens) is CP-sharded; decode rows coexist in the same
  // mqa_->Forward call (mirrors DeepSeekV4DecoderLayer::Forward's identical scatter/gather dance).
  //
  // Decoder SWA bounded replay: the late layers leave CP entirely. Every CP rank holds the same
  // trunk at the switch (each attention block all-gathers its shard back to full width before the
  // FFN), so EnterLateLayerTail gathers the same tail rows everywhere and each rank can run the
  // whole tail redundantly against its own replicated KV pool -- no scatter, no gather, no CP
  // metadata. At ~128 rows per request that redundancy is far cheaper than the per-layer collectives
  // it replaces, and splitting the tail zigzag-wise is not an option anyway: the tail is the end of
  // each sequence, and the trailing zigzag chunk belongs to one rank, so the shards would be
  // extremely uneven.
  auto& model_input = forwarding_context.GetModelInput();
  const bool cp_active_this_step =
      cp_size_ > 1 && model_input->dp_context_tokens > 0 && !model_input->IsLateLayerTailActive();

  // ATTN core
  {
    if (cp_active_this_step) {
      CREATE_BUFFER_SCOPE(cp_hidden_stash, dsv41_attn_buffer_.cp_local_hidden_buffer);
      CREATE_BUFFER_SCOPE(cp_full_tensors, dsv41_attn_buffer_.cp_full_attn_output_buffer);

      const Tensor full_hidden_view = hidden_buffer_tensors_0[0];
      const size_t hidden_units = full_hidden_view.shape[1];
      const size_t full_dp_context_tokens = model_input->dp_context_tokens;
      const size_t dp_decode_tokens_now = model_input->dp_decode_tokens;
      const size_t local_dp_context_tokens = model_input->flash_meta->local_abs_positions.size();
      const size_t combined_tokens = local_dp_context_tokens + dp_decode_tokens_now;
      const size_t group_decode_offset = dp_grouping_active_ ? model_input->GetAttnDpGroupOffset() : 0;
      const size_t full_decode_tokens = full_hidden_view.shape[0] - full_dp_context_tokens;

#ifdef ENABLE_KUNLUN
      // Kunlun: the narrow local workspace receives this rank's rows straight out of the full trunk and
      // the trunk itself is handed to the attention block as its wide Q-head output scratch, so neither
      // direction needs a full-trunk staging copy.
      auto& cp_work = cp_hidden_stash;
      const Tensor& full_input = full_hidden_view;
      cp_work[0].dtype = full_hidden_view.dtype;
      cp_work[0].shape = {combined_tokens, hidden_units};
      Tensor hidden_prefill_src = full_input.GetView({full_dp_context_tokens, hidden_units}, 0);
      Tensor hidden_prefill_dst = cp_work[0].GetView({local_dp_context_tokens, hidden_units}, 0);
      STATUS_CHECK_RETURN(cp_communicator_->ScatterToLocal(hidden_prefill_src, hidden_prefill_dst,
                                                           model_input->flash_meta->local_abs_positions_dev));
      if (dp_decode_tokens_now > 0) {
        Tensor hidden_decode_src = full_input.GetView({dp_decode_tokens_now, hidden_units},
                                                      (full_dp_context_tokens + group_decode_offset) * hidden_units);
        Tensor hidden_decode_dst =
            cp_work[0].GetView({dp_decode_tokens_now, hidden_units}, local_dp_context_tokens * hidden_units);
        STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&hidden_decode_src, &hidden_decode_dst));
      }
#else
      // CUDA Stage 3 (move every row exactly once): the narrow direction scatters straight out of the
      // trunk into the dedicated compact workspace -- a different buffer, so nothing has to be staged
      // first -- the attention writes its output in place there, and the CP gather below re-orders
      // straight into the trunk's row space. The pre-Stage-3 formulation round-tripped the whole trunk
      // through that workspace twice per layer; ModelInput::PcpMixedStage3Enabled() /
      // KSANA_DISABLE_PCP_MIXED_OPT=1 keeps it available for A/B in the same binary.
      auto& cp_work = hidden_buffer_tensors_0;
      const bool mixed_stage3 = ModelInput::PcpMixedStage3Enabled();
      // This rank never owns more prefill rows than the whole group, so the compact layout always fits
      // the trunk-sized workspace (which is allocated at the attention Q row pitch).
      KLLM_CHECK_WITH_INFO(combined_tokens <= full_hidden_view.shape[0],
                           fmt::format("CP compact layout needs {} rows, the trunk has {}", combined_tokens,
                                       full_hidden_view.shape[0]));
      // Compact workspace for this layer: this rank's zigzag prefill rows, then this group's decode rows.
      Tensor compact_hidden = cp_hidden_stash[0];
      compact_hidden.shape = {combined_tokens, hidden_units};
      // The Stage-3 path hands the compact workspace to the attention block as if it were the trunk and
      // restores the real handle on every exit path (including a failed status).
      struct CompactTrunkScope {
        std::vector<Tensor>& trunk;
        Tensor saved;
        bool restored = false;
        void Restore() {
          if (!restored) {
            trunk[0] = saved;
            restored = true;
          }
        }
        ~CompactTrunkScope() { Restore(); }
      } compact_trunk_scope{hidden_buffer_tensors_0, full_hidden_view};
      if (mixed_stage3) {
        Tensor hidden_prefill_src = full_hidden_view.GetView({full_dp_context_tokens, hidden_units}, 0);
        Tensor hidden_prefill_dst = compact_hidden.GetView({local_dp_context_tokens, hidden_units}, 0);
        STATUS_CHECK_RETURN(cp_communicator_->ScatterToLocal(hidden_prefill_src, hidden_prefill_dst,
                                                             model_input->flash_meta->local_abs_positions_dev));
        if (dp_decode_tokens_now > 0) {
          Tensor hidden_decode_src = full_hidden_view.GetView(
              {dp_decode_tokens_now, hidden_units}, (full_dp_context_tokens + group_decode_offset) * hidden_units);
          Tensor hidden_decode_dst =
              compact_hidden.GetView({dp_decode_tokens_now, hidden_units}, local_dp_context_tokens * hidden_units);
          STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&hidden_decode_src, &hidden_decode_dst));
        }
        hidden_buffer_tensors_0[0] = compact_hidden;
      } else {
        cp_hidden_stash[0].shape = full_hidden_view.shape;
        STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&full_hidden_view, &cp_hidden_stash[0]));

        hidden_buffer_tensors_0[0].shape = {combined_tokens, hidden_units};
        Tensor hidden_prefill_src = cp_hidden_stash[0].GetView({full_dp_context_tokens, hidden_units}, 0);
        Tensor hidden_prefill_dst = hidden_buffer_tensors_0[0].GetView({local_dp_context_tokens, hidden_units}, 0);
        STATUS_CHECK_RETURN(cp_communicator_->ScatterToLocal(hidden_prefill_src, hidden_prefill_dst,
                                                             model_input->flash_meta->local_abs_positions_dev));
        if (dp_decode_tokens_now > 0) {
          Tensor hidden_decode_src = cp_hidden_stash[0].GetView(
              {dp_decode_tokens_now, hidden_units}, (full_dp_context_tokens + group_decode_offset) * hidden_units);
          Tensor hidden_decode_dst = hidden_buffer_tensors_0[0].GetView({dp_decode_tokens_now, hidden_units},
                                                                       local_dp_context_tokens * hidden_units);
          STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&hidden_decode_src, &hidden_decode_dst));
        }
      }
#endif

      Status attn_status;
      {
        // RAII: restore dp_context_tokens on every exit path (a stuck shrank value silently
        // desynchronizes the ranks' later CP collectives -- see DeepSeekV4DecoderLayer's identical
        // guard comment).
        struct DpContextTokensGuard {
          std::shared_ptr<ModelInput>& model_input;
          size_t full_value;
          ~DpContextTokensGuard() { model_input->dp_context_tokens = full_value; }
        } dp_context_tokens_guard{model_input, full_dp_context_tokens};

        model_input->dp_context_tokens = local_dp_context_tokens;
#ifdef ENABLE_KUNLUN
        // Q-head output can be wider than hidden_units. Reuse the existing wide
        // main buffer only after its input rows have been copied into cp_work.
        attn_status = mqa_->ForwardWithPcpScratch(cp_work, reduce_buffer_tensors, forwarding_context, cp_communicator_,
                                                  hidden_buffer_tensors_0[0]);
#else
        attn_status = mqa_->Forward(cp_work, reduce_buffer_tensors, forwarding_context, cp_communicator_,
                                    /*cp_collective_active=*/true);
#endif
        if (attn_status.OK()) {
          // A single-rank ATTN_TP sub-communicator would turn this all-reduce into a D2D copy of rows
          // the mqa already wrote into cp_work (see Dsv41Mqa::CanBypassSingleRankAttnTpAllReduce); skip
          // it in that case. Same helper, same arguments as inside Forward, so the output target and
          // this decision cannot diverge.
          const bool skip_attn_tp_all_reduce =
              !dp_grouping_active_ && mqa_->CanBypassSingleRankAttnTpAllReduce(forwarding_context);
          // Attention weights shard across ATTN_TP; CP peers own different token rows.
          if (!skip_attn_tp_all_reduce) {
            attn_status = tp_comm_->AllReduce(reduce_buffer_tensors, cp_work, is_multi_token_forward,
                                              forwarding_context,
                                              /*use_attn_tp_scope=*/true);
          }
        }
      }
      STATUS_CHECK_RETURN(attn_status);

      // Merge the step's decode rows back into the trunk and restore the gathered prefill rows.
#ifdef ENABLE_KUNLUN
      if (dp_grouping_active_ && full_decode_tokens > 0) {
        Tensor decode_local =
            cp_work[0].GetView({dp_decode_tokens_now, hidden_units}, local_dp_context_tokens * hidden_units);
        Tensor decode_full =
            cp_full_tensors[0].GetView({full_decode_tokens, hidden_units}, full_dp_context_tokens * hidden_units);
        STATUS_CHECK_RETURN(MergeDecodeOutputs(decode_local, decode_full, forwarding_context));
      } else if (dp_decode_tokens_now > 0) {
        Tensor decode_park =
            cp_full_tensors[0].GetView({dp_decode_tokens_now, hidden_units}, full_dp_context_tokens * hidden_units);
        Tensor decode_src =
            cp_work[0].GetView({dp_decode_tokens_now, hidden_units}, local_dp_context_tokens * hidden_units);
        STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&decode_src, &decode_park));
      }
      Tensor combined_prefill_local = cp_work[0].GetView({local_dp_context_tokens, hidden_units}, 0);
      // The trunk's own row space is the gather target: no copy-back round trip.
      STATUS_CHECK_RETURN(cp_communicator_->AllGatherKv(combined_prefill_local, hidden_buffer_tensors_0[0],
                                                        model_input->flash_meta->token_reverse_index,
                                                        model_input->flash_meta->cp_max_rank_tokens));
      hidden_buffer_tensors_0[0].shape = full_hidden_view.shape;
      if (full_decode_tokens > 0) {
        Tensor decode_park =
            cp_full_tensors[0].GetView({full_decode_tokens, hidden_units}, full_dp_context_tokens * hidden_units);
        Tensor decode_final_dst = hidden_buffer_tensors_0[0].GetView({full_decode_tokens, hidden_units},
                                                                     full_dp_context_tokens * hidden_units);
        STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&decode_park, &decode_final_dst));
      }
#else
      compact_trunk_scope.Restore();
      if (mixed_stage3) {
        Tensor full_prefill_dst = full_hidden_view.GetView({full_dp_context_tokens, hidden_units}, 0);
        Tensor combined_prefill_local = compact_hidden.GetView({local_dp_context_tokens, hidden_units}, 0);
        // dst is the trunk itself: GatherFirstDim reads CpCommunicator's own gather scratch, never the
        // local rows it is about to overwrite, so no staging copy is needed.
        STATUS_CHECK_RETURN(cp_communicator_->AllGatherKv(combined_prefill_local, full_prefill_dst,
                                                          model_input->flash_meta->token_reverse_index,
                                                          model_input->flash_meta->cp_max_rank_tokens));
        if (full_decode_tokens > 0) {
          Tensor decode_src = compact_hidden.GetView({dp_decode_tokens_now, hidden_units},
                                                     local_dp_context_tokens * hidden_units);
          Tensor decode_dst = full_hidden_view.GetView({full_decode_tokens, hidden_units},
                                                       full_dp_context_tokens * hidden_units);
          if (dp_grouping_active_) {
            STATUS_CHECK_RETURN(MergeDecodeOutputs(decode_src, decode_dst, forwarding_context));
          } else {
            STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&decode_src, &decode_dst));
          }
        }
      } else {
        // Pre-Stage-3 formulation: park the decode rows, gather the prefill rows into the CP output
        // buffer, then copy both blocks back into the trunk.
        if (dp_grouping_active_ && full_decode_tokens > 0) {
          Tensor decode_local = hidden_buffer_tensors_0[0].GetView({dp_decode_tokens_now, hidden_units},
                                                                   local_dp_context_tokens * hidden_units);
          Tensor decode_full =
              cp_full_tensors[0].GetView({full_decode_tokens, hidden_units}, full_dp_context_tokens * hidden_units);
          STATUS_CHECK_RETURN(MergeDecodeOutputs(decode_local, decode_full, forwarding_context));
        } else if (dp_decode_tokens_now > 0) {
          Tensor decode_park =
              cp_full_tensors[0].GetView({dp_decode_tokens_now, hidden_units}, full_dp_context_tokens * hidden_units);
          Tensor decode_src = hidden_buffer_tensors_0[0].GetView({dp_decode_tokens_now, hidden_units},
                                                                 local_dp_context_tokens * hidden_units);
          STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&decode_src, &decode_park));
        }
        Tensor combined_prefill_local =
            hidden_buffer_tensors_0[0].GetView({local_dp_context_tokens, hidden_units}, 0);
        STATUS_CHECK_RETURN(cp_communicator_->AllGatherKv(combined_prefill_local, cp_full_tensors[0],
                                                          model_input->flash_meta->token_reverse_index,
                                                          model_input->flash_meta->cp_max_rank_tokens));
        // Copy the gathered full prefill rows back into the trunk; the trunk's shape is restored only after the copy
        // because the copy re-describes dst with the source's shape.
        Tensor full_prefill_src = cp_full_tensors[0].GetView({full_dp_context_tokens, hidden_units}, 0);
        Tensor full_prefill_dst = hidden_buffer_tensors_0[0].GetView({full_dp_context_tokens, hidden_units}, 0);
        STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&full_prefill_src, &full_prefill_dst));
        hidden_buffer_tensors_0[0].shape = full_hidden_view.shape;
        if (full_decode_tokens > 0) {
          Tensor decode_park =
              cp_full_tensors[0].GetView({full_decode_tokens, hidden_units}, full_dp_context_tokens * hidden_units);
          Tensor decode_final_dst = hidden_buffer_tensors_0[0].GetView({full_decode_tokens, hidden_units},
                                                                       full_dp_context_tokens * hidden_units);
          STATUS_CHECK_RETURN(cp_copy_layer_->Forward(&decode_park, &decode_final_dst));
        }
      }
#endif
    } else {
      STATUS_CHECK_RETURN(mqa_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context,
                                        cp_communicator_, /*cp_collective_active=*/false));
      // With CP enabled the attention weights are sharded on tp/(dp*cp), so decode-only steps must
      // also reduce over the CP ATTN_TP sub-group (V4's identical reasoning). A single-rank sub-group
      // degenerates into a D2D copy of what Forward already produced in place, so skip it there.
      const bool skip_attn_tp_all_reduce =
          !dp_grouping_active_ && mqa_->CanBypassSingleRankAttnTpAllReduce(forwarding_context);
      if (!skip_attn_tp_all_reduce) {
        STATUS_CHECK_RETURN(tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0,
                                                is_multi_token_forward, forwarding_context,
                                                /*use_attn_tp_scope=*/cp_size_ > 1));
      }
    }
  }

  if (dp_grouping_active_ && !cp_active_this_step) {
    const size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];
    const size_t offset = model_input->GetAttnDpGroupOffset();
    Tensor local =
        hidden_buffer_tensors_0[0].GetView({model_input->dp_decode_tokens, hidden_units}, offset * hidden_units);
    STATUS_CHECK_RETURN(MergeDecodeOutputs(local, hidden_buffer_tensors_0[0], forwarding_context));
  }

  return Status();
}

Status DeepSeekV41DecoderLayer::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                          std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                          ForwardingContext& forwarding_context, bool skip_vl_correction_bias) {
  size_t seq_len = hidden_buffer_tensors_0[0].shape[0];
  size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];

  PROFILE_EVENT_SCOPE(DS_CommonMlp_seq_len_,
                      fmt::format("DS_CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units),
                      forwarding_context.GetCurrentRank());

  if (!is_moe_) {
    PROFILE_EVENT_SCOPE(CommonMlp, "CommonMlp", forwarding_context.GetCurrentRank());
    mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context);
  } else {
    CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
    auto& gated_buffer_ = moe_buffer_tensors;

    auto routed_forward = [&](const Tensor& routed_hidden, LayerExecContext exec_ctx,
                              std::vector<Tensor>* fused_output = nullptr,
                              const Tensor* shared_output = nullptr) -> Status {
      {
        PROFILE_EVENT_SCOPE(expert_gate, "expert_gate", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(expert_gate_->Forward(routed_hidden, gated_buffer_[0], exec_ctx));
      }
      {
        PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
        Tensor routing_input_ids;
        const Tensor* routing_input_ids_ptr = nullptr;
        if (vision_enabled_ && !skip_vl_correction_bias) {
          const Tensor& all_input_ids = forwarding_context.GetModelInput()->input_ids;
          size_t token_offset = 0;
          if (forwarding_context.GetModelCommunicator() && enable_full_shared_expert_) {
            const size_t dp_group_id = forwarding_context.GetModelInput()->attn_dp_group_id_;
            token_offset = forwarding_context.GetModelInput()->attn_dp_group_offsets_[dp_group_id];
          }
          routing_input_ids = all_input_ids.GetView({seq_len}, token_offset);
          routing_input_ids_ptr = &routing_input_ids;
        }
        STATUS_CHECK_RETURN(moe_->Forward(routed_hidden, gated_buffer_[0], reduce_buffer_tensors[0],
                                          fused_output ? *fused_output : moe_buffer_tensors, routing_input_ids_ptr,
                                          shared_output, exec_ctx));
      }
      return Status();
    };
    auto shared_forward = [&](std::vector<Tensor>& shared_hidden, const LayerExecContext& exec_ctx) -> Status {
      PROFILE_EVENT_SCOPE(CommonShareMlp, "CommonShareMlp", forwarding_context.GetCurrentRank());
      return shared_expert_->Forward(shared_hidden, reduce_buffer_tensors, is_multi_token_forward, forwarding_context,
                                     exec_ctx);
    };

    Tensor shared_output;
    const bool has_comm = (forwarding_context.GetModelCommunicator() != nullptr);
    if (shared_expert_ && has_comm && !enable_full_shared_expert_ && shared_expert_->UsesSwiglu() &&
        moe_->CanAbsorbSharedExpert(hidden_buffer_tensors_0[0])) {
      LayerExecContext routed_ctx;
      routed_ctx.skip_vl_correction_bias = skip_vl_correction_bias;
      routed_ctx.absorb_shared_expert = true;
      STATUS_CHECK_RETURN(routed_forward(hidden_buffer_tensors_0[0], routed_ctx, &reduce_buffer_tensors));
      return Status();
    }
#ifdef ENABLE_KUNLUN
    if (shared_expert_buffer_ && !forwarding_context.IsGraphCapturing()) {
      PROFILE_EVENT_SCOPE(moe_shared_overlap, "dsv41_moe_shared_overlap", forwarding_context.GetCurrentRank());
      auto& device = *forwarding_context.GetContext()->device;
      auto& primary = device.GetPrimaryComputeStream();
      auto& secondary = device.GetSecondaryComputeStream();
      auto& sync_event = device.GetComputeSyncEvent();
      EventRecord(sync_event, primary);
      StreamWaitEvent(secondary, sync_event);

      // Join on errors and exceptions too, before primary can reuse input/scratch.
      struct Join {
        Stream& primary;
        Stream& secondary;
        Event& done;
        bool joined = false;
        ~Join() {
          if (!joined) {
            EventRecord(done, secondary);
            StreamWaitEvent(primary, done);
          }
        }
      } join{primary, secondary, sync_event};

      STATUS_CHECK_RETURN(shared_forward(hidden_buffer_tensors_0, LayerExecContext(secondary)));
      CREATE_BUFFER_SCOPE(shared_expert_output, shared_expert_buffer_);
      shared_output = shared_expert_output[0];
      // Preserve the GEMM overlap: only finalize waits for shared down projection.
      EventRecord(sync_event, secondary);
      auto& fused_output = has_comm && !enable_full_shared_expert_ ? reduce_buffer_tensors : hidden_buffer_tensors_0;
      LayerExecContext overlap_ctx;
      overlap_ctx.skip_vl_correction_bias = skip_vl_correction_bias;
      STATUS_CHECK_RETURN(routed_forward(hidden_buffer_tensors_0[0], overlap_ctx, &fused_output, &shared_output));
      join.joined = true;  // The fused finalize already enqueued the primary wait.
      return Status();
    } else {
#else
    if (enable_decode_moe_residual_fusion_ && shared_expert_ && shared_expert_->CanPreserveInput(has_comm)) {
      // Run shared expert first (without mutating hidden_buffer_tensors_0[0] or hidden_buffer_1),
      // so DecodeMoE's MulSum kernel can fuse the residual add and skip a separate AddResidualKernel launch.
      LayerExecContext shared_ctx;
      shared_ctx.preserve_shared_expert_input = true;
      STATUS_CHECK_RETURN(shared_forward(hidden_buffer_tensors_0, shared_ctx));
      bool residual_fused = false;
      LayerExecContext routed_ctx;
      routed_ctx.skip_vl_correction_bias = skip_vl_correction_bias;
      routed_ctx.residual_input = &reduce_buffer_tensors[0];
      routed_ctx.fused_output_target = &reduce_buffer_tensors[0];
      routed_ctx.residual_fused_out = &residual_fused;
      STATUS_CHECK_RETURN(routed_forward(hidden_buffer_tensors_0[0], routed_ctx));
      if (!residual_fused) {
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors));
      }
      return Status();
    }
    {
#endif
      LayerExecContext routed_ctx;
      routed_ctx.skip_vl_correction_bias = skip_vl_correction_bias;
      STATUS_CHECK_RETURN(routed_forward(hidden_buffer_tensors_0[0], routed_ctx));
      STATUS_CHECK_RETURN(shared_forward(hidden_buffer_tensors_0, {}));
      shared_output = has_comm && !enable_full_shared_expert_ ? reduce_buffer_tensors[0] : hidden_buffer_tensors_0[0];
    }

    if (has_comm && !enable_full_shared_expert_) {
      PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(shared_output, moe_buffer_tensors[0], reduce_buffer_tensors));
    } else {
      PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(add_->Forward(shared_output, moe_buffer_tensors[0], hidden_buffer_tensors_0));
    }
  }
  return Status();
}

/**************************************************************************
 * DeepSeekV41Model
 **************************************************************************/

DeepSeekV41Model::DeepSeekV41Model(const RuntimeConfig& runtime_config, const int rank,
                                   std::shared_ptr<Context> context, std::shared_ptr<BaseWeight> base_weight,
                                   std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context),
      first_k_dense_replace_(base_model_config_->moe ? base_model_config_->moe->first_k_dense_replace : 0) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;

  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  STATUS_CHECK_FAILURE(engram_module_.FinalizeKvWorkspace());
}

DeepSeekV41Model::~DeepSeekV41Model() = default;

Status DeepSeekV41Model::Forward(std::shared_ptr<BaseWeight>& base_weight, std::vector<ForwardRequest>& forward_reqs,
                                 HiddenUnitDeviceBuffer* hidden_unit, RunMode run_mode, size_t model_input_slot,
                                 const int64_t* prev_ring_dev, bool gpu_input_already_prepared) {
  struct ForwardRequestsGuard {
    std::vector<ForwardRequest>*& slot;
    ~ForwardRequestsGuard() { slot = nullptr; }
  } guard{forward_reqs_};
  forward_reqs_ = &forward_reqs;
  return CommonModel::Forward(base_weight, forward_reqs, hidden_unit, run_mode, model_input_slot, prev_ring_dev,
                              gpu_input_already_prepared);
}

void DeepSeekV41Model::RegisterInflightResources(InflightResourceManager& mgr) {
  // V4.1 reuses the V4 "compressor_slot" pool for the ratio-2 ring state; the V4.1
  // attention meta creator wires it into compressor_v41 (see WireInflightResources).
  auto slot_res = std::make_shared<CompressorSlotResource>();
  slot_res->Init(runtime_config_);
  mgr.RegisterResource("compressor_slot", std::move(slot_res));
}

Status DeepSeekV41Model::CreateLayers(LayerCreationContext& creation_context,
                                      ModelCreationConfig& model_creation_config) {
  const DataType weight_type = model_creation_config.attn_config.layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  const size_t hidden_units = model_creation_config.attn_config.layer_info.base_cfg->hidden_units;
  const size_t moe_buffer_size = max_token_num * hidden_units;

  KLLM_CHECK_WITH_INFO(creation_context.base_cfg->mhc != nullptr, "DeepSeekV41 requires a non-null mhc config");
  // The shift-mHC scheme carries `H^pre` between sublayers through a shared device buffer, so
  // every sublayer of the model must run in one process. Under pipeline parallelism the first
  // sublayer of a non-first rank would fold with a stale/absent buffer.
  // TODO(winminkong): supporting PP needs the coefficients to travel with the pipeline
  // payload (sglang passes `pre_mix` through PPProxyTensors and seeds each stage with an
  // identity mix). Until then, fail loudly instead of producing wrong numbers.
  KLLM_CHECK_WITH_INFO(pipeline_config_.lower_layer_idx == 0,
                       "deepseek_v41 shift-mHC does not support pipeline parallelism yet "
                       "(pipeline_config_.lower_layer_idx must be 0)");

  v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(base_model_config_);
  KLLM_CHECK_WITH_INFO(v41_config_ != nullptr, "DeepSeekV41Model requires a DeepSeekV41Config");

  Mhc::CreateBuffers(CommonModel::GetBufferManager(), *creation_context.base_cfg->mhc, creation_context, mhc_buffers_);
  moe_buffer_ = CommonModel::GetBufferManager()->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);

  if (creation_context.runtime_config.enable_shared_expert_moe_overlap) {
    shared_expert_buffer_ =
        SharedExpertLayer::CreateParallelBuffer(CommonModel::GetBufferManager(), creation_context,
                                                model_creation_config, creation_context.runtime_config.inter_data_type);
  }

  // Pre-allocate the shared Dsv41AttnBuffer (kv_compressed_output, topk_indices).
  STATUS_CHECK_RETURN(Dsv41Mqa::CreateBuffers(CommonModel::GetBufferManager(), model_creation_config.attn_config,
                                              creation_context.runtime_config, dsv41_attn_buffer_));

  // Model-wide PCP communicator, constructed and Reserve()'d exactly once here (per-layer
  // instances would re-allocate the CP scratch per layer) -- mirrors DeepSeekV4Model::CreateLayers'
  // identical block, including the sizing formulas' comments (see that code).
  {
    const int model_cp_size = model_creation_config.attn_config.layer_info.cp_size;
    if (model_cp_size > 1) {
      cp_communicator_ = std::make_shared<CpCommunicator>(creation_context.runtime_config, creation_context.context);
      const size_t cp_hidden_units = model_creation_config.attn_config.layer_info.base_cfg->hidden_units;
      const size_t cp_head_dim = model_creation_config.attn_config.layer_info.base_cfg->size_per_head;
      const size_t cp_q_lora_rank = model_creation_config.attn_config.layer_info.base_cfg->dsv4_attn->q_lora_rank;
      const size_t cp_max_step_token_num = creation_context.runtime_config.max_step_token_num;
      const size_t cp_max_batch_size = static_cast<size_t>(creation_context.runtime_config.max_batch_size);
      const size_t cp_per_rank_max_tokens =
          DivRoundUp<size_t>(cp_max_step_token_num, static_cast<size_t>(model_cp_size)) + 2 * cp_max_batch_size;
      size_t cp_max_feature_dim = std::max({cp_q_lora_rank, cp_head_dim, cp_hidden_units});
      // Two TYPE_INT32 tables ride the CP gather: the indexer's top-k indices (published into the global
      // packed layout at the late-layer tail boundary) and the hierarchical candidate blocks. Reserve()
      // sizes its scratch in inter_data_type_ elements while the gather moves the caller's own element
      // width, so an INT32 row of `width` entries needs width * sizeof(int32_t) / sizeof(inter_data_type)
      // elements of capacity. Cover the wider table on every backend: both ends publish INT32 rows.
      const size_t index_topk = creation_context.base_cfg->dsa->index_topk;
      const size_t candidate_topk_blocks =
          creation_context.base_cfg->dsv41_attn != nullptr
              ? static_cast<size_t>(creation_context.base_cfg->dsv41_attn->candidate_topk_blocks)
              : 0;
      const size_t int32_row_width = std::max(index_topk, candidate_topk_blocks);
      const size_t inter_element_bytes =
          std::max<size_t>(GetTypeSize(creation_context.runtime_config.inter_data_type), 1);
      cp_max_feature_dim =
          std::max(cp_max_feature_dim, DivRoundUp(int32_row_width * sizeof(int32_t), inter_element_bytes));
      cp_communicator_->Reserve(model_cp_size, cp_per_rank_max_tokens, cp_max_feature_dim);
    }
  }

#ifdef ENABLE_KUNLUN
  // Keep very small token batches on TP to avoid SP collective overhead.
  constexpr size_t kSpMinTokens = 32;
  sp_communicator_ = std::make_unique<SpCommunicator>(creation_context.runtime_config, *creation_context.base_cfg->mhc,
                                                      creation_context.context, kSpMinTokens,
                                                      /*require_shift_mhc=*/true, /*allow_pcp=*/true);
  STATUS_CHECK_RETURN(
      sp_communicator_->Reserve(max_token_num, creation_context.base_cfg->mhc->hc_mult * hidden_units, hidden_units));
#endif

  initial_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);

  for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
    const bool is_moe = layer_idx >= first_k_dense_replace_;
    layers_[layer_idx] =
        std::make_shared<DeepSeekV41DecoderLayer>(layer_idx, is_moe, creation_context, model_creation_config,
                                                  mhc_buffers_, dsv41_attn_buffer_, moe_buffer_, shared_expert_buffer_,
#ifdef ENABLE_KUNLUN
                                                  cp_communicator_, sp_communicator_.get());
#else
                                                  cp_communicator_);
#endif
  }

  if (context_->global->IsSamplingNode()) {
    nextn_final_shift_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);
  }

  // Late layers share source KV/index K, but their index-source layers still compute query top-k.
  late_layer_start_ = static_cast<int>(v41_config_->dsv41_attn ? v41_config_->dsv41_attn->LateLayerStart() : 0);
  if (creation_context.runtime_config.enable_decoder_swa_bounded_replay) {
    KLLM_CHECK_WITH_INFO(late_layer_start_ > 0 && late_layer_start_ <= pipeline_config_.upper_layer_idx,
                         "decoder SWA bounded replay requires a KV source followed by local late layers");
    const auto& ratios = v41_config_->dsv4_attn->compress_ratios;
    KLLM_CHECK_WITH_INFO(
        ratios.at(late_layer_start_ - 1) == 1 && v41_config_->dsv41_attn->IsIndexSourceLayer(late_layer_start_ - 1),
        "decoder SWA bounded replay requires the last KV source to publish C1 top-k");
    if (v41_config_->dsv41_attn->IsHierarchicalIndexerEnabled()) {
      KLLM_CHECK_WITH_INFO(v41_config_->dsv41_attn->candidate_source_layer_id < late_layer_start_,
                           "Candidate-source results must be available before the decoder tail boundary");
    }
    for (int layer = late_layer_start_; layer <= pipeline_config_.upper_layer_idx; ++layer) {
      KLLM_CHECK_WITH_INFO(ratios.at(layer) <= 1 && !v41_config_->dsv41_attn->IsKvSourceLayer(layer),
                           "Late layers must use SWA/shared C1 and must not own compressed KV");
      KLLM_CHECK_WITH_INFO(std::find(v41_config_->engram_config.engram_layer_ids.begin(),
                                     v41_config_->engram_config.engram_layer_ids.end(),
                                     layer) == v41_config_->engram_config.engram_layer_ids.end(),
                           "decoder SWA bounded replay does not support Engram layers after the KV source boundary");
    }
#ifdef ENABLE_CUDA
    const size_t tail_tokens = max_token_num;
    const size_t capture_layers =
        base_model_config_->dspark ? base_model_config_->dspark->dspark_target_layer_ids.size() : 0;
    // Each row move consumes its scratch before the next one reuses it.
    const size_t hidden_bytes = V41TailWorkspaceBytes(base_model_config_->hidden_units, GetTypeSize(weight_type));
    const size_t row_bytes = std::max({V41TailWorkspaceBytes(hidden_bytes, base_model_config_->mhc->hc_mult),
                                       V41TailWorkspaceBytes(hidden_bytes, capture_layers),
                                       V41TailWorkspaceBytes(base_model_config_->mhc->hc_mult, sizeof(float))});
    const size_t workspace_bytes = V41TailWorkspaceBytes(tail_tokens, row_bytes);
    const bool shared_workspace = CanShareV41TailWorkspace(creation_context.runtime_config, pipeline_config_);
    std::shared_ptr<Tensor> workspace;
    if (shared_workspace) {
      // Retain the Tensor object: later layer creation may replace its device backing.
      workspace = creation_context.workspace_mgr->GetWorkspace(workspace_bytes);
    } else {
      workspace =
          std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{workspace_bytes});
    }
    tail_row_workspace_.Init(tail_tokens, row_bytes, std::move(workspace));
    KLLM_LOG_INFO << "V4.1 tail row workspace: logical_bytes=" << workspace_bytes << " shared=" << shared_workspace;
#else
    const size_t hc_mult = base_model_config_->mhc->hc_mult;
    const size_t tail_tokens = DeepSeekV41TailAttentionMetadata::TokenCapacity(creation_context.runtime_config);
    const size_t residual_bytes = tail_tokens * hidden_units * hc_mult * GetTypeSize(weight_type);
    const size_t pre_bytes = tail_tokens * hc_mult * sizeof(float);
    tail_buffers_.residual = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {residual_bytes});
    tail_buffers_.pre = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {pre_bytes});
#endif
    tail_row_gather_ = std::make_unique<GatherFirstDimLayer>();
    STATUS_CHECK_RETURN(
        tail_row_gather_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank));
  }
  KLLM_LOG_INFO << "deepseek_v41: late_layer_start=" << late_layer_start_
                << " bounded_replay=" << creation_context.runtime_config.enable_decoder_swa_bounded_replay;

  // Engram (n-gram hash memory) on the layers listed in `engram_layer_ids`.
  if (EngramActive()) {
    STATUS_CHECK_RETURN(CreateEngram(creation_context, *v41_config_));
  }

  if (pipeline_config_.lower_nextn_layer_idx >=
      static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer)) {
    // DSpark is enabled by a non-zero block size; match the runtime clearing of
    // dspark_block_size (which does not reset the dspark pointer) when mtp_step_num==0.
    const bool enable_dspark = base_model_config_->dspark != nullptr &&
                               base_model_config_->dspark->dspark_block_size > 0 &&
                               creation_context.runtime_config.mtp_step_num > 0;

    // TODO(winminkong): only the DSpark draft head is ported. The classic MTP layer
    // (e_proj / h_proj / enorm / hnorm, i.e. DeepSeekV4MtpLayer) has no weights in the V4.1
    // checkpoint, so when DSpark is off (mtp_step_num == 0 clears dspark_block_size at
    // config time) there is nothing to build — deliberately no fallback path.
    if (!enable_dspark) {
      KLLM_LOG_INFO << "deepseek_v41: DSpark draft head is disabled (dspark_block_size="
                    << (base_model_config_->dspark ? base_model_config_->dspark->dspark_block_size : 0)
                    << ", mtp_step_num=" << creation_context.runtime_config.mtp_step_num
                    << "); no speculative layer is created";
      return Status();
    }

    const size_t num_target = base_model_config_->dspark->dspark_target_layer_ids.size();
    dspark_hidden_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, base_model_config_->weight_data_type,
                                   {creation_context.runtime_config.max_step_token_num * hidden_units * num_target});

    for (int layer_idx = pipeline_config_.lower_nextn_layer_idx; layer_idx <= pipeline_config_.upper_nextn_layer_idx;
         ++layer_idx) {
      const bool is_moe = layer_idx >= first_k_dense_replace_;
      layers_[layer_idx] = std::make_shared<DeepSeekV41DecoderLayer>(
          layer_idx, is_moe, creation_context, model_creation_config, mhc_buffers_, dsv41_attn_buffer_, moe_buffer_,
          shared_expert_buffer_,
#ifdef ENABLE_KUNLUN
          cp_communicator_, sp_communicator_.get());
#else
          cp_communicator_);
#endif
      dspark_layers_[layer_idx] = std::make_shared<DeepSeekV41DSparkLayer>(
          layer_idx, creation_context, model_creation_config, layers_[layer_idx], /*is_embed_layer=*/
          layer_idx == pipeline_config_.lower_nextn_layer_idx,                    /*is_head_layer=*/
          layer_idx == pipeline_config_.upper_nextn_layer_idx, &dspark_hidden_tensor_);
    }
    nextn_layer_idx_ = pipeline_config_.lower_nextn_layer_idx;

    if (context_->global->IsSamplingNode()) {
      // Draft head weights: the last stage owns `norm.weight` (mapped to the internal
      // `shared_head.norm` name) plus markov_head / confidence_head.
      const std::string layer_prefix = fmt::format("model.layers.{}", pipeline_config_.upper_nextn_layer_idx);
      nextn_shared_head_norm_ = std::make_unique<Layernorm>(
          layer_prefix + ".shared_head.norm.weight",
          model_creation_config.attn_config.layer_info.base_cfg->layernorm_eps, creation_context);

      dspark_markov_head_ = std::make_unique<DSparkMarkovHead>(
          layer_prefix + ".markov_head.markov_w1.weight", layer_prefix + ".markov_head.markov_w2.weight",
          layer_prefix + ".confidence_head.proj.weight", creation_context,
          model_creation_config.attn_config.layer_info.quant_backend);

      dspark_step_token_ids_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT32,
                                      {static_cast<size_t>(creation_context.runtime_config.max_batch_size)});
      dspark_step_token_ids_host_.resize(creation_context.runtime_config.max_batch_size);
      dspark_block_size_ = base_model_config_->dspark->dspark_block_size;

      if (creation_context.runtime_config.enable_adaptive_mtp) {
        const size_t max_batch_size = static_cast<size_t>(creation_context.runtime_config.max_batch_size);
        next_step_hidden_tensors_ = {Tensor(LOCATION_DEVICE, TYPE_BF16,
                                            {max_batch_size * dspark_block_size_, base_model_config_->hidden_units})};
        dspark_confidence_tensor_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {max_batch_size, dspark_block_size_});
        dspark_confidence_host_ = Tensor(LOCATION_HOST, TYPE_FP32, dspark_confidence_tensor_.shape);
      }

      dspark_layer_ = std::make_unique<DSparkLayer>();
      dspark_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
    }

    // DraftModel for MTP/DSpark speculative decoding (non-owning refs, layers stay owned by
    // the model).
    draft_model_ = std::make_unique<DeepSeekV41MtpDraftModel>(
        &dspark_layers_, nextn_shared_head_norm_.get(), nextn_final_shift_mhc_.get(),
        pipeline_config_.lower_nextn_layer_idx, pipeline_config_.upper_nextn_layer_idx);
  }

  return Status();
}

#ifdef ENABLE_CUDA
Status DeepSeekV41Model::GatherTailRowsInPlace(Tensor& tensor, const DeepSeekV41TailAttentionMetadata& tail,
                                               Stream& stream) {
  const Tensor& indices = tail.trunk_tail_tokens != 0 ? tail.trunk_token_indices : tail.token_indices;
  const size_t compact_tokens = indices.shape[0];
  const auto usage = tail_row_workspace_.ValidateGather(tensor, tail.full_tokens, compact_tokens);
  const Tensor& workspace = tail_row_workspace_.GetTensor();
  StreamWaitEvent(stream, tail.ready_event);
  CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::GatherFirstDim(tensor.GetPtr<void>(), indices.GetPtr<int>(),
                                                            compact_tokens, usage.row_bytes, workspace.GetPtr<void>(),
                                                            stream.Get()));
  MemcpyAsync(tensor.GetPtr<void>(), workspace.GetPtr<void>(), usage.compact_bytes, MEMCPY_DEVICE_TO_DEVICE, stream);
  tensor.shape[0] = compact_tokens;
  return Status();
}
#endif

namespace {

template <typename TailBuffers, typename Visitor>
auto ForEachLateLayerTailBuffer(Tensor& residual, TensorBuffer* h_pre_buffer, TailBuffers& buffers, Visitor&& visit) {
  CREATE_BUFFER_SCOPE(pre, h_pre_buffer);
  const std::pair<Tensor&, Tensor&> pairs[] = {{residual, buffers.residual}, {pre[0], buffers.pre}};
  constexpr bool returns_status = std::is_same_v<decltype(visit(residual, buffers.residual)), Status>;
  for (auto& [active, buffer] : pairs) {
    if constexpr (returns_status) {
      STATUS_CHECK_RETURN(visit(active, buffer));
    } else {
      visit(active, buffer);
    }
  }
  if constexpr (returns_status) {
    return Status();
  }
}

}  // namespace

Status DeepSeekV41Model::EnterLateLayerTail(ForwardingContext& forwarding_context, std::vector<Tensor>& residual_buffer,
                                            size_t dspark_slots) {
  auto& input = *forwarding_context.GetModelInput();
  auto& full_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(*input.shared_attention_meta);
  auto& tail = *full_shared.late_layer_tail;
  KLLM_CHECK_WITH_INFO(tail.prepared && !input.IsLateLayerTailActive(),
                       "Tail metadata must be prepared before switching");
  KLLM_CHECK_WITH_INFO(tail.layout.total_tail_tokens == 0 || full_shared.published_topk_ratio == 1,
                       "decoder SWA bounded replay requires a current C1 source top-k result; do not skip its indexer");
  KLLM_CHECK_WITH_INFO(dspark_slots == 0, "DSpark target layers must be captured after the late-layer tail switch");
  Stream& stream = context_->device->GetPrimaryComputeStream();
  StreamWaitEvent(stream, tail.ready_event);
#ifdef ENABLE_CUDA
  // Validate both borrows before compacting either live buffer in the shared workspace.
  const size_t compact_tokens = tail.trunk_tail_tokens != 0 ? tail.trunk_tail_tokens : tail.token_indices.shape[0];
  tail_row_workspace_.ValidateGather(residual_buffer[0], tail.full_tokens, compact_tokens);
  {
    CREATE_BUFFER_SCOPE(pre, mhc_buffers_.h_pre_buffer);
    tail_row_workspace_.ValidateGather(pre[0], tail.full_tokens, compact_tokens);
  }
#endif
#ifndef ENABLE_CUDA
  const Tensor& trunk_indices = tail.trunk_tail_tokens != 0 ? tail.trunk_token_indices : tail.token_indices;
#endif
  STATUS_CHECK_RETURN(ForEachLateLayerTailBuffer(residual_buffer[0], mhc_buffers_.h_pre_buffer, tail_buffers_,
                                                 [&](Tensor& active, Tensor& buffer) {
#ifdef ENABLE_CUDA
                                                   STATUS_CHECK_RETURN(GatherTailRowsInPlace(active, tail, stream));
                                                   buffer = active;
#else
        KLLM_CHECK_WITH_INFO(active.shape.size() == 2 && active.shape[0] == tail.full_tokens,
                             "Tail gather requires the full packed row layout");
        const size_t row_bytes = active.shape[1] * GetTypeSize(active.dtype);
        KLLM_CHECK_WITH_INFO(trunk_indices.shape[0] * row_bytes <= buffer.GetTotalBytes(),
                             "Tail state buffer capacity exceeded");
        Tensor compact = buffer;
        STATUS_CHECK_RETURN(tail_row_gather_->Forward(&active, &trunk_indices, &compact));
        active = compact;
#endif
                                                   return Status();
                                                 }));
  input.input_ids = tail.input_ids;
  if (tail.trunk_tail_tokens != 0) input.attn_dp_group_offsets_ = tail.trunk_group_offsets;
  if (tail.layout.total_tail_tokens != 0) {
    KLLM_CHECK_WITH_INFO(
        full_shared.published_topk_ratio == 1,
        "decoder SWA bounded replay requires a current C1 source top-k result; do not skip its indexer");
    CREATE_BUFFER_SCOPE(topk, dsv41_attn_buffer_.topk_indices_buffer);
    // Take an explicit view at the tail's own row count: under PCP the shared top-k buffer is sized for
    // max(max_token_num, cp_full_tokens) and the CP indexer path restamps its shape, so the buffer's
    // current shape[0] is not the publish row space. tail.local_full_tokens is.
    Tensor full_topk = topk[0].GetView({tail.local_full_tokens, topk[0].shape[1]}, 0);
    STATUS_CHECK_RETURN(tail.GatherSourceRows(full_topk, full_shared, *tail_row_gather_));
    input.SetLateLayerTailView(tail.input_ids, tail.layout.total_tail_tokens, tail.total_prefix_tokens,
                               tail.flash.get(), tail.shared.get(), &tail.tail_topk_indices);
  }
  KLLM_LOG_DEBUG << "V4.1 enter late tail: " << tail.full_tokens << " -> " << tail.token_indices.shape[0];
  return Status();
}

#ifdef ENABLE_KUNLUN
// Enter SP by copying this rank's contiguous token shard into the local residual buffer.
Status DeepSeekV41Model::BeginSequenceParallel(Tensor& full, ForwardingContext& ctx, bool seed_pre) {
  auto& sp = *sp_communicator_;
  if (!sp.Active(full.shape[0], ctx.IsGraphCapturing())) return Status();
  const size_t hc_mult = base_model_config_->mhc->hc_mult;
  Tensor local = sp.InputBuffer();
  STATUS_CHECK_RETURN(sp.ScatterToLocal(full, local));
  // Carry over the previous sublayer's pre coefficients; the first sublayer uses identity coefficients.
  if (seed_pre && sp.ValidRows()) {
    CREATE_BUFFER_SCOPE(pre, mhc_buffers_.h_pre_buffer);
    pre[0].shape = {sp.Rows(), hc_mult};
    Tensor full_pre = pre[0];
    Tensor local_pre = pre[0].GetView({sp.ShardRows(), hc_mult});
    STATUS_CHECK_RETURN(sp.ScatterToLocal(full_pre, local_pre));
  }
  return Status();
}

// Gather the residual (or folded hidden) and matching mHC pre coefficients in full token order, then leave SP.
Status DeepSeekV41Model::MaterializeSequenceParallel(Tensor& full, bool folded) {
  auto& sp = *sp_communicator_;
  if (!sp.IsActive()) return Status();
  const size_t hc_mult = base_model_config_->mhc->hc_mult;
  STATUS_CHECK_RETURN(sp.AllGather(folded ? sp.OutputBuffer() : sp.InputBuffer(), full));
  CREATE_BUFFER_SCOPE(pre, mhc_buffers_.h_pre_buffer);
  Tensor local_pre = pre[0].GetView({sp.ShardRows(), hc_mult});
  Tensor full_pre = pre[0].GetView({sp.Rows(), hc_mult});
  STATUS_CHECK_RETURN(sp.AllGather(local_pre, full_pre));
  // GetView keeps a separate shape; update the shared buffer's row count to match the full residual.
  pre[0].shape = full_pre.shape;
  sp.End();
  return Status();
}

Status DeepSeekV41Model::FoldSequenceParallelForHead(Tensor& full, Layernorm* norm) {
  auto& sp = *sp_communicator_;
  if (!sp.IsActive()) return Status();
  const size_t hidden_units = base_model_config_->hidden_units;
  std::vector<Tensor> local_residual{sp.InputBuffer().GetView({sp.ValidRows(), full.shape[1]})};
  std::vector<Tensor> local_hidden{sp.OutputBuffer().GetView({sp.ValidRows(), hidden_units})};
  if (sp.ValidRows()) {
    STATUS_CHECK_RETURN(nextn_final_shift_mhc_->FinalShiftForward(local_residual, local_hidden));
    if (norm) STATUS_CHECK_RETURN(norm->Forward(local_hidden[0], local_hidden[0]));
  }
  full.shape = {sp.Rows(), hidden_units};
  return MaterializeSequenceParallel(full, /*folded=*/true);
}
#endif

Status DeepSeekV41Model::ForwardDecoderLayers(ForwardingContext& forwarding_context,
                                              std::vector<Tensor>& residual_buffer, bool is_multi_token_forward,
                                              size_t& dspark_slot_out) {
  const bool use_dspark = base_model_config_->dspark != nullptr && dspark_layer_ != nullptr;
  const size_t num_target_layers = use_dspark ? base_model_config_->dspark->dspark_target_layer_ids.size() : 0;
  auto& input = *forwarding_context.GetModelInput();
  auto* tail = static_cast<DeepSeekV41SharedAttentionMeta&>(*input.shared_attention_meta).late_layer_tail.get();
  const int tail_boundary_layer = tail && tail->prepared ? late_layer_start_ - 1 : -1;
  const size_t hidden_bytes = base_model_config_->hidden_units * GetTypeSize(residual_buffer[0].dtype);
  const size_t dst_pitch = num_target_layers * hidden_bytes;
  size_t dspark_slot = 0;
  bool apply_prev_post = false;
#ifdef ENABLE_KUNLUN
  SpCommunicator::StepScope sp_scope(sp_communicator_.get());
  // The tail boundary and DSpark capture need a materialized residual; Engram gates local rows.
  const auto requires_full_residual = [&](int layer_idx) {
    return layer_idx == tail_boundary_layer ||
           (use_dspark && base_model_config_->dspark->dspark_target_layer_ids.count(layer_idx) > 0);
  };
#endif
  // Scan once for the whole layer loop. Tail/DP/SP views only remove rows from this batch,
  // so a batch without image tokens also needs no VL mask in those views.
  // Capture retains masking so the same graph can replay a later image batch.
  // A host/device row-count mismatch also retains masking for unknown layouts.
  const bool needs_image_mask =
      v41_config_->vision_enabled &&
      (forwarding_context.IsGraphCapturing() || input.input_ids_cpu.size() != input.input_ids.shape[0] ||
       std::find(input.input_ids_cpu.begin(), input.input_ids_cpu.end(), v41_config_->image_token_id) !=
           input.input_ids_cpu.end());
  const bool skip_vl_correction_bias = v41_config_->vision_enabled && !needs_image_mask;

  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
#ifdef ENABLE_KUNLUN
    if (requires_full_residual(layer_idx)) {
      KLLM_CHECK_WITH_INFO(!apply_prev_post, "Full residual reader requires completed FFN post");
      STATUS_CHECK_RETURN(MaterializeSequenceParallel(residual_buffer[0]));
    }
#endif
    // Engram first: it adds this layer's gathered n-gram bias to the residual stream before
    // anything reads that residual. The gather itself was kicked off by SubmitStep at the top
    // of LayerForward.
    if (engram_module_.HasLayer(layer_idx)) {
      const Tensor* input_ids = needs_image_mask ? &input.input_ids : nullptr;
#ifdef ENABLE_KUNLUN
      KLLM_CHECK_WITH_INFO(!apply_prev_post, "Engram requires completed FFN post");
      auto& sp = *sp_communicator_;
      if (sp.IsActive()) {
        std::vector<Tensor> local_residual{sp.InputBuffer().GetView({sp.ValidRows(), residual_buffer[0].shape[1]})};
        STATUS_CHECK_RETURN(engram_module_.ApplyLayer(layer_idx, local_residual, forwarding_context, input_ids,
                                                      v41_config_->image_token_id, std::min(sp.RowOffset(), sp.Rows()),
                                                      &sp));
      } else {
#endif
        STATUS_CHECK_RETURN(engram_module_.ApplyLayer(layer_idx, residual_buffer, forwarding_context, input_ids,
                                                      v41_config_->image_token_id));
#ifdef ENABLE_KUNLUN
      }
#endif
    }

    // Then capture the hidden states of the DSpark target layers, reduce-mean over the hc axis
    // on the fly.
    if (use_dspark && base_model_config_->dspark->dspark_target_layer_ids.count(layer_idx) > 0) {
      STATUS_CHECK_RETURN(dspark_layer_->ForwardCaptureMeanReduce(
          dspark_hidden_tensor_.template GetPtr<uint8_t>() + dspark_slot * hidden_bytes,
          residual_buffer[0].template GetPtr<void>(), residual_buffer[0].shape[0], base_model_config_->mhc->hc_mult,
          base_model_config_->hidden_units, dst_pitch));
      ++dspark_slot;
    }

    std::function<Status()> before_ffn;
    if (layer_idx == tail_boundary_layer) {
      before_ffn = [&] { return EnterLateLayerTail(forwarding_context, residual_buffer, dspark_slot); };
    }
    bool defer_post = false;
#ifdef ENABLE_KUNLUN
    const int next_layer = layer_idx + 1;
    // Engram also reads completed residuals, but can keep them in local SP storage.
    defer_post = !before_ffn && next_layer <= forwarding_context.GetPipelineConfig().upper_layer_idx &&
                 !requires_full_residual(next_layer) && !engram_module_.HasLayer(next_layer);
    // Materialize the source layer for the row switch; subsequent layers may re-enter SP over the tail.
    if (!before_ffn) {
      STATUS_CHECK_RETURN(BeginSequenceParallel(residual_buffer[0], forwarding_context, /*seed_pre=*/layer_idx != 0));
    }
#endif
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context,
                                                    apply_prev_post, defer_post, before_ffn, skip_vl_correction_bias));
    apply_prev_post = defer_post;
  }

#ifdef ENABLE_KUNLUN
  auto& sp = *sp_communicator_;
  if (sp.IsActive() && context_->global->IsSamplingNode() && !runtime_config_.is_profile_mode &&
      !forwarding_context.GetForwardingBuffers()->HasExternalNextStepHiddenBuffer() && !input.has_request_target &&
      (input.logits_idx_uint64_tensor.GetElementNumber() != 0 || !input.prompt_score_logits_idx_list.empty())) {
    // Fold and norm local HC streams before gathering; the head receives all normed token rows.
    STATUS_CHECK_RETURN(FoldSequenceParallelForHead(residual_buffer[0], lm_head_prenorm_.get()));
  } else {
    STATUS_CHECK_RETURN(MaterializeSequenceParallel(residual_buffer[0]));
  }
#endif
  dspark_slot_out = dspark_slot;
  return Status();
}

Status DeepSeekV41Model::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  PROFILE_EVENT_SCOPE(DS_LayerForward_, "DS_LayerForward", forwarding_context.GetCurrentRank());
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;

  struct TailViewGuard {
    DeepSeekV41Model& model;
    Tensor& residual;
    ModelInput& input;
    const Tensor full_ids = input.input_ids;
    const size_t full_context_tokens = input.dp_context_tokens;
    const size_t full_prefix_tokens = input.dp_total_prefix_len;
    const std::vector<int> full_attn_dp_group_offsets = input.attn_dp_group_offsets_;
    LateLayerTailBuffers full_buffers;

    TailViewGuard(DeepSeekV41Model& model, Tensor& residual, ForwardingContext& context)
        : model(model), residual(residual), input(*context.GetModelInput()) {
      ForEachLateLayerTailBuffer(residual, model.mhc_buffers_.h_pre_buffer, full_buffers,
                                 [](const Tensor& active, Tensor& full) { full = active; });
      full_buffers.pre.shape = {full_buffers.residual.shape[0], model.base_model_config_->mhc->hc_mult};
    }

    ~TailViewGuard() {
      input.SetLateLayerTailView(full_ids, full_context_tokens, full_prefix_tokens, nullptr, nullptr, nullptr);
      input.attn_dp_group_offsets_ = full_attn_dp_group_offsets;
      // Keep the folded residual for the head; restore the full pre view and any unfolded residual.
      ForEachLateLayerTailBuffer(residual, model.mhc_buffers_.h_pre_buffer, full_buffers,
                                 [&](Tensor& active, const Tensor& full) {
                                   if (&active != &residual || active.shape[1] == full.shape[1]) active = full;
                                 });
    }
  };
  std::optional<TailViewGuard> view_guard;

  if (run_mode == RunMode::kMain) {
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    auto& input = *forwarding_context.GetModelInput();
    auto* tail = static_cast<DeepSeekV41SharedAttentionMeta&>(*input.shared_attention_meta).late_layer_tail.get();
    if (tail && tail->prepared) {
      KLLM_CHECK_WITH_INFO(!forwarding_context.GetForwardingBuffers()->HasExternalNextStepHiddenBuffer(),
                           "decoder SWA bounded replay cannot export full prompt hidden states");
      view_guard.emplace(*this, residual_buffer[0], forwarding_context);
    }

    // Stage-3 PCP: upload this step's full-sequence rotary positions once instead of once per CP
    // layer (V4.1 attention is sharded over 21 layers, each of which previously rebuilt the identical
    // host vector and re-issued the identical H2D). Only steps that actually enter the CP attention
    // block need it: a decode-only step has no prefill rows, and a captured graph never contains the
    // block (its rows and its H2D are re-established by the eager step that precedes each replay).
    if (ModelInput::PcpMixedStage3Enabled() && cp_communicator_ != nullptr && input.dp_context_tokens > 0 &&
        !input.IsLateLayerTailActive() && !forwarding_context.IsGraphCapturing()) {
      CREATE_BUFFER_SCOPE(cp_step_rotary_pos_tensors, dsv41_attn_buffer_.cp_full_rotary_pos_buffer);
      STATUS_CHECK_RETURN(input.PrepareCpFullRotaryPos(cp_step_rotary_pos_tensors[0]));
    } else {
      input.ClearCpFullRotaryPos();
    }

    // Engram SubmitStep: async hash + gather for every engram layer of this step. Only the
    // main path hashes: the DSpark stages have no engram layers.
    const bool engram_active = EngramActive() && engram_module_.IsInitialized();
    if (engram_active) {
      std::vector<EngramStepRequest> requests;
      if (forward_reqs_ != nullptr) {
        requests =
            BuildEngramRequests(*forward_reqs_, static_cast<int>(v41_config_->engram_config.engram_max_ngram_size),
                                v41_config_->vision_enabled ? v41_config_->image_token_id : -1, &engram_token_tags_);
      }
      STATUS_CHECK_RETURN(engram_module_.SubmitStep(requests, forwarding_context));
    }

    size_t dspark_slot = 0;
    // EndStep must run even when a decoder layer fails, otherwise the next request sees an
    // open Engram step and stale asynchronous buffers.
    Status engram_end_status;
    {
      struct EngramStepGuard {
        EngramModule* module;
        Status& status;
        ~EngramStepGuard() {
          if (module != nullptr) {
            status = module->EndStep();
          }
        }
      } engram_step_guard{engram_active ? &engram_module_ : nullptr, engram_end_status};

      const Status decoder_status =
          ForwardDecoderLayers(forwarding_context, residual_buffer, is_multi_token_forward, dspark_slot);
      if (!decoder_status.OK()) {
        return decoder_status;
      }
    }
    STATUS_CHECK_RETURN(engram_end_status);

    const bool use_dspark = base_model_config_->dspark != nullptr && dspark_layer_ != nullptr;
    const size_t num_target_layers = use_dspark ? base_model_config_->dspark->dspark_target_layer_ids.size() : 0;
    if (context_->global->IsSamplingNode() && num_target_layers > 0) {
      KLLM_CHECK_WITH_INFO(
          !view_guard || dspark_slot == num_target_layers,
          fmt::format("DSpark replay captured {} of {} target layers", dspark_slot, num_target_layers));
      const size_t token_num = residual_buffer[0].shape[0];
      dspark_hidden_tensor_.shape = {token_num, num_target_layers * base_model_config_->hidden_units};
      dspark_hidden_tensor_.dtype = residual_buffer[0].dtype;
      dspark_step_logits_ptr_ = nullptr;  // Reset DSpark step logits ptr

      for (int layer_idx = forwarding_context.GetPipelineConfig().lower_nextn_layer_idx;
           layer_idx <= forwarding_context.GetPipelineConfig().upper_nextn_layer_idx; ++layer_idx) {
        STATUS_CHECK_RETURN(dspark_layers_[layer_idx]->InjectKVForward(forwarding_context));
      }
    }
  } else if ((run_mode == RunMode::kNextN && draft_model_) ||
             (run_mode == RunMode::kDSpark && !dspark_layers_.empty())) {
    forwarding_context.SetIsForwardingLayers(false);  // Don't record ForwardingLayers event
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
#ifdef ENABLE_KUNLUN
    SpCommunicator::StepScope sp_scope(sp_communicator_.get());
    // Draft layers consume the predecessor's pre coefficients, including the
    // first DSpark stage. Keep shards through the stages, then restore for the head.
    STATUS_CHECK_RETURN(BeginSequenceParallel(residual_buffer[0], forwarding_context, /*seed_pre=*/true));
#endif
    if (run_mode == RunMode::kNextN) {
      STATUS_CHECK_RETURN(draft_model_->ForwardLayer(residual_buffer, forwarding_context));
    } else {
      for (int layer_idx = forwarding_context.GetPipelineConfig().lower_nextn_layer_idx;
           layer_idx <= forwarding_context.GetPipelineConfig().upper_nextn_layer_idx; ++layer_idx) {
        STATUS_CHECK_RETURN(dspark_layers_[layer_idx]->Forward(residual_buffer, forwarding_context));
      }
    }
#ifdef ENABLE_KUNLUN
    bool fold_for_head = run_mode == RunMode::kDSpark && sp_communicator_->IsActive() &&
                         context_->global->IsSamplingNode() && !runtime_config_.is_profile_mode;
    if (fold_for_head) {
      const auto hidden_save = GetHiddenStateSaveConfig(forwarding_context, run_mode);
      // Only a save before the head fold needs the original HC streams.
      fold_for_head = hidden_save.buffer == nullptr || hidden_save.stage != HiddenStateSaveStage::kBeforeHeadFold;
    }
    if (fold_for_head) {
      // Confidence uses the folded hidden before RMSNorm. Gather H-wide rows now and leave the draft norm to LmHead.
      STATUS_CHECK_RETURN(FoldSequenceParallelForHead(residual_buffer[0]));
    } else {
      STATUS_CHECK_RETURN(MaterializeSequenceParallel(residual_buffer[0]));
    }
#endif
  }

  if (forwarding_context.GetForwardingBuffers()->runtime_config.enable_full_shared_expert) {
    // EP 开启时，需要清除其他 DP 的脏数据
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    const size_t org_token_size = residual_buffer[0].shape[0];
    const size_t token_hidden_stat_bytes = residual_buffer[0].GetTotalBytes() / org_token_size;
    const size_t dp_group_id = forwarding_context.GetModelInput()->attn_dp_group_id_;
    const int dp_token_offset = forwarding_context.GetModelInput()->attn_dp_group_offsets_[dp_group_id];
    const size_t dp_token_size =
        forwarding_context.GetModelInput()->dp_context_tokens + forwarding_context.GetModelInput()->dp_decode_tokens;

    if (dp_token_offset > 0) {
      MemsetAsync(residual_buffer[0].GetPtr<void>(), 0, dp_token_offset * token_hidden_stat_bytes,
                  forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }

    if (dp_token_offset + dp_token_size < org_token_size) {
      MemsetAsync(residual_buffer[0].GetPtr<uint8_t>() + (dp_token_offset + dp_token_size) * token_hidden_stat_bytes, 0,
                  (org_token_size - dp_token_offset - dp_token_size) * token_hidden_stat_bytes,
                  forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }
  }
  return Status();
}

bool DeepSeekV41Model::FoldHiddenBeforeLmHead(std::vector<Tensor>& input_tensors,
                                              std::vector<Tensor>& workspace_tensors, const RunMode run_mode) {
#ifdef ENABLE_KUNLUN
  // SP main output is folded and normed; DSpark output is only folded, retaining its pre-norm confidence input.
  if (input_tensors[0].shape[1] == base_model_config_->hidden_units) return run_mode == RunMode::kMain;
#endif
  nextn_final_shift_mhc_->FinalShiftForward(input_tensors, input_tensors, &workspace_tensors[0]);
  return false;
}

Status DeepSeekV41Model::LmHead(ForwardingContext& forwarding_context, std::shared_ptr<BaseWeight>& base_weight,
                                std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  auto& input = *forwarding_context.GetModelInput();
  auto* tail = static_cast<DeepSeekV41SharedAttentionMeta&>(*input.shared_attention_meta).late_layer_tail.get();
  if (run_mode != RunMode::kMain || !tail || !tail->prepared) {
    return CommonModel::LmHead(forwarding_context, base_weight, forward_reqs, run_mode);
  }
  auto& residual = GetHiddenUnitBufferTensors(forwarding_context)[0];
  KLLM_CHECK_WITH_INFO(tail->logits_indices_host.size() == input.logits_idx_uint64_tensor.GetElementNumber(),
                       "Compact tail logits must preserve the original sampling row count");
  // Forward rebinds residual storage; only the persistent mHC pre view needs restoring.
  struct PreViewGuard {
    TensorBuffer* buffer;
    Tensor full_pre;

    explicit PreViewGuard(TensorBuffer* buffer) : buffer(buffer) {
      CREATE_BUFFER_SCOPE(pre, buffer);
      full_pre = pre[0];
    }

    ~PreViewGuard() {
      CREATE_BUFFER_SCOPE(pre, buffer);
      pre[0] = full_pre;
    }
  } guard{mhc_buffers_.h_pre_buffer};
  // Late layers write in place; rebuild the compact views over the same tail storage.
  ForEachLateLayerTailBuffer(residual, mhc_buffers_.h_pre_buffer, tail_buffers_,
                             [&](Tensor& active, const Tensor& buffer) {
                               const auto dtype = active.dtype;
                               const size_t width = active.shape[1];
                               active = buffer;
                               active.dtype = dtype;
                               active.shape = {tail->input_ids.shape[0], width};
                             });
  // The original full-row indices are no longer read after the decoder; reuse their storage for the head.
  if (!tail->logits_indices_host.empty()) {
    MemcpyAsync(input.logits_idx_uint64_tensor.GetPtr<void>(), tail->logits_indices_host.data(),
                input.logits_idx_uint64_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());
  }
  return CommonModel::LmHead(forwarding_context, base_weight, forward_reqs, run_mode);
}

Status DeepSeekV41Model::ForwardHead(std::vector<ForwardRequest>& forward_reqs, size_t step_index,
                                     const uint32_t* prev_step_tokens_dev) {
  std::lock_guard<std::mutex> forward_lock(forward_mutex_);
  PROFILE_EVENT_SCOPE(DSparkMarkovApply, "DSparkMarkovApply", forwarding_context_->GetCurrentRank());

  // 1) Pull this step's per-req token from forwarding_tokens.
  const size_t batch_size = forward_reqs.size();
  const uint32_t* token_ids_dev = prev_step_tokens_dev;
  if (token_ids_dev == nullptr) {
    for (size_t r = 0; r < batch_size; ++r) {
      const auto& tokens = *forward_reqs[r].forwarding_tokens;
      dspark_step_token_ids_host_[r] = static_cast<uint32_t>(tokens[tokens.size() - dspark_block_size_ + step_index]);
    }
    dspark_step_token_ids_.shape = {batch_size};
    MemcpyAsync(dspark_step_token_ids_.GetPtr<void>(), dspark_step_token_ids_host_.data(),
                batch_size * sizeof(uint32_t), MEMCPY_HOST_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    token_ids_dev = dspark_step_token_ids_.GetPtr<uint32_t>();
  }

  // 2) Markov bias correction (embed → matmul → bf16 add + fp32 write).
  const Tensor& logits_tensor = forwarding_context_->GetModelOutput()->logits_tensor;
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context_->GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context_->GetForwardingBuffers()->hidden_buffer_1);
  const size_t vocab_size = hidden_buffer_tensors_0[0].shape[1];
  KLLM_CHECK_WITH_INFO(
      vocab_size == logits_tensor.shape[1] && (step_index + 1) * batch_size <= hidden_buffer_tensors_0[0].shape[0] &&
          (step_index + 1) * batch_size <= logits_tensor.shape[0],
      fmt::format(
          "DSpark ForwardHead buffer mismatch: hidden_buffer_0 [{} x {}] vs logits_tensor [{} x {}], step {} batch {} "
          "needs {} rows",
          hidden_buffer_tensors_0[0].shape[0], vocab_size, logits_tensor.shape[0], logits_tensor.shape[1], step_index,
          batch_size, (step_index + 1) * batch_size));
  const size_t offset = step_index * batch_size * vocab_size;
  Tensor logits_row = hidden_buffer_tensors_0[0].GetView({batch_size, vocab_size}, offset);
  Tensor corrected_row = logits_tensor.GetView({batch_size, vocab_size}, offset);
  const bool adaptive = runtime_config_.enable_adaptive_mtp;
  const size_t hidden_dim = base_model_config_->hidden_units;
  // One step writes a column of the [request, step] confidence matrix.
  STATUS_CHECK_RETURN(dspark_markov_head_->Forward(
      token_ids_dev, batch_size, logits_row, corrected_row, hidden_buffer_tensors_1[0],
      adaptive ? next_step_hidden_tensors_[0].GetView({batch_size, hidden_dim}, step_index * batch_size * hidden_dim)
               : Tensor(),
      adaptive ? dspark_confidence_tensor_.GetView({batch_size}, step_index) : Tensor(), dspark_block_size_));
  if (adaptive && step_index + 1 == dspark_block_size_) {
    dspark_confidence_host_.shape = {batch_size, dspark_block_size_};
    MemcpyAsync(dspark_confidence_host_.GetPtr<void>(), dspark_confidence_tensor_.GetPtr<void>(),
                dspark_confidence_host_.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetPrimaryComputeStream());
    // The final head-only sampling synchronizes this stream before scores are consumed.
  }

  // Publish this step's [B, V] row base.
  dspark_step_logits_ptr_ = corrected_row.GetPtr<float>();
  return Status();
}

/**************************************************************************
 * Engram
 **************************************************************************/

Status DeepSeekV41Model::CreateEngram(LayerCreationContext& creation_context, const DeepSeekV41Config& v41_config) {
  const auto& engram_config = v41_config.engram_config;

  std::string layer_list;
  for (size_t i = 0; i < engram_config.engram_layer_ids.size(); ++i) {
    layer_list += fmt::format("{}{}", engram_config.engram_layer_ids[i],
                              i + 1 == engram_config.engram_layer_ids.size() ? "" : ", ");
  }
  KLLM_LOG_INFO << "deepseek_v41: Engram layers [" << layer_list << "], n_hash_cols=" << engram_config.NumHashCols()
                << ", head_dim=" << engram_config.engram_head_dim;

  // TP > 1: the embedding table is row-sharded and each rank gathers only its
  // own shard. An all-reduce (inside ApplyLayer, after Dequant) reconstructs
  // the full embedding before the wkv projection.
  const int tp = static_cast<int>(creation_context.context->global->GetTensorParallelSize());
  if (tp > 1) {
    KLLM_LOG_INFO << fmt::format(
        "Engram module running under TP={}.  "
        "Embedding all-reduce is active; gate inputs are replicated so no scalar all-reduce is needed.",
        tp);
  }

  const auto& engram_layer_ids = engram_config.engram_layer_ids;

  // Mmap safetensors files that hold engram tables so LoadEngramLayerWeights can
  // create zero-copy Tensor views into them.  Scan all *.safetensors files under
  // the model directory — the FilterWeightNames pass already removed embed
  // weights from the normal loading path, and the header parsing here is cheap
  // (a single JSON parse per file).
  const std::string& model_dir = v41_config.path;
  if (!model_dir.empty()) {
    for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
      if (!entry.is_regular_file()) continue;
      const auto& path = entry.path();
      if (path.extension() != ".safetensors") continue;
      // Download tools leave hidden sidecar files like `.etag.<shard>.safetensors` (a ~40-byte
      // hash) next to each shard; they match the extension but are not checkpoint files.
      const auto filename = path.filename().native();
      if (!filename.empty() && filename.front() == '.') continue;

      auto m = std::make_unique<SafetensorMmap>(path.string());
      if (!m->IsValid()) {
        KLLM_LOG_WARNING << "Failed to mmap safetensors file: " << path;
        continue;
      }
      if (!m->ParseHeader()) {
        KLLM_LOG_WARNING << "Failed to parse safetensors header: " << path;
        continue;
      }

      // Only keep files that actually contain engram embed weights.  Each layer's
      // table (~98GB) lives in its own safetensors file; the model directory can
      // contain dozens of non-engram files that should not be mmap'd here.
      bool has_engram_tensor = false;
      for (int lid : engram_layer_ids) {
        const std::string ls = std::to_string(lid);
        if (m->HasTensor("model.layers." + ls + ".engram.embed.weight") ||
            m->HasTensor("layers." + ls + ".engram.embed.weight")) {
          has_engram_tensor = true;
          break;
        }
      }
      if (!has_engram_tensor) continue;

      engram_mmaps_.push_back(std::move(m));
    }
    KLLM_LOG_INFO << fmt::format("Mmap'd {} safetensors files for engram tables", engram_mmaps_.size());
  }

  auto module_config = BuildEngramConfig(creation_context);
  STATUS_CHECK_RETURN(engram_module_.Init(module_config, creation_context));

  const int lower = pipeline_config_.lower_layer_idx;
  const int upper = pipeline_config_.upper_layer_idx;
  for (int layer_idx : engram_layer_ids) {
    if (layer_idx < lower || layer_idx > upper) {
      continue;
    }
    EngramLayerWeights weights;
    STATUS_CHECK_RETURN(LoadEngramLayerWeights(layer_idx, creation_context, weights));
    STATUS_CHECK_RETURN(engram_module_.AddLayer(layer_idx, weights));
  }

  return Status();
}

EngramModuleConfig DeepSeekV41Model::BuildEngramConfig(LayerCreationContext& creation_context) {
  EngramModuleConfig config;
  config.embed_on_device = false;
  config.gather_thread_num = 4;
  config.max_token_num = creation_context.runtime_config.max_step_token_num;

  const auto& runtime = creation_context.runtime_config;
  const auto& parallel = runtime.parallel_basic_config;
  // attn_cp_size is not part of the audit: Engram runs on the residual trunk outside attention,
  // its input rows are this rank's complete step tokens, and its AllGather is a TP collective that
  // does not touch the shared LayerWorkspaceManager buffer. CP only adds comm-stream collectives
  // over its own cp_* buffers, so the single-primary-stream lifetime argument still holds.
  config.allow_rank_major_kv =
      creation_context.base_cfg->hidden_units == 5120 && creation_context.base_cfg->mhc != nullptr &&
      creation_context.base_cfg->mhc->hc_mult == 4 && runtime.inter_data_type == TYPE_BF16 &&
      parallel.tensor_parallel_size == 4 && parallel.attn_data_parallel_size == 1 &&
      creation_context.pipeline_config.world_size == 1 && runtime.max_pp_batch_num == 1 && !runtime.enable_cuda_graph &&
      runtime.moe_all_to_all_mode == MoeAllToAllMode::DISABLED && !runtime.enable_shared_expert_moe_dispatch_overlap &&
      !runtime.enable_shared_expert_moe_overlap;

  config.allow_kv_workspace_reuse = true;

  const auto& e = v41_config_->engram_config;

  auto& spec = config.meta_spec;
  spec.model_dir = v41_config_->path;
  spec.vocab_size = static_cast<int>(v41_config_->vocab_size);
  spec.max_ngram_size = static_cast<int>(e.engram_max_ngram_size);
  spec.engram_vocab_size = static_cast<int>(e.engram_vocab_size);
  spec.n_heads = static_cast<int>(e.engram_n_heads);
  spec.head_dim = static_cast<int>(e.engram_head_dim);
  spec.pad_token_id = static_cast<int>(e.engram_pad_token_id);
  spec.compressed_vocab_size = static_cast<int>(e.engram_compressed_vocab_size);
  spec.layer_ids = e.engram_layer_ids;
  spec.num_embeddings.assign(e.engram_num_embeddings.begin(), e.engram_num_embeddings.end());

  return config;
}

// 图像占位和 prefix cache 的 pad 都标成 dead token，n-gram 不吃内容哈希。
std::vector<EngramStepRequest> BuildEngramRequests(const std::vector<ForwardRequest>& forward_reqs, const int max_ngram,
                                                   const int32_t image_token_id,
                                                   std::vector<std::vector<int32_t>>* token_tags_storage) {
  // prefix cache 打开后 forwarding_tokens 里是 pad，不再等于 image_token_id。两者都是图像段。
  const auto is_image_placeholder = [image_token_id](int token_id) {
    return token_id == image_token_id || IsMmPrefixPadId(token_id);
  };
  std::vector<EngramStepRequest> requests;
  requests.reserve(forward_reqs.size());
  size_t storage_slots = 0;
  if (image_token_id >= 0 && token_tags_storage != nullptr) {
    for (const auto& req : forward_reqs) {
      if (req.forwarding_tokens && !req.forwarding_tokens->empty()) {
        storage_slots += req.GetSkipTokenNum() > 0 ? 2 : 1;
      }
    }
    token_tags_storage->clear();
    token_tags_storage->reserve(storage_slots);
  }

  for (const auto& req : forward_reqs) {
    if (!req.forwarding_tokens || req.forwarding_tokens->empty()) {
      continue;
    }

    const auto& tokens = *req.forwarding_tokens;
    const size_t total_tokens = tokens.size();
    // The cached/new split must be the one the rest of the forward uses, i.e.
    // GetSkipTokenNum() / GetInputIdsLength(). Under the flexible cache `prefix_cache_len`
    // is raised above `kv_cached_token_num` (see ForwardRequest::GetSkipTokenNum), so reading
    // the raw field would under-count the prefix and stage a different token count than the
    // model computes. EngramModule::ApplyLayer cross-checks the staged count against the
    // residual's row count, so such a mismatch fails the step loudly instead of biasing the
    // wrong positions.
    const size_t skip = std::min(req.GetSkipTokenNum(), total_tokens);

    EngramStepRequest r;

    // All cached: nothing new to hash.
    if (skip >= total_tokens) {
      continue;
    }

    const size_t history_cap = max_ngram > 0 ? static_cast<size_t>(max_ngram - 1) : 0;

    if (skip > 0) {
      // Decode or split-fuse chunk: the cached prefix is in forwarding_tokens.
      // Use its tail as history so n-grams bridge the prefix/new-token boundary.
      const size_t history_size = std::min(skip, history_cap);
      r.history = tokens.data() + skip - history_size;
      r.history_size = history_size;
      if (image_token_id >= 0 && token_tags_storage != nullptr) {
        token_tags_storage->emplace_back(history_size, 0);
        auto& history_tags = token_tags_storage->back();
        bool has_image_token = false;
        for (size_t i = 0; i < history_size; ++i) {
          if (is_image_placeholder(r.history[i])) {
            history_tags[i] = EngramHashMap::kDeadToken;
            has_image_token = true;
          }
        }
        if (has_image_token) {
          r.history_tags = history_tags.data();
        }
      }
      r.token_ids = tokens.data() + skip;
      r.token_num = total_tokens - skip;
    } else {
      // Prefill first step: no prefix, n-grams are self-contained within the batch.
      r.history = nullptr;
      r.history_size = 0;
      r.token_ids = tokens.data();
      r.token_num = total_tokens;
    }

    if (image_token_id >= 0 && token_tags_storage != nullptr) {
      token_tags_storage->emplace_back(r.token_num, 0);
      auto& tags = token_tags_storage->back();
      bool has_image_token = false;
      for (size_t i = 0; i < r.token_num; ++i) {
        if (is_image_placeholder(r.token_ids[i])) {
          tags[i] = EngramHashMap::kDeadToken;
          has_image_token = true;
        }
      }
      if (has_image_token) {
        r.token_tags = tags.data();
      }
    }
    requests.push_back(r);
  }

  return requests;
}

Status DeepSeekV41Model::LoadEngramLayerWeights(int layer_idx, LayerCreationContext& creation_context,
                                                EngramLayerWeights& weights) {
  weights = EngramLayerWeights();

  // 1. Load q_weight and k_weight from the normal weight registry (small tensors).
  std::string prefix = "model.layers." + std::to_string(layer_idx) + ".engram.";
  if (creation_context.base_weight) {
    weights.q_weight = creation_context.base_weight->GetModelWeights(prefix + "q_weight");
    weights.k_weight = creation_context.base_weight->GetModelWeights(prefix + "k_weight");
  }

  // 2. Load embed/embed_scale from mmap'd safetensors (~98GB per layer).
  //    These were filtered out of the normal weight-loading path by
  //    DeepSeekV41WeightLoader::FilterWeightNames, so we reach directly into the
  //    safetensors files that contain them.
  //
  //    Raw safetensors keys may use either the full model.layers.N.engram.embed.* form
  //    or the shorter layers.N.engram.embed.* form; probe both.
  const std::string layer_str = std::to_string(layer_idx);
  const std::vector<std::string> embed_name_candidates = {
      "model.layers." + layer_str + ".engram.embed.weight",
      "layers." + layer_str + ".engram.embed.weight",
  };
  const std::vector<std::string> scale_name_candidates = {
      "model.layers." + layer_str + ".engram.embed.scale",
      "model.layers." + layer_str + ".engram.embed_scale.weight",
      "layers." + layer_str + ".engram.embed.scale",
      "layers." + layer_str + ".engram.embed_scale.weight",
  };

  for (auto& mptr : engram_mmaps_) {
    if (!mptr || !mptr->IsValid()) continue;
    if (!weights.embed_weight.shape.empty() && !weights.embed_scale.shape.empty()) break;

    if (weights.embed_weight.shape.empty()) {
      for (const auto& name : embed_name_candidates) {
        if (mptr->HasTensor(name)) {
          weights.embed_weight = mptr->CreateTensorView(name);
          break;
        }
      }
    }

    if (weights.embed_scale.shape.empty()) {
      for (const auto& name : scale_name_candidates) {
        if (mptr->HasTensor(name)) {
          weights.embed_scale = mptr->CreateTensorView(name);
          break;
        }
      }
    }
  }

  // embed.weight is mandatory: without it the table has nothing to gather. embed.scale is only required for
  // fp8 tables; fp16 tables (the checkpoint format) carry no per-block scale. Fail before AddLayer so the error
  // is surfaced at startup rather than silently at runtime.
  if (weights.embed_weight.shape.empty()) {
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("Engram embed.weight not found via mmap for layer {}.  "
                              "The engram table (~98GB) lives in *.safetensors under the model directory "
                              "and is filtered out of the normal weight loader – "
                              "check that the safetensors files are present and mmap-able.",
                              layer_idx));
  }
  const bool embed_is_fp8 = weights.embed_weight.dtype == TYPE_FP8_E4M3;
  if (embed_is_fp8 && weights.embed_scale.shape.empty()) {
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("Engram embed.scale not found via mmap for layer {}.  "
                              "fp8 engram tables need their scale in the same safetensors file.",
                              layer_idx));
  }
  if (!embed_is_fp8 && weights.embed_weight.dtype != TYPE_FP16) {
    return Status(RetCode::RET_MODEL_INVALID,
                  fmt::format("Engram embed.weight for layer {} must be fp8 e4m3 or fp16, got dtype {}", layer_idx,
                              static_cast<int>(weights.embed_weight.dtype)));
  }

  KLLM_LOG_INFO << fmt::format("Loaded engram embed.weight for layer {} via mmap (shape=[{}, {}], dtype={})", layer_idx,
                               weights.embed_weight.shape[0], weights.embed_weight.shape[1],
                               embed_is_fp8 ? "fp8_e4m3" : "fp16");
  if (embed_is_fp8) {
    KLLM_LOG_INFO << fmt::format("Loaded engram embed.scale for layer {} via mmap (shape=[{}, {}])", layer_idx,
                                 weights.embed_scale.shape[0], weights.embed_scale.shape[1]);
  }

  return Status();
}

}  // namespace ksana_llm
