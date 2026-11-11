/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/deepseek_v4_model.h"

#include <algorithm>
#include <atomic>
#include <vector>

#include "device/device_utils.h"
#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/emb_lookup_layer.h"
#include "models/base/utils.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v4/deepseek_v4_dspark.h"
#include "models/deepseek_v4/deepseek_v4_mtp_draft_model.h"
#include "profiler/profile_event.h"
#include "runtime/profile_metrics.h"
#include "utils/memory_utils.h"
#include "utils/utils.h"

namespace ksana_llm {

DeepSeekV4DecoderLayer::DeepSeekV4DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext& creation_context,
                                               ModelCreationConfig& model_creation_config, MhcBuffers& mhc_buffers,
                                               Dsv4AttnBuffer& dsv4_attn_buffer, TensorBuffer* moe_buffer,
                                               TensorBuffer* shared_expert_buffer,
                                               std::shared_ptr<CpCommunicator> cp_communicator,
                                               std::shared_ptr<DcpCommunicator> dcp_communicator)
    : is_moe_(is_moe),
      dsv4_attn_buffer_(dsv4_attn_buffer),
      enable_full_shared_expert_(creation_context.runtime_config.enable_full_shared_expert),
      layer_idx_(layer_idx),
      rank_(creation_context.rank),
      num_hash_layers_(model_creation_config.attn_config.layer_info.base_cfg->num_hash_layers),
      enable_shared_expert_moe_dispatch_overlap_(
          creation_context.runtime_config.enable_shared_expert_moe_dispatch_overlap),
      enable_shared_expert_moe_overlap_(creation_context.runtime_config.enable_shared_expert_moe_overlap),
      mhc_buffers_(mhc_buffers),
      moe_buffer_(moe_buffer),
      shared_expert_buffer_(shared_expert_buffer) {
  MoeScaleNormMode moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;

  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  pre_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_attn", creation_context, mhc_buffers,
                                             layer_prefix + ".input_layernorm.weight");
  post_attention_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_ffn", creation_context, mhc_buffers,
                                              layer_prefix + ".post_attention_layernorm.weight");

  add_ = std::make_shared<Add>(creation_context);

  if (is_moe) {
    shared_expert_ = std::make_shared<SharedExpertLayer>(layer_idx, creation_context, model_creation_config,
                                                         ".mlp.shared_expert.{}.weight", shared_expert_buffer);
    expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                            model_creation_config.attn_config.layer_info.quant_backend);
    const bool is_hash_layer = layer_idx < static_cast<int>(num_hash_layers_);
    if (is_hash_layer) {
      // DSv4 hash layers feed a per-token-id expert lookup table (tid2eid)
      // into TopKSoftplusSqrtLayer via the existing "gate extra weight" slot.
      moe_ = std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                   layer_prefix + ".mlp.experts.down_proj.weight", layer_prefix + ".mlp.gate.tid2eid",
                                   creation_context, moe_scale_norm_mode);
    } else if (model_creation_config.attn_config.layer_info.moe->use_e_score_correction_bias) {
      moe_ = std::make_shared<MoE>(
          layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight", layer_prefix + ".mlp.experts.down_proj.weight",
          layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context, moe_scale_norm_mode);
    } else {
      moe_ =
          std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                layer_prefix + ".mlp.experts.down_proj.weight", creation_context, moe_scale_norm_mode);
    }

    const auto& a2a_mode = creation_context.runtime_config.moe_all_to_all_mode;
    using_deepep_runtime_ =
        (a2a_mode == MoeAllToAllMode::DEEPEP_NORMAL || a2a_mode == MoeAllToAllMode::DEEPEP_LOW_LATENCY);
    // 多机 EP 配置已保证 EP=TP，DeepEP combine 后 routed 输出完整。
    is_routed_output_tp_complete_ = using_deepep_runtime_;

    if (enable_shared_expert_moe_dispatch_overlap_ && using_deepep_runtime_) {
      // SBO interface lives on BaseMoeLayer, so no dynamic_cast is needed.
      moe_->GetMoeLayer()->AttachSharedExpertForOverlap(shared_expert_.get());
    }
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  }

  // Dsv4Mqa (KV compressor + c4_indexer) is a third, independent attention mechanism from both dense
  // MLA and DSA. DCP (write-sharding/DcpCommunicator/LSE output) has no wiring at all today -- without
  // this check, setting dcp_size>1 on a DeepSeek-V4 model would silently run past this layer and
  // produce wrong results instead of failing at startup (unlike DSA, which at least rejects it
  // explicitly -- see MultiHeadLatentAttention's constructor). PCP (AllGatherKv/cp_communicator_) is
  // wired below (mirroring DeepSeekV3DecoderLayer's constructor).
  const int dsv4_cp_size = model_creation_config.attn_config.layer_info.cp_size;
  const int dsv4_cp_rank = model_creation_config.attn_config.layer_info.cp_rank;
  const int dsv4_dcp_size = model_creation_config.attn_config.layer_info.dcp_size;
  const int dsv4_dcp_rank = model_creation_config.attn_config.layer_info.dcp_rank;
  // layer_info.tensor_para_size==1 (single card): attention weights are unsharded and O_PROJ is
  // already complete per rank, so the post-attention AllReduce must be skipped.
  skip_attn_allreduce_ = (model_creation_config.attn_config.layer_info.tensor_para_size == 1);
  // decode_grouping == 1: mirrors ModelInput's dp_grouping predicate (dcp_size<=1 && cp_size>1 &&
  // decode_grouping). Decode attention is then routed into tp/cp groups and needs the cp_comm merge
  // in Forward; off keeps it false so the merge is a no-op.
  dp_grouping_active_ = (model_creation_config.attn_config.layer_info.cp_size > 1 &&
                         model_creation_config.attn_config.layer_info.dcp_size <= 1 &&
                         creation_context.runtime_config.parallel_basic_config.decode_grouping == 1);
  // The decode merge's de-pad assumes exactly 2 routing groups (len_0 = attn_dp_group_offsets_[1]);
  // a larger attn_cp_size would need an N-segment gather that is not implemented.
  if (dp_grouping_active_) {
    KLLM_CHECK_WITH_INFO(model_creation_config.attn_config.layer_info.cp_size == 2,
                         "add-card decode grouping only supports attn_cp_size == 2 (2 routing groups)");
  }
  cp_size_ = dsv4_cp_size;
  cp_rank_ = dsv4_cp_rank;
  if (cp_size_ > 1) {
    // Model-wide instance, constructed and Reserve()'d once in DeepSeekV4Model::CreateLayers --
    // see DeepSeekV4Model::cp_communicator_'s doc comment for why this must not be a fresh
    // per-layer allocation.
    cp_communicator_ = cp_communicator;
    KLLM_LOG_INFO << fmt::format("DeepSeekV4DecoderLayer[{}]: PCP enabled, cp_size={}, cp_rank={}", layer_idx, cp_size_,
                                 cp_rank_);
  }
  dcp_size_ = dsv4_dcp_size;
  dcp_rank_ = dsv4_dcp_rank;
  if (dcp_size_ > 1) {
    // Model-wide instance; see the cp_communicator_ assignment above for the rationale.
    dcp_communicator_ = dcp_communicator;
    KLLM_LOG_INFO << fmt::format("DeepSeekV4DecoderLayer[{}]: DCP enabled, dcp_size={}, dcp_rank={}", layer_idx,
                                 dcp_size_, dcp_rank_);
  }

  mqa_ = std::make_shared<Dsv4Mqa>(layer_idx, /*is_neox*/ false, creation_context, model_creation_config,
                                   dsv4_attn_buffer);

  tp_comm_ = std::make_shared<TpCommunicator>();
}

Status DeepSeekV4DecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                       ForwardingContext& forwarding_context) {
  PROFILE_EVENT_SCOPE(decoder_layer_forward,
                      fmt::format("dsv4_decoder_layer{}_seq{}", layer_idx_, residual_buffer[0].shape[0]), rank_);
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  // ==================== ATTN block start ====================
  // ATTN mhc pre + fused RMSNorm
  pre_attention_mhc_->PreForwardWithNorm(residual_buffer, hidden_buffer_tensors_0);

  // PCP: the trunk (embedding/MLP/MoE, and hidden_buffer_tensors_0 here) carries the full sequence
  // on every rank -- only the attention module's own compute (through its post-attn AllReduce)
  // should be reduced to this cp_rank's local zigzag chunk. Only the PREFILL row range
  // [0, dp_context_tokens) is CP-sharded; decode rows never participate in CP and must coexist in
  // the same mqa_->Forward call -- see DeepSeekV3DecoderLayer::Forward's identical comment, which
  // this mirrors. Unlike that MLA case, DSv4's residual_buffer is never touched inside this block
  // (mqa_->Forward only reads/writes hidden_buffer_tensors_0/reduce_buffer_tensors; the residual add
  // happens afterward in PostForward, outside CP scope), so only hidden_buffer_tensors_0 needs the
  // scatter/gather dance.
  auto& model_input = forwarding_context.GetModelInput();
  const bool cp_active_this_step = cp_size_ > 1 && model_input->dp_context_tokens > 0;

  // ATTN core
  {
    PROFILE_EVENT_SCOPE(attn, "attn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
    if (cp_active_this_step) {
      auto& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
      CREATE_BUFFER_SCOPE(cp_hidden_stash, dsv4_attn_buffer_.cp_local_hidden_buffer);

      const Tensor full_hidden_view = hidden_buffer_tensors_0[0];
      const size_t hidden_units = full_hidden_view.shape[1];
      cp_hidden_stash[0].shape = full_hidden_view.shape;
      MemcpyAsync(cp_hidden_stash[0].GetPtr<void>(), full_hidden_view.GetPtr<void>(), full_hidden_view.GetTotalBytes(),
                  MEMCPY_DEVICE_TO_DEVICE, stream);

      const size_t full_dp_context_tokens = model_input->dp_context_tokens;
      const size_t dp_decode_tokens_now = model_input->dp_decode_tokens;
      const size_t local_dp_context_tokens = model_input->flash_meta->local_abs_positions.size();
      const size_t combined_tokens = local_dp_context_tokens + dp_decode_tokens_now;

      // Build the combined buffer: this rank's CP-local prefill-shard rows first, decode rows second
      // (matching the row-layout convention Dsv4Mqa::Forward already assumes).
      hidden_buffer_tensors_0[0].shape = {combined_tokens, hidden_units};

      Tensor hidden_prefill_src = cp_hidden_stash[0].GetView({full_dp_context_tokens, hidden_units}, 0);
      Tensor hidden_prefill_dst = hidden_buffer_tensors_0[0].GetView({local_dp_context_tokens, hidden_units}, 0);
      STATUS_CHECK_RETURN(cp_communicator_->ScatterToLocal(hidden_prefill_src, hidden_prefill_dst,
                                                           model_input->flash_meta->local_abs_positions_dev));

      if (dp_decode_tokens_now > 0) {
        // Decode rows need no CP transform -- relocate this rank's own group's decode rows from the
        // stash (whose decode range is full-batch, group-major) into the slot right after the
        // (now-shrunk) prefill-shard region. The group offset only exists under add-card decode
        // grouping (attn_dp_group_offsets_ holds per-group decode counts); other configs keep the
        // master layout with no group offset.
        size_t dp_group_offset = 0;
        if (dp_grouping_active_) {
          KLLM_CHECK_WITH_INFO(model_input->attn_dp_group_id_ < model_input->attn_dp_group_offsets_.size(),
                               fmt::format("attn dp group {} out of range (offsets size {})",
                                           model_input->attn_dp_group_id_,
                                           model_input->attn_dp_group_offsets_.size()));
          dp_group_offset = static_cast<size_t>(model_input->attn_dp_group_offsets_[model_input->attn_dp_group_id_]);
        }
        Tensor hidden_decode_src = cp_hidden_stash[0].GetView(
            {dp_decode_tokens_now, hidden_units}, (full_dp_context_tokens + dp_group_offset) * hidden_units);
        Tensor hidden_decode_dst = hidden_buffer_tensors_0[0].GetView({dp_decode_tokens_now, hidden_units},
                                                                      local_dp_context_tokens * hidden_units);
        MemcpyAsync(hidden_decode_dst.GetPtr<void>(), hidden_decode_src.GetPtr<void>(),
                    hidden_decode_src.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
      }

      Status attn_status;
      {
        // RAII: guarantee dp_context_tokens is restored to full_dp_context_tokens on every exit from
        // this scope -- normal fall-through, an early return later added between the two assignments,
        // or an exception unwinding through mqa_->Forward/tp_comm_->AllReduce. The previous plain
        // assignment-then-assignment pair relied on every path reaching the second assignment; skipping
        // it left dp_context_tokens stuck at this rank's own (possibly zero) zigzag-local count for
        // every later step, causing ranks to silently diverge on which NCCL collectives they still owed
        // their CP-group peers.
        struct DpContextTokensGuard {
          std::shared_ptr<ModelInput>& model_input;
          size_t full_value;
          ~DpContextTokensGuard() { model_input->dp_context_tokens = full_value; }
        } dp_context_tokens_guard{model_input, full_dp_context_tokens};

        model_input->dp_context_tokens = local_dp_context_tokens;
        attn_status = mqa_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context,
                                    cp_communicator_, dcp_communicator_,
                                    /*cp_collective_active=*/cp_active_this_step);
        if (attn_status.OK() && !skip_attn_allreduce_) {
          // DSv4's O_PROJ (wo_b_proj_) is sharded on the plain attn_tensor_parallel_size, same as MLA's
          // o_proj -- this AllReduce must therefore also be scoped to the CP ATTN_TP sub-group here; see
          // TpCommunicator::AllReduce's use_attn_tp_scope doc comment.
          attn_status = tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward,
                                            forwarding_context, /*use_attn_tp_scope=*/true);
        }
      }
      STATUS_CHECK_RETURN(attn_status);

      // hidden_buffer_tensors_0[0] (still the combined-size buffer) now holds: rows
      // [0, local_dp_context_tokens) = this rank's post-attn prefill-shard output (needs AllGatherKv
      // back to full_dp_context_tokens rows); rows [local_dp_context_tokens, combined_tokens) =
      // decode's already-correct post-attn output (needs relocating to its final offset,
      // full_dp_context_tokens). The decode rows must land in cp_full_attn_output_buffer's decode
      // range [full_dp_context_tokens, full_tokens) before the full_tokens-width copyback below --
      // add-card fills it via the two-group merge, non add-card via a plain park below.
      CREATE_BUFFER_SCOPE(cp_full_tensors, dsv4_attn_buffer_.cp_full_attn_output_buffer);
      const size_t full_tokens = full_hidden_view.shape[0];
      const size_t decode_full_tokens = full_tokens - full_dp_context_tokens;

      // Merge the two routing groups' decode rows first: the full_tokens-width copyback below
      // overwrites the whole combined buffer, so decode rows must already sit in the spare buffer's
      // decode range [full_dp_context_tokens, full_tokens) before that copy. The prefill gather only
      // writes [0, full_dp_context_tokens), never the decode range. This two-group merge only exists
      // under add-card decode grouping; other configs park their own decode rows instead.
      if (dp_grouping_active_ && decode_full_tokens > 0) {
        KLLM_CHECK_WITH_INFO(model_input->attn_dp_group_offsets_.size() == 2,
                             fmt::format("two-group decode merge assumes exactly 2 attn dp groups, got {}",
                                         model_input->attn_dp_group_offsets_.size()));
        // add-card: attn_dp_group_offsets_ holds DECODE-only counts (prefill runs global and is
        // excluded from dp_input_ids_lens), so offsets_[1] is exactly group 0's decode row count,
        // the de-pad boundary this two-group merge splits on.
        const size_t len_0 = static_cast<size_t>(model_input->attn_dp_group_offsets_[1]);
        const size_t len_1 = decode_full_tokens - len_0;
        const size_t decode_max_rank_tokens = std::max(len_0, len_1);
        auto& standard_shared = *model_input->GetSharedAttentionMeta().GetStandard();
        const size_t depad_cursor = standard_shared.cp_token_reverse_index.shape[0];
        // depad_cursor is the prefill write cursor (== full_dp_context_tokens); the de-pad view must
        // not run past full_tokens, itself capped at max_step_token_num by the scheduler.
        KLLM_CHECK_WITH_INFO(
            depad_cursor + decode_full_tokens <= full_tokens,
            fmt::format("cp_token_reverse_index overflow: cursor {} + decode {} > full_tokens {}", depad_cursor,
                        decode_full_tokens, full_tokens));
        Tensor decode_depad_index = standard_shared.cp_token_reverse_index.GetView(
            {decode_full_tokens}, depad_cursor);
        std::vector<int32_t> decode_depad_host(decode_full_tokens);
        for (size_t i = 0; i < len_0; ++i) {
          decode_depad_host[i] = static_cast<int32_t>(i);
        }
        for (size_t i = len_0; i < decode_full_tokens; ++i) {
          decode_depad_host[i] = static_cast<int32_t>(decode_max_rank_tokens + (i - len_0));
        }
        MemcpyAsync(decode_depad_index.GetPtr<void>(), decode_depad_host.data(),
                    decode_full_tokens * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, stream);
        Tensor decode_local = hidden_buffer_tensors_0[0].GetView({dp_decode_tokens_now, hidden_units},
                                                                 local_dp_context_tokens * hidden_units);
        Tensor decode_full = cp_full_tensors[0].GetView({decode_full_tokens, hidden_units},
                                                        full_dp_context_tokens * hidden_units);
        STATUS_CHECK_RETURN(cp_communicator_->AllGatherKv(decode_local, decode_full, decode_depad_index,
                                                          decode_max_rank_tokens));
      } else if (dp_decode_tokens_now > 0) {
        // Non add-card CP has no two-group merge. Park this rank's decode output into the spare
        // buffer's decode range [full_dp_context_tokens, full_tokens) so the full_tokens-width
        // copyback below restores it instead of overwriting it with stale scratch bytes.
        Tensor decode_park = cp_full_tensors[0].GetView({dp_decode_tokens_now, hidden_units},
                                                        full_dp_context_tokens * hidden_units);
        Tensor decode_src = hidden_buffer_tensors_0[0].GetView({dp_decode_tokens_now, hidden_units},
                                                               local_dp_context_tokens * hidden_units);
        MemcpyAsync(decode_park.GetPtr<void>(), decode_src.GetPtr<void>(), decode_src.GetTotalBytes(),
                    MEMCPY_DEVICE_TO_DEVICE, stream);
      }

      // Prefill gather: restore the CP-local prefill-shard rows back to the full prefill sequence.
      Tensor combined_prefill_local = hidden_buffer_tensors_0[0].GetView({local_dp_context_tokens, hidden_units}, 0);
      STATUS_CHECK_RETURN(cp_communicator_->AllGatherKv(combined_prefill_local, cp_full_tensors[0],
                                                        model_input->flash_meta->token_reverse_index,
                                                        model_input->flash_meta->cp_max_rank_tokens));
      hidden_buffer_tensors_0[0].shape = full_hidden_view.shape;
      MemcpyAsync(hidden_buffer_tensors_0[0].GetPtr<void>(), cp_full_tensors[0].GetPtr<void>(),
                  full_tokens * hidden_units * hidden_buffer_tensors_0[0].GetDTypeSize(),
                  MEMCPY_DEVICE_TO_DEVICE, stream);
    } else {
      mqa_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context, cp_communicator_,
                    dcp_communicator_, /*cp_collective_active=*/cp_active_this_step);
      // Scope the O_PROJ reduce by the model-wide cp_size_, not by whether THIS step has prefill rows:
      // with CP enabled the attention weights are sharded on tp/(dp*cp) (so each rank holds the full
      // head set and its own token subset), and the correct reduce width is therefore the CP ATTN_TP
      // sub-group for decode-only steps too -- the node-wide TP group would instead sum different
      // tokens' already-complete outputs. Mirrors deepseek_v3_model.cpp's comment on the same point.
      // when attn_tp==1 (single card) each rank already holds the full head set, so there is
      // nothing to reduce -- skip it.
      if (!skip_attn_allreduce_) {
        tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
                            /*use_attn_tp_scope=*/cp_size_ > 1);
      }
    }
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);
  }

  // X-1 (KLLM_PCP_OPT_8CARD_DP, attn-dp decode grouping): the attention output above is this rank's
  // own group's COMPACT rows [0, dp_total_tokens). All-gather the two routing groups' rows across the
  // cp_comm pair {0,4}/{1,5}/{2,6}/{3,7}, then de-pad back to the full token set before the residual
  // add and the global MoE read it. Prefill steps skip this: the cp_active_this_step branch already
  // restored the full sequence through AllGatherKv.
  if (dp_grouping_active_ && !cp_active_this_step) {
    const size_t full_tokens = residual_buffer[0].shape[0];
    const size_t dp_tokens = hidden_buffer_tensors_0[0].shape[0];
    const size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];
    KLLM_CHECK_WITH_INFO(model_input->attn_dp_group_offsets_.size() == 2,
                         fmt::format("two-group decode merge assumes exactly 2 attn dp groups, got {}",
                                     model_input->attn_dp_group_offsets_.size()));
    const size_t len_0 = static_cast<size_t>(model_input->attn_dp_group_offsets_[1]);
    const size_t len_1 = full_tokens - len_0;
    const size_t max_rank_tokens = std::max(len_0, len_1);

    // De-pad index: restored row i lives at gathered row i for i < len_0, and at gathered row
    // max_rank_tokens + (i - len_0) for i >= len_0 (the second group's block). Reuses the prefill
    // cp_token_reverse_index device buffer, which is idle on a decode-only step (PrepareCpFlashSlots
    // only fills it for prefill rows, so it must be re-viewed from offset 0 rather than reusing the
    // stale flash_meta->token_reverse_index view).
    auto& standard_shared = *model_input->GetSharedAttentionMeta().GetStandard();
    Tensor depad_index = standard_shared.cp_token_reverse_index.GetView({full_tokens}, 0);
    std::vector<int32_t> depad_host(full_tokens);
    for (size_t i = 0; i < len_0; ++i) {
      depad_host[i] = static_cast<int32_t>(i);
    }
    for (size_t i = len_0; i < full_tokens; ++i) {
      depad_host[i] = static_cast<int32_t>(max_rank_tokens + (i - len_0));
    }
    MemcpyAsync(depad_index.GetPtr<void>(), depad_host.data(), full_tokens * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());

    Tensor local_hidden = hidden_buffer_tensors_0[0].GetView({dp_tokens, hidden_units}, 0);
    STATUS_CHECK_RETURN(cp_communicator_->AllGatherKv(local_hidden, hidden_buffer_tensors_0[0],
                                                      depad_index.GetView({full_tokens}), max_rank_tokens));
  }

  // ATTN mhc post
  pre_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer);
  // ==================== ATTN block end ======================

  // ==================== FFN block start ====================
  // FFN mhc pre + fused RMSNorm
  post_attention_mhc_->PreForwardWithNorm(residual_buffer, hidden_buffer_tensors_0);

  const size_t dp_group_id = forwarding_context.GetModelInput()->attn_dp_group_id_;
  const int dp_token_offset = forwarding_context.GetModelInput()->attn_dp_group_offsets_[dp_group_id];
  const size_t dp_context_tokens = forwarding_context.GetModelInput()->dp_context_tokens;
  const size_t dp_decode_tokens = forwarding_context.GetModelInput()->dp_decode_tokens;
  const size_t dp_token_size = std::max(dp_context_tokens + dp_decode_tokens, 1ul);
  const size_t org_token_size = residual_buffer[0].shape[0];
  const size_t token_hidden_stat_bytes = residual_buffer[0].GetTotalBytes() / org_token_size;
  const size_t dp_bytes_offset = dp_token_offset * token_hidden_stat_bytes;
  const size_t dp_bytes = dp_token_size * token_hidden_stat_bytes;

  KLLM_LOG_DEBUG << fmt::format(
      "rank: {}, dp_group_id: {}, dp_token_offset: {}, dp_context_tokens: {}, dp_decode_tokens: {}, dp_token_size: {}, "
      "dp_bytes_offset: {}, dp_bytes: {}",
      forwarding_context.GetCurrentRank(), dp_group_id, dp_token_offset, dp_context_tokens, dp_decode_tokens,
      dp_token_size, dp_bytes_offset, dp_bytes);

  // DP is attention-side only: FFN input is the full token set, so reduce_buffer is not rebound here.

  // Insert sync event to ensure that the data is ready for SharedExpert.
  auto& primary_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  auto& sync_event = forwarding_context.GetContext()->device->GetComputeSyncEvent();
  // Record event: input data ready for both branches.
  EventRecord(sync_event, primary_stream);

  // FFN core — routed-expert gating + MoE + shared MLP + fusion add.
  {
    PROFILE_EVENT_SCOPE(ffn, "ffn", forwarding_context.GetCurrentRank());
    MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
    STATUS_CHECK_RETURN(
        CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

    // 单卡，未开启TP：AllReduce 为空。
    // 多卡开启 full_shared_expert，且本层是 dense 或 routed 已完整：跳过 AllReduce。
    // 其余多卡仍需汇总分片输出。
    if (!IsFfnOutputTpComplete()) {
      // KLLM_PCP_OPT_8CARD ("cp add-card"): the CP group's attn_tp width (see CpGroupTopology's
      // comment) is exactly the domain MoE's shared-expert weights are sharded over (see
      // GlobalContext::GetModelTensorParallelSize), so this AllReduce must be scoped to it; the
      // node-wide tp_comm_ would otherwise sum two CP groups' different token batches' outputs
      // together. deployment_mode == 0 (or cp_size_<=1): use_attn_tp_scope stays false.
      const bool moe_use_group_scope =
          cp_size_ > 1 && forwarding_context.GetContext()->global->GetDeploymentMode() == 1;
      tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context,
                          /*use_attn_tp_scope=*/moe_use_group_scope);
    }
    MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);
  }

  // FFN mhc post
  post_attention_mhc_->PostForward(hidden_buffer_tensors_0, residual_buffer);
  // ==================== FFN block end ====================
  return Status();
}

Status DeepSeekV4DecoderLayer::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                         std::vector<Tensor>& reduce_buffer_tensors, const bool is_multi_token_forward,
                                         ForwardingContext& forwarding_context) {
  size_t seq_len = hidden_buffer_tensors_0[0].shape[0];
  size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];

  // KLLM_PCP_OPT_8CARD (cp=2): attention's CP sharding leaves reduce_buffer_tensors[0].shape at the
  // local chunk size (e.g. 32) while hidden_buffer_tensors_0 was already restored to the full
  // sequence (64). MoE writes the full sequence out through this buffer, so restore the row count
  // before Forward -- otherwise the operator's combine/mul_sum writes past the chunk-sized view.
  reduce_buffer_tensors[0].shape = {seq_len, hidden_units};

  PROFILE_EVENT_SCOPE(DS_CommonMlp_seq_len_,
                      fmt::format("DS_CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units),
                      forwarding_context.GetCurrentRank());

  if (!is_moe_) {
    PROFILE_EVENT_SCOPE(CommonMlp, "CommonMlp", forwarding_context.GetCurrentRank());
    mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context);
  } else {
    // Stage 1. Compute moe for mlp input from local nodes.
    CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
    auto& gated_buffer_ = moe_buffer_tensors;

    // Decide overlap mode (cached static — env read once per process).
    //   NONE     : serial (default).
    //   FULL     : SharedExpert overlaps with the entire MoE forward
    //              (legacy SHARED_EXPERT_PARALLEL=1 behavior).
    //   DISPATCH : SharedExpert overlaps only with MoE Dispatch (all-to-all);
    //              avoids contending for SMs against ProcessTokens GEMMs.
    const SboMode sbo_mode =
        DecideSboMode(enable_shared_expert_moe_dispatch_overlap_, enable_shared_expert_moe_overlap_);
    // DISPATCH path requires EP+DeepEP at runtime (otherwise the operator's hook
    // will not fire and we'd just degrade to FULL semantics). Guard at the
    // model-layer side too, so we never call BindOverlapForwardContext() when the
    // operator can't honor it.
    const bool use_dispatch_overlap = (sbo_mode == SboMode::DISPATCH) && using_deepep_runtime_;
    const bool enable_shared_expert_parallel = (sbo_mode == SboMode::FULL);
    // Routed-expert gate: launched once on the primary stream for ALL SBO paths.
    {
      PROFILE_EVENT_SCOPE(expert_gate, "expert_gate", forwarding_context.GetCurrentRank());
      STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0]));
    }

    if (use_dispatch_overlap) {
      // ═══ DISPATCH-overlap path ═══
      // The operator launches SharedExpert on secondary stream right after
      // Dispatch is enqueued (see HummingFp4MoeLayer::ForwardT). We just bind
      // per-step state, call Forward, then wait for SharedExpert before Add.
      auto& primary_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
      auto& sync_event = forwarding_context.GetContext()->device->GetComputeSyncEvent();

      // SBO interface lives on BaseMoeLayer; attach was performed at construction
      // time when (dispatch_overlap_enabled && using_deepep_runtime_) held, so the
      // operator's overlap branch will fire when conditions are met.
      BaseMoeLayer* moe_layer = moe_->GetMoeLayer();
      moe_layer->BindOverlapForwardContext(&forwarding_context, &hidden_buffer_tensors_0, &reduce_buffer_tensors,
                                           is_multi_token_forward);

      {
        PROFILE_EVENT_SCOPE(moe, "MOE_with_dispatch_overlap", forwarding_context.GetCurrentRank());
        const Tensor* input_ids_ptr =
            layer_idx_ < static_cast<int>(num_hash_layers_) ? &forwarding_context.GetModelInput()->input_ids : nullptr;
        STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors[0],
                                          moe_buffer_tensors, input_ids_ptr));
      }

      // Hygiene: clear transient pointers to prevent stale-pointer reuse on the
      // next step (e.g., if SBO is later disabled mid-run).
      moe_layer->ClearOverlapForwardContext();

      // Wait for SharedExpert (recorded on sync_event by the operator) before Add.
      StreamWaitEvent(primary_stream, sync_event);

      CREATE_BUFFER_SCOPE(shared_expert_output, shared_expert_buffer_);
      if (!forwarding_context.GetModelCommunicator() || IsFfnOutputTpComplete()) {
        // 单卡，或多卡开启 full_shared_expert 且 routed 已完整：直接 shared + routed。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(add_->Forward(shared_expert_output[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
      } else if (!enable_full_shared_expert_) {
        // 多卡未开 full_shared_expert：shared 分片；routed 完整时只在 rank0 加入。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
        if (!is_routed_output_tp_complete_ || forwarding_context.GetCurrentRank() == 0) {
          STATUS_CHECK_RETURN(add_->Forward(shared_expert_output[0], moe_buffer_tensors[0], reduce_buffer_tensors));
        } else {
          reduce_buffer_tensors[0].dtype = shared_expert_output[0].dtype;
          reduce_buffer_tensors[0].shape = shared_expert_output[0].shape;
          MemcpyAsync(reduce_buffer_tensors[0].GetPtr<void>(), shared_expert_output[0].GetPtr<void>(),
                      shared_expert_output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                      forwarding_context.GetContext()->device->GetPrimaryComputeStream());
        }
      } else {
        // 多卡开启 full_shared_expert、routed 仍分片：只在 rank0 加 shared，再 AllReduce。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
        if (forwarding_context.GetCurrentRank() == 0) {
          STATUS_CHECK_RETURN(add_->Forward(shared_expert_output[0], moe_buffer_tensors[0], reduce_buffer_tensors));
        } else {
          reduce_buffer_tensors[0].dtype = moe_buffer_tensors[0].dtype;
          reduce_buffer_tensors[0].shape = moe_buffer_tensors[0].shape;
          MemcpyAsync(reduce_buffer_tensors[0].GetPtr<void>(), moe_buffer_tensors[0].GetPtr<void>(),
                      moe_buffer_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                      forwarding_context.GetContext()->device->GetPrimaryComputeStream());
        }
      }
    } else if (enable_shared_expert_parallel) {
      // ═══ Multi-stream parallel path ═══
      auto& primary_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
      auto& secondary_stream = forwarding_context.GetContext()->device->GetSecondaryComputeStream();
      auto& sync_event = forwarding_context.GetContext()->device->GetComputeSyncEvent();

      const bool shared_expert_async = (hidden_buffer_tensors_0[0].shape[0] < 128);

      // ─── Step 1: launch SharedExpert on secondary (or primary) stream ───
      {
        PROFILE_EVENT_SCOPE(CommonShareMlp, shared_expert_async ? "CommonShareMlp_async" : "CommonShareMlp_sync",
                            forwarding_context.GetCurrentRank());

        if (shared_expert_async) {
          // Wait for input ready on secondary stream (event recorded before CommonMlp).
          StreamWaitEvent(secondary_stream, sync_event);

          // Launch SharedExpert kernels on secondary stream (uses parallel buffers).
          LayerExecContext shared_expert_ctx(secondary_stream);
          STATUS_CHECK_RETURN(shared_expert_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors,
                                                      is_multi_token_forward, forwarding_context, shared_expert_ctx));

          // Record event: SharedExpert done on secondary stream.
          EventRecord(sync_event, secondary_stream);
        } else {
          LayerExecContext shared_expert_ctx(primary_stream);
          STATUS_CHECK_RETURN(shared_expert_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors,
                                                      is_multi_token_forward, forwarding_context, shared_expert_ctx));
        }
      }

      // ─── Step 2: launch MoE on primary stream ───
      {
        PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
        const Tensor* input_ids_ptr =
            layer_idx_ < static_cast<int>(num_hash_layers_) ? &forwarding_context.GetModelInput()->input_ids : nullptr;
        STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors[0],
                                          moe_buffer_tensors, input_ids_ptr));
      }

      // ─── Step 3: merge ───
      if (shared_expert_async) {
        StreamWaitEvent(primary_stream, sync_event);
      }

      CREATE_BUFFER_SCOPE(shared_expert_output, shared_expert_buffer_);
      if (!forwarding_context.GetModelCommunicator() || IsFfnOutputTpComplete()) {
        // 单卡，或多卡开启 full_shared_expert 且 routed 已完整：直接 shared + routed。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(add_->Forward(shared_expert_output[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
      } else if (!enable_full_shared_expert_) {
        // 多卡未开 full_shared_expert：shared 分片；routed 完整时只在 rank0 加入。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
        if (!is_routed_output_tp_complete_ || forwarding_context.GetCurrentRank() == 0) {
          STATUS_CHECK_RETURN(add_->Forward(shared_expert_output[0], moe_buffer_tensors[0], reduce_buffer_tensors));
        } else {
          reduce_buffer_tensors[0].dtype = shared_expert_output[0].dtype;
          reduce_buffer_tensors[0].shape = shared_expert_output[0].shape;
          MemcpyAsync(reduce_buffer_tensors[0].GetPtr<void>(), shared_expert_output[0].GetPtr<void>(),
                      shared_expert_output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                      forwarding_context.GetContext()->device->GetPrimaryComputeStream());
        }
      } else {
        // 多卡开启 full_shared_expert、routed 仍分片：只在 rank0 加 shared，再 AllReduce。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
        if (forwarding_context.GetCurrentRank() == 0) {
          STATUS_CHECK_RETURN(add_->Forward(shared_expert_output[0], moe_buffer_tensors[0], reduce_buffer_tensors));
        } else {
          reduce_buffer_tensors[0].dtype = moe_buffer_tensors[0].dtype;
          reduce_buffer_tensors[0].shape = moe_buffer_tensors[0].shape;
          MemcpyAsync(reduce_buffer_tensors[0].GetPtr<void>(), moe_buffer_tensors[0].GetPtr<void>(),
                      moe_buffer_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                      forwarding_context.GetContext()->device->GetPrimaryComputeStream());
        }
      }
    } else {
      // ═══ Serial path (original logic): MoE → SharedExpert → Add ═══
      {
        PROFILE_EVENT_SCOPE(moe, "MOE", forwarding_context.GetCurrentRank());
        const Tensor* input_ids_ptr =
            layer_idx_ < static_cast<int>(num_hash_layers_) ? &forwarding_context.GetModelInput()->input_ids : nullptr;
        STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], reduce_buffer_tensors[0],
                                          moe_buffer_tensors, input_ids_ptr));
      }

      // Whole shared-expert weights: each rank computes a token slice, one AllGather replaces the boundary AllReduce.
      // KLLM_PCP_OPT_8CARD: this must match the sharding width ProcessSharedExpertGateUpWeight/
      // ProcessSharedExpertDownWeight actually loaded the weight at (GetModelTensorParallelSize,
      // not the raw device count) -- otherwise the token chunking below and the "rank % effective_tp
      // == 0" checks further down pick the wrong slice/owner once a CP group is narrower than the
      // node. Flag off: identical to GetTensorParallelSize() as before.
      // KNOWN UNVERIFIED RISK (only reachable when enable_full_shared_expert=true, not exercised by
      // the 2026-11-03 8-card add-card validation, which runs with it false): TokenParallelAllGather
      // (csrc/layers/nvidia/token_parallel_allgather.cpp) is the collective `shared_token_parallel`
      // below actually calls. Whether it reduces over GetModelCommunicator() (node-wide, like
      // embed_tokens/lm_head -- see ProcessEmbedTokensWeight's comment for the bug class this causes
      // if the shard width doesn't match) or some CP-scoped sub-communicator was NOT confirmed before
      // this flag shipped. Before enabling enable_full_shared_expert together with
      // KLLM_PCP_OPT_8CARD, verify that collective's scope and correct effective_tp accordingly.
      const size_t effective_tp = forwarding_context.GetContext()->global->GetModelTensorParallelSize();
      const bool shared_token_parallel = IsSharedTokenParallel();
      size_t shared_chunk_tokens = seq_len;
      if (shared_token_parallel) {
        const size_t chunk = TokenParallelChunkSize(seq_len, effective_tp);
        const size_t token_offset =
            TokenParallelTokenOffset(forwarding_context.GetCurrentRank(), seq_len, effective_tp);
        const size_t valid_tokens = (token_offset < seq_len) ? std::min(chunk, seq_len - token_offset) : 0;
        const size_t row_bytes = hidden_units * hidden_buffer_tensors_0[0].GetDTypeSize();
        Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
        // Compact this rank's chunk to the front; memcpy is safe (offset is 0 or >= chunk).
        if (token_offset > 0 && valid_tokens > 0) {
          MemcpyAsync(hidden_buffer_tensors_0[0].GetPtr<void>(),
                      hidden_buffer_tensors_0[0].GetPtr<uint8_t>() + token_offset * row_bytes, valid_tokens * row_bytes,
                      MEMCPY_DEVICE_TO_DEVICE, stream);
        }
        // Zero-pad to equal chunks (ncclAllGather requirement); seq_len may not divide TP.
        if (valid_tokens < chunk) {
          MemsetAsync(hidden_buffer_tensors_0[0].GetPtr<uint8_t>() + valid_tokens * row_bytes, 0,
                      (chunk - valid_tokens) * row_bytes, stream);
        }
        hidden_buffer_tensors_0[0].shape = {chunk, hidden_units};
        shared_chunk_tokens = chunk;
      }

      {
        PROFILE_EVENT_SCOPE(CommonShareMlp, "CommonShareMlp", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(shared_expert_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors,
                                                    is_multi_token_forward, forwarding_context));
      }

      if (shared_token_parallel) {
        // Shared output lands in hidden_buffer_0 (shared_expert_layer swaps after buffer_1); gather the
        // per-rank chunks back, reusing reduce_buffer (free again) as the receive buffer.
        hidden_buffer_tensors_0[0].shape = {shared_chunk_tokens, hidden_units};
        STATUS_CHECK_RETURN(TokenParallelAllGather(&hidden_buffer_tensors_0[0], &reduce_buffer_tensors[0], seq_len,
                                                   forwarding_context.GetContext(),
                                                   forwarding_context.GetCurrentRank()));
      }

      if (!forwarding_context.GetModelCommunicator()) {
        // 单卡，未开启TP：输出 tensor = shared + routed。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
      } else if (IsFfnOutputTpComplete()) {
        // 多卡开启 full_shared_expert 且 routed 已完整：直接 shared + routed。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_token_parallel", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
      } else if (is_routed_output_tp_complete_) {
        // 多卡未开 full_shared_expert 且 routed 已完整：只在 rank%tp==0 上 reduce += routed。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_split", forwarding_context.GetCurrentRank());
        if (static_cast<size_t>(forwarding_context.GetCurrentRank()) % effective_tp == 0) {
          STATUS_CHECK_RETURN(add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors));
        }
      } else if (enable_full_shared_expert_) {
        // 多卡开启 full_shared_expert、routed 仍分片：只在 rank%tp==0 加 shared，再 AllReduce。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_full_shared", forwarding_context.GetCurrentRank());
        if (static_cast<size_t>(forwarding_context.GetCurrentRank()) % effective_tp == 0) {
          STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], reduce_buffer_tensors));
        } else {
          Stream& stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
          reduce_buffer_tensors[0].dtype = moe_buffer_tensors[0].dtype;
          reduce_buffer_tensors[0].shape = moe_buffer_tensors[0].shape;
          MemcpyAsync(reduce_buffer_tensors[0].GetPtr<void>(), moe_buffer_tensors[0].GetPtr<void>(),
                      moe_buffer_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
        }
      } else {
        // 多卡未开 full_shared_expert、routed 仍分片：每卡 reduce += routed，再 AllReduce。
        PROFILE_EVENT_SCOPE(add_layer, "add_layer_with_comm", forwarding_context.GetCurrentRank());
        STATUS_CHECK_RETURN(add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors));
      }
    }
  }
  return Status();
}

/**********************************************************
 * DeepSeekV4MtpLayer
 ***********************************************************/

DeepSeekV4MtpLayer::DeepSeekV4MtpLayer(const int layer_idx, LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config,
                                       std::shared_ptr<DeepSeekV4DecoderLayer> decoder_layer)
    : hc_mult(model_creation_config.attn_config.layer_info.mhc->hc_mult),
      hidden_dim(model_creation_config.attn_config.layer_info.base_cfg->hidden_units) {
  enorm_ = std::make_unique<Layernorm>(fmt::format("model.layers.{}.enorm.weight", layer_idx),
                                       model_creation_config.attn_config.layer_info.base_cfg->layernorm_eps,
                                       creation_context);
  hnorm_ = std::make_unique<Layernorm>(fmt::format("model.layers.{}.hnorm.weight", layer_idx),
                                       model_creation_config.attn_config.layer_info.base_cfg->layernorm_eps,
                                       creation_context);

  gather_layer_ = std::make_unique<AssembleTokensHiddenLayer>();
  gather_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);

  e_proj_ = std::make_unique<Linear>(fmt::format("model.layers.{}.e_proj.weight", layer_idx), creation_context,
                                     model_creation_config.attn_config.layer_info.quant_backend);
  h_proj_ = std::make_unique<Linear>(fmt::format("model.layers.{}.h_proj.weight", layer_idx), creation_context,
                                     model_creation_config.attn_config.layer_info.quant_backend);

  add_ = std::make_unique<Add>(creation_context);
  decoder_layer_ = decoder_layer;
}

Status DeepSeekV4MtpLayer::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  PROFILE_EVENT_SCOPE(DeepSeekV4MtpLayer, fmt::format("DeepSeekV4MtpLayer_Forward_seq{}", residual_buffer[0].shape[0]),
                      forwarding_context.GetCurrentRank());

  auto& mtp_hidden_buffer = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer();
  const auto& model_input = forwarding_context.GetModelInput();
  {
    CREATE_BUFFER_SCOPE(shared_buffer, forwarding_context.GetForwardingBuffers()->shared_buffer);

    const size_t token_num = residual_buffer[0].shape[0];
    // Reshape directly since expand is skipped
    residual_buffer[0].shape[1] = hidden_dim;

    // Embedding Norm + E-projection on residual_buffer
    STATUS_CHECK_RETURN(enorm_->Forward(residual_buffer[0], residual_buffer[0]));
    STATUS_CHECK_RETURN(e_proj_->Forward(residual_buffer[0], shared_buffer));

    // Gather last token hidden from mtp_hidden_buffer
    STATUS_CHECK_RETURN(
        static_cast<AssembleTokensHiddenLayer*>(gather_layer_.get())
            ->Forward(&mtp_hidden_buffer[0], model_input->GetEffectiveNextNGatherIdxTensor(), &mtp_hidden_buffer[0]));

    // Reshape gathered mtp_hidden to [token_num * hc_mult, hidden_dim] for norm and proj
    mtp_hidden_buffer[0].shape = {token_num * hc_mult, hidden_dim};

    // Hidden Norm + E-projection on gatherd mtp_hidden_buffer
    STATUS_CHECK_RETURN(hnorm_->Forward(mtp_hidden_buffer[0], mtp_hidden_buffer[0]));
    STATUS_CHECK_RETURN(h_proj_->Forward(mtp_hidden_buffer[0], residual_buffer));

    // Add with broadcast: h_proj_output[t*hc, d] + e_proj_output[t, d] -> residual_buffer[t*hc, d]
    STATUS_CHECK_RETURN(add_->Forward(residual_buffer[0], shared_buffer[0], residual_buffer));

    // Reshape residual_buffer to [token_num, hc_mult * hidden_dim]
    residual_buffer[0].shape = {token_num, hc_mult * hidden_dim};
  }
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context));

  return Status();
}

/**********************************************************
 * DeepSeekV4Model
 ***********************************************************/

DeepSeekV4Model::DeepSeekV4Model(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                                 std::shared_ptr<BaseWeight> base_weight,
                                 std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context),
      first_k_dense_replace_(base_model_config_->moe ? base_model_config_->moe->first_k_dense_replace : 0) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;

  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
}

void DeepSeekV4Model::RegisterInflightResources(InflightResourceManager& mgr) {
  auto slot_res = std::make_shared<CompressorSlotResource>();
  slot_res->Init(runtime_config_);
  mgr.RegisterResource("compressor_slot", std::move(slot_res));
}

Status DeepSeekV4Model::CreateLayers(LayerCreationContext& creation_context,
                                     ModelCreationConfig& model_creation_config) {
  const DataType weight_type = model_creation_config.attn_config.layer_info.base_cfg->weight_data_type;
  const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  // DeepEP normal: moe_buffer_ holds unclamped dispatch recv rows -- up to global_ep_size x rows this
  // rank sent (ceil(max_token_num/tp) in token-parallel mode) -- so max_token_num sizing overflows.
  size_t moe_buffer_tokens = max_token_num;
  if (creation_context.runtime_config.moe_all_to_all_mode == MoeAllToAllMode::DEEPEP_NORMAL) {
    const auto& parallel_config = creation_context.runtime_config.parallel_basic_config;
    const size_t global_ep_size = parallel_config.expert_parallel_size * parallel_config.expert_world_size;
    const size_t tp = creation_context.context->global->GetTensorParallelSize();
    const bool token_parallel = (parallel_config.attn_data_parallel_size == 1 && tp > 1);
    const size_t send_tokens = token_parallel ? ((max_token_num + tp - 1) / tp) : max_token_num;
    moe_buffer_tokens = std::max(max_token_num, global_ep_size * send_tokens);
    KLLM_LOG_INFO << fmt::format(
        "DeepEP normal: moe_buffer_ sized for worst-case recv tokens {} (max_step_token_num={}, global_ep_size={}, "
        "tp={}, token_parallel={})",
        moe_buffer_tokens, max_token_num, global_ep_size, tp, token_parallel);
  }
  const size_t moe_buffer_size =
      moe_buffer_tokens * model_creation_config.attn_config.layer_info.base_cfg->hidden_units;
  KLLM_CHECK_WITH_INFO(creation_context.base_cfg->mhc != nullptr, "DeepSeekV4 requires a non-null mhc config");
  Mhc::CreateBuffers(CommonModel::GetBufferManager(), *creation_context.base_cfg->mhc, creation_context.runtime_config,
                     mhc_buffers_);
  moe_buffer_ = CommonModel::GetBufferManager()->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);

  // Allocate independent buffers for shared expert multi-stream parallel execution.
  // Allocate when either SHARED_EXPERT_PARALLEL (FULL overlap) or
  // SHARED_EXPERT_DISPATCH_OVERLAP (DISPATCH overlap) is enabled — both paths
  // need SharedExpert to run on a separate stream with its own buffers to avoid
  // racing the primary stream's MoE workspace.
  const bool enable_shared_expert_parallel = creation_context.runtime_config.enable_shared_expert_moe_overlap ||
                                             creation_context.runtime_config.enable_shared_expert_moe_dispatch_overlap;
  if (enable_shared_expert_parallel) {
    shared_expert_buffer_ = SharedExpertLayer::CreateParallelBuffer(CommonModel::GetBufferManager(), creation_context,
                                                                    model_creation_config, weight_type);
  }

  // Pre-allocate the shared Dsv4AttnBuffer (kv_compressed_output, topk_indices).
  STATUS_CHECK_RETURN(Dsv4Mqa::CreateBuffers(CommonModel::GetBufferManager(), model_creation_config.attn_config,
                                             creation_context.runtime_config, dsv4_attn_buffer_));

  // Model-wide PCP/DCP communicators, constructed and Reserve()'d exactly once here (NOT inside
  // DeepSeekV4DecoderLayer's constructor, which runs once per layer) -- see cp_communicator_'s
  // doc comment in the header for why a per-layer instance OOMs at realistic
  // max_chunked_kv_tokens/cp_size combinations. cp_size/cp_rank/dcp_size/dcp_rank are global
  // parallelism topology, identical for every layer, so reading them once from
  // model_creation_config.attn_config.layer_info here (before any layer construction mutates
  // attn_config.idx) is equivalent to what every layer would have read individually.
  {
    const int model_cp_size = model_creation_config.attn_config.layer_info.cp_size;
    if (model_cp_size > 1) {
      cp_communicator_ = std::make_shared<CpCommunicator>(creation_context.runtime_config, creation_context.context);
      const auto& dsv4_attn_config = *model_creation_config.attn_config.layer_info.base_cfg->dsv4_attn;
      const size_t hidden_units = model_creation_config.attn_config.layer_info.base_cfg->hidden_units;
      const size_t head_dim = model_creation_config.attn_config.layer_info.base_cfg->size_per_head;
      // max_feature_dim must cover every width this cp_communicator_ gathers: dp_x (hidden_units),
      // q_a (q_lora_rank), kv_a (head_dim) inside Dsv4Mqa::Forward, and the post-attn hidden
      // output (hidden_units) inside DeepSeekV4DecoderLayer::Forward -- see both classes' CP
      // branches.
      //
      // max_tokens_per_rank: every AllGatherKv/AllGatherHidden/ScatterToLocal call this
      // communicator ever makes is padded to FlashAttentionMeta::cp_max_rank_tokens (see
      // AllGatherImpl's own doc comment and model_input.cpp's PartitionZigzag call) -- a per-step
      // quantity bounded by the scheduler's max_step_token_num/model_cp_size, NOT by
      // max_chunked_kv_tokens. The latter is a KV-cache-chunking-specific quantity that
      // schedule_config_parser.cpp unconditionally raises to at least max_token_len (so a single
      // long prompt still fits in one KV chunk) -- using it here instead sizes this buffer by the
      // model's longest SUPPORTED sequence rather than by the scheduler's actual per-step token
      // budget, which previously made raw_gather_buffer_/padded_local_buffer_ scale with
      // max_token_len (e.g. 524288 in a typical chunked-prefill online config) instead of
      // max_step_token_num (e.g. 1024 in that same config) -- a ~512x difference that was large
      // enough on its own to OOM at model-construction time even with Dsv4AttnBuffer sized
      // correctly. Mirrors Dsv4Mqa::CreateBuffers' own per_rank_max_tokens formula (same
      // DivRoundUp + 2*max_batch_size zigzag-rounding-slack reasoning; see that function's
      // comment) so the two independently-allocated CP scratch pools agree on what "one rank's
      // worst-case token count" means.
      const size_t cp_max_step_token_num = creation_context.runtime_config.max_step_token_num;
      const size_t cp_max_batch_size = static_cast<size_t>(creation_context.runtime_config.max_batch_size);
      const size_t cp_per_rank_max_tokens =
          DivRoundUp<size_t>(cp_max_step_token_num, static_cast<size_t>(model_cp_size)) + 2 * cp_max_batch_size;
      const size_t cp_max_feature_dim =
          std::max({static_cast<size_t>(dsv4_attn_config.q_lora_rank), head_dim, hidden_units});
      cp_communicator_->Reserve(model_cp_size, cp_per_rank_max_tokens, cp_max_feature_dim);
    }
    const int model_dcp_size = model_creation_config.attn_config.layer_info.dcp_size;
    if (model_dcp_size > 1) {
      dcp_communicator_ = std::make_shared<DcpCommunicator>(creation_context.runtime_config, creation_context.context);
      const size_t atp_size = creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size;
      const size_t head_num = static_cast<size_t>(model_creation_config.attn_config.layer_info.base_cfg->head_num);
      const size_t head_dim = model_creation_config.attn_config.layer_info.base_cfg->size_per_head;
      const size_t n_local_heads = (atp_size > 0) ? (head_num / atp_size) : head_num;
      // DcpCommunicator::Reserve's scratch backs two distinct call sites with very different row
      // counts: the decode-step collectives (GatherQueryForDcp/CombineDcpAttention, called from
      // PagedDsv4AttentionLayer, bounded by max_batch_size -- one decode token per request) stay
      // at max_batch_size (max_tokens below); C4Indexer's flash/prefill MergeDcpTopK call (see
      // c4_indexer.cpp's flash branch) can see up to the whole step's token budget in one call,
      // so it gets its own, separate max_topk_tokens bound -- passed through Reserve's dedicated
      // parameter so only the two topK AllGather buffers grow, not the much wider per-head
      // attention-combine scratch (which flash doesn't use yet and would otherwise balloon for no
      // benefit).
      const size_t max_tokens = creation_context.runtime_config.max_batch_size;
      const size_t max_topk_tokens = std::max(max_tokens, creation_context.runtime_config.max_step_token_num);
      // DSA/C4 indexer: the decode path additionally AllGathers every rank's local top-K
      // candidates before merging them (DcpCommunicator::MergeDcpTopK), so the communicator needs
      // scratch sized for the indexer's top-K width. Mirrors DeepSeekV3DecoderLayer's identical
      // Reserve argument.
      const auto* dsa_cfg = model_creation_config.attn_config.layer_info.dsa;
      const size_t dsa_index_topk = (dsa_cfg != nullptr && dsa_cfg->index_kpool <= 1) ? dsa_cfg->index_topk : 0;
      dcp_communicator_->Reserve(model_dcp_size, max_tokens, n_local_heads * static_cast<size_t>(model_dcp_size),
                                 head_dim, head_dim, dsa_index_topk, max_topk_tokens);
    }
  }

  initial_mhc_ = std::make_unique<Mhc>("", creation_context, mhc_buffers_);

  for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
    const bool is_moe = layer_idx >= first_k_dense_replace_;
    layers_[layer_idx] = std::make_shared<DeepSeekV4DecoderLayer>(
        layer_idx, is_moe, creation_context, model_creation_config, mhc_buffers_, dsv4_attn_buffer_, moe_buffer_,
        shared_expert_buffer_, cp_communicator_, dcp_communicator_);
  }

  if (context_->global->IsSamplingNode()) {
    final_mhc_ = std::make_unique<Mhc>("model.hc_head", creation_context, mhc_buffers_);
  }

  if (pipeline_config_.lower_nextn_layer_idx >=
      static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer)) {
    // DSpark is enabled by a non-zero block size; match the runtime clearing of
    // dspark_block_size (which does not reset the dspark pointer) when mtp_step_num==0.
    const bool enable_dspark =
        base_model_config_->dspark != nullptr && base_model_config_->dspark->dspark_block_size > 0;
    // Allocate DSpark cross-layer hidden state capture buffer (shared across all DSpark layers).
    if (enable_dspark) {
      const size_t num_target = base_model_config_->dspark->dspark_target_layer_ids.size();
      dspark_hidden_tensor_ =
          Tensor(MemoryLocation::LOCATION_DEVICE, base_model_config_->weight_data_type,
                 {creation_context.runtime_config.max_step_token_num * base_model_config_->hidden_units * num_target});
    }
    for (int layer_idx = pipeline_config_.lower_nextn_layer_idx; layer_idx <= pipeline_config_.upper_nextn_layer_idx;
         ++layer_idx) {
      const bool is_moe = layer_idx >= first_k_dense_replace_;
      layers_[layer_idx] = std::make_shared<DeepSeekV4DecoderLayer>(
          layer_idx, is_moe, creation_context, model_creation_config, mhc_buffers_, dsv4_attn_buffer_, moe_buffer_,
          shared_expert_buffer_, cp_communicator_, dcp_communicator_);
      // DSpark and MTP are mutually exclusive; create only one spec layer set.
      if (enable_dspark) {
        dspark_layers_[layer_idx] = std::make_shared<DeepSeekV4DSparkLayer>(
            layer_idx, creation_context, model_creation_config, layers_[layer_idx], /*is_embed_layer=*/
            layer_idx == pipeline_config_.lower_nextn_layer_idx, &dspark_hidden_tensor_);
      } else {
        nextn_layers_[layer_idx] = std::make_shared<DeepSeekV4MtpLayer>(layer_idx, creation_context,
                                                                        model_creation_config, layers_[layer_idx]);
      }
    }
    nextn_layer_idx_ = pipeline_config_.lower_nextn_layer_idx;

    if (context_->global->IsSamplingNode()) {
      // Create spec-specific hc_head and shared_head.norm (shared across all MTP steps).
      const std::string layer_prefix = fmt::format("model.layers.{}", pipeline_config_.upper_nextn_layer_idx);
      nextn_final_mhc_ = std::make_unique<Mhc>(layer_prefix + ".hc_head", creation_context, mhc_buffers_);
      nextn_shared_head_norm_ = std::make_unique<Layernorm>(
          layer_prefix + ".shared_head.norm.weight",
          model_creation_config.attn_config.layer_info.base_cfg->layernorm_eps, creation_context);

      // Create DSpark markov head (additive logits-bias generator).
      if (enable_dspark) {
        dspark_markov_head_ = std::make_unique<DSparkMarkovHead>(
            layer_prefix + ".markov_head.markov_w1.weight", layer_prefix + ".markov_head.markov_w2.weight",
            layer_prefix + ".confidence_head.proj.weight", creation_context,
            model_creation_config.attn_config.layer_info.quant_backend);

        // Single-step markov input.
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
    }

    // Allocate and inject next-step hidden buffer for MTP (owned by model).
    if (!enable_dspark && creation_context.runtime_config.mtp_step_num > 0) {
      next_step_hidden_tensors_ = {Tensor(MemoryLocation::LOCATION_DEVICE, base_model_config_->weight_data_type,
                                          {creation_context.runtime_config.max_step_token_num *
                                           base_model_config_->hidden_units * base_model_config_->mhc->hc_mult})};
      forwarding_context_->GetForwardingBuffers()->SetExternalNextStepHiddenBuffer(&next_step_hidden_tensors_);
    }

    // Create DraftModel for MTP speculative decoding (non-owning refs, layers remain owned by model).
    draft_model_ = std::make_unique<DeepSeekV4MtpDraftModel>(
        &nextn_layers_, nextn_shared_head_norm_.get(), nextn_final_mhc_.get(), pipeline_config_.lower_nextn_layer_idx,
        pipeline_config_.upper_nextn_layer_idx);
  }

  return Status();
}

Status DeepSeekV4Model::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  PROFILE_EVENT_SCOPE(DS_LayerForward_, "DS_LayerForward", forwarding_context.GetCurrentRank());
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;

  if (run_mode == RunMode::kMain) {
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);

    // Capture hidden states of layers in dspark_target_layer_ids for is_embed_layer.
    // Reduce-mean over the hc_mult axis on the fly.
    auto& dspark_buffer = dspark_hidden_tensor_;
    const bool use_dspark = base_model_config_->dspark != nullptr;
    const size_t num_target_layers = use_dspark ? base_model_config_->dspark->dspark_target_layer_ids.size() : 0;
    const size_t token_num = residual_buffer[0].shape[0];
    const size_t hidden_bytes = base_model_config_->hidden_units * GetTypeSize(residual_buffer[0].dtype);
    const size_t dst_pitch = num_target_layers * hidden_bytes;
    size_t dspark_slot = 0;

    for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
         layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));

      if (use_dspark && base_model_config_->dspark->dspark_target_layer_ids.count(layer_idx) > 0) {
        STATUS_CHECK_RETURN(dspark_layer_->ForwardCaptureMeanReduce(
            dspark_buffer.template GetPtr<uint8_t>() + dspark_slot * hidden_bytes,
            residual_buffer[0].template GetPtr<void>(), token_num, base_model_config_->mhc->hc_mult,
            base_model_config_->hidden_units, dst_pitch));
        ++dspark_slot;
      }
    }

    if (context_->global->IsSamplingNode() && num_target_layers > 0) {
      dspark_buffer.shape = {token_num, num_target_layers * base_model_config_->hidden_units};
      dspark_buffer.dtype = residual_buffer[0].dtype;
      dspark_step_logits_ptr_ = nullptr;  // Reset DSpark step logits ptr

      for (int layer_idx = forwarding_context.GetPipelineConfig().lower_nextn_layer_idx;
           layer_idx <= forwarding_context.GetPipelineConfig().upper_nextn_layer_idx; ++layer_idx) {
        STATUS_CHECK_RETURN(dspark_layers_[layer_idx]->InjectKVForward(forwarding_context));
      }
    }
  } else if (run_mode == RunMode::kNextN && !nextn_layers_.empty()) {
    forwarding_context.SetIsForwardingLayers(false);  // Don't record ForwardingLayers event
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    STATUS_CHECK_RETURN(draft_model_->ForwardLayer(residual_buffer, forwarding_context));
  } else if (run_mode == RunMode::kDSpark && !dspark_layers_.empty()) {
    forwarding_context.SetIsForwardingLayers(false);  // Don't record ForwardingLayers event
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    for (int layer_idx = forwarding_context.GetPipelineConfig().lower_nextn_layer_idx;
         layer_idx <= forwarding_context.GetPipelineConfig().upper_nextn_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(dspark_layers_[layer_idx]->Forward(residual_buffer, forwarding_context));
    }
  }

  // No per-attn-DP zeroing of residual_buffer: DP is attention-side only, the FFN runs on the
  // full token set, and the paired LmHead ReduceSum is gone (see NeedAllReduceBeforeLmHead).
  return Status();
}

Status DeepSeekV4Model::ForwardHead(std::vector<ForwardRequest>& forward_reqs, size_t step_index,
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

}  // namespace ksana_llm
