/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_dspark.h"

#include <fmt/core.h>

#include <algorithm>

#include "device/device_utils.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "models/deepseek_v41/deepseek_v41_model.h"
#include "pd_v2/prefill/pd_v2_layer_event_tracker.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

DeepSeekV41DSparkLayer::DeepSeekV41DSparkLayer(const int layer_idx, LayerCreationContext& creation_context,
                                               ModelCreationConfig& model_creation_config,
                                               std::shared_ptr<DeepSeekV41DecoderLayer> decoder_layer,
                                               bool is_embed_layer, bool is_head_layer, Tensor* dspark_hidden_buffer)
    : layer_idx_(layer_idx),
      local_layer_idx_(creation_context.pipeline_config.ComputeLocalLayerIdx(
          layer_idx, static_cast<int>(model_creation_config.attn_config.layer_info.base_cfg->num_layer))),
      hidden_dim_(model_creation_config.attn_config.layer_info.base_cfg->hidden_units),
      layernorm_eps_(model_creation_config.layernorm_config.layernorm_eps),
      kv_cache_dtype_(model_creation_config.attn_config.layer_info.kv_cache_dtype),
      dspark_hidden_buffer_ptr_(dspark_hidden_buffer) {
  const auto& quant_backend = model_creation_config.attn_config.layer_info.quant_backend;

  // Stage 0 of the draft head turns the captured target-layer hidden states into the draft input.
  if (is_embed_layer) {
    KLLM_CHECK_WITH_INFO(creation_context.base_cfg->dspark != nullptr,
                         "DeepSeekV41 DSpark embed stage requires a non-null dspark config");
    num_target_layers_ = creation_context.base_cfg->dspark->dspark_target_layer_ids.size();
    main_norm_ = std::make_unique<Layernorm>(fmt::format("model.layers.{}.main_norm.weight", layer_idx),
                                             model_creation_config.attn_config.layer_info.base_cfg->layernorm_eps,
                                             creation_context);
    main_proj_ = std::make_unique<Linear>(fmt::format("model.layers.{}.main_proj.weight", layer_idx), creation_context,
                                          quant_backend);
  }

  const std::string attn_prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
#ifdef ENABLE_KUNLUN
  fuse_main_norm_quant_ = num_target_layers_ > 0;
#endif
  // The embed stage produces INT8 rows/scales once for every wkv GEMM.
  wkv_proj_ = std::make_unique<Linear>(attn_prefix + ".wkv.weight", creation_context, quant_backend,
                                       /*skip_quant=*/!is_embed_layer || fuse_main_norm_quant_);
  kv_norm_weight_ = creation_context.base_weight->GetModelWeights(attn_prefix + ".kv_norm.weight");

  // Inject-KV parameters setup.
  const size_t block_token_num = creation_context.runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK_WITH_INFO(block_token_num > 0 && (block_token_num & (block_token_num - 1)) == 0,
                       "DSparkInjectKV expects block_token_num power-of-two > 0");
  page_bits_ = static_cast<uint32_t>(__builtin_ctz(block_token_num));
  // block_token_num must in {2, 64, 256}
  KLLM_CHECK_WITH_INFO(page_bits_ == 1 || page_bits_ == 6 || page_bits_ == 8,
                       "DSparkInjectKV expects page_bits in {1, 6, 8}");
  cos_sin_cache_ptr_ = std::any_cast<void*>(model_creation_config.attn_config.layer_info.cos_sin_cache_ptr);

  dspark_layer_ = std::make_unique<DSparkLayer>();
  dspark_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);

  decoder_layer_ = decoder_layer;
}

Status DeepSeekV41DSparkLayer::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  PROFILE_EVENT_SCOPE(DeepSeekV41DSparkLayer,
                      fmt::format("DeepSeekV41DSparkLayer_Forward_seq{}", residual_buffer[0].shape[0]),
                      forwarding_context.GetCurrentRank());

  const auto& input = *forwarding_context.GetModelInput();
  const bool is_multi_token_forward = input.multi_token_request_num > 0;
  const bool skip_vl_correction_bias = decoder_layer_->VisionEnabled() && !forwarding_context.IsGraphCapturing() &&
                                       input.input_ids_cpu.size() == input.input_ids.shape[0] &&
                                       std::find(input.input_ids_cpu.begin(), input.input_ids_cpu.end(),
                                                 decoder_layer_->ImageTokenId()) == input.input_ids_cpu.end();
  return decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context, false, false, {},
                                 skip_vl_correction_bias);
}

Status DeepSeekV41DSparkLayer::InjectKVForward(ForwardingContext& forwarding_context) {
  PROFILE_EVENT_SCOPE(DeepSeekV41DSparkLayer_InjectKV, "DeepSeekV41DSparkLayer_InjectKV",
                      forwarding_context.GetCurrentRank());

  auto& dspark_hidden = *dspark_hidden_buffer_ptr_;
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);

  if (num_target_layers_ > 0) {
    // Convert concat'd hidden from selected main-decoder layers.
    KLLM_CHECK(dspark_hidden.shape[1] == num_target_layers_ * hidden_dim_);
    // main_proj into hidden_buffer_0: [T, num_target*hidden] -> [T, hidden].
    STATUS_CHECK_RETURN(main_proj_->Forward(dspark_hidden, hidden_buffer_tensors_0[0]));
    if (!fuse_main_norm_quant_) {
      // main_norm back into dspark_hidden: [T, hidden] -> [T, hidden].
      STATUS_CHECK_RETURN(main_norm_->Forward(hidden_buffer_tensors_0[0], dspark_hidden));
    }
  }

  Tensor wkv_input = dspark_hidden;
#ifdef ENABLE_KUNLUN
  Tensor scales;
  STATUS_CHECK_RETURN(wkv_proj_->GetQuantizedInput(dspark_hidden.shape[0], wkv_input, scales));
  if (fuse_main_norm_quant_) {
    STATUS_CHECK_RETURN(main_norm_->ForwardQuantized(hidden_buffer_tensors_0[0], wkv_input, scales));
  }
#endif
  KLLM_CHECK(wkv_input.shape[1] == hidden_dim_);

  // wkv_proj into hidden_buffer_tensors_0: [T, hidden] -> [T, head_dim]
  STATUS_CHECK_RETURN(wkv_proj_->Forward(wkv_input, hidden_buffer_tensors_0[0]));
  // Fused RMSNorm + RoPE + cache store.
  return InjectKV(hidden_buffer_tensors_0[0], forwarding_context);
}

Status DeepSeekV41DSparkLayer::InjectKV(Tensor& kv_buffer, ForwardingContext& forwarding_context) {
  KLLM_CHECK_WITH_INFO(kv_buffer.dtype == TYPE_BF16, "DSparkInjectKV only supports bfloat16");

  const auto& model_input = forwarding_context.GetModelInput();
  // Packed batch is [DP0 | DP1 | ...]; raw_out_loc / positions are this DP only.
  // Slice the same range Dsv41Mqa uses, otherwise DP>0 writes the leading (other-DP) rows.
  const size_t attn_dp_group_id = model_input->attn_dp_group_id_;
  const size_t dp_token_offset = (attn_dp_group_id < model_input->attn_dp_group_offsets_.size())
                                     ? static_cast<size_t>(model_input->attn_dp_group_offsets_[attn_dp_group_id])
                                     : 0;
  const size_t dp_total_tokens = model_input->dp_context_tokens + model_input->dp_decode_tokens;

  // pd_v2 Prefill: report each DSpark stage after its SWA rows are written, so the completion
  // event is recorded on the same compute stream that produced them (stream-ordered). These
  // layers have compress_ratio == 0, so their SWA rows are the only state they contribute to
  // the transfer -- there is no compressor state for them.
  //
  // RecordLayerProgress does not start a transfer by itself: it records a cudaEvent for the
  // layer in the current batch's tracker slot and bumps that slot's max_recorded layer. The
  // tracker's monitor thread waits on the event and fires the dispatcher callback when it
  // completes; the dispatcher is what gates the transfer on every node-local layer.
  //
  // A CP rank with no local rows still takes part in the transfer — KV is replicated across CP
  // ranks and the dispatcher waits for every node-local layer — so the empty-shard return below
  // must report too, exactly like Dsv41Mqa.
  auto report_layer_progress = [&] {
    auto pd_v2_tracker = Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance();
    if (pd_v2_tracker->IsActive()) {
      pd_v2_tracker->RecordLayerProgress(forwarding_context.GetCurrentRank(), local_layer_idx_,
                                         forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    }
  };

  if (dp_total_tokens == 0) {
    report_layer_progress();
    return Status();
  }

  const size_t head_dim = kv_buffer.shape[1];
  Tensor kv_local = kv_buffer.GetView({dp_total_tokens, head_dim}, dp_token_offset * head_dim);

  KLLM_CHECK_WITH_INFO(kv_buffer.shape[0] >= dp_token_offset + dp_total_tokens,
                       "DSpark injection hidden rows do not match the current attention layout");
  const auto& shared = static_cast<DeepSeekV41SharedAttentionMeta&>(model_input->GetSharedAttentionMeta());
  const auto& meta = shared.mqa_v41.batch;
#ifdef ENABLE_KUNLUN
  const auto& layer = meta.layers->at(local_layer_idx_);
  void* kcache_ptr = layer.swa_cache;
  const int64_t swa_block_size = layer.swa_block_bytes;
  const int64_t num_blocks = layer.swa_blocks;
  const Tensor& positions_tensor = meta.positions_tensor;
#else
  // Per-layer SWA cache base ptr lives at slots [2 + local_layer_idx_].
  const auto& swa_cache_ptrs = shared.mqa_v41.layer_swa_kv_cache_ptr_tensor;
  KLLM_CHECK_WITH_INFO(local_layer_idx_ >= 0 && swa_cache_ptrs.shape.size() == 1 &&
                           2 + static_cast<size_t>(local_layer_idx_) < swa_cache_ptrs.shape[0],
                       fmt::format("DSpark layer {} is outside the SWA pointer table", local_layer_idx_));
  void* kcache_ptr = swa_cache_ptrs.GetPtr<void*>()[2 + local_layer_idx_];
  const int64_t swa_block_size = swa_cache_ptrs.GetPtr<int64_t>()[1];
  const int64_t num_blocks = swa_cache_ptrs.GetPtr<int64_t>()[0];
  // The merged batch meta carries the full-sequence positions for the rows this injection writes: under
  // PCP every rank replicates the SWA pool, so `batch` is bound over the CP group's whole gathered set,
  // and the late-layer tail binds its own compacted [tail_prefill | decode] rows. Positions and
  // raw_out_loc therefore always come from the same owner, in the same order and length.
  const Tensor& positions_tensor = meta.positions_tensor;
  KLLM_CHECK_WITH_INFO(positions_tensor.shape[0] >= dp_total_tokens,
                       fmt::format("DSpark injection positions ({}) shorter than dp_total_tokens ({})",
                                   positions_tensor.shape[0], dp_total_tokens));
  KLLM_CHECK_WITH_INFO(meta.raw_out_loc_tensor.shape[0] >= dp_total_tokens,
                       fmt::format("DSpark injection raw_out_loc ({}) shorter than dp_total_tokens ({})",
                                   meta.raw_out_loc_tensor.shape[0], dp_total_tokens));
  if (!forwarding_context.IsGraphCapturing()) {
    StreamWaitEvent(forwarding_context.GetContext()->device->GetPrimaryComputeStream(),
                    model_input->rotary_embedding_event);
  }
#endif
  const int32_t* raw_out_loc_ptr = meta.raw_out_loc_tensor.GetPtr<int32_t>();
  const int64_t* positions_ptr = positions_tensor.GetPtr<int64_t>();

  STATUS_CHECK_RETURN(dspark_layer_->ForwardInjectKV(
      kv_local.GetPtr<void>(), kv_norm_weight_.GetPtr<void>(), kcache_ptr, positions_ptr, cos_sin_cache_ptr_,
      raw_out_loc_ptr, layernorm_eps_, dp_total_tokens, swa_block_size, page_bits_, kv_cache_dtype_, num_blocks));

  // pd_v2 Prefill: report the layer after ForwardInjectKV wrote its prompt SWA rows. Those
  // rows are all a DSpark stage contributes to what Decode reads (compress_ratio == 0 means no
  // compressor state), and the report happens inside the epoch opened for this batch's main
  // forward. Dsv41Mqa skips these layers (pd_v2_progress_from_inject_), so this is their only
  // report -- without it the dispatcher never sees the node's last layer complete.
  //
  // This call only records an event; it does not check transfer readiness or start the send.
  // The tracker's monitor thread does that and fires the dispatcher callback.
  auto pd_v2_tracker = Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance();
  if (pd_v2_tracker->IsActive()) {
    pd_v2_tracker->RecordLayerProgress(forwarding_context.GetCurrentRank(), local_layer_idx_,
                                       forwarding_context.GetContext()->device->GetPrimaryComputeStream());
  }
  return Status();
}

}  // namespace ksana_llm
