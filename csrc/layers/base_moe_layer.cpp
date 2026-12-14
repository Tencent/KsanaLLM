/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/base_moe_layer.h"

#include <atomic>

#include "device/device_utils.h"
#include "models/base/forwarding_context.h"
#include "modules/ffn/shared_expert_layer.h"
#include "utils/logger.h"

namespace ksana_llm {

void BaseMoeLayer::SaveModelPerfTensor(const Tensor& tensor, const std::string& tensor_name) {
  if (model_perf_forwarding_context_ != nullptr) {
    model_perf_forwarding_context_->save_tensor(tensor, fmt::format("layer{}", params_.layer_idx), tensor_name);
  }
}

// Caller has already verified using_deepep_ && shared_expert_for_overlap_ &&
// overlap_forwarding_context_. Body is host-async: it only enqueues kernels onto
// secondary_stream and records an event; primary stream is untouched.
//
// This single implementation is shared by every MoE subclass (CutlassMoeLayer,
// HummingFp4MoeLayer, ...) by virtue of inheriting from BaseMoeLayer.
Status BaseMoeLayer::DispatchOverlapLaunchSharedExpert() {
  auto& secondary_stream = context_->device->GetSecondaryComputeStream();
  auto& sync_event = context_->device->GetComputeSyncEvent();

  // Cross-layer serialization: wait for the previous layer's SharedExpert
  // (recorded on the same sync_event) to release the parallel buffers before
  // we overwrite them. Mirrors the convention of the FULL-overlap path in the
  // model decoder layer's CommonMlp.
  StreamWaitEvent(secondary_stream, sync_event);

  LayerExecContext shared_expert_ctx(secondary_stream);
  Status st =
      shared_expert_for_overlap_->Forward(*overlap_hidden_in_, *overlap_reduce_buffer_, overlap_is_multi_token_forward_,
                                          *overlap_forwarding_context_, shared_expert_ctx);
  KLLM_CHECK_WITH_INFO(st.OK(), "BaseMoeLayer SBO: SharedExpert forward failed");

  // Mark SharedExpert completion. Model layer will StreamWaitEvent(primary,
  // sync_event) before consuming the SharedExpert output in Add.
  EventRecord(sync_event, secondary_stream);
  return Status();
}

#ifdef ENABLE_CUDA
void BaseMoeLayer::InitAttentionDataParallelFields(const RuntimeConfig& runtime_config) {
  attn_dp_atp_size_ = runtime_config.parallel_basic_config.attn_tensor_parallel_size;
  if (attn_dp_atp_size_ == 0) {
    attn_dp_atp_size_ = 1;
  }
  attn_dp_group_id_ = rank_ / attn_dp_atp_size_;
  attn_dp_rank_id_ = rank_ % attn_dp_atp_size_;
}

void BaseMoeLayer::InitExpertLoadMonitor(const RuntimeConfig& runtime_config, size_t expert_num, size_t ep_size) {
  if (!runtime_config.enable_expert_load_monitor) return;
  // MoeLayer/Humming override Init without BaseLayer::Init; derive these fields the same way.
  InitAttentionDataParallelFields(runtime_config);

  // Token-parallel MoE: every rank records its slice, DP head reports; otherwise only
  // the DP head records. Each DP group/node serves its own requests and reports separately.
  const bool is_token_parallel = IsTokenParallelMoeEnabled();
  const bool is_reporter = attn_dp_rank_id_ == 0;
  if (!is_token_parallel && !is_reporter) return;

  ExpertLoadMonitorConfig monitor_config;
  monitor_config.report_interval_ms = runtime_config.expert_load_monitor_interval_ms;
  monitor_config.top_n = runtime_config.expert_load_monitor_top_n;
  monitor_config.report_layer_details = runtime_config.expert_load_monitor_report_layer_details;
  // Only token-parallel MoE shards tokens across TP ranks and needs the sum; nullptr
  // otherwise disables aggregation (and avoids waiting on NCCL init in other paths).
  ncclComm_t tp_comm = is_token_parallel ? context_->device->ext->GetNCCLParam().nccl_comm : nullptr;

  expert_load_monitor_ = ExpertLoadMonitor::GetInstance();
  expert_load_monitor_->Configure(monitor_config, tp_comm, is_reporter, rank_, is_token_parallel);
  expert_load_monitor_->RegisterLayer(static_cast<int>(params_.layer_idx), static_cast<int>(expert_num),
                                      static_cast<int>(ep_size), context_->device->GetDeviceId());
}

void BaseMoeLayer::AggregateExpertLoadMonitor() {
  if (expert_load_monitor_ == nullptr) return;
  Stream& compute_stream = context_->device->GetPrimaryComputeStream();
  // Same stream as NcclAllReduceSumLayer: the collective must follow the communicator's
  // stream so every rank issues them in one order.
  Stream& aggregate_stream =
      context_->global->IsRunContextDecodeAndDecodeSerially() ? compute_stream : context_->device->GetCommStream();
  expert_load_monitor_->BeginForward(static_cast<int>(params_.layer_idx), compute_stream, aggregate_stream);
}

void BaseMoeLayer::RecordExpertLoadMonitor(const int32_t* topk_ids, size_t num_tokens) {
  if (expert_load_monitor_ == nullptr) return;
  if (IsTokenParallelMoeEnabled() && original_num_tokens_ == 0 && num_tokens > 0) {
    // SplitMoEInputByToken() sets original_num_tokens_ before ForwardT; without
    // it LocalTokenNum() returns 0 and this rank would silently record nothing.
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
      KLLM_LOG_WARNING << "ExpertLoadMonitor: RecordExpertLoadMonitor called before SplitMoEInputByToken; "
                          "token-parallel routes are not counted.";
    }
    return;
  }
  // Invariant: padding rows are zero-filled and still yield valid argmax expert ids, so
  // routes must be truncated to LocalTokenNum(num_tokens) * expert_topk.
  expert_load_monitor_->Record(params_.layer_idx, topk_ids,
                               static_cast<int>(LocalTokenNum(num_tokens) * params_.expert_topk),
                               context_->device->GetPrimaryComputeStream());
}
#endif

}  // namespace ksana_llm
