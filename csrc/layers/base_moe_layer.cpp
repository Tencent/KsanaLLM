/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/base_moe_layer.h"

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

}  // namespace ksana_llm
