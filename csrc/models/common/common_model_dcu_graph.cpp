/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "models/common/common_model.h"

#ifdef ENABLE_DCU
#  include <algorithm>
#  include <memory>
#  include <vector>

#  include "device/device_utils.h"
#  include "device/hygon/graph/dcu_graph_eligibility.h"
#  include "device/hygon/graph/graph_executor.h"
#  include "device/hygon/graph/graph_request_target.h"
#  include "device/hygon/graph/graph_shape.h"
#  include "kernels/hygon/attention_kernel_wrapper.h"
#  include "profiler/profile_event.h"
#  include "utils/logger.h"
#  include "utils/request.h"

namespace ksana_llm {

void CommonModel::InitDcuGraph() {
  STATUS_CHECK_FAILURE(ValidateDcuGraphConfig(runtime_config_));
  const auto eligibility =
      ResolveDcuGraphEligibility(*base_model_config_, runtime_config_, context_->global->IsStandalone());
  if (eligibility.enabled) {
    graph_executor_ = std::make_unique<GraphExecutor>(runtime_config_.graph_execution, CreateDeviceGraphBackend());
    KLLM_LOG_INFO << "DCU Graph enabled: cache-free GPT-MoE startup PIECEWISE prefill";
  } else if (eligibility.requested) {
    KLLM_LOG_WARNING << "DCU Graph uses eager execution: " << eligibility.reason;
  }
}

Status CommonModel::ForwardLayersWithDcuGraph(std::vector<ForwardRequest>& requests, RunMode run_mode,
                                              size_t model_input_slot) {
  const auto& input = forwarding_context_->GetModelInput();
  auto& residual = GetHiddenUnitBufferTensors(*forwarding_context_);
  const size_t actual_tokens = residual.empty() || residual[0].shape.empty() ? 0 : residual[0].shape[0];
  auto forward = [&](size_t padded_tokens) {
    const std::string event = ProfileEvent::IsEnabled()
                                  ? fmt::format("CommonModel.LayerForward_bs={}_tokens={}_padded_tokens={}",
                                                requests.size(), actual_tokens, padded_tokens)
                                  : "CommonModel.LayerForward";
    PROFILE_EVENT_SCOPE(layer_forward, event, forwarding_context_->GetCurrentRank());
    return LayerForward(*forwarding_context_, run_mode);
  };
  const bool startup = !requests.empty() && std::all_of(requests.begin(), requests.end(), [](const auto& req) {
    return req.internal_warmup != InternalWarmupType::NONE;
  });
  const bool require_program = std::any_of(requests.begin(), requests.end(), [](const auto& req) {
    return req.internal_warmup == InternalWarmupType::GRAPH_CAPTURE;
  });
  const bool targets_compatible = std::all_of(requests.begin(), requests.end(), [](const auto& req) {
    return IsGraphCompatibleRequestTarget(req.request_target);
  });
  const size_t bucket = GraphPrefillTokenBucket(actual_tokens);
  const bool prefill_only = input->multi_token_request_num > 0 && input->single_token_request_num == 0;
  const bool eligible =
      graph_executor_ && !runtime_config_.is_profile_mode && run_mode == RunMode::kMain && targets_compatible &&
      prefill_only && !input->use_cache && graph_executor_->EnabledFor(actual_tokens) &&
      GraphDensePrefillCaptureSupported(actual_tokens) &&
      bucket <= runtime_config_.graph_execution.max_prefill_tokens && bucket <= runtime_config_.max_step_token_num;
  if (!eligible) {
    if (require_program) return Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED, "Startup shape requires eager execution.");
    const size_t rounds = runtime_config_.is_profile_mode ? g_profile_layer_forwarding_round : 1;
    for (size_t i = 0; i < rounds; ++i) {
      STATUS_CHECK_RETURN(forward(actual_tokens));
    }
    return Status();
  }

  GraphExecuteRequest graph_request;
  graph_request.actual_tokens = actual_tokens;
  graph_request.bucket_tokens = bucket;
  graph_request.input_slot = model_input_slot;
  graph_request.startup_capture = startup;
  graph_request.native_stream = reinterpret_cast<void*>(context_->device->GetPrimaryComputeStream().Get());

  const auto actual_shape = residual[0].shape;
  const auto cu_shape = input->graph_dp_prefill_cu_seqlens_int32_tensor.shape;
  const bool precomputed = input->use_precomputed_dense_cu_seqlens;
  auto* metrics = forwarding_context_->current_forward_metrics;
  auto restore = [&]() {
    residual[0].shape = actual_shape;
    input->graph_dp_prefill_cu_seqlens_int32_tensor.shape = cu_shape;
    input->use_precomputed_dense_cu_seqlens = precomputed;
    forwarding_context_->current_forward_metrics = metrics;
  };

  Status status;
  try {
    // Replay also needs current eager attention metadata. Preparing it must be
    // outside Execute: a cache hit does not re-enter the model workload.
    auto& stream = context_->device->GetPrimaryComputeStream();
    StreamWaitEvent(stream, input->kvcache_offset_event);
    const size_t offset_count = input->dp_multi_token_request_num + 1;
    input->graph_dp_prefill_cu_seqlens_int32_tensor.shape = {offset_count};
    input->use_precomputed_dense_cu_seqlens = true;
    InvokeDensePrefillCuSeqlens(input->dp_prefill_q_offset_uint64_tensor.GetPtr<size_t>(),
                                input->graph_dp_prefill_cu_seqlens_int32_tensor.GetPtr<int32_t>(), offset_count,
                                stream.Get());
    const size_t row_bytes = actual_shape[1] * GetTypeSize(residual[0].dtype);
    if (bucket > actual_tokens) {
      MemsetAsync(residual[0].GetPtr<uint8_t>() + actual_tokens * row_bytes, 0, (bucket - actual_tokens) * row_bytes,
                  stream);
    }
    residual[0].shape[0] = bucket;
    forwarding_context_->current_forward_metrics = nullptr;
    status = graph_executor_->Execute(
        graph_request, [&]() { return forward(bucket); },
        [&]() {
          restore();
          return forward(actual_tokens);
        });
    restore();
  } catch (...) {
    restore();
    forwarding_context_->SetIsForwardingLayers(false);
    throw;
  }
  if (status.OK() && require_program && !graph_executor_->HasProgram(graph_request)) {
    return Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED, "Startup request completed without a captured PIECEWISE program.");
  }
  return status;
}

}  // namespace ksana_llm
#endif
