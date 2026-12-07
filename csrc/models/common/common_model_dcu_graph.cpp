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
#  include "modules/attention/gated_deltanet_attention.h"
#  include "profiler/profile_event.h"
#  include "utils/logger.h"
#  include "utils/request.h"

namespace ksana_llm {

bool CommonModel::SupportsBf16GreedyLogits() const {
  return runtime_config_.inter_data_type == TYPE_BF16 && base_model_config_->gdn != nullptr &&
         (base_model_config_->type == "qwen3_5_moe" || base_model_config_->type == "qwen3_5_moe_text");
}

namespace {

std::vector<size_t> DecodeGraphQueryShape(const ModelInput& input) {
  std::vector<size_t> shape;
  for (const auto& meta : input.page_metas) {
    KLLM_CHECK_WITH_INFO(meta->block_table.shape.size() == 2, "Decode graph requires a two-dimensional KV table.");
    shape.insert(shape.end(), {meta->q_seq_len, meta->dp_reqs.size(), meta->block_table.shape[1]});
  }
  return shape;
}

// Shape/metrics are host views. Restore them on every return, including failed capture.
class ScopedDecodeGraphState {
 public:
  ScopedDecodeGraphState(ForwardingContext& context, size_t sequence_bucket)
      : context_(context),
        shape_(context.GetAttentionForwardContext().forward_shape.shape),
        saved_shape_(shape_),
        metrics_(context.current_forward_metrics) {
    context_.current_forward_metrics = nullptr;
    if (shape_.size() > 4) shape_[4] = sequence_bucket;
  }
  ~ScopedDecodeGraphState() {
    shape_ = saved_shape_;
    context_.current_forward_metrics = metrics_;
  }

 private:
  ForwardingContext& context_;
  std::vector<size_t>& shape_;
  std::vector<size_t> saved_shape_;
  ForwardPerfMetrics* metrics_;
};

}  // namespace

void CommonModel::InitDcuGraph() {
  STATUS_CHECK_FAILURE(ValidateDcuGraphConfig(runtime_config_));
  const auto eligibility =
      ResolveDcuGraphEligibility(*base_model_config_, runtime_config_, context_->global->IsStandalone());
  if (eligibility.enabled) {
    graph_executor_ = std::make_unique<GraphExecutor>(runtime_config_.graph_execution, CreateDeviceGraphBackend());
    KLLM_LOG_INFO << "DCU Graph enabled: decode_mode=" << static_cast<int>(runtime_config_.graph_execution.decode_mode)
                  << ", prefill_mode=" << static_cast<int>(runtime_config_.graph_execution.prefill_mode);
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
  const bool decode_only = input->single_token_request_num > 0 && input->multi_token_request_num == 0;
  if (graph_executor_ && !runtime_config_.is_profile_mode && run_mode == RunMode::kMain && targets_compatible &&
      decode_only &&
      graph_executor_->EnabledFor(GraphExecutionStage::DECODE, actual_tokens, input->dp_single_token_request_num)) {
    std::lock_guard<std::mutex> lock(graph_executor_mutex_);
    if (runtime_config_.parallel_basic_config.tensor_parallel_size > 1) {
      auto& communicator = forwarding_context_->GetModelCommunicator();
      if (!communicator || !communicator->PrepareDecodeGraphCollective())
        return Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED,
                      "Qwen TP2 decode graph requires initialized custom collectives.");
    }
    auto& stream = context_->device->GetPrimaryComputeStream();
    StreamWaitEvent(stream, input->kvcache_offset_event);
    StreamWaitEvent(stream, input->rotary_embedding_event);
    const size_t sequence_bucket = GraphSequenceLengthBucket(input->single_token_request_max_tokens);
    ScopedDecodeGraphState restore(*forwarding_context_, sequence_bucket);
    GraphExecuteRequest request;
    request.stage = GraphExecutionStage::DECODE;
    request.mode = runtime_config_.graph_execution.decode_mode;
    if (runtime_config_.dflash_config != nullptr) {
      request.workload = GraphWorkload::DFLASH_TARGET_VERIFY;
    } else if (runtime_config_.mtp_step_num > 0) {
      request.workload = GraphWorkload::MTP_TARGET_VERIFY;
    }
    request.actual_tokens = request.bucket_tokens = actual_tokens;
    request.batch_size = input->dp_single_token_request_num;
    request.sequence_bucket = sequence_bucket;
    request.input_slot = model_input_slot;
    request.query_shape = DecodeGraphQueryShape(*input);
    request.startup_capture = startup;
    request.native_stream = reinterpret_cast<void*>(stream.Get());
    // Task selection is per forward, so neither it nor its H2D source address may be frozen in a FULL graph.
    // Keep baseline restore/publish semantics while retaining graph replay for all decoder layers.
    auto* shared = dynamic_cast<Qwen35SharedAttentionMeta*>(input->shared_attention_meta.get());
    struct SnapshotScope {
      Qwen35SharedAttentionMeta* meta;
      bool previous;
      ~SnapshotScope() {
        if (meta != nullptr) meta->snapshot_tasks_outside_graph = previous;
      }
    } scope{shared, shared != nullptr && shared->snapshot_tasks_outside_graph};
    if (shared != nullptr) {
      shared->snapshot_tasks_outside_graph = true;
      ExecuteGdnSnapshotTasks(*shared, true, stream);
    }
    Status status = graph_executor_->Execute(
        request, [&]() { return forward(actual_tokens); }, [&]() { return forward(actual_tokens); });
    if (status.OK() && shared != nullptr) ExecuteGdnSnapshotTasks(*shared, false, stream);
    return status;
  }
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

  std::lock_guard<std::mutex> lock(graph_executor_mutex_);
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

bool CommonModel::RequiresSerializedMtpForward() const {
  return base_model_config_->gdn != nullptr &&
         (base_model_config_->type == "qwen3_5_moe" || base_model_config_->type == "qwen3_5_moe_text") &&
         context_->global->GetTensorParallelSize() > 1;
}

bool CommonModel::RequiresSuccessfulMtpForward() const {
  return base_model_config_->gdn != nullptr &&
         (base_model_config_->type == "qwen3_5_moe" || base_model_config_->type == "qwen3_5_moe_text");
}

Status CommonModel::ExecuteMtpDraftLayer(ForwardingContext& context, const std::function<Status()>& eager) {
  const auto& input = context.GetModelInput();
  auto& residual = GetHiddenUnitBufferTensors(context);
  const size_t tokens = residual.empty() || residual[0].shape.empty() ? 0 : residual[0].shape[0];
  const size_t batch = input->dp_single_token_request_num;
  if (!graph_executor_ || runtime_config_.is_profile_mode || input->multi_token_request_num != 0 ||
      runtime_config_.graph_execution.capture_policy != GraphCapturePolicy::LAZY ||
      !graph_executor_->EnabledFor(GraphExecutionStage::DECODE, tokens, batch))
    return eager();
  std::lock_guard<std::mutex> lock(graph_executor_mutex_);
  if (runtime_config_.parallel_basic_config.tensor_parallel_size > 1) {
    auto& communicator = context.GetModelCommunicator();
    if (!communicator || !communicator->PrepareDecodeGraphCollective())
      return Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED, "Qwen TP2 draft graph requires initialized custom collectives.");
  }
  auto& stream = context_->device->GetPrimaryComputeStream();
  StreamWaitEvent(stream, input->kvcache_offset_event);
  StreamWaitEvent(stream, input->rotary_embedding_event);
  ScopedDecodeGraphState restore(context, GraphSequenceLengthBucket(input->single_token_request_max_tokens));
  GraphExecuteRequest request;
  request.stage = GraphExecutionStage::DECODE;
  request.mode = GraphExecutionMode::PIECEWISE;
  request.workload = GraphWorkload::MTP_DRAFT;
  request.actual_tokens = request.bucket_tokens = tokens;
  request.batch_size = batch;
  request.input_slot = context.GetActiveModelInputSlot();
  request.native_stream = reinterpret_cast<void*>(stream.Get());
  return graph_executor_->Execute(request, eager, eager);
}

}  // namespace ksana_llm
#endif
