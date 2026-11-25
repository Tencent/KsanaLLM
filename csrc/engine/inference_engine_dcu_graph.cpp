/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "engine/inference_engine.h"

#ifdef ENABLE_DCU
#  include <algorithm>
#  include <functional>
#  include <limits>
#  include <memory>
#  include <string>
#  include <vector>

#  include "pybind11/gil.h"

#  include "device/hygon/graph/dcu_graph_eligibility.h"
#  include "device/hygon/graph/graph_request_target.h"
#  include "device/hygon/graph/graph_shape.h"
#  include "utils/request.h"
#  include "utils/waiter.h"

namespace ksana_llm {

Status InferenceEngine::DoGraphStartupCapture() {
  RuntimeConfig runtime;
  BatchSchedulerConfig scheduler;
  STATUS_CHECK_RETURN(env_->GetRuntimeConfig(runtime));
  STATUS_CHECK_RETURN(env_->GetBatchSchedulerConfig(scheduler));
  const auto& config = runtime.graph_execution;
  if (!runtime.enable_cuda_graph || config.capture_policy != GraphCapturePolicy::STARTUP ||
      config.prefill_mode == GraphExecutionMode::DISABLED)
    return Status();
  const auto model = env_->GetBaseModelConfig();
  if (!model) return Status(RET_MODEL_INVALID, "No model configuration before Graph startup capture.");
  const auto eligibility = ResolveDcuGraphEligibility(*model, runtime, context_->global->IsStandalone());
  if (!eligibility.enabled) {
    KLLM_LOG_WARNING << "Skipping Graph startup capture; model uses eager: " << eligibility.reason;
    return Status();
  }
  if (scheduler.max_token_len < 2 || config.warmup_steps == std::numeric_limits<size_t>::max()) {
    return Status(RET_INVALID_ARGUMENT, "Graph startup requires max_token_len >= 2 and a finite warmup run count.");
  }
  constexpr size_t kMaxGroup = (size_t{1} << IdGenerator::kSubIdBits) - 1;
  const size_t max_batch = std::min(scheduler.max_batch_size, kMaxGroup);
  const size_t token_capacity =
      max_batch != 0 && scheduler.max_token_len > std::numeric_limits<size_t>::max() / max_batch
          ? std::numeric_limits<size_t>::max()
          : max_batch * scheduler.max_token_len;
  const bool automatic = config.startup_prefill_token_sizes.empty();
  std::vector<size_t> sizes;
  if (automatic) {
    sizes = GraphPiecewiseDensePrefillCaptureSizes(
        std::min({config.max_prefill_tokens, runtime.max_step_token_num,
                  GraphDensePrefillDefaultMaxCaptureTokens(scheduler.max_batch_size), token_capacity}));
  } else {
    for (size_t configured : config.startup_prefill_token_sizes) {
      const size_t bucket = GraphPrefillTokenBucket(configured);
      if (!GraphDensePrefillCaptureSupported(bucket) || bucket > config.max_prefill_tokens ||
          bucket > runtime.max_step_token_num) {
        return Status(RET_INVALID_ARGUMENT,
                      fmt::format("Graph startup token size {} exceeds its capture/buffer limit.", configured));
      }
      sizes.push_back(bucket);
    }
  }
  std::sort(sizes.begin(), sizes.end(), std::greater<size_t>());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (sizes.empty() || config.max_cached_programs == 0) {
    return Status(RET_INVALID_ARGUMENT, "Graph startup requires a nonempty capture table and program capacity.");
  }
  if (sizes.size() > config.max_cached_programs) {
    if (!automatic) return Status(RET_INVALID_ARGUMENT, "Explicit Graph startup table exceeds max_cached_programs.");
    sizes.resize(config.max_cached_programs);
    KLLM_LOG_INFO << "HIP graph startup table pruned to max_cached_programs=" << config.max_cached_programs;
  }
  std::vector<PiecewiseDensePrefillCaptureBatch> batches;
  for (size_t bucket : sizes) {
    auto batch = MakePiecewiseDensePrefillCaptureBatch(bucket, scheduler.max_token_len, max_batch);
    if (!batch.Valid()) {
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("Graph startup bucket {} cannot fit a uniform request group.", bucket));
    }
    batches.push_back(batch);
  }

  pybind11::gil_scoped_release release;
  const size_t run_count = config.warmup_steps + 1;
  size_t captured = 0;
  KLLM_LOG_INFO << "HIP graph startup capture begin: mode=piecewise, prefill_attention=dense_varlen"
                << ", capture_size_count=" << sizes.size() << ", warmup_steps=" << config.warmup_steps;
  for (const auto& batch : batches) {
    bool completed = true;
    for (size_t run = 0; run < run_count; ++run) {
      auto input = std::make_shared<KsanaPythonInput>();
      input->input_tokens.resize(batch.sequence_length);
      for (size_t i = 0; i < batch.sequence_length; ++i) input->input_tokens[i] = static_cast<int>(i % 100);
      input->sampling_config.max_new_tokens = 1;
      input->sampling_config.ignore_eos = true;
      input->sampling_config.num_return_sequences = static_cast<int>(batch.batch_size);
      input->request_target["logits"] = MakeGraphStartupCaptureRequestTarget();
      auto request = std::make_shared<Request>(input, std::make_shared<std::unordered_map<std::string, std::string>>());
      request->internal_warmup =
          run < config.warmup_steps ? InternalWarmupType::GRAPH_WARMUP : InternalWarmupType::GRAPH_CAPTURE;
      request->waiter = std::make_shared<Waiter>(1);
      request_queue_.Write({Status(), request});
      request->waiter->Wait();
      if (!request->finish_status.OK()) {
        // Only clean capture failures retain the normal eager path. Poisoned
        // contexts and execution/replay failures propagate and fail startup.
        if (!IsRecoverableGraphCaptureError(request->finish_status.GetCode())) return request->finish_status;
        KLLM_LOG_WARNING << "HIP graph startup bucket " << batch.token_bucket
                         << " uses eager after clean capture failure: " << request->finish_status.GetMessage();
        completed = false;
        break;
      }
    }
    if (completed) ++captured;
  }
  KLLM_LOG_INFO << "HIP graph startup capture complete: mode=piecewise, cached_bucket_count=" << captured
                << ", eager_bucket_count=" << batches.size() - captured;
  return Status();
}

}  // namespace ksana_llm
#endif
