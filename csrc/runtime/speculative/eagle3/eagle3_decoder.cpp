/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/eagle3/eagle3_decoder.h"

#include <algorithm>

#include "executor/model_builder.h"
#include "executor/model_executor.h"
#include "executor/model_sampler.h"
#include "models/base/forwarding_context.h"
#include "models/base/model_delegate.h"
#include "runtime/executor_infer_request.h"
#include "runtime/model_input.h"
#include "runtime/model_output.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "runtime/speculative/mtp/mtp_gather_index_builder.h"
#include "runtime/speculative/mtp/mtp_state_guard.h"
#include "utils/logger.h"
#include "utils/waiter.h"

namespace ksana_llm {
namespace {

// PreMainForward arms the waiter and leaves the gather builder installed for the full main->draft sequence. This
// guard guarantees both resources are released even when a model or sampler error exits the loop early.
class Eagle3ForwardCompletionGuard {
 public:
  Eagle3ForwardCompletionGuard(ForwardingContext* forwarding_context, std::shared_ptr<Waiter> waiter, bool notify)
      : forwarding_context_(forwarding_context), waiter_(std::move(waiter)), notify_(notify) {}

  ~Eagle3ForwardCompletionGuard() noexcept {
    if (forwarding_context_) {
      auto& model_input = forwarding_context_->GetModelInput();
      if (model_input) {
        model_input->SetExternalGatherIdxBuilder(nullptr);
      }
    }
    if (notify_ && waiter_) {
      waiter_->Notify();
    }
  }

 private:
  ForwardingContext* forwarding_context_;
  std::shared_ptr<Waiter> waiter_;
  bool notify_;
};

}  // namespace

Eagle3Decoder::Eagle3Decoder(size_t step_num, bool serialize_main_draft, ModelDelegate* model_delegate,
                             std::mutex* infer_req_mutex)
    : step_num_(step_num),
      serialize_main_draft_(serialize_main_draft),
      model_delegate_(model_delegate),
      infer_req_mutex_(infer_req_mutex),
      previous_draft_done_(std::make_shared<Waiter>(0)) {
  KLLM_LOG_INFO << "Eagle3Decoder created: step_num=" << step_num_
                << ", serialize_main_draft=" << serialize_main_draft_;
}

Eagle3Decoder::~Eagle3Decoder() { Shutdown(); }

SpecSchedulingInfo Eagle3Decoder::ComputeSchedulingInfo(size_t step_num) {
  SpecSchedulingInfo info;
  info.extra_kv_tokens = step_num;
  info.extra_token_capacity = step_num - std::min(step_num, size_t{1});
  info.workload_multiplier = step_num;
  return info;
}

SpecSchedulingInfo Eagle3Decoder::GetSchedulingInfo() const { return ComputeSchedulingInfo(step_num_); }

Status Eagle3Decoder::ExecuteForward(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                     HiddenUnitDeviceBuffer* hidden_unit,
                                     std::shared_ptr<ScheduleOutput> schedule_output, ModelExecutor* model_executor,
                                     ModelSampler* model_sampler, ModelBuilder* model_builder) {
  ForwardingContext* forwarding_context = model_delegate_->GetForwardingContext();
  // Construct before every early return: a serialized main forward has already Reset(1), so failing to notify here
  // would permanently block the next iteration.
  Eagle3ForwardCompletionGuard completion_guard(forwarding_context, previous_draft_done_, serialize_main_draft_);
  if (step_num_ == 0 || reqs.empty()) {
    return Status();
  }

  std::lock_guard<std::mutex> lock(*infer_req_mutex_);
  // EAGLE3 mutates the same four request fields as MTP while chaining sampled tokens. Reusing the established guard
  // keeps success, Status-error and exception exits behaviorally identical to the other model-backed decoder.
  MtpStateGuard state_guard(reqs);

  for (auto& infer_req : reqs) {
    infer_req->spec_state.draft_tokens.clear();
    infer_req->forwarding_tokens.resize(infer_req->forwarding_tokens.size() -
                                        infer_req->spec_state.forwarding_tokens_draft_num +
                                        infer_req->spec_state.accepted_tokens.size());
    infer_req->forwarding_tokens.insert(infer_req->forwarding_tokens.end(), infer_req->generated_tokens.begin(),
                                        infer_req->generated_tokens.end());
    infer_req->forwarding_tokens.erase(infer_req->forwarding_tokens.begin());
    infer_req->sampling_token_num = kStepGenerateTokenNum;
  }

  for (size_t draft_step = 0; draft_step < step_num_; ++draft_step) {
    auto model_input = std::make_shared<NewModelInput>();
    // EAGLE3 uses the complete model pipeline (unlike MTP's DraftModelInterface path) because DeepSeekV3Model owns
    // target auxiliary capture, draft attention and the independent draft lm_head.
    STATUS_CHECK_RETURN(model_builder->BuildModelInput(schedule_output, model_input, RunMode::kNextN,
                                                       ModelBuilder::RequestOrderPolicy::kOffsetsOnly));

    auto model_output = std::make_shared<NewModelOutput>();
    // Draft step 0 consumes the target's freshly captured aux hidden (fc over 3H); later steps chain from the
    // previous step's own output (H). Set it here, before Forward, so both the kContext and kDecode sub-forwards
    // of this step agree -- on KUNLUN a per-sub-forward flip would leave the two halves disagreeing mid-step.
    model_delegate_->SetDraftConsumesAux(draft_step == 0);
    STATUS_CHECK_RETURN(model_executor->Forward(model_input, hidden_unit, model_output));

    auto sampling_output = std::make_shared<SamplingOutput>();
    STATUS_CHECK_RETURN(model_sampler->Sampling(model_output, sampling_output));

    for (auto& infer_req : reqs) {
      infer_req->spec_state.draft_tokens.mtp.emplace_back(infer_req->sampling_result_tokens.back());
      if (draft_step + 1 < step_num_) {
        infer_req->kv_cached_token_num = infer_req->forwarding_tokens.size();
        infer_req->prefix_cache_len = infer_req->kv_cached_token_num;
        infer_req->forwarding_tokens.emplace_back(infer_req->spec_state.draft_tokens.mtp.back());
        infer_req->sampling_result_tokens.clear();
      }
    }
  }

  // Keep the generated draft tokens and final sampling state.
  state_guard.MarkComplete();
  return Status();
}

void Eagle3Decoder::PrepareForMainForward(ForwardingContext& forwarding_context) {
  auto* forwarding_buffers = forwarding_context.GetForwardingBuffers();
  if (!forwarding_buffers) return;

  // EAGLE3 and MTP select the same per-request hidden rows. Reuse the position-only builder rather than duplicating
  // the index math merely because the selected hidden buffer belongs to a different model component.
  if (!gather_index_builder_) {
    gather_index_builder_ = std::make_unique<MtpGatherIndexBuilder>(
        forwarding_buffers->runtime_config.max_step_token_num, forwarding_context.GetContext(),
        forwarding_context.GetCurrentRank());
  }
  forwarding_context.GetModelInput()->SetExternalGatherIdxBuilder(gather_index_builder_.get());
  // Drop positions recorded during the previous scheduling step. On KUNLUN each stage updates the map in place
  // (no swap), so without a reset a request absent from this step could keep a stale position.
  gather_index_builder_->Clear();
}

void Eagle3Decoder::Shutdown() {
  if (previous_draft_done_) {
    previous_draft_done_->Stop();
  }
}

}  // namespace ksana_llm
