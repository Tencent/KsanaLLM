/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/orchestration/composite_speculative_decoder.h"

#include <algorithm>
#include <string>
#include <unordered_set>

#include "fmt/format.h"
#include "runtime/executor_infer_request.h"
#include "runtime/generation_controller.h"
#include "runtime/schedule_output.h"
#include "runtime/speculative/common/draft_generator_interface.h"
#include "utils/logger.h"

namespace ksana_llm {

void CompositeSpeculativeDecoder::Register(std::unique_ptr<SpeculativeDecoderInterface> decoder) {
  if (!decoder) {
    KLLM_LOG_WARNING << "CompositeSpeculativeDecoder::Register called with null decoder";
    return;
  }
  KLLM_LOG_INFO << "Registered decoder: " << decoder->GetName();
  decoders_.push_back(std::move(decoder));
}

SpecSchedulingInfo CompositeSpeculativeDecoder::GetAggregatedSchedulingInfo() const {
  SpecSchedulingInfo aggregated;
  for (const auto& decoder : decoders_) {
    auto info = decoder->GetSchedulingInfo();
    aggregated.extra_kv_tokens += info.extra_kv_tokens;
    aggregated.extra_token_capacity += info.extra_token_capacity;
    aggregated.workload_multiplier += info.workload_multiplier;
  }
  return aggregated;
}

void CompositeSpeculativeDecoder::BeforeForward(SpecContext& ctx) {
  for (auto& decoder : decoders_) {
    decoder->BeforeForward(ctx);
  }
}

void CompositeSpeculativeDecoder::ExecuteForward(SpecContext& ctx) {
  for (auto& decoder : decoders_) {
    decoder->ExecuteForward(ctx);
  }
}

void CompositeSpeculativeDecoder::AfterForward(SpecContext& ctx) {
  for (auto& decoder : decoders_) {
    decoder->AfterForward(ctx);
  }
}

void CompositeSpeculativeDecoder::Verify(SpecContext& ctx) {
  for (auto& decoder : decoders_) {
    decoder->Verify(ctx);
  }
}

void CompositeSpeculativeDecoder::PreMainForward(SpecContext& ctx) {
  for (auto& decoder : decoders_) {
    decoder->PreMainForward(ctx);
    if (!ctx.execution_status.OK()) return;
  }
}

void CompositeSpeculativeDecoder::Shutdown() {
  for (auto& decoder : decoders_) {
    decoder->Shutdown();
  }
}

void CompositeSpeculativeDecoder::FillMiddlePrefillCache(
    std::vector<std::shared_ptr<ExecutorInferRequest>>& running_reqs, const std::vector<int64_t>& middle_req_ids,
    HiddenUnitDeviceBuffer* hidden_unit, std::shared_ptr<ScheduleOutput> schedule_output) {
  if (middle_req_ids.empty() || hidden_unit == nullptr || schedule_output == nullptr || decoders_.empty()) {
    return;
  }
  std::unordered_set<int64_t> middle_ids(middle_req_ids.begin(), middle_req_ids.end());
  std::vector<std::shared_ptr<ExecutorInferRequest>> middle_reqs;
  middle_reqs.reserve(middle_ids.size());
  for (const auto& req : running_reqs) {
    if (middle_ids.count(req->req_id) != 0) {
      middle_reqs.push_back(req);
    }
  }
  for (auto& decoder : decoders_) {
    const Status fill_status = decoder->FillPrefillCache(middle_reqs, hidden_unit, schedule_output);
    // The middle-chunk NextN fill is an optimization. A per-request data condition (for example the fill's write
    // position not matching its token bookkeeping) must cost only this step's prefetch: never the whole serving
    // process. Escalating it here took every rank down under load. The decoder now reports those conditions as a
    // Status instead of throwing, so no exception boundary is needed here.
    if (!fill_status.OK()) {
      KLLM_LOG_ERROR << fmt::format("{} prefill cache fill skipped: {}", decoder->GetName(),
                                    fill_status.GetMessage());
    }
  }
}

void CompositeSpeculativeDecoder::HandlePostprocess(std::vector<std::shared_ptr<ExecutorInferRequest>>& all_reqs,
                                                    HiddenUnitDeviceBuffer* hidden_unit,
                                                    std::shared_ptr<ScheduleOutput> schedule_output,
                                                    GenerationController* generation_controller,
                                                    const std::vector<int64_t>* frozen_middle_prefill_req_ids) {
  std::vector<std::shared_ptr<ExecutorInferRequest>> filtered_reqs;
  auto completion_context = SpecContext::ForMtp(&all_reqs, hidden_unit, schedule_output, nullptr);
  // Complete after request/context restoration, including an empty batch or an exception.
  struct Completion {
    CompositeSpeculativeDecoder& decoder;
    SpecContext& context;
    ~Completion() { decoder.AfterForward(context); }
  } completion{*this, completion_context};

  if (frozen_middle_prefill_req_ids != nullptr && !frozen_middle_prefill_req_ids->empty()) {
    FillMiddlePrefillCache(all_reqs, *frozen_middle_prefill_req_ids, hidden_unit, schedule_output);
  }
  auto* running_reqs = &all_reqs;
  if (frozen_middle_prefill_req_ids != nullptr && !frozen_middle_prefill_req_ids->empty()) {
    std::unordered_set<int64_t> middle_ids(frozen_middle_prefill_req_ids->begin(),
                                           frozen_middle_prefill_req_ids->end());
    filtered_reqs.reserve(all_reqs.size() - std::min(all_reqs.size(), middle_ids.size()));
    for (const auto& req : all_reqs) {
      if (middle_ids.count(req->req_id) != 0) {
        req->generated_tokens.clear();
        req->spec_state.accepted_tokens.clear();
        req->spec_state.draft_tokens.clear();
        continue;
      }
      filtered_reqs.push_back(req);
    }
    running_reqs = &filtered_reqs;
    if (schedule_output) {
      schedule_output = std::make_shared<ScheduleOutput>(*schedule_output);
      schedule_output->executor_running_reqs = filtered_reqs;
    }
  }
  // Step 1: UpdateGenerationState clears stale structured generator state.
  if (generation_controller) {
    generation_controller->UpdateGenerationState(*running_reqs);
  }

  // Clear stale draft_tokens left over from split-fuse intermediate prefill steps.
  // Must run BEFORE VerifyDraftTokens (RCA 2026-07-21).
  for (auto& req : *running_reqs) {
    if (req->spec_state.forwarding_tokens_draft_num == 0) {
      req->spec_state.draft_tokens.clear();
    }
  }

  // Step 2: Verify draft tokens against sampling results. This also moves
  // sampling_result_tokens into generated_tokens even when no speculative
  // decoder is registered (see DefaultFilterDraftTokens fallback below) —
  // it must always run, regardless of decoders_.empty().
  VerifyDraftTokens(*running_reqs);

  // The remaining steps (generate draft tokens for the next decode step, and
  // execute the speculative forward pass) only apply when decoders are registered.
  if (decoders_.empty()) return;

  // Step 3: Generate draft tokens for the next decode step.
  {
    // Decoders write draft tokens directly into req->spec_state.draft_tokens;
    // the ctx.output field in ForDraftGen is unused (pass nullptr).
    SpecContext ctx = SpecContext::ForDraftGen(running_reqs, nullptr);
    for (auto& req : *ctx.reqs) {
      KLLM_LOG_DEBUG << "Before BeforeForward: req_id=" << req->req_id
                     << ", draft_tokens.size=" << req->spec_state.draft_tokens.size();
    }
    BeforeForward(ctx);
    for (auto& req : *ctx.reqs) {
      KLLM_LOG_DEBUG << "After BeforeForward: req_id=" << req->req_id
                     << ", draft_tokens.size=" << req->spec_state.draft_tokens.size()
                     << ", spec=" << req->spec_state.draft_tokens.spec.size();
    }
  }

  // Step 4: Update sampling_token_num for scheduling/workload estimation.
  for (auto& req : *running_reqs) {
    size_t draft_token_num = req->spec_state.draft_tokens.size();
    req->sampling_token_num = kStepGenerateTokenNum + draft_token_num;
  }

  // Step 5: Execute speculative forward pass (MTP/DSpark decode).
  // hidden_unit shape and dtype are set by the caller (ModelRunner::HandlePostprocess).
  {
    completion_context.reqs = running_reqs;
    completion_context.schedule_output = schedule_output;
    ExecuteForward(completion_context);
  }
}

void CompositeSpeculativeDecoder::VerifyDraftTokens(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs) {
  KLLM_LOG_DEBUG << "VerifyDraftTokens: decoders=" << decoders_.size() << ", reqs=" << reqs.size();

  // Save draft token count before filtering (some filter implementations may clear draft_tokens).
  std::vector<size_t> pre_filter_draft_counts;
  pre_filter_draft_counts.reserve(reqs.size());
  for (const auto& req : reqs) {
    pre_filter_draft_counts.push_back(req->spec_state.draft_tokens.size());
  }

  // If specific decoders are registered, delegate to their Verify().
  if (!decoders_.empty()) {
    for (auto& req : reqs) {
      for (auto& decoder : decoders_) {
        // Build a single-request context for each decoder.
        std::vector<std::shared_ptr<ExecutorInferRequest>> single_req = {req};
        auto ctx = SpecContext::ForVerify(&single_req);
        decoder->Verify(ctx);
      }
    }
  } else {
    // Fallback: use the default verification logic for all requests.
    for (auto& req : reqs) {
      DefaultFilterDraftTokens(req);
    }
  }

  // Collect per-position hit-rate statistics and log aggregate every 10 seconds.
  CollectAndLogDraftHitStats(reqs, pre_filter_draft_counts);
}

bool CompositeSpeculativeDecoder::AreAllCompatible() const {
  for (size_t i = 0; i < decoders_.size(); ++i) {
    for (size_t j = i + 1; j < decoders_.size(); ++j) {
      // Compatibility is a pairwise contract. Checking both directions prevents a permissive decoder (MTP currently
      // accepts every peer) from masking a stricter decoder that must run alone.
      if (!decoders_[i]->IsCombinableWith(decoders_[j].get()) ||
          !decoders_[j]->IsCombinableWith(decoders_[i].get())) {
        KLLM_LOG_WARNING << "Decoders " << decoders_[i]->GetName() << " and " << decoders_[j]->GetName()
                         << " are incompatible";
        return false;
      }
    }
  }
  return true;
}

void CompositeSpeculativeDecoder::CollectAndLogDraftHitStats(
    const std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
    const std::vector<size_t>& pre_filter_draft_counts) {
  // Accumulate per-position hit/draft counts across all requests in this batch.
  static std::vector<std::pair<size_t, size_t>> accumulated;
  for (size_t i = 0; i < reqs.size(); ++i) {
    const size_t draft_num = pre_filter_draft_counts[i];
    if (draft_num == 0) continue;
    const size_t hit_num = reqs[i]->spec_state.accepted_tokens.size();
    if (accumulated.size() < draft_num) accumulated.resize(draft_num);
    for (size_t pos = 0; pos < draft_num; ++pos) {
      accumulated[pos].first += (pos < hit_num ? 1 : 0);
      accumulated[pos].second += 1;
    }
  }

  // Aggregate INFO log every 10 seconds.
  constexpr size_t kReportIntervalMs = 10000;
  static IntervalLogger interval_logger(kReportIntervalMs);
  if (interval_logger.ShouldLog()) {
    size_t agg_hit = 0, agg_draft = 0;
    std::string per_index_str;
    for (const auto& [hit, draft] : accumulated) {
      agg_hit += hit;
      agg_draft += draft;
      if (!per_index_str.empty()) per_index_str += ", ";
      per_index_str += fmt::format("{:.1f}%", draft > 0 ? hit * 100.f / draft : 0.f);
    }
    KLLM_LOG_INFO << fmt::format(
        "Draft hit rate: {:.1f}%, Hit tokens: {}, Draft tokens: {}; Per draft token hit rate: [{}]",
        agg_draft > 0 ? agg_hit * 100.f / agg_draft : 0.f, agg_hit, agg_draft, per_index_str);
    accumulated.clear();
  }
}

}  // namespace ksana_llm
