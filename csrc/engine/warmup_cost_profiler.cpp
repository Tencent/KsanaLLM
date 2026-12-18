/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "engine/warmup_cost_profiler.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "profiler/timer.h"
#include "runtime/infer_request.h"
#include "utils/logger.h"
#include "utils/request.h"
#include "utils/waiter.h"

namespace ksana_llm {

namespace {

std::shared_ptr<InferRequest> BuildInferRequest(const std::vector<int>& input_tokens, size_t prefix_token_len,
                                                size_t block_token_num, const std::shared_ptr<Waiter>& waiter,
                                                std::shared_ptr<KsanaPythonInput>& out_python_input,
                                                std::shared_ptr<Request>& out_request) {
  auto python_input = std::make_shared<KsanaPythonInput>();
  python_input->sampling_config.ignore_eos = true;
  python_input->sampling_config.max_new_tokens = 1;
  KLLM_CHECK(input_tokens.size() > prefix_token_len);
  const auto draft_begin = input_tokens.begin() + prefix_token_len + kStepGenerateTokenNum;
  python_input->input_tokens.assign(input_tokens.begin(), draft_begin);

  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(python_input, req_ctx);
  req->waiter = waiter;

  auto infer_req = std::make_shared<InferRequest>(req, 0);
  infer_req->block_token_num = block_token_num;
  // Seed internal MTP drafts so the target pass samples every query position.
  // User-provided drafts may be disabled independently of DSpark.
  infer_req->draft_tokens.mtp.assign(draft_begin, input_tokens.end());

  out_python_input = python_input;
  out_request = req;

  return infer_req;
}

}  // namespace

void WarmupCostProfiler::Init(std::shared_ptr<ScheduleProcessorInterface> schedule_processor,
                              std::shared_ptr<Environment> env) {
  schedule_processor_ = std::move(schedule_processor);
  cost_table_ = CostTable();
  env_ = std::move(env);
  KLLM_CHECK(schedule_processor_ != nullptr);
  KLLM_CHECK(env_ != nullptr);

  BatchSchedulerConfig batch_scheduler_config;
  KLLM_CHECK(env_->GetBatchSchedulerConfig(batch_scheduler_config).OK());
  max_batch_size_ = batch_scheduler_config.max_batch_size;
  max_step_token_num_ = batch_scheduler_config.max_step_token_num;
  max_decode_tokens_per_req_ = batch_scheduler_config.max_decode_tokens_per_req;

  RuntimeConfig runtime_config;
  KLLM_CHECK(env_->GetRuntimeConfig(runtime_config).OK());
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  const auto& parallel = runtime_config.parallel_basic_config;
  timing_recovery_enabled_ = parallel.IsPcpTp4Topology() && parallel.attn_data_parallel_size == 1;

  CacheManagerConfig cache_config;
  KLLM_CHECK(env_->GetCacheManagerConfig(cache_config).OK());
  const bool encoder_replay = cache_config.enable_swa_encoder_replay && cache_config.sliding_window_size > 0;

  // Keep the sampling prefix internal and within the sequence limit.
  KLLM_CHECK(block_token_num_ > 0);
  KLLM_CHECK_WITH_INFO(batch_scheduler_config.max_token_len > max_decode_tokens_per_req_,
                       "DSpark cost profiling requires room for a draft block");
  const size_t max_prefix_tokens = batch_scheduler_config.max_token_len - max_decode_tokens_per_req_ - 1;
  if (encoder_replay) {
    // An uncached short-context proxy avoids rebuilding the SWA window for every profiling request.
    prefix_token_len_ = 0;
  } else {
    KLLM_CHECK_WITH_INFO(max_prefix_tokens >= block_token_num_,
                         "DSpark cost profiling requires room for a cached prefix block and a draft block");
    // A single cached block suffices without replay; retain the original 256-token default.
    constexpr size_t kDefaultPrefixTokens = 256;
    prefix_token_len_ = std::min(std::max(kDefaultPrefixTokens, block_token_num_), max_prefix_tokens) /
                        block_token_num_ * block_token_num_;
  }
  expected_prefix_hit_tokens_ = prefix_token_len_;
  KLLM_CHECK_WITH_INFO(prefix_token_len_ + kStepGenerateTokenNum <= max_step_token_num_,
                       "DSpark cost profiling requires room for the initial prefix warmup");

  KLLM_LOG_INFO << "WarmupCostProfiler initialized: max_batch_size=" << max_batch_size_
                << ", max_decode_tokens_per_req=" << max_decode_tokens_per_req_
                << ", block_token_num=" << block_token_num_ << ", prefix_token_len=" << prefix_token_len_
                << ", expected_prefix_hit_tokens=" << expected_prefix_hit_tokens_;
}

std::vector<size_t> WarmupCostProfiler::BuildBatchSizes() const {
  std::vector<size_t> points;
  const size_t upper = max_batch_size_;
  constexpr size_t kMaxGap = 32;

  for (size_t x = 1; x <= upper;) {
    points.push_back(x);
    x = std::min(x * 2, x + kMaxGap);
  }

  if (!points.empty() && points.back() != upper) {
    points.push_back(upper);
  }

  return points;
}

Status WarmupCostProfiler::WarmupPrefix() {
  BatchRunResult result;
  STATUS_CHECK_RETURN(RunBatch(1, 1, true, result));
  KLLM_LOG_INFO << "WarmupCostProfiler: prefix warmup done, prefix_token_len=" << prefix_token_len_;
  return Status();
}

Status WarmupCostProfiler::RunBatch(size_t batch_size, size_t total_decode_tokens, bool warmup,
                                    BatchRunResult& result) {
  const size_t tokens_per_req_base = total_decode_tokens / batch_size;
  const size_t tokens_per_req_remainder = total_decode_tokens % batch_size;
  auto batch_waiter = std::make_shared<Waiter>(static_cast<int>(batch_size));
  // Request contains references to Python input; both must outlive execution.
  std::vector<std::shared_ptr<KsanaPythonInput>> python_inputs;
  std::vector<std::shared_ptr<Request>> requests;
  std::vector<std::shared_ptr<InferRequest>> batch_infer_reqs;
  python_inputs.reserve(batch_size);
  requests.reserve(batch_size);
  batch_infer_reqs.reserve(batch_size);

  for (size_t r = 0; r < batch_size; ++r) {
    std::shared_ptr<KsanaPythonInput> pi;
    std::shared_ptr<Request> req;
    const size_t tokens_per_req = tokens_per_req_base + (r < tokens_per_req_remainder ? 1 : 0);

    std::vector<int> input_tokens(prefix_token_len_ + tokens_per_req);
    for (size_t i = 0; i < prefix_token_len_; ++i) {
      input_tokens[i] = static_cast<int>(i % 100);
    }

    if (!warmup) {
      const int tail_base = static_cast<int>(next_tail_id_++);
      KLLM_CHECK_WITH_INFO(next_tail_id_ + tokens_per_req < static_cast<size_t>(env_->GetVocabSize()),
                           "DSpark cost profile exhausted the unique tail token range");
      for (size_t j = 0; j < tokens_per_req; ++j) {
        input_tokens[prefix_token_len_ + j] = tail_base + static_cast<int>(j);
      }
    }

    auto ir = BuildInferRequest(input_tokens, prefix_token_len_, block_token_num_, batch_waiter, pi, req);
    batch_infer_reqs.push_back(ir);
    python_inputs.push_back(pi);
    requests.push_back(req);
  }

  const auto t0 = warmup ? 0 : ProfileTimer::GetCurrentTimeInNs();
  STATUS_CHECK_RETURN(schedule_processor_->AddInferRequest(batch_infer_reqs));
  batch_waiter->Wait();
  result.elapsed_ns = warmup ? 0 : static_cast<int64_t>(ProfileTimer::GetCurrentTimeInNs() - t0);
  result.prefix_cached = true;
  for (const auto& req : requests) {
    STATUS_CHECK_RETURN(req->finish_status);
    // Zero-prefix profiling intentionally needs no cache hit; cold nonzero prefixes are still discarded.
    result.prefix_cached &= static_cast<size_t>(req->prefix_cache_hit_tokens) == expected_prefix_hit_tokens_;
  }
  return Status();
}

bool WarmupCostProfiler::NeedsTimingRecovery(const std::vector<int64_t>& samples) {
  if (samples.empty()) return false;
  auto sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  return sorted.front() > 0 && static_cast<long double>(sorted[sorted.size() / 2]) > 2.0L * sorted.front();
}

bool WarmupCostProfiler::SteadyTimingMedian(const std::vector<int64_t>& samples, size_t rounds, int64_t& median) {
  if (rounds == 0 || samples.size() < rounds) return false;
  auto sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  if (sorted.front() <= 0 || static_cast<long double>(sorted[rounds - 1]) > 2.0L * sorted.front()) return false;
  median = sorted[rounds / 2];
  return true;
}

Status WarmupCostProfiler::ProfileOnePoint(size_t batch_size, size_t total_decode_tokens) {
  // Charge only queries forwarded with a prefix hit, including the rebuilt replay window.
  const size_t replay_tokens_per_req = prefix_token_len_ - expected_prefix_hit_tokens_;
  const size_t target_queries = batch_size * replay_tokens_per_req + total_decode_tokens;
  // DSpark always generates a full draft block, even when profiling a narrower target pass.
  const size_t draft_queries = batch_size * (max_decode_tokens_per_req_ - kStepGenerateTokenNum);
  if (std::max(target_queries, draft_queries) > max_step_token_num_) {
    KLLM_LOG_WARNING << "WarmupCostProfiler: skipping point exceeding cached-prefix query token budget, batch_size="
                     << batch_size << ", X=" << total_decode_tokens
                     << ", replay_tokens_per_req=" << replay_tokens_per_req << ", draft_queries=" << draft_queries
                     << ", max_step_tokens=" << max_step_token_num_;
    return Status();
  }
  constexpr size_t kRounds = 5;
  constexpr size_t kMaxAttempts = kRounds + 3;
  std::vector<int64_t> elapsed_ns_vec;
  elapsed_ns_vec.reserve(kRounds);

  for (size_t attempt = 0; attempt < kMaxAttempts && elapsed_ns_vec.size() < kRounds; ++attempt) {
    BatchRunResult result;
    STATUS_CHECK_RETURN(RunBatch(batch_size, total_decode_tokens, false, result));
    if (!result.prefix_cached) {
      // This round recomputed the prefix, so the next attempt can reuse it.
      KLLM_LOG_WARNING << "WarmupCostProfiler: ignoring prefix-cache miss, batch_size=" << batch_size
                       << ", X=" << total_decode_tokens << ", attempt=" << attempt + 1;
      continue;
    }
    elapsed_ns_vec.push_back(result.elapsed_ns);
  }
  if (elapsed_ns_vec.size() != kRounds) {
    KLLM_LOG_WARNING << "WarmupCostProfiler: skipping point after " << kMaxAttempts
                     << " attempts, batch_size=" << batch_size << ", X=" << total_decode_tokens
                     << ", valid_rounds=" << elapsed_ns_vec.size();
    return Status();
  }

  int64_t recovered_median = 0;
  const bool recover_timing = timing_recovery_enabled_ && NeedsTimingRecovery(elapsed_ns_vec);
  if (recover_timing) {
    // Large isolated scheduling/IPC stalls can dominate three of the first
    // five runs. The monotone envelope would then poison every wider query
    // point in this batch row. Collect real same-shape measurements instead.
    constexpr size_t kMaxTimingRetries = 8;
    for (size_t retry = 0; retry < kMaxTimingRetries && !SteadyTimingMedian(elapsed_ns_vec, kRounds, recovered_median);
         ++retry) {
      BatchRunResult result;
      STATUS_CHECK_RETURN(RunBatch(batch_size, total_decode_tokens, false, result));
      if (result.prefix_cached) elapsed_ns_vec.push_back(result.elapsed_ns);
    }
    if (!SteadyTimingMedian(elapsed_ns_vec, kRounds, recovered_median)) {
      KLLM_LOG_WARNING << "WarmupCostProfiler: skipping unstable timing point, batch_size=" << batch_size
                       << ", X=" << total_decode_tokens << ", valid_rounds=" << elapsed_ns_vec.size();
      return Status();
    }
    KLLM_LOG_WARNING << "WarmupCostProfiler: recovered CP4 timing jitter, batch_size=" << batch_size
                     << ", X=" << total_decode_tokens << ", valid_rounds=" << elapsed_ns_vec.size()
                     << ", steady_median_ns=" << recovered_median;
  }

  std::string all_ns_str;
  for (size_t i = 0; i < elapsed_ns_vec.size(); ++i) {
    if (i) all_ns_str += ",";
    all_ns_str += std::to_string(elapsed_ns_vec[i]);
  }

  std::sort(elapsed_ns_vec.begin(), elapsed_ns_vec.end());
  const int64_t median_ns = recover_timing ? recovered_median : elapsed_ns_vec[kRounds / 2];
  STATUS_CHECK_RETURN(cost_table_.Put(batch_size, total_decode_tokens, median_ns));

  KLLM_LOG_INFO << "WarmupCostProfiler: X=" << total_decode_tokens << " batch_size=" << batch_size
                << " tokens_per_req_base=" << total_decode_tokens / batch_size << " (+"
                << total_decode_tokens % batch_size << " reqs get +1) runs=" << elapsed_ns_vec.size() << " all_ns=["
                << all_ns_str << "]"
                << " median_ns=" << median_ns;

  return Status();
}

Status WarmupCostProfiler::Profile() {
  cost_table_ = CostTable();
  STATUS_CHECK_RETURN(WarmupPrefix());
  const auto batches = BuildBatchSizes();
  KLLM_LOG_INFO << "WarmupCostProfiler: starting batch-conditioned sweep, batches=" << batches.size()
                << ", max_batch=" << max_batch_size_ << ", max_queries_per_request=" << max_decode_tokens_per_req_;

  for (const size_t batch : batches) {
    int64_t running_max = 0;
    for (size_t width = 1; width <= max_decode_tokens_per_req_; ++width) {
      const size_t x = batch * width;
      STATUS_CHECK_RETURN(ProfileOnePoint(batch, x));

      int64_t ns = 0;
      if (!cost_table_.Get(batch, x, ns)) continue;
      running_max = std::max(running_max, ns);
      STATUS_CHECK_RETURN(cost_table_.Put(batch, x, running_max));
    }
  }

  KLLM_LOG_INFO << "WarmupCostProfiler: batch-conditioned sweep done, " << cost_table_.Values().size()
                << " measured entries (batch, query_tokens); queries interpolate within each batch, "
                   "unprofiled batches interpolate at equal queries/request";
  if (cost_table_.Empty()) {
    KLLM_LOG_WARNING << "WarmupCostProfiler: no valid cost points; DSpark keeps full-width verification";
  }

  for (const size_t batch : batches) {
    for (size_t width = 1; width <= max_decode_tokens_per_req_; ++width) {
      int64_t ns = 0;
      if (!cost_table_.Get(batch, batch * width, ns)) continue;
      KLLM_LOG_INFO << "  [B=" << batch << ", X=" << batch * width << "] elapsed_ns=" << ns;
    }
  }

  return Status();
}

}  // namespace ksana_llm
