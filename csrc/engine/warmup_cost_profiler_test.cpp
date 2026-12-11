/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "engine/warmup_cost_profiler.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <stdexcept>

#include "runtime/infer_request.h"
#include "utils/request.h"

namespace ksana_llm {
namespace {

// Exercise the real request planning/launch path with a cached prefix, without a model forward.
class RecordingScheduleProcessor : public ScheduleProcessorInterface {
 public:
  struct Shape {
    std::vector<int> input_tokens;
    std::vector<int> drafts;
    std::vector<int> forwarding_tokens;
    size_t query_tokens;
    size_t sampling_rows;
    size_t logits_custom_length;
    size_t forwarding_drafts;
  };

  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& reqs) override {
    if (!enqueue_status.OK()) return enqueue_status;
    std::vector<Shape> shapes;
    for (auto& req : reqs) {
      req->output_tokens = req->input_tokens;
      req->ResetPrefillingTokens();
      auto workload = req->GetPlanningWorkload();
      const size_t cached_tokens = prefix_cached && !miss_every_batch && cache_miss_batches.count(batches.size()) == 0
                                       ? std::min(prefix_hit_tokens, req->input_tokens.size() - 1)
                                       : 0;
      workload.prefill_start_offset = cached_tokens;
      workload.prefill_token_num = req->input_tokens.size() - cached_tokens;
      req->prefix_cache_hit_tokens = static_cast<int>(cached_tokens);
      req->SetPlanningWorkload(workload);
      req->SetPlanningTask();
      req->LaunchPlanningTask();
      EXPECT_TRUE(req->draft_tokens.spec.empty());
      EXPECT_TRUE(req->request_target.empty());
      shapes.push_back({req->input_tokens, req->draft_tokens.mtp, req->forwarding_tokens, req->GetInflightQueryLen(),
                        req->GetInflightSamplingTokenNum(), req->logits_custom_length,
                        req->forwarding_tokens_draft_num});
      req->finished = true;
      req->Notify();
    }
    batches.push_back(std::move(shapes));
    prefix_cached = true;
    return Status();
  }

  void Initialize(std::shared_ptr<BatchSchedulerInterface>) override {}
  std::shared_ptr<ScheduleResult> GetNextScheduleResult() override { return nullptr; }
  void UpdateWithGenerationResult(const GenerationOutputGroup&) override {}
  void Lock() override {}
  void Unlock() override {}
  void Start() override {}
  void Stop() override {}

  static constexpr size_t kPrefixTokens = 256;
  size_t prefix_hit_tokens = kPrefixTokens;
  std::vector<std::vector<Shape>> batches;
  bool prefix_cached = true;
  std::set<size_t> cache_miss_batches;
  bool miss_every_batch = false;
  Status enqueue_status;
};

class WarmupCostProfilerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto env = std::make_shared<Environment>();
    auto model = std::make_shared<BaseModelConfig>();
    model->vocab_size = 100000;
    env->SetBaseModelConfig(std::move(model));
    BatchSchedulerConfig config;
    config.max_batch_size = 5;
    config.max_decode_tokens_per_req = 4;
    config.max_token_len = 1024;
    config.enable_speculative_decoding = false;
    env->SetBatchSchedulerConfig(config);
    AttnBackendConfig attention;
    attention.block_token_num = 16;
    env->SetAttnBackendConfig(attention);
    processor_ = std::make_shared<RecordingScheduleProcessor>();
    profiler_.Init(processor_, env);
  }

  WarmupCostProfiler profiler_;
  std::shared_ptr<RecordingScheduleProcessor> processor_;

  void EnableEncoderReplay(size_t window) {
    CacheManagerConfig cache_config;
    ASSERT_TRUE(profiler_.env_->GetCacheManagerConfig(cache_config).OK());
    cache_config.enable_swa_encoder_replay = true;
    cache_config.sliding_window_size = window;
    profiler_.env_->SetCacheManagerConfig(cache_config);
    profiler_.Init(processor_, profiler_.env_);
  }
};

TEST_F(WarmupCostProfilerTest, MajorityTimingStallsRequireFiveVerifiedSteadyRuns) {
  // Real observed CP4 B4/X8 timings: a 114ms median vs two ~19ms runs.
  std::vector<int64_t> samples{19058560, 19312977, 175566740, 505229717, 114329411};
  EXPECT_TRUE(profiler_.NeedsTimingRecovery(samples));
  int64_t median = 0;
  EXPECT_FALSE(profiler_.SteadyTimingMedian(samples, 5, median));
  samples.insert(samples.end(), {19200000, 19100000, 19400000});
  EXPECT_TRUE(profiler_.SteadyTimingMedian(samples, 5, median));
  EXPECT_EQ(median, 19200000);
}

TEST_F(WarmupCostProfilerTest, StableOrSingleOutlierTimingsKeepTheOriginalMedianPolicy) {
  EXPECT_FALSE(profiler_.NeedsTimingRecovery({19, 20, 21, 22, 23}));
  EXPECT_FALSE(profiler_.NeedsTimingRecovery({19, 20, 21, 22, 505}));
  // An actually slow shape must not be replaced by a made-up fast cost.
  EXPECT_FALSE(profiler_.NeedsTimingRecovery({110, 114, 115, 116, 117}));
  int64_t median = 0;
  EXPECT_FALSE(profiler_.SteadyTimingMedian({19, 20, 100, 110, 120, 130, 140, 150}, 5, median));
  EXPECT_FALSE(profiler_.SteadyTimingMedian({0, 19, 20, 21, 22}, 5, median));
}

TEST_F(WarmupCostProfilerTest, TimingRecoveryIsCp4Only) {
  EXPECT_FALSE(profiler_.timing_recovery_enabled_);
  RuntimeConfig cfg;
  ASSERT_TRUE(profiler_.env_->GetRuntimeConfig(cfg).OK());
  cfg.parallel_basic_config.attn_cp_size = 4;
  cfg.parallel_basic_config.tensor_parallel_size = 4;
  profiler_.env_->SetRuntimeConfig(cfg);
  profiler_.Init(processor_, profiler_.env_);
  EXPECT_TRUE(profiler_.timing_recovery_enabled_);
  cfg.parallel_basic_config.attn_cp_size = 1;
  profiler_.env_->SetRuntimeConfig(cfg);
  profiler_.Init(processor_, profiler_.env_);
  EXPECT_FALSE(profiler_.timing_recovery_enabled_);
}

TEST_F(WarmupCostProfilerTest, TargetPassSamplesEveryQueryPosition) {
  // Include a single query, multiple drafts, and unequal per-request widths.
  for (const auto& [batch, tokens] : {std::pair<size_t, size_t>{1, 1}, {1, 4}, {2, 5}}) {
    processor_->batches.clear();
    ASSERT_TRUE(profiler_.ProfileOnePoint(batch, tokens).OK());
    ASSERT_EQ(processor_->batches.size(), 5);
    for (const auto& shapes : processor_->batches) {
      ASSERT_EQ(shapes.size(), batch);
      size_t total_queries = 0, total_rows = 0;
      for (size_t r = 0; r < batch; ++r) {
        const auto& shape = shapes[r];
        const size_t width = tokens / batch + (r < tokens % batch ? 1 : 0);
        EXPECT_EQ(shape.input_tokens.size(), RecordingScheduleProcessor::kPrefixTokens + 1);
        EXPECT_EQ(shape.drafts.size(), width - 1);
        EXPECT_EQ(shape.forwarding_drafts, width - 1);
        EXPECT_EQ(shape.query_tokens, width);
        EXPECT_EQ(shape.sampling_rows, width);
        EXPECT_EQ(shape.logits_custom_length, 0);
        auto expected_forwarding = shape.input_tokens;
        expected_forwarding.insert(expected_forwarding.end(), shape.drafts.begin(), shape.drafts.end());
        EXPECT_EQ(shape.forwarding_tokens, expected_forwarding);
        total_queries += shape.query_tokens;
        total_rows += shape.sampling_rows;
      }
      EXPECT_EQ(total_queries, tokens);
      EXPECT_EQ(total_rows, tokens);
    }
  }
}

TEST_F(WarmupCostProfilerTest, StoresMeasuredPointsAndInterpolatesMissingShapes) {
  processor_->prefix_cached = false;
  ASSERT_TRUE(profiler_.Profile().OK());
  // One cold prefix request completes before the 4 batches * 4 widths * 5 timed rounds.
  ASSERT_EQ(processor_->batches.size(), 81);
  ASSERT_EQ(processor_->batches.front().size(), 1);
  EXPECT_TRUE(processor_->batches.front().front().drafts.empty());
  EXPECT_EQ(processor_->batches.front().front().query_tokens, RecordingScheduleProcessor::kPrefixTokens + 1);
  EXPECT_EQ(processor_->batches[1].front().query_tokens, 1);
  const auto& costs = profiler_.GetCostTable();
  // Batches 1, 2, 4, 5 each have four measured widths.
  EXPECT_EQ(costs.Values().size(), 16);
  EXPECT_EQ(costs.Values().count((size_t{2} << 32) | 3), 0);
  EXPECT_EQ(costs.Values().count((size_t{3} << 32) | 5), 0);
  CostTable received;
  for (const auto& [key, ns] : costs.Values()) received.PutEncoded(key, ns);
  for (const auto& [batch, tokens] : {std::pair<size_t, size_t>{2, 3}, {3, 5}, {5, 20}}) {
    int64_t ns = 0, received_ns = 0;
    ASSERT_TRUE(costs.Get(batch, tokens, ns));
    EXPECT_GT(ns, 0);
    ASSERT_TRUE(received.Get(batch, tokens, received_ns));
    EXPECT_EQ(received_ns, ns);
  }
}

TEST_F(WarmupCostProfilerTest, PrefixWarmupDoesNotStoreCostsOrConsumeTailIds) {
  processor_->prefix_cached = false;
  const size_t next_tail = profiler_.next_tail_id_;
  ASSERT_TRUE(profiler_.WarmupPrefix().OK());
  ASSERT_EQ(processor_->batches.size(), 1);
  EXPECT_TRUE(processor_->prefix_cached);
  EXPECT_TRUE(profiler_.GetCostTable().Empty());
  EXPECT_EQ(profiler_.next_tail_id_, next_tail);
}

TEST_F(WarmupCostProfilerTest, PrefixWarmupFailureStopsBeforeMeasurements) {
  processor_->enqueue_status = Status(RET_RUNTIME_FAILED, "Prefix warmup enqueue failed");
  const Status status = profiler_.Profile();
  EXPECT_EQ(status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_TRUE(processor_->batches.empty());
  EXPECT_TRUE(profiler_.GetCostTable().Empty());
}

TEST_F(WarmupCostProfilerTest, RetriesMissingPrefixAndStoresValidCost) {
  processor_->cache_miss_batches = {4};
  const Status status = profiler_.ProfileOnePoint(2, 8);
  ASSERT_TRUE(status.OK());
  EXPECT_EQ(processor_->batches.size(), 6);
  int64_t ns = 0;
  EXPECT_TRUE(profiler_.GetCostTable().Get(2, 8, ns));
  EXPECT_GT(ns, 0);
}

TEST_F(WarmupCostProfilerTest, RetryBudgetAllowsThreeCacheMisses) {
  processor_->cache_miss_batches = {0, 1, 2};
  ASSERT_TRUE(profiler_.ProfileOnePoint(2, 8).OK());
  EXPECT_EQ(processor_->batches.size(), 8);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1);
}

TEST_F(WarmupCostProfilerTest, ExhaustedRetriesDoNotAbortTheSweep) {
  // After the prefix warmup, four misses leave fewer than five valid samples for the first point.
  processor_->cache_miss_batches = {1, 2, 3, 4};
  ASSERT_TRUE(profiler_.Profile().OK());
  EXPECT_EQ(processor_->batches.size(), 84);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 15);
  int64_t ns = 0;
  EXPECT_FALSE(profiler_.GetCostTable().Get(1, 1, ns));
  EXPECT_TRUE(profiler_.GetCostTable().Get(5, 20, ns));
}

TEST_F(WarmupCostProfilerTest, PersistentCacheMissesLeaveAnEmptyTableWithoutFailing) {
  processor_->miss_every_batch = true;
  ASSERT_TRUE(profiler_.Profile().OK());
  EXPECT_EQ(processor_->batches.size(), 129);
  EXPECT_TRUE(profiler_.GetCostTable().Empty());
}

TEST_F(WarmupCostProfilerTest, NonReplayProfilesThroughBatch128WithSingle256TokenPrefixBlock) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_batch_size = 128;
  config.max_decode_tokens_per_req = 6;
  config.max_step_token_num = 12288;
  profiler_.env_->SetBatchSchedulerConfig(config);
  AttnBackendConfig attention;
  attention.block_token_num = 256;
  profiler_.env_->SetAttnBackendConfig(attention);
  profiler_.Init(processor_, profiler_.env_);
  ASSERT_EQ(profiler_.prefix_token_len_, 256u);
  EXPECT_EQ(profiler_.expected_prefix_hit_tokens_, 256u);
  processor_->prefix_cached = false;
  ASSERT_TRUE(profiler_.Profile().OK());
  // One prefix warmup, then nine batches * six widths * five rounds.
  ASSERT_EQ(processor_->batches.size(), 271u);
  EXPECT_EQ(processor_->batches.front().front().query_tokens, 257u);
  EXPECT_EQ(processor_->batches[1].front().query_tokens, 1u);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 54u);
  int64_t ns = 0;
  for (size_t batch : {32u, 64u, 96u, 128u}) {
    for (size_t width = 1; width <= 6; ++width) {
      EXPECT_TRUE(profiler_.GetCostTable().Get(batch, batch * width, ns));
    }
  }
}

TEST_F(WarmupCostProfilerTest, NonReplayAllowsSequenceLimitWithOnlyOnePrefixBlock) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_token_len = 256 + config.max_decode_tokens_per_req + 1;
  profiler_.env_->SetBatchSchedulerConfig(config);
  AttnBackendConfig attention;
  attention.block_token_num = 256;
  profiler_.env_->SetAttnBackendConfig(attention);
  ASSERT_NO_THROW(profiler_.Init(processor_, profiler_.env_));
  EXPECT_EQ(profiler_.prefix_token_len_, 256u);
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 4).OK());
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
}

TEST_F(WarmupCostProfilerTest, NonReplayDefaultPrefixGrowsToActualBlockSize) {
  AttnBackendConfig attention;
  attention.block_token_num = 512;
  profiler_.env_->SetAttnBackendConfig(attention);
  ASSERT_NO_THROW(profiler_.Init(processor_, profiler_.env_));
  EXPECT_EQ(profiler_.prefix_token_len_, 512u);
  EXPECT_EQ(profiler_.expected_prefix_hit_tokens_, 512u);
  processor_->prefix_hit_tokens = 512;
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 4).OK());
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
}

TEST_F(WarmupCostProfilerTest, DisablingEncoderReplayRestoresFullSingleBlockPrefixHit) {
  AttnBackendConfig attention;
  attention.block_token_num = 256;
  profiler_.env_->SetAttnBackendConfig(attention);
  EnableEncoderReplay(128);
  ASSERT_EQ(profiler_.prefix_token_len_, 0u);
  CacheManagerConfig cache_config;
  ASSERT_TRUE(profiler_.env_->GetCacheManagerConfig(cache_config).OK());
  cache_config.enable_swa_encoder_replay = false;
  profiler_.env_->SetCacheManagerConfig(cache_config);
  profiler_.Init(processor_, profiler_.env_);
  EXPECT_EQ(profiler_.prefix_token_len_, 256u);
  EXPECT_EQ(profiler_.expected_prefix_hit_tokens_, 256u);
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 1).OK());
  EXPECT_EQ(processor_->batches.size(), 5u);
  EXPECT_EQ(processor_->batches.front().front().query_tokens, 1u);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
}

TEST_F(WarmupCostProfilerTest, NonReplayQueryBudgetRejectsOnlyOversizedQueries) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_step_token_num = 6;
  config.max_token_len = 10;
  profiler_.env_->SetBatchSchedulerConfig(config);
  AttnBackendConfig attention;
  attention.block_token_num = 1;
  profiler_.env_->SetAttnBackendConfig(attention);
  profiler_.Init(processor_, profiler_.env_);
  processor_->prefix_hit_tokens = 5;
  ASSERT_TRUE(profiler_.ProfileOnePoint(2, 6).OK());
  EXPECT_EQ(processor_->batches.size(), 5u);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
  const size_t next_tail = profiler_.next_tail_id_;
  ASSERT_TRUE(profiler_.ProfileOnePoint(2, 7).OK());
  EXPECT_EQ(processor_->batches.size(), 5u);
  EXPECT_EQ(profiler_.next_tail_id_, next_tail);
  int64_t ns = 0;
  EXPECT_FALSE(profiler_.GetCostTable().Get(2, 7, ns));
}

TEST_F(WarmupCostProfilerTest, FixedDraftPassMustFitEvenForNarrowTargetQueries) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_step_token_num = 6;
  config.max_token_len = 10;
  profiler_.env_->SetBatchSchedulerConfig(config);
  AttnBackendConfig attention;
  attention.block_token_num = 1;
  profiler_.env_->SetAttnBackendConfig(attention);
  profiler_.Init(processor_, profiler_.env_);
  const size_t next_tail = profiler_.next_tail_id_;
  // Three one-token target queries fit, but the fixed three-token draft block per request does not.
  ASSERT_TRUE(profiler_.ProfileOnePoint(3, 3).OK());
  EXPECT_TRUE(processor_->batches.empty());
  EXPECT_TRUE(profiler_.GetCostTable().Empty());
  EXPECT_EQ(profiler_.next_tail_id_, next_tail);
}

TEST_F(WarmupCostProfilerTest, EncoderReplayProfilesWithoutCachedPrefix) {
  EnableEncoderReplay(128);
  processor_->prefix_hit_tokens = 384;
  processor_->prefix_cached = false;
  ASSERT_TRUE(profiler_.Profile().OK());
  EXPECT_EQ(processor_->batches.size(), 81);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 16);
  EXPECT_EQ(profiler_.prefix_token_len_, 0u);
  EXPECT_EQ(profiler_.expected_prefix_hit_tokens_, 0u);
  EXPECT_EQ(processor_->batches.front().front().query_tokens, 1u);
  EXPECT_EQ(processor_->batches[1].front().query_tokens, 1u);
}

TEST_F(WarmupCostProfilerTest, EncoderReplayZeroPrefixSupportsUnalignedWindows) {
  EnableEncoderReplay(129);
  processor_->prefix_hit_tokens = 368;
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 1).OK());
  EXPECT_EQ(processor_->batches.size(), 5);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1);
  EXPECT_EQ(profiler_.prefix_token_len_, 0u);
  EXPECT_EQ(processor_->batches.front().front().query_tokens, 1u);
}

TEST_F(WarmupCostProfilerTest, EncoderReplayZeroPrefixDoesNotRetryColdRequests) {
  EnableEncoderReplay(128);
  processor_->prefix_hit_tokens = 384;
  processor_->miss_every_batch = true;
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 1).OK());
  EXPECT_EQ(processor_->batches.size(), 5);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1);
}

TEST_F(WarmupCostProfilerTest, EncoderReplayZeroPrefixSupportsSmallSequenceLimits) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_token_len = config.max_decode_tokens_per_req + 1;
  profiler_.env_->SetBatchSchedulerConfig(config);
  ASSERT_NO_THROW(EnableEncoderReplay(256));
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 4).OK());
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
}

TEST_F(WarmupCostProfilerTest, EncoderReplayZeroPrefixProfilesThroughBatch128) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_batch_size = 128;
  config.max_decode_tokens_per_req = 6;
  config.max_step_token_num = 12288;
  profiler_.env_->SetBatchSchedulerConfig(config);
  AttnBackendConfig attention;
  attention.block_token_num = 256;
  profiler_.env_->SetAttnBackendConfig(attention);
  EnableEncoderReplay(128);
  processor_->prefix_hit_tokens = 256;
  processor_->prefix_cached = false;
  ASSERT_TRUE(profiler_.Profile().OK());
  EXPECT_EQ(profiler_.prefix_token_len_, 0u);
  EXPECT_EQ(profiler_.expected_prefix_hit_tokens_, 0u);
  EXPECT_EQ(processor_->batches.size(), 271u);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 54u);
  EXPECT_EQ(processor_->batches[1].front().input_tokens.size(), 1u);
  int64_t ns = 0;
  for (size_t batch : {64u, 96u, 128u}) {
    for (size_t width = 1; width <= 6; ++width) {
      EXPECT_TRUE(profiler_.GetCostTable().Get(batch, batch * width, ns));
    }
  }
  size_t queries = 0;
  for (const auto& shape : processor_->batches.back()) {
    EXPECT_EQ(shape.input_tokens.size(), 1u);
    EXPECT_EQ(shape.drafts.size(), 5u);
    EXPECT_EQ(shape.sampling_rows, 6u);
    queries += shape.query_tokens;
  }
  EXPECT_EQ(queries, 768u);
}

TEST_F(WarmupCostProfilerTest, EncoderReplayZeroPrefixSupportsLargeCacheBlocks) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_token_len = 2048;
  profiler_.env_->SetBatchSchedulerConfig(config);
  AttnBackendConfig attention;
  attention.block_token_num = 512;
  profiler_.env_->SetAttnBackendConfig(attention);
  ASSERT_NO_THROW(EnableEncoderReplay(128));
  EXPECT_EQ(profiler_.prefix_token_len_, 0u);
  ASSERT_TRUE(profiler_.ProfileOnePoint(1, 4).OK());
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
}

TEST_F(WarmupCostProfilerTest, ZeroPrefixBudgetChecksTargetAndFixedDraftQueries) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_step_token_num = 6;
  profiler_.env_->SetBatchSchedulerConfig(config);
  EnableEncoderReplay(128);
  processor_->prefix_hit_tokens = 128;
  processor_->cache_miss_batches = {0};
  ASSERT_TRUE(profiler_.ProfileOnePoint(2, 6).OK());
  ASSERT_EQ(processor_->batches.size(), 5u);
  size_t cached_queries = 0;
  for (const auto& shape : processor_->batches.back()) cached_queries += shape.query_tokens;
  EXPECT_EQ(cached_queries, config.max_step_token_num);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);

  const size_t next_tail = profiler_.next_tail_id_;
  ASSERT_TRUE(profiler_.ProfileOnePoint(2, 7).OK());
  EXPECT_EQ(processor_->batches.size(), 5u);
  EXPECT_EQ(profiler_.next_tail_id_, next_tail);
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 1u);
  // Three one-token target queries fit, but their fixed three-token draft pass does not.
  ASSERT_TRUE(profiler_.ProfileOnePoint(3, 3).OK());
  EXPECT_EQ(processor_->batches.size(), 5u);
  EXPECT_EQ(profiler_.next_tail_id_, next_tail);
}

TEST_F(WarmupCostProfilerTest, OverCapacityPointsAreSkippedWithoutAbortingSweep) {
  BatchSchedulerConfig config;
  ASSERT_TRUE(profiler_.env_->GetBatchSchedulerConfig(config).OK());
  config.max_step_token_num = 6;
  profiler_.env_->SetBatchSchedulerConfig(config);
  EnableEncoderReplay(128);
  processor_->prefix_hit_tokens = 128;
  ASSERT_TRUE(profiler_.Profile().OK());
  EXPECT_EQ(processor_->batches.size(), 36u);  // Warmup plus seven measured points with five rounds each.
  EXPECT_EQ(profiler_.GetCostTable().Values().size(), 7u);
  int64_t ns = 0;
  EXPECT_TRUE(profiler_.GetCostTable().Get(2, 4, ns));
  EXPECT_TRUE(profiler_.GetCostTable().Get(2, 6, ns));
  EXPECT_FALSE(profiler_.GetCostTable().Get(2, 8, ns));
  EXPECT_FALSE(profiler_.GetCostTable().Get(4, 4, ns));
}

}  // namespace
}  // namespace ksana_llm
