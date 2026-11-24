/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/draft_pruner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>

#include "runtime/executor_infer_request.h"
#include "runtime/speculative/common/draft_generator_interface.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace {

TEST(DraftPrunerTest, BatchConditionedCostsKeepDraftWorkFixed) {
  CostTable costs;
  costs.Put(2, 2, 100);
  costs.Put(2, 3, 110);
  for (size_t x = 4; x <= 6; ++x) costs.Put(2, x, 400);
  // The same total query count at another batch is a different workload.
  for (size_t x = 3; x <= 9; ++x) costs.Put(3, x, 10);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(2, 6, ns));
  EXPECT_EQ(ns, 400);
  ASSERT_TRUE(costs.Get(3, 6, ns));
  EXPECT_EQ(ns, 10);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(2, 2, {0.99f, 0.99f, 0.05f, 0.05f}, costs), std::vector<size_t>({1, 0}));
  // The existing IPC key/value representation reconstructs the complete surface.
  CostTable received;
  for (const auto& [key, value] : costs.Values()) received.PutEncoded(key, value);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(2, 2, {0.99f, 0.99f, 0.05f, 0.05f}, received),
            std::vector<size_t>({1, 0}));
}

TEST(DraftPrunerTest, UnprofiledBatchesInterpolateAtEqualQueriesPerRequest) {
  CostTable costs;
  costs.Put(2, 2, 100);
  costs.Put(2, 4, 160);
  costs.Put(4, 4, 300);
  costs.Put(4, 8, 500);
  int64_t ns = 0;
  ASSERT_TRUE(costs.Get(3, 3, ns));
  EXPECT_EQ(ns, 200);
  ASSERT_TRUE(costs.Get(3, 6, ns));
  EXPECT_EQ(ns, 330);
  ASSERT_TRUE(costs.Get(3, 4, ns));
  EXPECT_NEAR(ns, 243, 1);  // Nanosecond rounding at the two interpolation stages.
  EXPECT_FALSE(costs.Get(5, 5, ns));
  EXPECT_FALSE(costs.Get(3, 7, ns));
  EXPECT_FALSE(costs.Get(0, 0, ns));
  EXPECT_FALSE(costs.Get(3, 2, ns));
  EXPECT_FALSE(costs.Get(3, std::numeric_limits<size_t>::max(), ns));
}

TEST(DraftPrunerTest, IncompleteBatchSurfacePreservesAllDrafts) {
  CostTable costs;
  costs.Put(2, 2, 100);
  costs.Put(2, 4, 200);
  // Width three is absent; known lower budgets do not justify a partial choice.
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(2, 2, std::vector<float>(4, 0.1f), costs), std::vector<size_t>({2, 2}));
}

TEST(DraftPrunerTest, UniformWidthMatchesProfiledShapes) {
  CostTable costs;
  costs.Put(2, 2, 100);
  costs.Put(2, 4, 120);
  costs.Put(2, 6, 400);
  EXPECT_EQ(DraftPruner::ComputeUniformKeptPrefixes(2, 2, {0.99f, 0.99f, 0.05f, 0.05f}, costs),
            std::vector<size_t>({1, 1}));
  EXPECT_EQ(DraftPruner::ComputeUniformKeptPrefixes(2, 2, {0.05f, 0.05f, 0.99f, 0.99f}, costs),
            std::vector<size_t>({1, 1}));
}

TEST(DraftPrunerTest, UniformWidthFallsBackOnMissingShapeAndBoundsConfidence) {
  CostTable partial;
  partial.Put(2, 2, 100);
  partial.Put(2, 4, 120);
  EXPECT_EQ(DraftPruner::ComputeUniformKeptPrefixes(2, 2, {0.f, 0.f, 0.f, 0.f}, partial),
            std::vector<size_t>({2, 2}));
  CostTable costs;
  for (size_t width = 1; width <= 4; ++width) costs.Put(2, width * 2, 100);
  EXPECT_EQ(DraftPruner::ComputeUniformKeptPrefixes(2, 3, {2.f, -1.f, 1.f, NAN, 1.f, 1.f}, costs),
            std::vector<size_t>({1, 1}));
  EXPECT_TRUE(DraftPruner::ComputeUniformKeptPrefixes(0, 3, {}, costs).empty());
}

TEST(DraftPrunerTest, UniformWidthUsesProfilerQueryCountIncludingBaseTokens) {
  CostTable costs;
  // The profiler counts base queries too: for three requests, 0/1/2 drafts cost 3/6/9 queries.
  ASSERT_TRUE(costs.Put(3, 3, 100).OK());
  ASSERT_TRUE(costs.Put(3, 6, 101).OK());
  ASSERT_TRUE(costs.Put(3, 9, 1000).OK());
  int64_t elapsed = 0;
  ASSERT_TRUE(costs.Get(3, 6, elapsed));
  EXPECT_EQ(elapsed, 101);
  EXPECT_TRUE(costs.Get(3, 5, elapsed));  // An incorrect key can still interpolate.
  EXPECT_EQ(DraftPruner::ComputeUniformKeptPrefixes(3, 2, std::vector<float>(6, 1.f), costs),
            std::vector<size_t>({1, 1, 1}));
}

TEST(DraftPrunerTest, UniformWidthMatchesRandomizedReference) {
  std::mt19937 generator(20261121);
  constexpr size_t batch = 3, drafts = 5;
  for (int trial = 0; trial < 100; ++trial) {
    SCOPED_TRACE(trial);
    std::vector<float> scores(batch * drafts);
    for (auto& score : scores) score = (generator() % 11) / 10.f;

    // Accumulate the marginal yield of each additional draft once across the batch.
    std::array<double, drafts> marginal_yield{};
    for (size_t request = 0; request < batch; ++request) {
      double prefix_probability = 1.0;
      for (size_t position = 0; position < drafts; ++position) {
        prefix_probability *= scores[request * drafts + position];
        marginal_yield[position] += prefix_probability;
      }
    }

    CostTable costs;
    std::array<double, drafts + 1> rates{};
    int64_t elapsed = 50;
    double expected_tokens = batch;
    for (size_t width = 0; width <= drafts; ++width) {
      elapsed += generator() % 30;
      ASSERT_TRUE(costs.Put(batch, batch * (width + 1), elapsed).OK());
      rates[width] = expected_tokens / elapsed;
      if (width < drafts) expected_tokens += marginal_yield[width];
    }
    // max_element selects the first maximum, so equal rates keep the narrower width.
    const size_t expected_width = std::max_element(rates.begin(), rates.end()) - rates.begin();
    EXPECT_EQ(DraftPruner::ComputeUniformKeptPrefixes(batch, drafts, scores, costs),
              std::vector<size_t>(batch, expected_width));
  }
}

TEST(DraftPrunerTest, BaseTokenCanMakeZeroDraftsOptimal) {
  CostTable costs;
  for (size_t x = 1; x <= 4; ++x) costs.PutEncoded(x, x * 100);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(1, 3, {0.9f, 0.9f, 0.9f}, costs), std::vector<size_t>({0}));
}

TEST(DraftPrunerTest, RequestsCompeteForOneBudget) {
  CostTable costs;
  costs.PutEncoded(2, 100);
  costs.PutEncoded(3, 110);
  for (size_t x = 4; x <= 6; ++x) costs.PutEncoded(x, 400);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(2, 2, {0.99f, 0.99f, 0.05f, 0.05f}, costs), std::vector<size_t>({1, 0}));
}

TEST(DraftPrunerTest, TiesAdmitEarlierPositionsBeforeLaterOnes) {
  CostTable costs;
  costs.PutEncoded(2, 100);
  costs.PutEncoded(3, 100);
  costs.PutEncoded(4, 100);
  costs.PutEncoded(5, 100);
  for (size_t x = 6; x <= 8; ++x) costs.PutEncoded(x, 1000);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(2, 3, std::vector<float>(6, 1.0f), costs), std::vector<size_t>({2, 1}));
}

TEST(DraftPrunerTest, InvalidConfidenceCannotIncreasePrefixSurvival) {
  CostTable costs;
  for (size_t x = 1; x <= 5; ++x) costs.PutEncoded(x, 100);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(1, 4, {2.0f, -1.0f, 1.0f, NAN}, costs), std::vector<size_t>({1}));
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(1, 4, {INFINITY, 1.0f, 1.0f, 1.0f}, costs), std::vector<size_t>({0}));
}

TEST(DraftPrunerTest, MissingCostCurvePreservesAllDrafts) {
  CostTable costs;
  costs.PutEncoded(2, 100);
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(2, 2, std::vector<float>(4, 0.1f), costs), std::vector<size_t>({2, 2}));
  EXPECT_EQ(DraftPruner::ComputeKeptPrefixes(0, 2, {}, costs), std::vector<size_t>());
}

TEST(DraftPrunerTest, MatchesExhaustivePrefixAllocation) {
  std::mt19937 rng(402);
  for (int trial = 0; trial < 200; ++trial) {
    constexpr size_t B = 3, K = 3;
    std::vector<float> scores(B * K);
    for (auto& score : scores) score = (rng() % 11) / 10.0f;
    CostTable costs;
    int64_t ns = 50;
    for (size_t x = B; x <= B * (K + 1); ++x) {
      ns += rng() % 30;
      if (trial % 2 == 0) {
        costs.PutEncoded(x, ns);
      } else {
        costs.Put(B, x, ns);
      }
    }
    const auto value = [&](const std::vector<size_t>& lengths) {
      size_t tokens = B;
      double expected = B;
      for (size_t r = 0; r < B; ++r) {
        double survival = 1.0;
        for (size_t p = 0; p < lengths[r]; ++p) {
          survival *= scores[r * K + p];
          expected += survival;
          ++tokens;
        }
      }
      int64_t elapsed = 0;
      costs.Get(B, tokens, elapsed);
      return expected / elapsed;
    };
    double best = 0.0;
    for (size_t a = 0; a <= K; ++a)
      for (size_t b = 0; b <= K; ++b)
        for (size_t c = 0; c <= K; ++c) best = std::max(best, value({a, b, c}));
    const auto kept = DraftPruner::ComputeKeptPrefixes(B, K, scores, costs);
    EXPECT_NEAR(value(kept), best, 1e-12) << "trial=" << trial;
  }
}

TEST(DraftPrunerTest, PrunedRequestsVerifyDifferentLengthsAndRollback) {
  CostTable costs;
  costs.PutEncoded(2, 100);
  costs.PutEncoded(3, 110);
  for (size_t x = 4; x <= 6; ++x) costs.PutEncoded(x, 400);
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  for (int r = 0; r < 2; ++r) {
    auto req = std::make_shared<ExecutorInferRequest>();
    req->req_id = r;
    req->spec_state.draft_tokens.mtp = {10, 20};
    req->sampling_config.stop_token_ids.clear();
    reqs.push_back(req);
  }
  float score_data[] = {0.99f, 0.99f, 0.05f, 0.05f};
  Tensor scores(LOCATION_HOST, TYPE_FP32, {2, 2}, score_data);
  DraftPruner::PruneDraftsOnly(reqs, scores, costs);
  EXPECT_EQ(reqs[0]->spec_state.draft_tokens.mtp, std::vector<int>({10}));
  EXPECT_TRUE(reqs[1]->spec_state.draft_tokens.mtp.empty());
  reqs[0]->sampling_result_tokens = {10, 30};
  reqs[1]->sampling_result_tokens = {40};
  EXPECT_EQ(DefaultFilterDraftTokens(reqs[0]), 1u);
  EXPECT_EQ(DefaultFilterDraftTokens(reqs[1]), 0u);
  EXPECT_EQ(reqs[0]->generated_tokens, std::vector<int>({30}));
  EXPECT_EQ(reqs[1]->generated_tokens, std::vector<int>({40}));
}

TEST(DraftPrunerTest, CurrentConfidenceDeterminesBudgetAcrossReordering) {
  CostTable costs;
  costs.PutEncoded(2, 100);
  costs.PutEncoded(3, 110);
  for (size_t x = 4; x <= 6; ++x) costs.PutEncoded(x, 400);
  auto original_high = std::make_shared<ExecutorInferRequest>();
  auto original_low = std::make_shared<ExecutorInferRequest>();
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {original_high, original_low};
  const auto redraft = [&] {
    for (auto& req : reqs) req->spec_state.draft_tokens.mtp = {10, 20};
  };
  float score_data[] = {0.99f, 0.99f, 0.05f, 0.05f};
  Tensor scores(LOCATION_HOST, TYPE_FP32, {2, 2}, score_data);
  redraft();
  DraftPruner::PruneDraftsOnly(reqs, scores, costs);
  EXPECT_EQ(original_high->spec_state.draft_tokens.mtp.size(), 1u);
  EXPECT_TRUE(original_low->spec_state.draft_tokens.mtp.empty());
  std::swap(reqs[0], reqs[1]);
  redraft();
  // Equal current observations use row order, regardless of the previous step.
  std::fill(std::begin(score_data), std::end(score_data), 0.5f);
  DraftPruner::PruneDraftsOnly(reqs, scores, costs);
  EXPECT_TRUE(original_high->spec_state.draft_tokens.mtp.empty());
  EXPECT_EQ(original_low->spec_state.draft_tokens.mtp.size(), 1u);
  redraft();
  // The next observation switches the budget immediately, without smoothing.
  score_data[0] = score_data[1] = 0.05f;
  score_data[2] = score_data[3] = 0.99f;
  DraftPruner::PruneDraftsOnly(reqs, scores, costs);
  EXPECT_EQ(original_high->spec_state.draft_tokens.mtp.size(), 1u);
  EXPECT_TRUE(original_low->spec_state.draft_tokens.mtp.empty());
}

}  // namespace
}  // namespace ksana_llm
