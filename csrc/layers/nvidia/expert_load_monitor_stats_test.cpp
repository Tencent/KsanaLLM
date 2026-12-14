/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/nvidia/expert_load_monitor_stats.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "layers/base_moe_layer.h"

namespace ksana_llm {
namespace {

// The comma in the template argument list would split EXPECT_EQ's arguments.
using CountExpert = std::pair<int64_t, int>;

// Runs one report period: `previous` is advanced exactly as the reporter does.
ExpertLoadLayerStats RunPeriod(const std::vector<uint64_t>& current, std::vector<int64_t>& previous, int ranks,
                               int top_n, std::vector<int64_t>& rank_load,
                               std::vector<std::pair<int64_t, int>>& experts_sorted) {
  std::fill(rank_load.begin(), rank_load.end(), 0);
  return ComputeExpertLoadLayerStats(current.data(), previous.data(), static_cast<int>(current.size()), ranks, top_n,
                                     rank_load.data(), experts_sorted);
}

}  // namespace

TEST(ExpertLoadMonitorStatsTest, ComputesDeltaRankLoadAndSkew) {
  const std::vector<uint64_t> current = {10, 0, 5, 5, 0, 0, 0, 0};
  std::vector<int64_t> previous(current.size(), 0);
  std::vector<int64_t> rank_load(2, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  const ExpertLoadLayerStats stats = RunPeriod(current, previous, 2, 2, rank_load, experts_sorted);

  EXPECT_EQ(stats.total, 20);
  // Contiguous sharding: experts 0..3 on rank 0, 4..7 on rank 1.
  EXPECT_EQ(rank_load[0], 20);
  EXPECT_EQ(rank_load[1], 0);
  EXPECT_EQ(stats.max_rank_load, 20);
  EXPECT_DOUBLE_EQ(stats.max_rank_share, 1.0);  // max(20) / total(20)
  EXPECT_EQ(stats.top_n, 2);
  // Ties are broken by the larger expert id, matching std::greater on the pair.
  EXPECT_EQ(experts_sorted[0], CountExpert(10, 0));
  EXPECT_EQ(experts_sorted[1], CountExpert(5, 3));
  EXPECT_DOUBLE_EQ(stats.topn_share, 15.0 / 20.0);
  // The previous histogram now mirrors the snapshot, so the next period is a delta.
  for (size_t e = 0; e < current.size(); ++e) EXPECT_EQ(previous[e], static_cast<int64_t>(current[e]));
}

TEST(ExpertLoadMonitorStatsTest, SecondPeriodOnlyCountsTheDelta) {
  std::vector<int64_t> previous(4, 0);
  std::vector<int64_t> rank_load(2, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  RunPeriod({4, 4, 4, 4}, previous, 2, 2, rank_load, experts_sorted);
  const ExpertLoadLayerStats stats = RunPeriod({5, 4, 6, 4}, previous, 2, 2, rank_load, experts_sorted);

  EXPECT_EQ(stats.total, 3);
  EXPECT_EQ(rank_load[0], 1);  // experts 0,1
  EXPECT_EQ(rank_load[1], 2);  // experts 2,3
  EXPECT_EQ(stats.max_rank_load, 2);
  EXPECT_DOUBLE_EQ(stats.max_rank_share, 2.0 / 3.0);
}

TEST(ExpertLoadMonitorStatsTest, HistogramResetYieldsNoNegativeDelta) {
  const std::vector<uint64_t> current = {50, 0};
  std::vector<int64_t> previous = {100, 0};
  std::vector<int64_t> rank_load(1, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  const ExpertLoadLayerStats stats = RunPeriod(current, previous, 1, 2, rank_load, experts_sorted);

  EXPECT_EQ(stats.total, 0);
  EXPECT_EQ(rank_load[0], 0);
  EXPECT_DOUBLE_EQ(stats.max_rank_share, 0.0);
  EXPECT_DOUBLE_EQ(stats.topn_share, 0.0);
  EXPECT_EQ(previous[0], 50);  // advanced to the reset value
}

TEST(ExpertLoadMonitorStatsTest, ExpertsNotDivisibleByRanks) {
  // 5 experts over 2 ranks: per_rank = 3, so rank 1 only owns experts 3 and 4.
  const std::vector<uint64_t> current = {1, 1, 1, 1, 1};
  std::vector<int64_t> previous(current.size(), 0);
  std::vector<int64_t> rank_load(2, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  const ExpertLoadLayerStats stats = RunPeriod(current, previous, 2, 5, rank_load, experts_sorted);

  EXPECT_EQ(rank_load[0], 3);
  EXPECT_EQ(rank_load[1], 2);
  EXPECT_EQ(stats.total, 5);
  EXPECT_NEAR(stats.max_rank_share, 3.0 / 5.0, 1e-12);
  EXPECT_DOUBLE_EQ(stats.topn_share, 1.0);
}

TEST(ExpertLoadMonitorStatsTest, TopNIsClamped) {
  const std::vector<uint64_t> current = {1, 2, 3, 4};
  std::vector<int64_t> previous(current.size(), 0);
  std::vector<int64_t> rank_load(1, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  // More slots than experts: every expert is ranked.
  EXPECT_EQ(RunPeriod(current, previous, 1, 32, rank_load, experts_sorted).top_n, 4);
  // Zero is clamped to one instead of producing an empty ranking.
  EXPECT_EQ(RunPeriod(current, previous, 1, 0, rank_load, experts_sorted).top_n, 1);
}

TEST(ExpertLoadMonitorStatsTest, RejectsDegenerateShapes) {
  std::vector<int64_t> previous(2, 0);
  std::vector<int64_t> rank_load(2, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  const uint64_t counts[2] = {1, 1};
  EXPECT_EQ(ComputeExpertLoadLayerStats(counts, previous.data(), 0, 2, 2, rank_load.data(), experts_sorted).total, 0);
  EXPECT_EQ(ComputeExpertLoadLayerStats(counts, previous.data(), 2, 0, 2, rank_load.data(), experts_sorted).total, 0);
  EXPECT_EQ(ComputeExpertLoadLayerStats(nullptr, previous.data(), 2, 2, 2, rank_load.data(), experts_sorted).total, 0);
  EXPECT_TRUE(experts_sorted.empty());
}


TEST(ExpertLoadMonitorStatsTest, SingleRankReportsTrivialMaxRankShareOne) {
  const std::vector<uint64_t> current = {3, 7, 0, 10};
  std::vector<int64_t> previous(current.size(), 0);
  std::vector<int64_t> rank_load(1, 0);
  std::vector<std::pair<int64_t, int>> experts_sorted;

  const ExpertLoadLayerStats stats = RunPeriod(current, previous, 1, 2, rank_load, experts_sorted);

  EXPECT_EQ(stats.total, 20);
  EXPECT_EQ(rank_load[0], 20);
  EXPECT_DOUBLE_EQ(stats.max_rank_share, 1.0);
  EXPECT_DOUBLE_EQ(stats.topn_share, 17.0 / 20.0);
}

TEST(ExpertLoadMonitorStatsTest, TokenParallelLocalTokenTruncationExcludesPadding) {
  auto valid_tokens = [](int rank, size_t original, size_t tp, size_t chunk_size) -> size_t {
    const size_t offset = TokenParallelTokenOffset(rank, original, tp);
    if (offset >= original) return 0;
    return std::min(chunk_size, original - offset);
  };

  // original=10, tp=4 -> chunk=3: ranks 0..2 get 3, rank 3 gets 1 (2 padding rows excluded).
  const size_t chunk_10 = TokenParallelChunkSize(10, 4);
  EXPECT_EQ(chunk_10, 3U);
  EXPECT_EQ(valid_tokens(0, 10, 4, chunk_10), 3U);
  EXPECT_EQ(valid_tokens(1, 10, 4, chunk_10), 3U);
  EXPECT_EQ(valid_tokens(2, 10, 4, chunk_10), 3U);
  EXPECT_EQ(valid_tokens(3, 10, 4, chunk_10), 1U);

  // original=6, tp=4 -> chunk=2: rank 3 has token_offset=6 >= original, returns 0.
  const size_t chunk_6 = TokenParallelChunkSize(6, 4);
  EXPECT_EQ(chunk_6, 2U);
  EXPECT_EQ(valid_tokens(2, 6, 4, chunk_6), 2U);
  EXPECT_EQ(valid_tokens(3, 6, 4, chunk_6), 0U);
}

}  // namespace ksana_llm
