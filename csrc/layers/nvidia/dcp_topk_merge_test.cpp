/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit tests for the DCP (decode-context-parallelism) indexer top-K merge kernels. Pure CUDA kernel
// tests: no ksana_llm framework objects needed, mirroring dcp_attention_combine_test.cpp's approach
// of checking each kernel against an independent host-side reference implementation.
//
// Covered: InvokeGatherTopKScores (local score gather), InvokeMergeDcpTopKCandidates (cross-rank
// pigeonhole merge into exact global top-K), InvokeFilterDcpTopKToLocalSlots (this rank's owned
// subset translated to physical cache slots).

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "layers/nvidia/dcp_topk_merge.h"
#include "test.h"

namespace ksana_llm {

namespace {

// Reference for InvokeGatherTopKScores: out[k] = scores[row, indices[row, k]], or -FLT_MAX where the
// index is -1 (an unfilled slot).
std::vector<float> ReferenceGatherTopKScores(const std::vector<float>& scores, const std::vector<int32_t>& raw_indices,
                                             int64_t score_stride, int num_rows, int topk) {
  std::vector<float> out(static_cast<size_t>(num_rows) * topk, 0.0f);
  for (int r = 0; r < num_rows; ++r) {
    for (int k = 0; k < topk; ++k) {
      const int32_t idx = raw_indices[static_cast<size_t>(r) * topk + k];
      out[static_cast<size_t>(r) * topk + k] =
          (idx >= 0) ? scores[static_cast<size_t>(r) * score_stride + idx] : -FLT_MAX;
    }
  }
  return out;
}

// Reference for InvokeMergeDcpTopKCandidates: convert every candidate to its global position
// (local_idx * dcp_size + originating_rank), sort descending by score, take the first `topk`, and
// pad with -1 when fewer than `topk` valid candidates exist in total. Ties are broken the same way
// the kernel's stable-ish bitonic order does not guarantee, so tests that compare against this
// reference use distinct scores.
std::vector<int32_t> ReferenceMergeDcpTopKCandidates(const std::vector<float>& gathered_scores,
                                                     const std::vector<int32_t>& gathered_raw_indices, int num_rows,
                                                     int dcp_size, int topk) {
  std::vector<int32_t> out(static_cast<size_t>(num_rows) * topk, -1);
  for (int r = 0; r < num_rows; ++r) {
    std::vector<std::pair<float, int32_t>> candidates;  // (score, global position)
    for (int rank = 0; rank < dcp_size; ++rank) {
      for (int k = 0; k < topk; ++k) {
        const int64_t gidx = (static_cast<int64_t>(rank) * num_rows + r) * topk + k;
        const int32_t local_idx = gathered_raw_indices[gidx];
        if (local_idx >= 0) {
          candidates.emplace_back(gathered_scores[gidx], local_idx * dcp_size + rank);
        }
      }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int k = 0; k < topk && k < static_cast<int>(candidates.size()); ++k) {
      out[static_cast<size_t>(r) * topk + k] = candidates[k].second;
    }
  }
  return out;
}

// Reference for InvokeFilterDcpTopKToLocalSlots: keep the global positions this rank owns
// (pos % dcp_size == dcp_rank), map each to a physical slot through this rank's own block table,
// and compact the survivors to the front of the row.
struct FilterReference {
  std::vector<int32_t> local_indices;  // [num_rows, topk]
  std::vector<int32_t> topk_length;    // [num_rows]
};

FilterReference ReferenceFilterDcpTopKToLocalSlots(const std::vector<int32_t>& global_positions,
                                                   const std::vector<int32_t>& block_table, int64_t block_table_stride,
                                                   int num_rows, int topk, int dcp_size, int dcp_rank, int page_bits,
                                                   const std::vector<int32_t>* batch_indices) {
  FilterReference ref;
  ref.local_indices.assign(static_cast<size_t>(num_rows) * topk, 0);
  ref.topk_length.assign(static_cast<size_t>(num_rows), 0);
  const int32_t mask = (1 << page_bits) - 1;
  for (int r = 0; r < num_rows; ++r) {
    const int table_row = (batch_indices != nullptr) ? (*batch_indices)[r] : r;
    int32_t count = 0;
    for (int k = 0; k < topk; ++k) {
      const int32_t global_pos = global_positions[static_cast<size_t>(r) * topk + k];
      if (global_pos >= 0 && global_pos % dcp_size == dcp_rank) {
        const int32_t local_idx = global_pos / dcp_size;
        const int32_t block_id =
            block_table[static_cast<size_t>(table_row) * block_table_stride + (local_idx >> page_bits)];
        ref.local_indices[static_cast<size_t>(r) * topk + count] = (block_id << page_bits) | (local_idx & mask);
        ++count;
      }
    }
    ref.topk_length[static_cast<size_t>(r)] = count;
  }
  return ref;
}

}  // namespace

class DcpTopKMergeTest : public testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess); }
  void TearDown() override { ASSERT_EQ(cudaStreamDestroy(stream_), cudaSuccess); }

  std::vector<float> RunGatherTopKScores(const std::vector<float>& scores, const std::vector<int32_t>& raw_indices,
                                         int64_t score_stride, int num_rows, int topk) {
    const size_t out_count = static_cast<size_t>(num_rows) * topk;
    float* dev_scores = nullptr;
    int32_t* dev_indices = nullptr;
    float* dev_out = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_scores, scores.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_indices, raw_indices.size() * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_out, out_count * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_indices, raw_indices.data(), raw_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
              cudaSuccess);

    InvokeGatherTopKScores(dev_scores, dev_indices, dev_out, score_stride, num_rows, topk, stream_);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

    std::vector<float> out(out_count);
    EXPECT_EQ(cudaMemcpy(out.data(), dev_out, out_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(dev_scores);
    cudaFree(dev_indices);
    cudaFree(dev_out);
    return out;
  }

  std::vector<int32_t> RunMergeDcpTopKCandidates(const std::vector<float>& gathered_scores,
                                                 const std::vector<int32_t>& gathered_raw_indices, int num_rows,
                                                 int dcp_size, int topk) {
    const size_t out_count = static_cast<size_t>(num_rows) * topk;
    float* dev_scores = nullptr;
    int32_t* dev_indices = nullptr;
    int32_t* dev_out = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_scores, gathered_scores.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_indices, gathered_raw_indices.size() * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_out, out_count * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(
        cudaMemcpy(dev_scores, gathered_scores.data(), gathered_scores.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_indices, gathered_raw_indices.data(), gathered_raw_indices.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    InvokeMergeDcpTopKCandidates(dev_scores, dev_indices, dev_out, num_rows, dcp_size, topk, stream_);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

    std::vector<int32_t> out(out_count);
    EXPECT_EQ(cudaMemcpy(out.data(), dev_out, out_count * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(dev_scores);
    cudaFree(dev_indices);
    cudaFree(dev_out);
    return out;
  }

  FilterReference RunFilterDcpTopKToLocalSlots(const std::vector<int32_t>& global_positions,
                                               const std::vector<int32_t>& block_table, int64_t block_table_stride,
                                               int num_rows, int topk, int dcp_size, int dcp_rank, int page_bits,
                                               const std::vector<int32_t>* batch_indices = nullptr) {
    const size_t row_count = static_cast<size_t>(num_rows) * topk;
    int32_t* dev_positions = nullptr;
    int32_t* dev_block_table = nullptr;
    int32_t* dev_local_indices = nullptr;
    int32_t* dev_topk_length = nullptr;
    int32_t* dev_batch_indices = nullptr;
    EXPECT_EQ(cudaMalloc(&dev_positions, row_count * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_block_table, block_table.size() * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_local_indices, row_count * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_topk_length, static_cast<size_t>(num_rows) * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_positions, global_positions.data(), row_count * sizeof(int32_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev_block_table, block_table.data(), block_table.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    if (batch_indices != nullptr) {
      EXPECT_EQ(cudaMalloc(&dev_batch_indices, static_cast<size_t>(num_rows) * sizeof(int32_t)), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dev_batch_indices, batch_indices->data(), static_cast<size_t>(num_rows) * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    InvokeFilterDcpTopKToLocalSlots(dev_positions, dev_block_table, dev_local_indices, dev_topk_length,
                                    block_table_stride, num_rows, topk, dcp_size, dcp_rank, page_bits, stream_,
                                    dev_batch_indices);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

    FilterReference result;
    result.local_indices.resize(row_count);
    result.topk_length.resize(static_cast<size_t>(num_rows));
    EXPECT_EQ(cudaMemcpy(result.local_indices.data(), dev_local_indices, row_count * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(result.topk_length.data(), dev_topk_length, static_cast<size_t>(num_rows) * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    cudaFree(dev_positions);
    cudaFree(dev_block_table);
    cudaFree(dev_local_indices);
    cudaFree(dev_topk_length);
    if (dev_batch_indices != nullptr) {
      cudaFree(dev_batch_indices);
    }
    return result;
  }

  cudaStream_t stream_;
};

// ---------------------------------------------------------------------------
// InvokeGatherTopKScores
// ---------------------------------------------------------------------------

TEST_F(DcpTopKMergeTest, GatherTopKScoresHandComputed) {
  // One row, score_stride 8, three selected local columns plus one unfilled slot.
  const std::vector<float> scores = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f};
  const std::vector<int32_t> raw_indices = {3, 0, 7, -1};
  const std::vector<float> out = RunGatherTopKScores(scores, raw_indices, /*score_stride=*/8, /*num_rows=*/1,
                                                     /*topk=*/4);
  ASSERT_EQ(out.size(), 4u);
  EXPECT_FLOAT_EQ(out[0], 3.5f);
  EXPECT_FLOAT_EQ(out[1], 0.5f);
  EXPECT_FLOAT_EQ(out[2], 7.5f);
  // An unfilled slot must become -FLT_MAX so it always loses the later cross-rank merge.
  EXPECT_EQ(out[3], -FLT_MAX);
}

TEST_F(DcpTopKMergeTest, GatherTopKScoresMatchesHostReferenceAcrossManyShapes) {
  for (const int num_rows : {1, 3, 8}) {
    for (const int topk : {1, 4, 16, 65}) {
      const int64_t score_stride = topk * 2 + 3;
      const size_t score_count = static_cast<size_t>(num_rows) * score_stride;
      std::vector<float> scores(score_count);
      for (size_t i = 0; i < score_count; ++i) {
        scores[i] = static_cast<float>(i) * 0.25f;
      }
      std::vector<int32_t> raw_indices(static_cast<size_t>(num_rows) * topk);
      for (size_t i = 0; i < raw_indices.size(); ++i) {
        // Every third slot unfilled, the rest spread over the strided row.
        raw_indices[i] = (i % 3 == 2) ? -1 : static_cast<int32_t>((i * 7) % score_stride);
      }

      const std::vector<float> out = RunGatherTopKScores(scores, raw_indices, score_stride, num_rows, topk);
      const std::vector<float> expected =
          ReferenceGatherTopKScores(scores, raw_indices, score_stride, num_rows, topk);
      ASSERT_EQ(out.size(), expected.size());
      for (size_t i = 0; i < out.size(); ++i) {
        if (expected[i] == -FLT_MAX) {
          EXPECT_EQ(out[i], -FLT_MAX) << "row=" << i / topk << " k=" << i % topk;
        } else {
          EXPECT_FLOAT_EQ(out[i], expected[i]) << "row=" << i / topk << " k=" << i % topk;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// InvokeMergeDcpTopKCandidates
// ---------------------------------------------------------------------------

TEST_F(DcpTopKMergeTest, MergeDcpTopKCandidatesHandComputedTwoRanks) {
  // dcp_size=2, topk=2, one row. Rank 0 owns global positions {0,2}, rank 1 owns {1,3}.
  // Local index i on rank r means global position i*dcp_size + r.
  //   rank 0 candidates: local 0 -> global 0 (score 1.0), local 1 -> global 2 (score 9.0)
  //   rank 1 candidates: local 0 -> global 1 (score 5.0), local 1 -> global 3 (score 7.0)
  // Sorted descending by score: global 2 (9.0), global 3 (7.0), global 1 (5.0), global 0 (1.0).
  // The exact global top-2 is therefore {2, 3}.
  const int num_rows = 1, dcp_size = 2, topk = 2;
  // AllGathered layout is [dcp_size, num_rows, topk].
  const std::vector<float> gathered_scores = {1.0f, 9.0f, 5.0f, 7.0f};
  const std::vector<int32_t> gathered_raw_indices = {0, 1, 0, 1};

  const std::vector<int32_t> out =
      RunMergeDcpTopKCandidates(gathered_scores, gathered_raw_indices, num_rows, dcp_size, topk);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0], 2);
  EXPECT_EQ(out[1], 3);
}

TEST_F(DcpTopKMergeTest, MergeDcpTopKCandidatesUnfilledSlotsSortLast) {
  // dcp_size=2, topk=2, one row. Only one real candidate exists; everything else is unfilled and
  // must sort below it, leaving -1 padding rather than a bogus position.
  const int num_rows = 1, dcp_size = 2, topk = 2;
  const std::vector<float> gathered_scores = {-FLT_MAX, -FLT_MAX, 3.0f, -FLT_MAX};
  const std::vector<int32_t> gathered_raw_indices = {-1, -1, 1, -1};

  const std::vector<int32_t> out =
      RunMergeDcpTopKCandidates(gathered_scores, gathered_raw_indices, num_rows, dcp_size, topk);
  ASSERT_EQ(out.size(), 2u);
  // local 1 on rank 1 -> global 1 * 2 + 1 = 3.
  EXPECT_EQ(out[0], 3);
  EXPECT_EQ(out[1], -1);
}

TEST_F(DcpTopKMergeTest, MergeDcpTopKCandidatesSingleRankIsNoOp) {
  // dcp_size <= 1 returns early without touching the output (nothing to merge). Pre-fill the device
  // buffer with a sentinel through the same cudaMalloc+cudaMemcpy path the other helpers use, since a
  // freshly cudaMalloc'd buffer the kernel never writes holds unspecified bytes, not -1.
  const int num_rows = 2, dcp_size = 1, topk = 4;
  const std::vector<float> gathered_scores(static_cast<size_t>(num_rows) * topk, 0.0f);
  const std::vector<int32_t> gathered_raw_indices(static_cast<size_t>(num_rows) * topk, -1);
  const std::vector<int32_t> sentinel(static_cast<size_t>(num_rows) * topk, -777);

  float* dev_scores = nullptr;
  int32_t* dev_indices = nullptr;
  int32_t* dev_out = nullptr;
  const size_t out_bytes = sentinel.size() * sizeof(int32_t);
  ASSERT_EQ(cudaMalloc(&dev_scores, gathered_scores.size() * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_indices, gathered_raw_indices.size() * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_out, out_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_out, sentinel.data(), out_bytes, cudaMemcpyHostToDevice), cudaSuccess);

  InvokeMergeDcpTopKCandidates(dev_scores, dev_indices, dev_out, num_rows, dcp_size, topk, stream_);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

  std::vector<int32_t> out(sentinel.size());
  ASSERT_EQ(cudaMemcpy(out.data(), dev_out, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
  cudaFree(dev_scores);
  cudaFree(dev_indices);
  cudaFree(dev_out);

  for (int32_t v : out) {
    EXPECT_EQ(v, -777) << "dcp_size<=1 must leave the output buffer untouched";
  }
}

TEST_F(DcpTopKMergeTest, MergeDcpTopKCandidatesMatchesHostReferenceAcrossManyShapes) {
  for (const int num_rows : {1, 2, 5}) {
    for (const int dcp_size : {2, 3, 4}) {
      for (const int topk : {1, 3, 8, 17}) {
        const size_t total = static_cast<size_t>(dcp_size) * num_rows * topk;
        std::vector<float> gathered_scores(total);
        std::vector<int32_t> gathered_raw_indices(total);
        // Distinct descending scores so the expected top-K order is unambiguous, and a
        // rank-dependent number of unfilled slots to exercise the -1 padding path.
        for (int rank = 0; rank < dcp_size; ++rank) {
          for (int r = 0; r < num_rows; ++r) {
            for (int k = 0; k < topk; ++k) {
              const size_t idx = (static_cast<size_t>(rank) * num_rows + r) * topk + k;
              const bool filled = (k % (rank + 2)) != 0;
              gathered_raw_indices[idx] = filled ? k : -1;
              gathered_scores[idx] = filled ? static_cast<float>((rank * 1000) + (r * 100) + k) : -FLT_MAX;
            }
          }
        }

        const std::vector<int32_t> out =
            RunMergeDcpTopKCandidates(gathered_scores, gathered_raw_indices, num_rows, dcp_size, topk);
        const std::vector<int32_t> expected =
            ReferenceMergeDcpTopKCandidates(gathered_scores, gathered_raw_indices, num_rows, dcp_size, topk);
        ASSERT_EQ(out.size(), expected.size());
        for (size_t i = 0; i < out.size(); ++i) {
          EXPECT_EQ(out[i], expected[i]) << "num_rows=" << num_rows << " dcp_size=" << dcp_size << " topk=" << topk
                                         << " row=" << i / topk << " k=" << i % topk;
        }
      }
    }
  }
}

TEST_F(DcpTopKMergeTest, MergeDcpTopKCandidatesMergedSetEqualsFullRowTopK) {
  // The pigeonhole argument the kernel relies on: merging only each rank's local top-K is exact.
  // Build a full global score row, shard it round-robin (global position p owned by rank p % dcp),
  // take each rank's local top-K, merge, and compare against sorting the full row directly.
  const int dcp_size = 4, topk = 6;
  const int global_tokens = dcp_size * topk;  // exactly fill the merge window
  std::vector<float> full_scores(static_cast<size_t>(global_tokens));
  for (int p = 0; p < global_tokens; ++p) {
    // Deterministic but non-monotonic so the top-K is not simply the last K positions.
    full_scores[p] = static_cast<float>((p * 37) % 101) - 50.0f;
    // Keep scores unique so the reference comparison has no tie ambiguity.
    full_scores[p] += static_cast<float>(p) * 0.001f;
  }

  const int num_rows = 1;
  std::vector<float> gathered_scores(static_cast<size_t>(dcp_size) * num_rows * topk);
  std::vector<int32_t> gathered_raw_indices(static_cast<size_t>(dcp_size) * num_rows * topk, -1);
  for (int rank = 0; rank < dcp_size; ++rank) {
    // This rank's local view: global position p with p % dcp_size == rank maps to local p / dcp_size.
    std::vector<std::pair<float, int32_t>> local;  // (score, local index)
    for (int p = rank; p < global_tokens; p += dcp_size) {
      local.emplace_back(full_scores[p], p / dcp_size);
    }
    std::stable_sort(local.begin(), local.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int k = 0; k < topk; ++k) {
      const size_t idx = static_cast<size_t>(rank) * num_rows * topk + k;
      if (k < static_cast<int>(local.size())) {
        gathered_scores[idx] = local[k].first;
        gathered_raw_indices[idx] = local[k].second;
      } else {
        gathered_scores[idx] = -FLT_MAX;
        gathered_raw_indices[idx] = -1;
      }
    }
  }

  const std::vector<int32_t> merged =
      RunMergeDcpTopKCandidates(gathered_scores, gathered_raw_indices, num_rows, dcp_size, topk);

  // Reference: sort the full global row directly.
  std::vector<int32_t> order(static_cast<size_t>(global_tokens));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int32_t a, int32_t b) { return full_scores[a] > full_scores[b]; });
  std::vector<int32_t> expected_topk(order.begin(), order.begin() + topk);

  ASSERT_EQ(merged.size(), static_cast<size_t>(topk));
  for (int k = 0; k < topk; ++k) {
    EXPECT_EQ(merged[k], expected_topk[k])
        << "merged local-top-K must equal the exact global top-K at k=" << k;
  }
}

// ---------------------------------------------------------------------------
// InvokeFilterDcpTopKToLocalSlots
// ---------------------------------------------------------------------------

TEST_F(DcpTopKMergeTest, FilterDcpTopKKeepsOnlyOwnedPositionsAndCompacts) {
  // dcp_size=2, dcp_rank=0, so only even global positions are owned by this rank.
  // page_bits=2 -> 4 local positions per page (page_size = 1 << page_bits = 4), so local indices
  // 0-3 live on page 0 and 4-7 on page 1; topk=5 so one slot is unowned and one is padding.
  const int num_rows = 1, topk = 5, dcp_size = 2, dcp_rank = 0, page_bits = 2;
  // Global positions: 0 (owned, local 0 -> page 0), 3 (not owned, odd), 8 (owned, local 4 -> page 1),
  // 2 (owned, local 1 -> page 0), -1 (padding).
  const std::vector<int32_t> global_positions = {0, 3, 8, 2, -1};
  // Two logical pages; physical block ids 7 (page 0), 9 (page 1).
  const std::vector<int32_t> block_table = {7, 9};
  const FilterReference out = RunFilterDcpTopKToLocalSlots(global_positions, block_table, /*block_table_stride=*/2,
                                                           num_rows, topk, dcp_size, dcp_rank, page_bits);

  ASSERT_EQ(out.topk_length.size(), 1u);
  EXPECT_EQ(out.topk_length[0], 3) << "only the three owned non-negative positions survive";
  // local 0 -> page 0 (block 7), slot 0 -> (7 << 2) | 0 = 28
  // local 4 -> page 1 (block 9), slot 0 -> (9 << 2) | 0 = 36
  // local 1 -> page 0 (block 7), slot 1 -> (7 << 2) | 1 = 29
  EXPECT_EQ(out.local_indices[0], 28);
  EXPECT_EQ(out.local_indices[1], 36);
  EXPECT_EQ(out.local_indices[2], 29);
}

TEST_F(DcpTopKMergeTest, FilterDcpTopKOwnsNothingWhenAllPositionsBelongElsewhere) {
  const int num_rows = 1, topk = 3, dcp_size = 4, dcp_rank = 3, page_bits = 2;
  // All positions map to rank 0/1/2, none to rank 3.
  const std::vector<int32_t> global_positions = {0, 1, 2};
  const std::vector<int32_t> block_table = {5};
  const FilterReference out = RunFilterDcpTopKToLocalSlots(global_positions, block_table, /*block_table_stride=*/1,
                                                           num_rows, topk, dcp_size, dcp_rank, page_bits);
  EXPECT_EQ(out.topk_length[0], 0);
}

TEST_F(DcpTopKMergeTest, FilterDcpTopKMatchesHostReferenceAcrossRanksAndShapes) {
  for (const int dcp_size : {2, 4}) {
    for (int dcp_rank = 0; dcp_rank < dcp_size; ++dcp_rank) {
      for (const int topk : {1, 5, 16}) {
        for (const int page_bits : {2, 6}) {
          const int num_rows = 3;
          const int page_size = 1 << page_bits;
          const int max_local_idx = topk * 2;
          const int64_t block_table_stride = max_local_idx / page_size + 2;
          std::vector<int32_t> global_positions(static_cast<size_t>(num_rows) * topk);
          for (size_t i = 0; i < global_positions.size(); ++i) {
            // Every fifth entry is padding; the rest are valid global positions.
            global_positions[i] = (i % 5 == 4) ? -1 : static_cast<int32_t>((i * 3) % (dcp_size * max_local_idx));
          }
          std::vector<int32_t> block_table(static_cast<size_t>(num_rows) * block_table_stride);
          for (size_t i = 0; i < block_table.size(); ++i) {
            block_table[i] = static_cast<int32_t>(i + 1);  // non-zero physical ids so a missed slot is visible
          }

          const FilterReference out =
              RunFilterDcpTopKToLocalSlots(global_positions, block_table, block_table_stride, num_rows, topk,
                                           dcp_size, dcp_rank, page_bits);
          const FilterReference expected =
              ReferenceFilterDcpTopKToLocalSlots(global_positions, block_table, block_table_stride, num_rows, topk,
                                                 dcp_size, dcp_rank, page_bits, /*batch_indices=*/nullptr);
          for (int r = 0; r < num_rows; ++r) {
            EXPECT_EQ(out.topk_length[r], expected.topk_length[r])
                << "dcp_size=" << dcp_size << " dcp_rank=" << dcp_rank << " topk=" << topk << " row=" << r;
            // The survivor set (front-compacted, order irrelevant beyond the compaction) must match.
            std::vector<int32_t> got(out.local_indices.begin() + static_cast<int64_t>(r) * topk,
                                     out.local_indices.begin() + static_cast<int64_t>(r) * topk + out.topk_length[r]);
            std::vector<int32_t> want(expected.local_indices.begin() + static_cast<int64_t>(r) * topk,
                                      expected.local_indices.begin() + static_cast<int64_t>(r) * topk +
                                          expected.topk_length[r]);
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            EXPECT_EQ(got, want) << "dcp_size=" << dcp_size << " dcp_rank=" << dcp_rank << " topk=" << topk
                                 << " row=" << r;
          }
        }
      }
    }
  }
}

TEST_F(DcpTopKMergeTest, FilterDcpTopKUsesBatchIndicesForPerTokenBlockTableRows) {
  // Flash/prefill batches have one block_table row per REQUEST but one token per row of
  // global_positions; batch_indices[row] selects the request's block table row. Two tokens from the
  // same request (both mapping to block_table row 0) with different block ids than row 1 proves the
  // indirection is actually used.
  const int num_rows = 2, topk = 2, dcp_size = 1, dcp_rank = 0, page_bits = 2;
  const std::vector<int32_t> global_positions = {0, 1, 0, 1};  // both tokens: local 0 and local 1
  const std::vector<int32_t> block_table = {7, 7, 99, 99};     // request 0 -> block 7, request 1 -> block 99
  const std::vector<int32_t> batch_indices = {0, 0};           // both tokens belong to request 0

  const FilterReference out =
      RunFilterDcpTopKToLocalSlots(global_positions, block_table, /*block_table_stride=*/2, num_rows, topk,
                                   dcp_size, dcp_rank, page_bits, &batch_indices);
  ASSERT_EQ(out.topk_length.size(), 2u);
  EXPECT_EQ(out.topk_length[0], 2);
  EXPECT_EQ(out.topk_length[1], 2);
  for (int r = 0; r < num_rows; ++r) {
    EXPECT_EQ(out.local_indices[static_cast<size_t>(r) * topk + 0], 28)  // (7 << 2) | 0
        << "row " << r << " must resolve through request 0's block table, not its own row";
    EXPECT_EQ(out.local_indices[static_cast<size_t>(r) * topk + 1], 29);  // (7 << 2) | 1
  }

  // Same positions, but with each token pointing at its own request row.
  const std::vector<int32_t> per_token_batch_indices = {0, 1};
  const FilterReference out2 =
      RunFilterDcpTopKToLocalSlots(global_positions, block_table, /*block_table_stride=*/2, num_rows, topk,
                                   dcp_size, dcp_rank, page_bits, &per_token_batch_indices);
  EXPECT_EQ(out2.local_indices[0], 28);  // row 0 -> request 0 -> block 7
  EXPECT_EQ(out2.local_indices[1], 29);
  EXPECT_EQ(out2.local_indices[2], 396);  // row 1 -> request 1 -> block 99: (99 << 2) | 0
  EXPECT_EQ(out2.local_indices[3], 397);
}

}  // namespace ksana_llm
