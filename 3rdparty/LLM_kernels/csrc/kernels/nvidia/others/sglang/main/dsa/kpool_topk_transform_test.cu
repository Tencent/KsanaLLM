/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * Unit tests for the DSA kpool pool-level top-K transform kernel.
 */

#include "csrc/kernels/nvidia/others/sglang/main/dsa/kpool_topk_transform.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

// Mirror of the kernel-side compile-time constant SGL_GROUP_TOPK (groups kept per row).
static constexpr int32_t kGroupTopK = 512;
// Offset added to each score row when row_starts is exercised.
static constexpr int32_t kRowStartOffset = 8;
// Page (block) size used by the page table, distinct from pool_size so tests
// catch page/token index-unit confusion.
static constexpr uint32_t kPageBits = 4;
static constexpr uint32_t kPageSize = 1u << kPageBits;
// Page table values are (batch_id + 1) * kPageValueBase + page_id, so they stay
// positive and the encoded (page, offset) pair is uniquely invertible back to
// the raw token.
static constexpr int32_t kPageValueBase = 1 << 20;
// Fill value for dst before the launch; any column left unwritten fails verification.
static constexpr int32_t kDstSentinel = -12345;

namespace {

// Distinct random scores in (-1, 1). Distinctness keeps the top-K group set deterministic:
// the kernel breaks exact score ties in non-deterministic atomic order.
std::vector<float> GenDistinctScores(size_t n, std::mt19937* rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::set<float> seen;
  std::vector<float> out;
  while (out.size() < n) {
    const float x = dist(*rng);
    if (seen.insert(x).second) out.push_back(x);
  }
  return out;
}

// Indices of the k largest scores, descending.
std::vector<int32_t> TopKIndices(const std::vector<float>& scores, int32_t k) {
  std::vector<int32_t> idx(scores.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&scores](int32_t a, int32_t b) { return scores[a] > scores[b]; });
  idx.resize(k);
  return idx;
}

}  // namespace

class KPoolTopKTransformTest : public NvidiaTestSuitBase {
 protected:
  using NvidiaTestSuitBase::stream;

  // Runs the kernel and verifies the result against a CPU reference.
  //   lengths           : score row length per work.
  //   pool_size         : tokens per pool group (> 1).
  //   use_page_table    : map raw tokens through a per-batch page table.
  //   use_batch_indices : prefill dispatch (batch_indices provided), else decode dispatch.
  //   use_row_starts    : offset each score row by kRowStartOffset.
  //   use_seq_lens      : append the ragged tail (seq_lens % pool_size tokens).
  //   extend_len        : decode only: works per batch (batch_id = bid / extend_len).
  //   pad_out_cols_to_64: round out_cols up to a multiple of 64 (as the GLM kpool
  //                       path does for the flash_mla sparse kernels); padding
  //                       columns must be -1.
  //
  // Rows with length <= kGroupTopK take the leading groups in order (deterministic, checked
  // exactly). Longer rows go through the radix top-K: the selected group set and per-column
  // slot layout are checked, but not the order of groups (non-deterministic).
  void TestCorrectness(const std::vector<uint32_t>& lengths, int32_t pool_size, bool use_page_table,
                       bool use_batch_indices, bool use_row_starts, bool use_seq_lens, uint32_t extend_len = 1,
                       bool pad_out_cols_to_64 = false) {
    const uint32_t batch_size = static_cast<uint32_t>(lengths.size());
    ASSERT_GT(batch_size, 0u);
    ASSERT_GT(pool_size, 1);
    ASSERT_TRUE(use_batch_indices || extend_len > 0u);

    const int32_t tail_cols = use_seq_lens ? pool_size - 1 : 0;
    const int32_t token_topk = kGroupTopK * pool_size;
    const int32_t raw_out_cols = token_topk + tail_cols;
    const int32_t out_cols = pad_out_cols_to_64 ? (raw_out_cols + 63) / 64 * 64 : raw_out_cols;
    const int64_t dst_stride = out_cols;
    const int32_t max_length = static_cast<int32_t>(*std::max_element(lengths.begin(), lengths.end()));
    const int64_t score_stride = (use_row_starts ? kRowStartOffset : 0) + max_length;
    const int32_t page_stride =
        (max_length * pool_size + pool_size + static_cast<int32_t>(kPageSize) - 1) / static_cast<int32_t>(kPageSize) +
        2;
    const uint32_t num_batches = use_batch_indices ? 2u : (batch_size + extend_len - 1) / extend_len;

    std::mt19937 rng(42u);

    std::vector<float> h_score = GenDistinctScores(static_cast<size_t>(batch_size) * score_stride, &rng);
    std::vector<int32_t> h_lengths(batch_size);
    std::vector<int32_t> h_row_starts(batch_size, kRowStartOffset);
    std::vector<int32_t> h_seq_lens(batch_size);
    std::vector<int32_t> h_batch_indices(batch_size);
    for (uint32_t bid = 0; bid < batch_size; ++bid) {
      h_lengths[bid] = static_cast<int32_t>(lengths[bid]);
      // Any value with the desired remainder works; use the realistic total token count.
      h_seq_lens[bid] = h_lengths[bid] * pool_size + static_cast<int32_t>((bid * 2 + 1) % pool_size);
      h_batch_indices[bid] = static_cast<int32_t>((bid + 1) % num_batches);
    }

    std::vector<int32_t> h_page_table;
    if (use_page_table) {
      h_page_table.resize(static_cast<size_t>(num_batches) * page_stride);
      for (uint32_t b = 0; b < num_batches; ++b) {
        for (int32_t page = 0; page < page_stride; ++page) {
          h_page_table[b * page_stride + page] = (b + 1) * kPageValueBase + page;
        }
      }
    }

    std::vector<int32_t> h_dst(static_cast<size_t>(batch_size) * out_cols, kDstSentinel);

    const size_t score_elem = static_cast<size_t>(batch_size) * score_stride;
    const size_t dst_elem = static_cast<size_t>(batch_size) * out_cols;
    const size_t page_elem = use_page_table ? static_cast<size_t>(num_batches) * page_stride : 0;
    BufferMeta d_score = CreateBuffer<float>(MEMORY_GPU, {score_elem});
    BufferMeta d_lengths = CreateBuffer<int32_t>(MEMORY_GPU, {batch_size});
    BufferMeta d_dst = CreateBuffer<int32_t>(MEMORY_GPU, {dst_elem});
    BufferMeta d_page_table = use_page_table ? CreateBuffer<int32_t>(MEMORY_GPU, {page_elem}) : BufferMeta{};
    BufferMeta d_batch_indices = use_batch_indices ? CreateBuffer<int32_t>(MEMORY_GPU, {batch_size}) : BufferMeta{};
    BufferMeta d_row_starts = use_row_starts ? CreateBuffer<int32_t>(MEMORY_GPU, {batch_size}) : BufferMeta{};
    BufferMeta d_seq_lens = use_seq_lens ? CreateBuffer<int32_t>(MEMORY_GPU, {batch_size}) : BufferMeta{};

    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_score.data_ptr, h_score.data(), score_elem * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_lengths.data_ptr, h_lengths.data(), batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_dst.data_ptr, h_dst.data(), dst_elem * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (use_page_table) {
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_page_table.data_ptr, h_page_table.data(), page_elem * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (use_batch_indices) {
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_batch_indices.data_ptr, h_batch_indices.data(), batch_size * sizeof(int32_t),
                                         cudaMemcpyHostToDevice));
    }
    if (use_row_starts) {
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_row_starts.data_ptr, h_row_starts.data(), batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (use_seq_lens) {
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(d_seq_lens.data_ptr, h_seq_lens.data(), batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    kpool::launch_kpool_topk_transform(
        static_cast<const float*>(d_score.data_ptr), score_stride, static_cast<const int32_t*>(d_lengths.data_ptr),
        static_cast<int32_t*>(d_dst.data_ptr), dst_stride, pool_size, out_cols,
        use_page_table ? static_cast<const int32_t*>(d_page_table.data_ptr) : nullptr, page_stride, kPageBits,
        use_batch_indices ? static_cast<const int32_t*>(d_batch_indices.data_ptr) : nullptr,
        use_batch_indices ? 0u : extend_len,
        use_row_starts ? static_cast<const int32_t*>(d_row_starts.data_ptr) : nullptr,
        use_seq_lens ? static_cast<const int32_t*>(d_seq_lens.data_ptr) : nullptr, batch_size, stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    std::vector<int32_t> out(dst_elem);
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(out.data(), d_dst.data_ptr, dst_elem * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (uint32_t bid = 0; bid < batch_size; ++bid) {
      const int32_t length = h_lengths[bid];
      const int32_t row_start = use_row_starts ? kRowStartOffset : 0;
      const int32_t history_len = std::min<int64_t>(static_cast<int64_t>(length) * pool_size, token_topk);
      const int32_t tail_count = use_seq_lens ? (h_seq_lens[bid] % pool_size) : 0;
      const int32_t batch_id = use_batch_indices ? h_batch_indices[bid] : static_cast<int32_t>(bid / extend_len);
      const int32_t page_base = use_page_table ? (batch_id + 1) * kPageValueBase : 0;
      const auto decode_raw = [&](int32_t v) -> int32_t {
        if (!use_page_table) return v;
        return (((v >> kPageBits) - page_base) << kPageBits) | (v & (kPageSize - 1));
      };
      const auto encode_raw = [&](int32_t raw) -> int32_t {
        if (!use_page_table) return raw;
        return ((page_base + (raw >> kPageBits)) << kPageBits) | (raw & (kPageSize - 1));
      };

      std::vector<int32_t> selected_groups;
      if (length > kGroupTopK) {
        const float* row = h_score.data() + static_cast<size_t>(bid) * score_stride + row_start;
        selected_groups = TopKIndices(std::vector<float>(row, row + length), kGroupTopK);
      }
      std::vector<int32_t> group_hits(length > kGroupTopK ? length : 0, 0);

      const int32_t* dst_row = out.data() + static_cast<size_t>(bid) * dst_stride;
      for (int32_t col = 0; col < out_cols; ++col) {
        const int32_t v = dst_row[col];
        if (col < history_len) {
          EXPECT_NE(v, -1) << "unwritten/-1 inside history region, bid=" << bid << " col=" << col;
          const int32_t raw = decode_raw(v);
          // Slot layout: a raw token keeps its slot within its pool group.
          EXPECT_EQ(raw % pool_size, col % pool_size) << "slot mismatch, bid=" << bid << " col=" << col << " v=" << v;
          const int32_t group = raw / pool_size;
          if (length <= kGroupTopK) {
            // Short rows select the leading groups in order: raw token == col.
            EXPECT_EQ(raw, col) << "short row mismatch, bid=" << bid << " col=" << col << " v=" << v;
          } else {
            ASSERT_GE(group, 0) << "group out of range, bid=" << bid << " col=" << col << " v=" << v;
            ASSERT_LT(group, length) << "group out of range, bid=" << bid << " col=" << col << " v=" << v;
            ++group_hits[group];
          }
        } else if (col < history_len + tail_count) {
          const int32_t raw = length * pool_size + (col - history_len);
          EXPECT_EQ(v, encode_raw(raw)) << "tail mismatch, bid=" << bid << " col=" << col;
        } else {
          EXPECT_EQ(v, -1) << "padding mismatch, bid=" << bid << " col=" << col << " v=" << v;
        }
      }

      if (length > kGroupTopK) {
        // Exactly kGroupTopK distinct groups, each contributing every slot once.
        std::vector<int32_t> got;
        for (int32_t g = 0; g < length; ++g) {
          if (group_hits[g] > 0) {
            EXPECT_EQ(group_hits[g], pool_size) << "group " << g << " hit " << group_hits[g] << " times, bid=" << bid;
            got.push_back(g);
          }
        }
        std::sort(selected_groups.begin(), selected_groups.end());
        EXPECT_EQ(got, selected_groups) << "selected group set mismatch, bid=" << bid;
      }
    }

    DeleteBuffer(d_score);
    DeleteBuffer(d_lengths);
    DeleteBuffer(d_dst);
    DeleteBuffer(d_page_table);
    DeleteBuffer(d_batch_indices);
    DeleteBuffer(d_row_starts);
    DeleteBuffer(d_seq_lens);
  }
};

// Rows with length <= kGroupTopK skip the radix top-K and emit the leading groups in order.
TEST_F(KPoolTopKTransformTest, ShortRowsIdentityMapping) {
  // 512 is the boundary length still taking the short path.
  TestCorrectness(/*lengths=*/{4, 100, 512}, /*pool_size=*/4, /*use_page_table=*/false,
                  /*use_batch_indices=*/false, /*use_row_starts=*/false, /*use_seq_lens=*/false);
}

// Rows with length > kGroupTopK select the kGroupTopK highest-scoring groups.
TEST_F(KPoolTopKTransformTest, LongRowsSelectTopKGroups) {
  // 513 is the minimal length taking the radix top-K path.
  TestCorrectness(/*lengths=*/{513, 700}, /*pool_size=*/4, /*use_page_table=*/false,
                  /*use_batch_indices=*/false, /*use_row_starts=*/false, /*use_seq_lens=*/false);
}

// Decode path with page table lookup and ragged tail append (mixed short/long rows).
TEST_F(KPoolTopKTransformTest, PageTableAndTailAppend) {
  TestCorrectness(/*lengths=*/{600, 30}, /*pool_size=*/4, /*use_page_table=*/true,
                  /*use_batch_indices=*/false, /*use_row_starts=*/false, /*use_seq_lens=*/true);
}

// Prefill path: batch ids come from batch_indices instead of bid / extend_len.
TEST_F(KPoolTopKTransformTest, PrefillBatchIndices) {
  TestCorrectness(/*lengths=*/{650, 20, 515}, /*pool_size=*/4, /*use_page_table=*/true,
                  /*use_batch_indices=*/true, /*use_row_starts=*/false, /*use_seq_lens=*/true);
}

// Score row offsets, decode with multiple works per batch, and a different pool size.
TEST_F(KPoolTopKTransformTest, RowStartsDecodeExtendLenSmallPool) {
  TestCorrectness(/*lengths=*/{520, 8, 640, 12}, /*pool_size=*/2, /*use_page_table=*/true,
                  /*use_batch_indices=*/false, /*use_row_starts=*/true, /*use_seq_lens=*/true,
                  /*extend_len=*/2);
}

// GLM kpool shape: out_cols is padded from 2048 + 4 - 1 = 2051 up to a multiple of 64
// (2112) for the flash_mla sparse kernels; the padding columns must be -1.
TEST_F(KPoolTopKTransformTest, PaddedOutColsFilledWithMinusOne) {
  TestCorrectness(/*lengths=*/{600, 30}, /*pool_size=*/4, /*use_page_table=*/true,
                  /*use_batch_indices=*/false, /*use_row_starts=*/false, /*use_seq_lens=*/true,
                  /*extend_len=*/1, /*pad_out_cols_to_64=*/true);
}

// Prefill variant of the padded width: batch_indices dispatch with padding.
TEST_F(KPoolTopKTransformTest, PaddedOutColsPrefill) {
  TestCorrectness(/*lengths=*/{650, 20, 515}, /*pool_size=*/4, /*use_page_table=*/true,
                  /*use_batch_indices=*/true, /*use_row_starts=*/false, /*use_seq_lens=*/true,
                  /*extend_len=*/1, /*pad_out_cols_to_64=*/true);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
