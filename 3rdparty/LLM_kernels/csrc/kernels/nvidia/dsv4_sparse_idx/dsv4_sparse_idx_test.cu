/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <vector>

namespace llm_kernels::nvidia {

namespace {

struct SwaCase {
  int token_num;
  int width;
  int mid_gap_mod;  // sprinkle mid-row -1 every N rows (0 = never)
};

class Dsv4SparseIdxTest : public ::testing::TestWithParam<SwaCase> {};

TEST_P(Dsv4SparseIdxTest, SwaCompactionAndLengths) {
  const auto p = GetParam();
  const int token_num = p.token_num;
  const int width = p.width;
  std::vector<int32_t> h(static_cast<size_t>(token_num) * width);
  std::vector<int32_t> expect_len(token_num);

  srand(42);
  for (int r = 0; r < token_num; ++r) {
    // Right-aligned window: head -1 gaps, then valid token slots.
    const int gaps = rand() % width;
    for (int i = 0; i < width; ++i) h[static_cast<size_t>(r) * width + i] = -1;
    int cnt = 0;
    for (int v = gaps; v < width; ++v) {
      h[static_cast<size_t>(r) * width + v] = 1000000 + v;
      ++cnt;
    }
    if (p.mid_gap_mod > 0 && r % p.mid_gap_mod == 0 && cnt > 4) {
      h[static_cast<size_t>(r) * width + gaps + 2] = -1;
      --cnt;
    }
    expect_len[r] = cnt;
  }

  int32_t* d_idx = nullptr;
  int32_t* d_len = nullptr;
  ASSERT_EQ(cudaMalloc(&d_idx, h.size() * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_len, token_num * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_idx, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

  ConvertSwaIndicesToPrefixValid(d_idx, token_num, width, d_len, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  std::vector<int32_t> out(h.size());
  std::vector<int32_t> outl(token_num);
  ASSERT_EQ(cudaMemcpy(out.data(), d_idx, h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(outl.data(), d_len, token_num * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);

  for (int r = 0; r < token_num; ++r) {
    ASSERT_EQ(outl[r], expect_len[r]) << "row " << r << " length";
    for (int i = 0; i < outl[r]; ++i) {
      ASSERT_GE(out[static_cast<size_t>(r) * width + i], 0) << "row " << r << " prefix entry " << i;
    }
    for (int i = outl[r]; i < width; ++i) {
      ASSERT_EQ(out[static_cast<size_t>(r) * width + i], -1) << "row " << r << " tail entry " << i;
    }
  }
  cudaStreamDestroy(stream);
  cudaFree(d_idx);
  cudaFree(d_len);
}

INSTANTIATE_TEST_SUITE_P(SwaShapes, Dsv4SparseIdxTest,
                         ::testing::Values(SwaCase{1000, 128, 3},   // SWA window
                                           SwaCase{500, 192, 0},   // DSpark-padded width
                                           SwaCase{64, 128, 7},
                                           SwaCase{1, 128, 0}));

TEST(Dsv4SparseIdxLengths, PrefixValidRows) {
  const int token_num = 1000;
  const int width = 512;  // C4 index_topk
  std::vector<int32_t> h(static_cast<size_t>(token_num) * width, -1);
  std::vector<int32_t> expect(token_num);
  srand(7);
  for (int r = 0; r < token_num; ++r) {
    const int len = rand() % (width + 1);
    for (int i = 0; i < len; ++i) h[static_cast<size_t>(r) * width + i] = r * 1000 + i;
    expect[r] = len;
  }
  int32_t* d_idx = nullptr;
  int32_t* d_len = nullptr;
  ASSERT_EQ(cudaMalloc(&d_idx, h.size() * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_len, token_num * sizeof(int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_idx, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ComputePrefixValidLengths(d_idx, token_num, width, d_len, stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<int32_t> out(token_num);
  ASSERT_EQ(cudaMemcpy(out.data(), d_len, token_num * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
  for (int r = 0; r < token_num; ++r) {
    ASSERT_EQ(out[r], expect[r]) << "row " << r;
  }
  cudaStreamDestroy(stream);
  cudaFree(d_idx);
  cudaFree(d_len);
}

}  // namespace
}  // namespace llm_kernels::nvidia
