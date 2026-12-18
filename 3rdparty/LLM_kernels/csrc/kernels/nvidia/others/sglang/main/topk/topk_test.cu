/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * Unit tests for the top-K transform kernels ported from SGLang DeepSeek-V4:
 *   https://github.com/sgl-project/sglang/blob/main/python/sglang/jit_kernel/csrc/deepseek_v4/topk_v2.cuh
 */

#include "csrc/kernels/nvidia/others/sglang/main/topk/topk_wrapper.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

using topk::TopKWrapper;

class TopKTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }
  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;

  // Apply the kernel's `page_to_indices` transform on the host:
  //   mask = (1 << page_bits) - 1
  //   out  = (page_table[i >> page_bits] << page_bits) | (i & mask)
  static int32_t PageToIndicesHost(const int32_t* page_table, uint32_t i, uint32_t page_bits) {
    const uint32_t mask = (1u << page_bits) - 1u;
    return (page_table[i >> page_bits] << page_bits) | static_cast<int32_t>(i & mask);
  }
};

// ----------------------------------------------------------------------------
// Wrapper API forwards for a short-path scenario.
// ----------------------------------------------------------------------------
TEST_F(TopKTestSuit, WrapperV2ForwardsToLauncher) {
  using Wrap = TopKWrapper<float, int32_t>;

  constexpr uint32_t batch_size = 1;
  constexpr uint32_t seq_len = 128;
  constexpr uint32_t page_size = 16;
  constexpr uint32_t page_bits = 4;
  constexpr uint32_t K = 512;

  const int64_t score_stride = seq_len;
  const int64_t page_table_stride = (seq_len + page_size - 1) / page_size;

  BufferMeta scores = CreateBuffer<float>(MemoryType::MEMORY_GPU, {seq_len}, /*is_random_init=*/true);
  BufferMeta seq_lens_buf = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {batch_size});
  BufferMeta page_table = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {(seq_len + page_size - 1) / page_size});
  BufferMeta page_indices = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {K});
  BufferMeta metadata = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {(batch_size + 1) * 4});

  uint32_t sl_h = seq_len;
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(seq_lens_buf.data_ptr, &sl_h, sizeof(uint32_t), cudaMemcpyHostToDevice));

  Wrap::TransformV2(seq_lens_buf.data_ptr, scores.data_ptr, page_table.data_ptr, page_indices.data_ptr,
                    /*raw_indices_out=*/nullptr, metadata.data_ptr, score_stride, page_table_stride, batch_size,
                    page_bits, /*max_seq_len=*/seq_len, /*static_cluster_threshold=*/-1,
                    /*batch_indices=*/nullptr, /*extend_len=*/1, /*k=*/K, stream);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  DeleteBuffer(scores);
  DeleteBuffer(seq_lens_buf);
  DeleteBuffer(page_table);
  DeleteBuffer(page_indices);
  DeleteBuffer(metadata);
}

// ----------------------------------------------------------------------------
// TopKV2 smoke: RegisterTopK short-path completes without error.
// ----------------------------------------------------------------------------
TEST_F(TopKTestSuit, TopKV2SmokeShortPath) {
  constexpr uint32_t batch_size = 2;
  constexpr uint32_t seq_len = 1024;
  constexpr uint32_t page_size = 16;
  constexpr uint32_t page_bits = 4;
  constexpr uint32_t K = 512;
  const int64_t score_stride = seq_len;
  const int64_t page_table_stride = (seq_len + page_size - 1) / page_size;

  BufferMeta scores = CreateBuffer<float>(MemoryType::MEMORY_GPU, {batch_size * static_cast<size_t>(score_stride)},
                                          /*is_random_init=*/true);
  BufferMeta seq_lens_buf = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {batch_size});
  BufferMeta page_table =
      CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {batch_size * static_cast<size_t>(page_table_stride)});
  BufferMeta page_indices = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {batch_size * K});
  BufferMeta metadata = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {(batch_size + 1) * 4});

  std::vector<uint32_t> sl_h(batch_size, seq_len);
  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(seq_lens_buf.data_ptr, sl_h.data(), sl_h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  std::vector<int32_t> pt_h(batch_size * page_table_stride);
  std::iota(pt_h.begin(), pt_h.end(), 0);
  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(page_table.data_ptr, pt_h.data(), pt_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  TopKWrapper<float, int32_t>::TransformV2(
      seq_lens_buf.data_ptr, scores.data_ptr, page_table.data_ptr, page_indices.data_ptr,
      /*raw_indices_out=*/nullptr, metadata.data_ptr, score_stride, page_table_stride, batch_size,
      /*page_bits=*/page_bits, /*max_seq_len=*/seq_len, /*static_cluster_threshold=*/-1,
      /*batch_indices=*/nullptr, /*extend_len=*/1, /*k=*/K, stream);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  DeleteBuffer(scores);
  DeleteBuffer(seq_lens_buf);
  DeleteBuffer(page_table);
  DeleteBuffer(page_indices);
  DeleteBuffer(metadata);
}

// ----------------------------------------------------------------------------
// TopKV2 trivial_transform correctness: page_indices for seq_len < K match the
// expected page transform, with -1 sentinel padding.
// ----------------------------------------------------------------------------
TEST_F(TopKTestSuit, TopKV2TrivialTransformCorrectness) {
  constexpr uint32_t batch_size = 1;
  constexpr uint32_t seq_len = 256;
  constexpr uint32_t page_size = 16;
  constexpr uint32_t page_bits = 4;
  constexpr uint32_t K = 512;
  const int64_t score_stride = seq_len;
  const int64_t page_table_stride = (seq_len + page_size - 1) / page_size;

  std::vector<float> scores_h(seq_len);
  std::iota(scores_h.begin(), scores_h.end(), 0.0f);
  std::vector<int32_t> pt_h(page_table_stride);
  std::iota(pt_h.begin(), pt_h.end(), 1000);

  BufferMeta scores = CreateBuffer<float>(MemoryType::MEMORY_GPU, {seq_len});
  BufferMeta seq_lens_buf = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {batch_size});
  BufferMeta page_table = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(page_table_stride)});
  BufferMeta page_indices = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {K});
  BufferMeta metadata = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {(batch_size + 1) * 4});

  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(scores.data_ptr, scores_h.data(), scores_h.size() * sizeof(float), cudaMemcpyHostToDevice));
  uint32_t sl_h = seq_len;
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(seq_lens_buf.data_ptr, &sl_h, sizeof(uint32_t), cudaMemcpyHostToDevice));
  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(page_table.data_ptr, pt_h.data(), pt_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  TopKWrapper<float, int32_t>::TransformV2(
      seq_lens_buf.data_ptr, scores.data_ptr, page_table.data_ptr, page_indices.data_ptr,
      /*raw_indices_out=*/nullptr, metadata.data_ptr, score_stride, page_table_stride, batch_size,
      /*page_bits=*/page_bits, /*max_seq_len=*/seq_len, /*static_cluster_threshold=*/-1,
      /*batch_indices=*/nullptr, /*extend_len=*/1, /*k=*/K, stream);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  std::vector<int32_t> out_h(K, -1);
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(out_h.data(), page_indices.data_ptr, K * sizeof(int32_t), cudaMemcpyDeviceToHost));

  for (uint32_t i = 0; i < seq_len; ++i) {
    const int32_t expected = PageToIndicesHost(pt_h.data(), i, page_bits);
    EXPECT_EQ(out_h[i], expected) << "mismatch at i=" << i;
  }
  for (uint32_t i = seq_len; i < K; ++i) {
    EXPECT_EQ(out_h[i], -1) << "expected -1 sentinel at i=" << i;
  }

  DeleteBuffer(scores);
  DeleteBuffer(seq_lens_buf);
  DeleteBuffer(page_table);
  DeleteBuffer(page_indices);
  DeleteBuffer(metadata);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
