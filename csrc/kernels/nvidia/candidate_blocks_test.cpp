/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/candidate_blocks.h"
#include "kernels/nvidia/indexer_candidate_test_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr int kGroup = IndexerCandidateKernels::kGroup;
constexpr int kTopkBlocks = IndexerCandidateKernels::kCapacity;

// The AOT cubins live in per-job subdirectories of the triton kernel dir.
bool HasCandidateArtifacts() {
  const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
  const std::string stems[] = {"_candidate_scores_kernel_G_8_LD_f32_LI_i32", "_candidate_flags_kernel_G_8_K_2048",
                               "_mask_candidates_kernel_G_8_LD_f32_LI_i32"};
  std::error_code ec;
  for (const std::string& stem : stems) {
    bool found = false;
    for (const auto& entry : std::filesystem::directory_iterator(kernels_dir, ec)) {
      if (entry.is_directory() && std::filesystem::is_regular_file(entry.path() / (stem + ".cubin"))) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

// Host reference of the source path: the set of kept blocks (best kTopkBlocks
// blocks per row by visible max score, the newest visible block pinned to +inf).
void ReferenceSource(const std::vector<float>& logits, const std::vector<int32_t>& lens, int rows, int width,
                     std::vector<float>& scores_out, std::vector<uint8_t>& keep) {
  const int num_blocks = (width + kGroup - 1) / kGroup;
  const float kNegInf = -std::numeric_limits<float>::infinity();
  scores_out.assign(static_cast<size_t>(rows) * width, 0.f);
  keep.assign(static_cast<size_t>(rows) * num_blocks, 0);

  for (int r = 0; r < rows; ++r) {
    const int len = lens[r];
    std::vector<float> scores(num_blocks, kNegInf);
    for (int b = 0; b < num_blocks; ++b) {
      for (int c = b * kGroup; c < std::min((b + 1) * kGroup, len); ++c) {
        scores[b] = std::max(scores[b], logits[static_cast<size_t>(r) * width + c]);
      }
    }
    if (len > 0) {
      scores[(len - 1) / kGroup] = std::numeric_limits<float>::infinity();
    }

    // Sorted descending, so the -inf picks (unreachable blocks) sit at the tail.
    std::vector<int> order(num_blocks);
    std::iota(order.begin(), order.end(), 0);
    const int k = std::min(kTopkBlocks, num_blocks);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b) { return scores[a] > scores[b]; });
    for (int i = 0; i < k && scores[order[i]] != kNegInf; ++i) {
      keep[static_cast<size_t>(r) * num_blocks + order[i]] = 1;
    }

    // The kernel reuses the logits row in place: block scores land at column
    // b (the row head), the rest of the row is untouched.
    for (int c = 0; c < width; ++c) {
      scores_out[static_cast<size_t>(r) * width + c] = logits[static_cast<size_t>(r) * width + c];
    }
    for (int b = 0; b < num_blocks; ++b) {
      scores_out[static_cast<size_t>(r) * width + b] = scores[b];
    }
  }
}

// Host reference of the consumer path: own logits restricted to the published
// candidate blocks.
void ReferenceConsumer(const std::vector<float>& logits, const std::vector<int32_t>& lens,
                       const std::vector<uint8_t>& keep, int rows, int width, std::vector<float>& masked) {
  const int num_blocks = (width + kGroup - 1) / kGroup;
  const float kNegInf = -std::numeric_limits<float>::infinity();
  masked.assign(static_cast<size_t>(rows) * width, kNegInf);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < lens[r]; ++c) {
      if (keep[static_cast<size_t>(r) * num_blocks + c / kGroup]) {
        masked[static_cast<size_t>(r) * width + c] = logits[static_cast<size_t>(r) * width + c];
      }
    }
  }
}

}  // namespace

class CandidateBlocksTest : public testing::Test {
 protected:
  void SetUp() override {
#ifndef ENABLE_CUDA
    GTEST_SKIP();
#else
    CUDA_CHECK(cudaFree(0));
    if (!HasCandidateArtifacts()) {
      GTEST_SKIP() << "candidate block triton artifacts not generated";
    }
    CUDA_CHECK(cudaStreamCreate(&stream_));
#endif
  }

  void TearDown() override {
#ifdef ENABLE_CUDA
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
#endif
  }

#ifdef ENABLE_CUDA
  cudaStream_t stream_ = nullptr;

  struct DeviceBuffers {
    float* logits = nullptr;
    int32_t* lens = nullptr;
    int32_t* row_lens = nullptr;
    int32_t* candidates = nullptr;
    uint8_t* flags = nullptr;
    int32_t* metadata = nullptr;
    int32_t* indices = nullptr;

    ~DeviceBuffers() {
      cudaFree(logits);
      cudaFree(lens);
      cudaFree(row_lens);
      cudaFree(candidates);
      cudaFree(flags);
      cudaFree(metadata);
      cudaFree(indices);
    }
  };

  // min_len lets radix-focused callers push every row past the topk window
  // (ceil(min_len / kGroup) > kTopkBlocks) so the radix branch is guaranteed.
  void RunSourceThenConsumer(int rows, int width, uint32_t seed, int min_len = 1, bool sort_candidates = false) {
    const int num_blocks = (width + kGroup - 1) / kGroup;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> score_dist(-2.f, 2.f);
    std::uniform_int_distribution<int> len_dist(min_len, width);

    std::vector<float> logits(static_cast<size_t>(rows) * width);
    for (auto& v : logits) {
      v = score_dist(gen);
    }
    std::vector<int32_t> lens(rows);
    for (auto& v : lens) {
      v = len_dist(gen);
    }
    // Meta-prepared input: per-row block counts (search windows start at 0).
    std::vector<int32_t> row_lens(lens.size());
    for (size_t i = 0; i < lens.size(); ++i) {
      row_lens[i] = (lens[i] + kGroup - 1) / kGroup;
    }
    // Fail fast if this ever stops feeding radix-length rows: the radix branch
    // needs row_lens > kTopkBlocks to be exercised at all.
    if (min_len > kTopkBlocks * kGroup) {
      ASSERT_GT(*std::min_element(row_lens.begin(), row_lens.end()), kTopkBlocks);
    }

    DeviceBuffers buf;
    CUDA_CHECK(cudaMalloc(&buf.logits, logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.lens, lens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&buf.row_lens, row_lens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&buf.candidates, static_cast<size_t>(rows) * kTopkBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&buf.flags, static_cast<size_t>(rows) * (num_blocks + 1)));
    CUDA_CHECK(cudaMalloc(&buf.metadata, static_cast<size_t>(rows + 1) * 2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(buf.logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.lens, lens.data(), lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.row_lens, row_lens.data(), row_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Source: publish the candidate table. The kernel rewrites the logits
    // rows in place (block b's score at column b, the row head); production
    // calls this only after the row's position top-k has consumed the logits.
    auto kernels = sort_candidates ? Singleton<TritonWrapper>::GetInstance()->PrepareIndexerCandidateKernels(256)
                                     : nullptr;
    if (sort_candidates) ASSERT_NE(kernels, nullptr);
    CandidateFilterArgs src_args{
        .logits = buf.logits,
        .seq_lens = buf.lens,
        .candidate_blocks = buf.candidates,
        .row_lens = buf.row_lens,
        .metadata = buf.metadata,
        .rows = rows,
        .width = width,
        .block_size = kGroup,
        .topk_blocks = kTopkBlocks,
        .is_source = true,
        .candidate_kernels = kernels.get(),
        .stream = stream_,
    };
    EXPECT_TRUE(ApplyCandidateFilter(src_args).OK());

    std::vector<float> src_rows_ref;
    std::vector<uint8_t> keep_ref;
    ReferenceSource(logits, lens, rows, width, src_rows_ref, keep_ref);

    std::vector<float> src_rows_dev(static_cast<size_t>(rows) * width);
    std::vector<int32_t> candidates_dev(static_cast<size_t>(rows) * kTopkBlocks, -2);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(
        cudaMemcpy(src_rows_dev.data(), buf.logits, src_rows_dev.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(candidates_dev.data(), buf.candidates, candidates_dev.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < src_rows_dev.size(); ++i) {
      EXPECT_EQ(src_rows_dev[i], src_rows_ref[i]) << "source rows (in-place block scores) mismatch at " << i;
    }
    // The published table: per row the picked blocks must equal the reference's kept blocks.
    for (int r = 0; r < rows; ++r) {
      std::vector<int32_t> got, want;
      for (int j = 0; j < kTopkBlocks; ++j) {
        const int32_t b = candidates_dev[static_cast<size_t>(r) * kTopkBlocks + j];
        if (b >= 0) {
          got.push_back(b);
        }
      }
      for (int b = 0; b < num_blocks; ++b) {
        if (keep_ref[static_cast<size_t>(r) * num_blocks + b]) {
          want.push_back(b);
        }
      }
      std::sort(got.begin(), got.end());
      EXPECT_EQ(got, want) << "candidate table mismatch at row " << r;
    }

    // Consumer: fresh logits masked to the published candidate blocks.
    std::vector<float> logits2(static_cast<size_t>(rows) * width);
    for (auto& v : logits2) {
      v = score_dist(gen);
    }
    CUDA_CHECK(cudaMemcpy(buf.logits, logits2.data(), logits2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CandidateFilterArgs dst_args{
        .logits = buf.logits,
        .seq_lens = buf.lens,
        .candidate_blocks = buf.candidates,
        .flags = buf.flags,
        .rows = rows,
        .width = width,
        .block_size = kGroup,
        .topk_blocks = kTopkBlocks,
        .is_source = false,
        .stream = stream_,
    };
    EXPECT_TRUE(ApplyCandidateFilter(dst_args).OK());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> dst_masked_ref;
    ReferenceConsumer(logits2, lens, keep_ref, rows, width, dst_masked_ref);
    std::vector<float> dst_masked_dev(static_cast<size_t>(rows) * width);
    CUDA_CHECK(
        cudaMemcpy(dst_masked_dev.data(), buf.logits, dst_masked_dev.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < dst_masked_dev.size(); ++i) {
      EXPECT_EQ(dst_masked_dev[i], dst_masked_ref[i]) << "consumer logits mismatch at " << i;
    }
  }
#endif  // ENABLE_CUDA
};

#ifdef ENABLE_CUDA

TEST_F(CandidateBlocksTest, NaivePath) {
  // Fewer blocks than topk_blocks and width not divisible by the group: every
  // reachable block is kept, the naive path -1 pads past each row's count and
  // the last block is partially kept.
  RunSourceThenConsumer(/*rows=*/5, /*width=*/516, /*seed=*/4);
}

TEST_F(CandidateBlocksTest, RadixFiltering) {
  // More blocks than topk_blocks and every row longer than the topk window
  // (row_lens >= kTopkBlocks + 1), so every row takes the radix branch and the
  // top-2048 selection really filters. This width also spans several
  // score-kernel rounds, exercising the in-row read-then-reuse aliasing
  // (round t's score stores at columns [t*512, (t+1)*512) overwrite columns
  // earlier rounds already consumed; the barrier bounds warp skew).
  RunSourceThenConsumer(/*rows=*/8, /*width=*/16448, /*seed=*/5,
                        /*min_len=*/kTopkBlocks * kGroup + 1);
}

TEST_F(CandidateBlocksTest, RejectsMisalignedWidth) {
  // width 518 is not a multiple of 4: topk_v2's 16 B vectorized score loads
  // require a multiple-of-4 score stride, and the stride is the width now
  // that the block scores live in the logits rows. The API boundary check
  // must fail before any kernel runs.
  CandidateFilterArgs args{
      .rows = 1,
      .width = 518,
      .block_size = kGroup,
      .topk_blocks = kTopkBlocks,
      .is_source = true,
      .stream = stream_,
  };
  EXPECT_THROW(ApplyCandidateFilter(args), std::runtime_error);
}

TEST_F(CandidateBlocksTest, ConsumerRestrictsSelectedIndicesBeforeTopK) {
  constexpr int width = 32768;
  constexpr int selected = 512;
  constexpr int blocks = width / kGroup;
  DeviceBuffers buf;
  CUDA_CHECK(cudaMalloc(&buf.logits, width * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buf.lens, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.candidates, kTopkBlocks * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.flags, (blocks + 1) * sizeof(uint8_t)));
  CUDA_CHECK(cudaMalloc(&buf.metadata, 8 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.indices, selected * sizeof(int32_t)));
  std::vector<int32_t> candidates(kTopkBlocks);
  std::iota(candidates.begin(), candidates.end(), 0);
  candidates.back() = blocks - 1;
  std::vector<float> logits(width);
  std::vector<int32_t> expected;
  for (int column = 0; column < width; ++column) {
    const bool allowed = column / kGroup < kTopkBlocks - 1 || column / kGroup == blocks - 1;
    logits[column] = column / 10000.0f + (allowed ? 0.0f : 100.0f);
    if (allowed) expected.push_back(column);
  }
  expected.erase(expected.begin(), expected.end() - selected);
  const int32_t length = width;
  CUDA_CHECK(
      cudaMemcpyAsync(buf.logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(buf.lens, &length, sizeof(length), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(buf.candidates, candidates.data(), candidates.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream_));
  CandidateFilterArgs args{.logits = buf.logits, .seq_lens = buf.lens, .candidate_blocks = buf.candidates,
                            .flags = buf.flags, .rows = 1, .width = width, .block_size = kGroup,
                            .topk_blocks = kTopkBlocks, .is_source = false, .stream = stream_};
  auto select = [&]() {
    llm_kernels::nvidia::topk::TopKWrapper<float, int32_t>::TransformV2(
        buf.lens, buf.logits, nullptr, buf.indices, nullptr, buf.metadata, width, 0, 1, 0, width, -1, nullptr, 1,
        selected, stream_);
    CUDA_CHECK(cudaGetLastError());
    return Status();
  };
  ASSERT_TRUE(SelectTopKWithCandidateFilter(args, select).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  std::vector<int32_t> got(selected);
  CUDA_CHECK(cudaMemcpy(got.data(), buf.indices, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  std::sort(got.begin(), got.end());
  EXPECT_EQ(got, expected);
}

TEST_F(CandidateBlocksTest, SourcePublishesAfterRawTopKSelection) {
  constexpr int width = 32768;
  constexpr int selected = 512;
  constexpr int blocks = width / kGroup;
  DeviceBuffers buf;
  CUDA_CHECK(cudaMalloc(&buf.logits, width * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&buf.lens, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.row_lens, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.candidates, kTopkBlocks * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.metadata, 8 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&buf.indices, selected * sizeof(int32_t)));
  std::vector<float> logits(width);
  std::iota(logits.begin(), logits.end(), 0.0f);
  const int32_t length = width, row_length = blocks;
  CUDA_CHECK(
      cudaMemcpyAsync(buf.logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(buf.lens, &length, sizeof(length), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(buf.row_lens, &row_length, sizeof(row_length), cudaMemcpyHostToDevice, stream_));
  CandidateFilterArgs args{.logits = buf.logits, .seq_lens = buf.lens, .candidate_blocks = buf.candidates,
                            .row_lens = buf.row_lens, .metadata = buf.metadata, .rows = 1, .width = width,
                            .block_size = kGroup, .topk_blocks = kTopkBlocks, .is_source = true, .stream = stream_};
  auto select = [&]() {
    llm_kernels::nvidia::topk::TopKWrapper<float, int32_t>::TransformV2(
        buf.lens, buf.logits, nullptr, buf.indices, nullptr, buf.metadata, width, 0, 1, 0, width, -1, nullptr, 1,
        selected, stream_);
    CUDA_CHECK(cudaGetLastError());
    return Status();
  };
  ASSERT_TRUE(SelectTopKWithCandidateFilter(args, select).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  std::vector<int32_t> got(selected), expected(selected);
  CUDA_CHECK(cudaMemcpy(got.data(), buf.indices, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  std::iota(expected.begin(), expected.end(), width - selected);
  std::sort(got.begin(), got.end());
  EXPECT_EQ(got, expected);
  got.resize(kTopkBlocks);
  expected.resize(kTopkBlocks);
  CUDA_CHECK(cudaMemcpy(got.data(), buf.candidates, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  std::iota(expected.begin(), expected.end(), blocks - kTopkBlocks);
  std::sort(got.begin(), got.end());
  EXPECT_EQ(got, expected);
}

TEST_F(CandidateBlocksTest, DefaultStreamConsumerWorksAcrossDevices) {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count < 2) GTEST_SKIP() << "two devices are needed to verify default-stream cache isolation";
  constexpr int width = 512;
  constexpr int blocks = width / kGroup;
  for (int device = 0; device < 2; ++device) {
    CUDA_CHECK(cudaSetDevice(device));
    DeviceBuffers buf;
    CUDA_CHECK(cudaMalloc(&buf.logits, width * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buf.lens, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&buf.candidates, kTopkBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&buf.flags, (blocks + 1) * sizeof(uint8_t)));
    std::vector<float> logits(width, 1.0f);
    std::vector<int32_t> candidates(kTopkBlocks, -1);
    candidates[0] = 1;
    candidates[1] = blocks - 1;
    const int32_t length = width;
    CUDA_CHECK(cudaMemcpy(buf.logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.lens, &length, sizeof(length), cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(buf.candidates, candidates.data(), candidates.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CandidateFilterArgs args{.logits = buf.logits, .seq_lens = buf.lens, .candidate_blocks = buf.candidates,
                              .flags = buf.flags, .rows = 1, .width = width, .block_size = kGroup,
                              .topk_blocks = kTopkBlocks, .is_source = false, .stream = nullptr};
    ASSERT_TRUE(ApplyCandidateFilter(args).OK());
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    CUDA_CHECK(cudaMemcpy(logits.data(), buf.logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int column = 0; column < width; ++column) {
      const bool allowed = column / kGroup == 1 || column / kGroup == blocks - 1;
      if (allowed) {
        EXPECT_EQ(logits[column], 1.0f);
      } else {
        EXPECT_EQ(logits[column], -std::numeric_limits<float>::infinity());
      }
    }
  }
  CUDA_CHECK(cudaSetDevice(0));
}

class IndexerCandidateBlocksTest : public CandidateBlocksTest {
 protected:
  void SetUp() override {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    if (properties.major != 9) GTEST_SKIP() << "Indexer candidate scoring requires SM90";
    const auto triton = Singleton<TritonWrapper>::GetInstance();
    if (!triton->HasAnyIndexerCandidateArtifacts()) {
      if (IndexerCandidateArtifactsOptionalForTest()) GTEST_SKIP() << "Indexer candidate artifacts not generated";
      FAIL() << "The SM90 build requires Indexer candidate artifacts under " << triton->GetKernelsDir()
             << ". Re-run CMake without DISABLE_GENERATE_TRITON_KERNEL or point KSANA_TRITON_KERNEL_PATH to the "
                "artifact root.";
    }
    CandidateBlocksTest::SetUp();
  }
};

TEST_F(IndexerCandidateBlocksTest, CandidateScoringPreservesCausalDomainAndPagedLayout) {
  auto triton = Singleton<TritonWrapper>::GetInstance();
  constexpr int kCandidatePositions = kTopkBlocks * kGroup;
  constexpr int rows = 8, heads = 32, dim = 128, width = kCandidatePositions + 32;
  const std::vector<int32_t> lengths{0, 1, 7, 8, 9, 513, kCandidatePositions, kCandidatePositions - 3};
  // The last row has a narrower source search domain than its causal visibility.
  const std::vector<int32_t> row_lens{0, 1, 1, 1, 2, 65, kTopkBlocks, kTopkBlocks - 1};
  const std::vector<int32_t> explicit_batches{1, 0, 1, 1, 0, 0, 1, 0};
  auto options = torch::TensorOptions().device(torch::kCUDA);
  auto upload = [](const void* source, size_t bytes, int offset = 0) {
    auto tensor = torch::empty({static_cast<int64_t>(bytes + offset)},
                               torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
    CUDA_CHECK(cudaMemcpy(tensor.data_ptr<uint8_t>() + offset, source, bytes, cudaMemcpyHostToDevice));
    return tensor;
  };
  for (int page : {64, 128, 256}) {
    const auto kernels = triton->PrepareIndexerCandidateKernels(page);
    ASSERT_NE(kernels, nullptr) << "Incomplete or incompatible Indexer artifacts for page " << page;
    const int pages_per_request = kCandidatePositions / page;
    const int table_stride = pages_per_request * 2 + 1;
    const int cache_stride = page * (dim + sizeof(float)) + 12;
    std::vector<int32_t> table(2 * table_stride);
    for (int request = 0; request < 2; ++request) {
      for (int logical = 0; logical < pages_per_request; ++logical) {
        table[request * table_stride + logical] = (1 - request) * pages_per_request + pages_per_request - 1 - logical;
      }
    }
    std::vector<uint8_t> cache(2 * pages_per_request * cache_stride, 0);
    for (int physical = 0; physical < 2 * pages_per_request; ++physical) {
      for (int position = 0; position < page; ++position) {
        const uint8_t value = position % 3 == 0 ? 0xb8 : (position % 3 == 1 ? 0x38 : 0x40);
        std::fill_n(cache.data() + physical * cache_stride + position * dim, dim, value);
        const float scale = (physical + 1) * 0.25f;
        std::memcpy(cache.data() + physical * cache_stride + page * dim + position * sizeof(float), &scale,
                    sizeof(scale));
      }
    }
    auto table_device = upload(table.data(), table.size() * sizeof(int32_t), 4);
    auto lengths_device = upload(lengths.data(), lengths.size() * sizeof(int32_t), 4);
    auto row_lens_device = upload(row_lens.data(), row_lens.size() * sizeof(int32_t), 4);
    auto batches_device = upload(explicit_batches.data(), explicit_batches.size() * sizeof(int32_t), 4);
    auto cache_device = upload(cache.data(), cache.size());
    auto query = torch::full({rows, heads, dim}, 0x38, options.dtype(torch::kUInt8));  // FP8 +1.
    auto weights = torch::full({rows, heads}, 1.f / heads, options.dtype(torch::kFloat32));
    auto* lens = reinterpret_cast<int32_t*>(lengths_device.data_ptr<uint8_t>() + 4);
    auto* block_lens = reinterpret_cast<int32_t*>(row_lens_device.data_ptr<uint8_t>() + 4);
    for (bool explicit_mapping : {false, true}) {
      auto logits = torch::full({rows, width}, -99.f, options.dtype(torch::kFloat32));
      std::vector<int32_t> raw(rows * kTopkBlocks, -1);
      for (int row = 0; row < rows; ++row) {
        const auto begin = raw.begin() + row * kTopkBlocks;
        if (row >= 6) {
          std::iota(begin, begin + kTopkBlocks, 0);
          std::reverse(begin, begin + kTopkBlocks);
        } else {
          const int32_t entries[]{64, 1, 0, 1, 2147483646, -1, 2};
          std::copy(std::begin(entries), std::end(entries), begin);
        }
      }
      auto candidates = upload(raw.data(), raw.size() * sizeof(int32_t));
      auto* ids = reinterpret_cast<int32_t*>(candidates.data_ptr<uint8_t>());
      CUDA_CHECK(cudaDeviceSynchronize());
      TritonWrapper::SortIndexerCandidates(*kernels, ids, block_lens, rows, stream_);
      TritonWrapper::ScoreIndexerCandidates(
          *kernels, query.data_ptr<uint8_t>(), cache_device.data_ptr<uint8_t>(), weights.data_ptr<float>(),
          reinterpret_cast<int32_t*>(table_device.data_ptr<uint8_t>() + 4), lens, ids,
          explicit_mapping ? reinterpret_cast<int32_t*>(batches_device.data_ptr<uint8_t>() + 4) : nullptr,
          logits.data_ptr<float>(), rows, width, table_stride, cache_stride, explicit_mapping ? 0 : rows / 2, stream_);
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      std::vector<float> actual(rows * width);
      CUDA_CHECK(cudaMemcpy(actual.data(), logits.data_ptr<float>(), actual.size() * sizeof(float),
                             cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(raw.data(), ids, raw.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      for (int row = 0; row < rows; ++row) {
        std::vector<int32_t> expected_ids;
        if (row >= 6) {
          expected_ids.resize(row_lens[row]);
          std::iota(expected_ids.begin(), expected_ids.end(), 0);
        } else {
          for (int id : {0, 1, 2, 64}) {
            if (id < row_lens[row]) expected_ids.push_back(id);
          }
        }
        std::vector<int32_t> actual_ids;
        for (int i = 0; i < kTopkBlocks; ++i) {
          if (raw[row * kTopkBlocks + i] >= 0) actual_ids.push_back(raw[row * kTopkBlocks + i]);
        }
        EXPECT_EQ(actual_ids, expected_ids);
        const int request = explicit_mapping ? explicit_batches[row] : row / (rows / 2);
        for (int column = 0; column < width; ++column) {
          const bool admitted = column < lengths[row] &&
                                std::binary_search(expected_ids.begin(), expected_ids.end(), column / kGroup);
          float expected = -std::numeric_limits<float>::infinity();
          if (admitted) {
            const int physical = table[request * table_stride + column / page];
            const int within = column % page;
            expected = within % 3 == 0 ? 0.f : (within % 3 == 1 ? 128.f : 256.f);
            expected *= (physical + 1) * 0.25f;
          }
          ASSERT_EQ(actual[row * width + column], expected)
              << "page=" << page << " row=" << row << " column=" << column << " explicit=" << explicit_mapping;
        }
      }
    }
  }
}

TEST_F(IndexerCandidateBlocksTest, SortedSourcePreservesLegacyConsumerDomain) {
  RunSourceThenConsumer(3, 516, 20261121, 1, true);
  RunSourceThenConsumer(3, 32772, 20261122, 20000, true);
}

#endif  // ENABLE_CUDA

}  // namespace ksana_llm
