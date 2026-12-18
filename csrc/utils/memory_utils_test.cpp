/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "utils/memory_utils.h"
#include "logger.h"
#include "test.h"

namespace ksana_llm {

TEST(AlignedMemoryQueueTest, ConstructorThrowsWhenAlignmentIsNotPowerOfTwo) {
  EXPECT_THROW({ AlignedMemoryQueue queue(3, [](size_t) -> void* { return nullptr; }); }, std::runtime_error);
}

TEST(AlignedMemoryQueueTest, AllocateAndAlignCorrectlyAllocatesMemory) {
  AlignedMemoryQueue queue(16, [](size_t size) -> void* { return malloc(size); });
  int* ptr1 = nullptr;
  double* ptr2 = nullptr;
  double* ptr3 = nullptr;
  queue.Add(ptr1, 1);
  queue.Add(ptr2, 1);
  queue.Add(ptr3, 0);
  queue.AllocateAndAlign();

  EXPECT_NE(nullptr, ptr1);
  EXPECT_NE(nullptr, ptr2);
  EXPECT_EQ(nullptr, ptr3);
  EXPECT_TRUE(reinterpret_cast<uintptr_t>(ptr1) % 16 == 0);
  EXPECT_TRUE(reinterpret_cast<uintptr_t>(ptr2) % 16 == 0);
}

TEST(MemoryUtilsTest, ComputeIndexerMaxQChunkSize) {
  // Small batches are capped by max_step_token_num.
  EXPECT_EQ(128u, ComputeIndexerMaxQChunkSize(256, 128));
#ifdef ENABLE_KUNLUN
  // Kunlun does not pad Q rows, and uses a 2GB logits limit.
  EXPECT_EQ(3u, ComputeIndexerMaxQChunkSize(256, 3));
  EXPECT_EQ(2u, ComputeIndexerMaxQChunkSize(1u << 28, 128));
#else
  // Value rounded up to nearest 4 for kSeqLenAlignment.
  EXPECT_EQ(4u, ComputeIndexerMaxQChunkSize(256, 3));
  // computed_q_chunk = 2^30 / (1<<28) = 4, smaller than max_step_token_num, capped by computed value.
  EXPECT_EQ(4u, ComputeIndexerMaxQChunkSize(1u << 28, 128));
#endif
}

#ifndef ENABLE_KUNLUN
// NVIDIA aligns to the same 2 GiB logits budget as P800: with max_token_len=1048576 the
// C1 layer (max_seq_len=1048576) yields a 512-token Q chunk and C2 (max_seq_len=524288)
// yields 1024, keeping the indexer workspace at ~2.2 GiB instead of ~4.4 GiB.
TEST(MemoryUtilsTest, IndexerChunkAlignsCudaLogitsBudgetToP800) {
  constexpr size_t max_token_len = 1048576;
  EXPECT_EQ(512u, ComputeIndexerMaxQChunkSize(max_token_len, max_token_len));
  EXPECT_EQ(1024u, ComputeIndexerMaxQChunkSize(max_token_len / 2, max_token_len));
  // A 4 GiB budget would double this chunk; pin the 2 GiB ceiling here.
  EXPECT_EQ(32u, ComputeIndexerMaxQChunkSize(1ul << 24, 128));
  EXPECT_LE((1ul << 24) * 32 * sizeof(float), size_t{2} << 30);
  EXPECT_GT((1ul << 24) * 64 * sizeof(float), size_t{2} << 30);
}
#endif

#ifdef ENABLE_KUNLUN
TEST(MemoryUtilsTest, IndexerChunkUsesUnpaddedKunlunKVLength) {
  // An unaligned KV length permits three rows; padding KV to 256 would permit only two.
  constexpr size_t max_seq_len = (1ul << 29) / 3;
  EXPECT_EQ(3u, ComputeIndexerMaxQChunkSize(max_seq_len, 128));
}

TEST(MemoryUtilsTest, IndexerChunkFitsKunlunLogitsBudget) {
  constexpr size_t max_seq_len = (1ul << 27) + 1;
  constexpr size_t budget = 2ul << 30;
  const size_t q_chunk = ComputeIndexerMaxQChunkSize(max_seq_len, 128);
  EXPECT_EQ(3u, q_chunk);
  EXPECT_LE(RoundUp(q_chunk * max_seq_len * sizeof(float), size_t{16}), budget);
  EXPECT_GT(RoundUp((q_chunk + 1) * max_seq_len * sizeof(float), size_t{16}), budget);
}
#endif

TEST(MemoryUtilsTest, IndexerChunkEnvOverrideUsesBackendAlignment) {
  const char* previous = std::getenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE");
  const std::string saved = previous != nullptr ? previous : "";
  setenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE", "5", 1);
#ifdef ENABLE_KUNLUN
  EXPECT_EQ(5u, ComputeIndexerMaxQChunkSize(256, 3));
#else
  EXPECT_EQ(8u, ComputeIndexerMaxQChunkSize(256, 3));
#endif
  if (previous != nullptr) {
    setenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE", saved.c_str(), 1);
  } else {
    unsetenv("KLLM_INDEXER_MAX_CHUNKED_Q_SIZE");
  }
}

}  // namespace ksana_llm
