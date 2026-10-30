/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/indexer_kernels_launcher.h"
#include "test.h"

namespace ksana_llm {

class IndexerKernelTest : public testing::Test {
 public:
  static void SetUpTestSuite() {
    XPU_CHECK(xpu_stream_create(&stream_));
    ctx_ = xdnn::create_context();
    ctx_->set_stream(stream_);
  }

  // Keep the context and stream alive until process exit, as in the other Kunlun kernel fixtures.
  static void TearDownTestSuite() { XPU_CHECK(xpu_wait(stream_)); }
  void TearDown() override { XPU_CHECK(xpu_wait(stream_)); }

 protected:
  void CheckTransform(int rows, int topk, int block_size, int pages, int rows_per_block = 800) {
    SCOPED_TRACE(testing::Message() << "rows=" << rows << " topk=" << topk << " block_size=" << block_size
                                    << " pages=" << pages << " rows_per_block=" << rows_per_block);
    constexpr int kRequests = 4;
    constexpr int32_t kGuard = 0x12345678;
    const int capacity = pages * block_size;
    const int extend_len = rows / kRequests;
    const size_t elements = static_cast<size_t>(rows) * topk;
    std::vector<int32_t> indices(elements + 2, kGuard), lengths(rows), batch_indices(rows);
    std::vector<int32_t> table(kRequests * pages);
    const std::array<int, 6> pattern = {
        0,        std::min(128, capacity), std::min(topk - 1, capacity), std::min(topk, capacity),
        capacity, capacity + block_size};
    for (int row = 0; row < rows; ++row) {
      // Repeated assignments to the same core see causal growth, shrinkage and another request.
      lengths[row] = pattern[(row + row / 768) % pattern.size()];
      if (row % 13 == 0) lengths[row] = -1;
      if (row % 37 == 0) lengths[row] = std::min(topk, capacity);
      batch_indices[row] = ((row % 768) * kRequests / std::min(rows, 768) + (row / 768 >= 3)) % kRequests;
      if (row % 29 == 0) batch_indices[row] = -1;
      if (row % 31 == 0) batch_indices[row] = kRequests;
      for (int col = 0; col < topk; ++col) {
        int token = (col * 1009 + row * 17) % (capacity + block_size);
        if (col == 1) token = block_size;
        if (col == 2) token = 512 * block_size - 1;
        if (col == 3) token = 512 * block_size;
        if (col % 19 == 0) token = -1;
        if (col % 23 == 0) token = capacity + block_size + 1;
        indices[1 + static_cast<size_t>(row) * topk + col] = token;
      }
    }
    for (size_t i = 0; i < table.size(); ++i) {
      table[i] = i % 7 == 0 ? -1 : static_cast<int32_t>(i * 3 + 7);
    }

    xdnn::ctx_guard guard(ctx_);
    auto* device_indices = guard.alloc_l3_or_gm<int32_t>(indices.size());
    auto* device_output = guard.alloc_l3_or_gm<int32_t>(indices.size());
    auto* device_lengths = guard.alloc_l3_or_gm<int32_t>(lengths.size());
    auto* device_table = guard.alloc_l3_or_gm<int32_t>(table.size());
    auto* device_batch_indices = guard.alloc_l3_or_gm<int32_t>(batch_indices.size());
    ASSERT_TRUE(device_indices && device_output && device_lengths && device_table && device_batch_indices);
    ASSERT_EQ(xpu_memcpy(device_lengths, lengths.data(), lengths.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device_table, table.data(), table.size() * sizeof(int32_t), XPU_HOST_TO_DEVICE), 0);
    ASSERT_EQ(xpu_memcpy(device_batch_indices, batch_indices.data(), batch_indices.size() * sizeof(int32_t),
                         XPU_HOST_TO_DEVICE),
              0);
    const size_t bytes = indices.size() * sizeof(int32_t);
    int block_shift = 0;
    while ((1 << block_shift) < block_size) ++block_shift;
    for (bool decode : {false, true}) {
      std::vector<int32_t> expected(indices.size(), -1);
      expected.front() = expected.back() = kGuard;
      for (int row = 0; row < rows; ++row) {
        const int request = decode ? row / extend_len : batch_indices[row];
        for (int col = 0; col < topk; ++col) {
          const size_t offset = 1 + static_cast<size_t>(row) * topk + col;
          // Short rows select every visible token without reading top-k output.
          const int token = lengths[row] <= topk ? col : indices[offset];
          if (request < 0 || request >= kRequests || token < 0 || token >= lengths[row]) continue;
          const int page = token / block_size;
          if (page >= pages) continue;
          const int block = table[request * pages + page];
          if (block >= 0) expected[offset] = block * rows_per_block + token % block_size;
        }
      }
      for (bool inplace : {false, true}) {
        SCOPED_TRACE(testing::Message() << "decode=" << decode << " inplace=" << inplace);
        std::vector<int32_t> actual(indices.size(), kGuard);
        ASSERT_EQ(xpu_memcpy(device_indices, indices.data(), bytes, XPU_HOST_TO_DEVICE), 0);
        ASSERT_EQ(xpu_memcpy(device_output, actual.data(), bytes, XPU_HOST_TO_DEVICE), 0);
        auto* output = inplace ? device_indices : device_output;
        ASSERT_EQ(launch_transform_indexer_indices_kernel(device_indices + 1, output + 1, device_lengths, device_table,
                                                          decode ? nullptr : device_batch_indices, kRequests, rows,
                                                          extend_len, topk, pages, block_size, block_shift,
                                                          rows_per_block, stream_),
                  0);
        ASSERT_EQ(xpu_wait(stream_), 0);
        ASSERT_EQ(xpu_memcpy(actual.data(), output, bytes, XPU_DEVICE_TO_HOST), 0);
        EXPECT_EQ(actual, expected);  // Exact mapped rows, padding and guards on both sides.
        if (!inplace) {
          ASSERT_EQ(xpu_memcpy(actual.data(), device_indices, bytes, XPU_DEVICE_TO_HOST), 0);
          EXPECT_EQ(actual, indices);
        }
      }
    }
  }

  static XPUStream stream_;
  static xdnn::Context* ctx_;
};

XPUStream IndexerKernelTest::stream_ = nullptr;
xdnn::Context* IndexerKernelTest::ctx_ = nullptr;

TEST_F(IndexerKernelTest, EmptyInputsAreNoops) {
  for (int rows : {0, -1}) {
    EXPECT_EQ(launch_transform_indexer_indices_kernel(nullptr, nullptr, nullptr, nullptr, nullptr, 0, rows, 0, 0, 0, 0,
                                                      0, 0, stream_),
              0);
  }
}

TEST_F(IndexerKernelTest, RejectsUnsupportedGeometry) {
  struct Geometry {
    int64_t topk = 512, pages = 8192, block_size = 8, rows_per_block = 800, extend_len = 1;
    int32_t block_shift = 3;
  };
  std::vector<Geometry> invalid;
  const int64_t too_large = int64_t{1} << 31;
  for (int64_t value : {int64_t{0}, too_large}) {
    Geometry geometry;
    geometry.topk = value;
    invalid.push_back(geometry);
    geometry = Geometry{};
    geometry.pages = value;
    invalid.push_back(geometry);
    geometry = Geometry{};
    geometry.block_size = value;
    invalid.push_back(geometry);
    geometry = Geometry{};
    geometry.rows_per_block = value;
    invalid.push_back(geometry);
  }
  Geometry geometry;
  geometry.block_size = 3;
  invalid.push_back(geometry);
  geometry = Geometry{};
  geometry.extend_len = 0;
  invalid.push_back(geometry);
  for (int shift : {-1, 31, 2}) {
    geometry = Geometry{};
    geometry.block_shift = shift;
    invalid.push_back(geometry);
  }
  for (size_t i = 0; i < invalid.size(); ++i) {
    SCOPED_TRACE(i);
    const auto& g = invalid[i];
    EXPECT_EQ(
        launch_transform_indexer_indices_kernel(nullptr, nullptr, nullptr, nullptr, nullptr, 4, 1, g.extend_len, g.topk,
                                                g.pages, g.block_size, g.block_shift, g.rows_per_block, stream_),
        -1);
  }
}

TEST_F(IndexerKernelTest, TransformsPrefillAndDecodeRequestTables) {
  for (int topk : {512, 1024, 2048}) {
    for (int block_size : {1, 8, 128}) {
      for (int rows_per_block : {block_size, 800}) {
        ASSERT_NO_FATAL_FAILURE(
            CheckTransform(72, topk, block_size, (topk + 173 + block_size - 1) / block_size, rows_per_block));
      }
    }
  }
}

TEST_F(IndexerKernelTest, HandlesSimdAndTileTails) {
  ASSERT_NO_FATAL_FAILURE(CheckTransform(769, 17, 128, 7));
  ASSERT_NO_FATAL_FAILURE(CheckTransform(797, 513, 128, 512));
}

TEST_F(IndexerKernelTest, ReusesTablesAcrossRowsAndLongWindows) {
  ASSERT_NO_FATAL_FAILURE(CheckTransform(3073, 512, 128, 512));
  ASSERT_NO_FATAL_FAILURE(CheckTransform(769, 1024, 128, 600));
  ASSERT_NO_FATAL_FAILURE(CheckTransform(3073, 512, 8, 8192));
}

}  // namespace ksana_llm
