/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit tests for TopKLayer (smoke tests, unified topk_v2 + KPool paths).

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "device/common_device.h"
#include "device/device_types.h"
#include "device/nvidia/cuda_utils.h"
#include "layers/topk_layer.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {

// ===========================================================================
// Test fixture
// ===========================================================================
class TopKLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    BlockManagerConfig block_manager_config;
    block_manager_config.host_allocator_config.blocks_num = 2;
    block_manager_config.host_allocator_config.block_token_num = 16;
    block_manager_config.host_allocator_config.block_size = 1024 * 1024;
    block_manager_config.host_allocator_config.device = MEMORY_HOST;
    block_manager_config.device_allocator_config.blocks_num = 2;
    block_manager_config.device_allocator_config.block_token_num = 16;
    block_manager_config.device_allocator_config.block_size = 1024 * 1024;
    block_manager_config.device_allocator_config.device = MEMORY_DEVICE;

    runtime_config_.inter_data_type = DataType::TYPE_FP32;
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.max_batch_size = 8;
    runtime_config_.max_seq_len = 4096;

    const auto& env = Singleton<Environment>::GetInstance();
    env->SetBlockManagerConfig(block_manager_config);

    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();

    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(nccl_uid);
  }

  void TearDown() override {}

  // Allocate a device tensor and zero-fill it.
  Tensor MakeDeviceTensor(DataType dtype, const std::vector<size_t>& shape) {
    Tensor t(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    CUDA_CHECK(cudaMemset(t.GetPtr<void>(), 0, t.GetTotalBytes()));
    return t;
  }

  // Build Init parameters: [k, pool_size, block_size]
  std::vector<std::any> MakeInitParams(uint32_t k, uint32_t pool_size = 1, uint32_t block_size = 16) {
    return {std::any(k), std::any(pool_size), std::any(block_size)};
  }

  // ---------------------------------------------------------------------------
  // Build topk_v2 input tensors:
  //   [0] scores      [num_works, score_stride]                    float
  //   [1] seq_lens    [num_works]                                  int32_t (cu_seq_len_end)
  //   [2] page_table  [num_batches, page_table_stride]             int32_t
  //   [3] metadata    [num_works+1, kTopkV2MetadataIntsPerBatch]   int32_t
  // ---------------------------------------------------------------------------
  std::vector<Tensor> MakeInputs(uint32_t num_batches, uint32_t seq_len, uint32_t page_size) {
    const uint32_t num_works = num_batches;
    const uint32_t score_stride = seq_len;
    const uint32_t page_table_stride = (seq_len + page_size - 1) / page_size;

    std::vector<Tensor> inputs;

    // [0] scores
    inputs.push_back(MakeDeviceTensor(TYPE_FP32, {num_works, score_stride}));

    // [1] seq_lens
    Tensor seq_lens_t = MakeDeviceTensor(TYPE_INT32, {num_works});
    {
      std::vector<int32_t> ends_h(num_works, static_cast<int32_t>(seq_len));
      CUDA_CHECK(
          cudaMemcpy(seq_lens_t.GetPtr<void>(), ends_h.data(), num_works * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    inputs.push_back(seq_lens_t);

    // [2] page_table (identity mapping)
    Tensor pt_t = MakeDeviceTensor(TYPE_INT32, {num_batches, page_table_stride});
    {
      std::vector<int32_t> pt_h(num_batches * page_table_stride);
      std::iota(pt_h.begin(), pt_h.end(), 0);
      CUDA_CHECK(cudaMemcpy(pt_t.GetPtr<void>(), pt_h.data(), pt_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    inputs.push_back(pt_t);

    // [3] metadata
    inputs.push_back(MakeDeviceTensor(TYPE_INT32, {num_works + 1, kTopkV2MetadataIntsPerBatch}));

    return inputs;
  }

  // ---------------------------------------------------------------------------
  // Build input tensors for ForwardKPool (decode path):
  //   [0] scores         [num_works, score_stride]   float   (zero-filled)
  //   [1] lengths        [num_works]                 int32_t (pool group count per work)
  //   [2] seq_lens       [num_works]                 int32_t (nonzero tail remainder)
  //   [3] page_table     [num_batches, page_stride]  int32_t (identity mapping)
  // ---------------------------------------------------------------------------
  std::vector<Tensor> MakeKPoolInputs(const std::vector<uint32_t>& lengths, uint32_t pool_size, uint32_t num_batches) {
    const uint32_t num_works = static_cast<uint32_t>(lengths.size());
    const int32_t max_length = static_cast<int32_t>(*std::max_element(lengths.begin(), lengths.end()));
    const int64_t score_stride = max_length;
    const uint32_t page_bits = 4;
    const int32_t page_stride = (max_length + 1) * static_cast<int32_t>(pool_size) / (1 << page_bits) + 1;

    std::vector<Tensor> inputs;

    // [0] scores
    inputs.push_back(MakeDeviceTensor(TYPE_FP32, {num_works, static_cast<size_t>(score_stride)}));

    // [1] lengths
    Tensor lengths_t = MakeDeviceTensor(TYPE_INT32, {num_works});
    {
      std::vector<int32_t> lengths_h(lengths.begin(), lengths.end());
      CUDA_CHECK(cudaMemcpy(lengths_t.GetPtr<void>(), lengths_h.data(), lengths_h.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    }
    inputs.push_back(lengths_t);

    // [2] seq_lens: total token count with a nonzero remainder (tail append).
    Tensor seq_lens_t = MakeDeviceTensor(TYPE_INT32, {num_works});
    {
      std::vector<int32_t> seq_lens_h(num_works);
      for (uint32_t r = 0; r < num_works; ++r) {
        seq_lens_h[r] = static_cast<int32_t>(lengths[r] * pool_size + (2 * r + 1) % pool_size);
      }
      CUDA_CHECK(cudaMemcpy(seq_lens_t.GetPtr<void>(), seq_lens_h.data(), seq_lens_h.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
    }
    inputs.push_back(seq_lens_t);

    // [3] page_table
    Tensor pt_t = MakeDeviceTensor(TYPE_INT32, {num_batches, static_cast<size_t>(page_stride)});
    {
      std::vector<int32_t> pt_h(static_cast<size_t>(num_batches) * page_stride);
      for (uint32_t b = 0; b < num_batches; ++b) {
        for (int32_t page = 0; page < page_stride; ++page) {
          pt_h[static_cast<size_t>(b) * page_stride + page] = page;
        }
      }
      CUDA_CHECK(cudaMemcpy(pt_t.GetPtr<void>(), pt_h.data(), pt_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    inputs.push_back(pt_t);

    return inputs;
  }

 protected:
  std::shared_ptr<Context> context_;
  RuntimeConfig runtime_config_;
};

// ===========================================================================
// Tests
// ===========================================================================

TEST_F(TopKLayerTest, InitK512) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  TopKLayer layer;
  EXPECT_TRUE(layer.Init(MakeInitParams(512u), runtime_config_, context_, 0).OK());
}

TEST_F(TopKLayerTest, InitK1024) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  TopKLayer layer;
  EXPECT_TRUE(layer.Init(MakeInitParams(1024u), runtime_config_, context_, 0).OK());
}

TEST_F(TopKLayerTest, InitK2048) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  TopKLayer layer;
  EXPECT_TRUE(layer.Init(MakeInitParams(2048u), runtime_config_, context_, 0).OK());
}

// Short rows are valid: return every candidate and pad the remaining slots.
TEST_F(TopKLayerTest, ShortRowsPadInvalidIndices) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  constexpr uint32_t num_batches = 2;
  constexpr uint32_t seq_len = 128;
  constexpr uint32_t page_size = 16;
  for (uint32_t k : {512u, 1024u, 2048u}) {
    SCOPED_TRACE(k);
    TopKLayer layer;
    ASSERT_TRUE(layer.Init(MakeInitParams(k, 1u, page_size), runtime_config_, context_, 0).OK());
    auto inputs = MakeInputs(num_batches, seq_len, page_size);
    Tensor output = MakeDeviceTensor(TYPE_INT32, {num_batches, k});
    ASSERT_TRUE(layer.Forward(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &output).OK());
    CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
    std::vector<int32_t> indices(num_batches * k);
    CUDA_CHECK(cudaMemcpy(indices.data(), output.GetPtr<void>(), indices.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (uint32_t batch = 0; batch < num_batches; ++batch) {
      for (uint32_t i = 0; i < k; ++i) {
        EXPECT_EQ(indices[batch * k + i], i < seq_len ? static_cast<int32_t>(batch * seq_len + i) : -1);
      }
    }
  }
}

TEST_F(TopKLayerTest, InvalidPageSizeThrows) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  TopKLayer layer;
  EXPECT_THROW(layer.Init(MakeInitParams(512u, /*pool_size=*/1u, /*block_size=*/12u), runtime_config_, context_, 0),
               std::runtime_error);
}

TEST_F(TopKLayerTest, InvalidKThrows) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  TopKLayer layer;
  EXPECT_THROW(layer.Init(MakeInitParams(/*k=*/4096u), runtime_config_, context_, 0), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Forward smoke tests
// ---------------------------------------------------------------------------
TEST_F(TopKLayerTest, ForwardK512) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  constexpr uint32_t num_batches = 2;
  constexpr uint32_t seq_len = 2048;
  constexpr uint32_t page_size = 64;
  constexpr uint32_t k = 512;

  TopKLayer layer;
  ASSERT_TRUE(
      layer.Init(MakeInitParams(k, /*pool_size=*/1u, /*block_size=*/page_size), runtime_config_, context_, 0).OK());

  auto inputs = MakeInputs(num_batches, seq_len, page_size);

  Tensor output = MakeDeviceTensor(TYPE_INT32, {num_batches, k});
  EXPECT_TRUE(layer.Forward(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &output).OK());
  CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(TopKLayerTest, ForwardK1024) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  constexpr uint32_t num_batches = 2;
  constexpr uint32_t seq_len = 4096;
  constexpr uint32_t page_size = 64;
  constexpr uint32_t k = 1024;

  TopKLayer layer;
  ASSERT_TRUE(
      layer.Init(MakeInitParams(k, /*pool_size=*/1u, /*block_size=*/page_size), runtime_config_, context_, 0).OK());

  auto inputs = MakeInputs(num_batches, seq_len, page_size);

  Tensor output = MakeDeviceTensor(TYPE_INT32, {num_batches, k});
  EXPECT_TRUE(layer.Forward(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &output).OK());
  CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(TopKLayerTest, ForwardK2048) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  constexpr uint32_t num_batches = 2;
  constexpr uint32_t seq_len = 4096;
  constexpr uint32_t page_size = 64;
  constexpr uint32_t k = 2048;

  TopKLayer layer;
  ASSERT_TRUE(
      layer.Init(MakeInitParams(k, /*pool_size=*/1u, /*block_size=*/page_size), runtime_config_, context_, 0).OK());

  auto inputs = MakeInputs(num_batches, seq_len, page_size);

  Tensor output = MakeDeviceTensor(TYPE_INT32, {num_batches, k});
  EXPECT_TRUE(layer.Forward(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &output).OK());
  CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// ===========================================================================
// Long-sequence Forward smoke test: rows beyond the old cluster capacity
// (262144) must route through the streaming/cluster paths without faulting.
// ===========================================================================
TEST_F(TopKLayerTest, ForwardK2048LongSeq) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  constexpr uint32_t num_batches = 2;
  constexpr uint32_t seq_len = 262144 + 256;  // just past the historical 256K limit
  constexpr uint32_t page_size = 64;
  constexpr uint32_t k = 2048;

  TopKLayer layer;
  ASSERT_TRUE(
      layer.Init(MakeInitParams(k, /*pool_size=*/1u, /*block_size=*/page_size), runtime_config_, context_, 0).OK());

  auto inputs = MakeInputs(num_batches, seq_len, page_size);

  Tensor output = MakeDeviceTensor(TYPE_INT32, {num_batches, k});
  EXPECT_TRUE(layer.Forward(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &output).OK());
  CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// ===========================================================================
// KPool path test (ForwardKPool, smoke test)
// ===========================================================================

// ---------------------------------------------------------------------------
// k=2048 / pool_size=4 (the DSA indexer configuration), decode path.
// Long rows (> 512 groups) exercise the radix top-K, short rows the direct
// path, and multiple works share batches via bid / extend_len.
// ---------------------------------------------------------------------------
TEST_F(TopKLayerTest, ForwardKPoolK2048Pool4) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif
  constexpr uint32_t k = 2048;
  constexpr uint32_t pool_size = 4;

  TopKLayer layer;
  ASSERT_TRUE(layer.Init(MakeInitParams(k, pool_size, /*block_size=*/16u), runtime_config_, context_, 0).OK());

  auto inputs = MakeKPoolInputs(/*lengths=*/{600, 8, 513, 40}, pool_size, /*num_batches=*/2);

  Tensor output = MakeDeviceTensor(TYPE_INT32, {inputs[0].shape[0], k + pool_size - 1});
  EXPECT_TRUE(layer.ForwardKPool(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &output).OK());
  CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// ===========================================================================
// ForwardDispatch's optional raw_indices_output must be filled with each
// selected entry's pre-page-table logical position (TopKMode::DUAL_OUTPUT),
// not left untouched.
// ===========================================================================

}  // namespace ksana_llm
