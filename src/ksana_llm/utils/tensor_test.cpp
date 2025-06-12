/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <filesystem>
#include <numeric>

#include "ksana_llm/utils/device_types.h"
#include "ksana_llm/utils/singleton.h"
#include "tensor.h"
#include "tensor_test_helper.h"
#include "test.h"

namespace ksana_llm {

TEST(WorkspaceTest, CommonTest) {
  InitializeTestEnvironment();
  WorkSpaceFunc f = GetWorkSpaceFunc();

  void* ws_addr_1 = nullptr;
  f(1024, &ws_addr_1);

  void* ws_addr_2 = nullptr;
  f(2048, &ws_addr_2);

  void* ws_addr_3 = nullptr;
  f(1536, &ws_addr_3);
  EXPECT_EQ(ws_addr_2, ws_addr_3);
}

TEST(TensorTest, CommonTest) {
  InitializeTestEnvironment();

  constexpr size_t tensor_parallel_size = 1;
  constexpr int attn_data_parallel_size = 1;
  std::shared_ptr<Context> context = std::make_shared<Context>(tensor_parallel_size, attn_data_parallel_size);
  constexpr size_t ELEM_NUM = 16;
  constexpr int RANK = 0;

  std::vector<int32_t> src_data(ELEM_NUM, 0);

  std::iota(src_data.begin(), src_data.end(), 1);
  Tensor tensor_with_block_id_on_host;
  Tensor tensor_with_refer_ptr_on_host;
  Tensor tensor_with_block_id_on_dev;
  Tensor tensor_with_refer_ptr_on_dev;
  Tensor output_data;

  tensor_with_block_id_on_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {ELEM_NUM}, RANK);
  tensor_with_refer_ptr_on_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {ELEM_NUM}, RANK, src_data.data());
  for (size_t src_idx = 0; src_idx < src_data.size(); ++src_idx) {
    EXPECT_EQ(tensor_with_refer_ptr_on_host.GetPtr<int32_t>()[src_idx], src_data[src_idx]);
  }
  std::memcpy(tensor_with_block_id_on_host.GetPtr<int32_t>(), tensor_with_refer_ptr_on_host.GetPtr<int32_t>(),
              tensor_with_block_id_on_host.GetTotalBytes());
  for (size_t src_idx = 0; src_idx < src_data.size(); ++src_idx) {
    EXPECT_EQ(tensor_with_block_id_on_host.GetPtr<int32_t>()[src_idx], src_data[src_idx]);
  }

  tensor_with_block_id_on_dev = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {ELEM_NUM}, RANK);
  MemcpyAsync(tensor_with_block_id_on_dev.GetPtr<int32_t>(), src_data.data(),
              tensor_with_block_id_on_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, context->GetH2DStreams()[RANK]);
  StreamSynchronize(context->GetH2DStreams()[RANK]);
  tensor_with_refer_ptr_on_dev = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {ELEM_NUM}, RANK,
                                        tensor_with_block_id_on_dev.GetPtr<int32_t>());
  MemcpyAsync(tensor_with_refer_ptr_on_dev.GetPtr<int32_t>(), tensor_with_block_id_on_dev.GetPtr<int32_t>(),
              tensor_with_refer_ptr_on_dev.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context->GetD2DStreams()[RANK]);
  StreamSynchronize(context->GetD2DStreams()[RANK]);
  output_data = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {ELEM_NUM}, RANK);
  MemcpyAsync(output_data.GetPtr<int32_t>(), tensor_with_refer_ptr_on_dev.GetPtr<int32_t>(),
              tensor_with_refer_ptr_on_dev.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, context->GetD2HStreams()[RANK]);
  StreamSynchronize(context->GetD2HStreams()[RANK]);
  for (size_t src_idx = 0; src_idx < src_data.size(); ++src_idx) {
    EXPECT_EQ(output_data.GetPtr<int32_t>()[src_idx], src_data[src_idx]);
  }
  EXPECT_EQ(tensor_with_refer_ptr_on_dev.GetPtr<int32_t>(), tensor_with_block_id_on_dev.GetPtr<int32_t>());

  std::string file_path = "test_tensor.npy";
  Tensor tensor_on_device(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2, 2}, 0);
  Tensor tensor_on_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {2, 2}, 0);

  std::vector<int32_t> data = {1, 2, 3, 4};
  MemcpyAsync(tensor_on_device.GetPtr<int32_t>(), data.data(), tensor_on_device.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context->GetD2HStreams()[RANK]);

  StreamSynchronize(context->GetD2HStreams()[RANK]);

  tensor_on_device.SaveToNpyFile(file_path);

  tensor_on_host.LoadFromNpyFile(file_path);
  EXPECT_EQ(tensor_on_host.GetElementNumber(), tensor_on_device.GetElementNumber());
  EXPECT_EQ(tensor_on_host.GetDTypeSize(), tensor_on_device.GetDTypeSize());
  EXPECT_EQ(tensor_on_host.GetTotalBytes(), tensor_on_device.GetTotalBytes());
  for (size_t i = 0; i < tensor_on_host.GetElementNumber(); ++i) {
    EXPECT_EQ(tensor_on_host.GetPtr<int32_t>()[i], data[i]);
  }
}

TEST(TensorTest, ShapeTypeWithCheckTest) {
  ShapeTypeWithCheck shape = std::vector<size_t>(2, 2);
  EXPECT_EQ(shape.end() - shape.begin(), 2);

  const ShapeTypeWithCheck const_shape = std::vector<size_t>(2, 2);
  EXPECT_EQ(const_shape.end() - const_shape.begin(), 2);
}

TEST(TensorTest, CosineSimilarityTest) {
#if defined(ENABLE_ACL)
  // NOTE(karlluo): for CastToFloat32Cpu is using torch::cuda, NPU/GCU is not supported yet.
  GTEST_SKIP() << "CosineSimilarityTest is not support NPU/GCU yet.";
#endif

  InitializeTestEnvironment();

  constexpr size_t tensor_parallel_size = 1;
  constexpr int attn_data_parallel_size = 1;
  std::shared_ptr<Context> context = std::make_shared<Context>(tensor_parallel_size, attn_data_parallel_size);
  constexpr size_t ELEM_NUM = 4;
  constexpr int RANK = 0;

  {
    std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data.data(), tensor_b.GetTotalBytes());

    float similarity = CosineSimilarity(tensor_a, tensor_b);
    EXPECT_NEAR(similarity, 1.0f, 1e-6f);
  }

  {
    std::vector<float> data_a = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> data_b = {0.0f, 1.0f, 0.0f, 0.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes());

    float similarity = CosineSimilarity(tensor_a, tensor_b);
    EXPECT_NEAR(similarity, 0.0f, 1e-6f);
  }

  {
    std::vector<float> data_a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> data_b = {-1.0f, -2.0f, -3.0f, -4.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes());

    float similarity = CosineSimilarity(tensor_a, tensor_b);
    EXPECT_NEAR(similarity, -1.0f, 1e-6f);
  }

  {
    std::vector<float> data_a = {3.0f, 4.0f, 0.0f, 0.0f};
    std::vector<float> data_b = {0.0f, 0.0f, 5.0f, 12.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes());

    float similarity = CosineSimilarity(tensor_a, tensor_b);
    EXPECT_NEAR(similarity, 0.0f, 1e-6f);  // 点积为0，所以余弦相似度为0
  }

  {
    std::vector<float> data_a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<int32_t> data_b = {1, 2, 3, 4};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_INT32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<int32_t>(), data_b.data(), tensor_b.GetTotalBytes());

    EXPECT_THROW(CosineSimilarity(tensor_a, tensor_b), std::exception);
  }

  {
    std::vector<float> data_a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> data_b = {1.0f, 2.0f, 3.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {3}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes());

    EXPECT_THROW(CosineSimilarity(tensor_a, tensor_b), std::exception);
  }

  {
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {0}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {0}, RANK);

    EXPECT_THROW(CosineSimilarity(tensor_a, tensor_b), std::exception);
  }

  {
    std::vector<float> data_a = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> data_b = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes());

    EXPECT_THROW(CosineSimilarity(tensor_a, tensor_b), std::exception);
  }

  {
    std::vector<float> data_a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> data_b = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {ELEM_NUM}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {ELEM_NUM}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    MemcpyAsync(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->GetH2DStreams()[RANK]);
    StreamSynchronize(context->GetH2DStreams()[RANK]);

    EXPECT_THROW(CosineSimilarity(tensor_a, tensor_b), std::exception);
  }

  {
    std::vector<float> data_a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> data_b = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor tensor_a(MemoryLocation::LOCATION_HOST, TYPE_FP32, {2, 2}, RANK);
    Tensor tensor_b(MemoryLocation::LOCATION_HOST, TYPE_FP32, {2, 2}, RANK);

    std::memcpy(tensor_a.GetPtr<float>(), data_a.data(), tensor_a.GetTotalBytes());
    std::memcpy(tensor_b.GetPtr<float>(), data_b.data(), tensor_b.GetTotalBytes());

    float similarity = CosineSimilarity(tensor_a, tensor_b);
    EXPECT_NEAR(similarity, 1.0f, 1e-6f);
  }
}

}  // namespace ksana_llm
