/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <xpu/runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <thread>

namespace {

// Mooncake's TCP workers use the Kunlun CUDA shim for pointer classification
// and native XPU copies for each hop between device and host memory.
TEST(KunlunStagedCopyContract, WorkerClassifiesAndCopiesExecutorBufferAfterBinding) {
  int device_count = 0;
  ASSERT_EQ(xpu_device_count(&device_count), XPU_SUCCESS);
  if (device_count == 0) {
    GTEST_SKIP() << "No Kunlun device visible";
  }
  const int executor_device = device_count > 1 ? 1 : 0;
  ASSERT_EQ(xpu_set_device(executor_device), XPU_SUCCESS);

  constexpr size_t kBytes = 4096;
  std::array<uint8_t, kBytes> source{};
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<uint8_t>(i % 251);
  }
  void* allocation = nullptr;
  ASSERT_EQ(xpu_malloc(&allocation, source.size(), XPU_MEM_HBM), XPU_SUCCESS);
  const std::unique_ptr<void, decltype(&xpu_free)> device_buffer(allocation, xpu_free);

  std::array<uint8_t, kBytes> destination{};
  std::thread worker([&] {
    ASSERT_EQ(xpu_set_device(executor_device), XPU_SUCCESS);
    cudaPointerAttributes device_attrs{};
    ASSERT_EQ(cudaPointerGetAttributes(&device_attrs, device_buffer.get()), cudaSuccess);
    EXPECT_EQ(device_attrs.type, cudaMemoryTypeDevice);
    EXPECT_EQ(device_attrs.device, executor_device);

    cudaPointerAttributes host_attrs{};
    ASSERT_EQ(cudaPointerGetAttributes(&host_attrs, source.data()), cudaSuccess);
    EXPECT_TRUE(host_attrs.type == cudaMemoryTypeHost || host_attrs.type == cudaMemoryTypeUnregistered);

    ASSERT_EQ(xpu_memcpy(device_buffer.get(), source.data(), source.size(), XPU_HOST_TO_DEVICE), XPU_SUCCESS);
    ASSERT_EQ(xpu_memcpy(destination.data(), device_buffer.get(), destination.size(), XPU_DEVICE_TO_HOST), XPU_SUCCESS);
  });
  worker.join();
  EXPECT_EQ(destination, source);
}

}  // namespace
