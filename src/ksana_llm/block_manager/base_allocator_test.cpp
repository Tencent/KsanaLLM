/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/block_manager/base_allocator.h"
#include <memory>
#include "gtest/gtest.h"
#include "ksana_llm/utils/device_types.h"

// 创建一个测试用的派生类，继承自 BaseAllocator
class TestableAllocator : public ksana_llm::BaseAllocator {
 public:
  using ksana_llm::BaseAllocator::AllocateMemory;
  using ksana_llm::BaseAllocator::block_mutex_;
  using ksana_llm::BaseAllocator::contiguous_mutex_;
  using ksana_llm::BaseAllocator::free_blocks_;
  using ksana_llm::BaseAllocator::FreeMemory;
  using ksana_llm::BaseAllocator::used_blocks_;
  using ksana_llm::BaseAllocator::used_contiguous_;

  TestableAllocator(const ksana_llm::AllocatorConfig& allocator_config, std::shared_ptr<ksana_llm::Context> context)
      : ksana_llm::BaseAllocator(allocator_config, context) {}

  // 模拟内存分配，不实际分配内存
  void AllocateMemory(void** ptr, size_t size) override { *ptr = new char[size]; }

  // 模拟内存释放
  void FreeMemory(void* ptr) override { delete[] static_cast<char*>(ptr); }
};

// 测试 PreAllocateBlocks 方法
TEST(BaseAllocatorTest, PreAllocateBlocks) {
  ksana_llm::AllocatorConfig config;
  config.blocks_num = 10;
  config.block_size = 1024;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);
  allocator.PreAllocateBlocks();

  // 检查是否预分配了正确数量的块
  EXPECT_EQ(allocator.free_blocks_.size(), 10);
  EXPECT_EQ(allocator.used_blocks_.size(), 0);
}

// 测试 AllocateBlocks 和 FreeBlocks 方法
TEST(BaseAllocatorTest, AllocateAndFreeBlocks) {
  ksana_llm::AllocatorConfig config;
  config.blocks_num = 5;
  config.block_size = 1024;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);
  allocator.PreAllocateBlocks();

  std::vector<int> allocated_blocks;
  ksana_llm::Status status = allocator.AllocateBlocks(3, allocated_blocks);

  // 检查分配状态和结果
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(allocated_blocks.size(), 3);
  EXPECT_EQ(allocator.free_blocks_.size(), 2);
  EXPECT_EQ(allocator.used_blocks_.size(), 3);

  // 释放已分配的块
  status = allocator.FreeBlocks(allocated_blocks);
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(allocator.free_blocks_.size(), 5);
  EXPECT_EQ(allocator.used_blocks_.size(), 0);
}

// 测试 AllocateContiguous 和 FreeContiguous 方法
TEST(BaseAllocatorTest, AllocateAndFreeContiguous) {
  ksana_llm::AllocatorConfig config;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);

  int block_id;
  ksana_llm::Status status = allocator.AllocateContiguous(4096, block_id);

  // 检查分配状态和结果
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(allocator.used_contiguous_.size(), 1);
  EXPECT_TRUE(allocator.IsContiguousUsed(block_id));

  // 释放连续内存块
  status = allocator.FreeContiguous(block_id);
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(allocator.used_contiguous_.size(), 0);
  EXPECT_FALSE(allocator.IsContiguousUsed(block_id));
}

// 测试 GetBlockPtrs 方法
TEST(BaseAllocatorTest, GetBlockPtrs) {
  ksana_llm::AllocatorConfig config;
  config.blocks_num = 5;
  config.block_size = 1024;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);
  allocator.PreAllocateBlocks();

  std::vector<int> allocated_blocks;
  ksana_llm::Status status = allocator.AllocateBlocks(2, allocated_blocks);
  EXPECT_TRUE(status.OK());

  std::vector<void*> addresses;
  status = allocator.GetBlockPtrs(allocated_blocks, addresses);

  // 检查获取地址的状态和结果
  EXPECT_TRUE(status.OK());
  EXPECT_EQ(addresses.size(), 2);

  // 清理
  allocator.FreeBlocks(allocated_blocks);
}

// 测试 GetContiguousPtr 方法
TEST(BaseAllocatorTest, GetContiguousPtr) {
  ksana_llm::AllocatorConfig config;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);

  int block_id;
  ksana_llm::Status status = allocator.AllocateContiguous(2048, block_id);
  EXPECT_TRUE(status.OK());

  void* address = nullptr;
  status = allocator.GetContiguousPtr(block_id, address);

  // 检查获取地址的状态和结果
  EXPECT_TRUE(status.OK());
  EXPECT_NE(address, nullptr);

  // 清理
  allocator.FreeContiguous(block_id);
}

// 测试 Clear 方法
TEST(BaseAllocatorTest, Clear) {
  ksana_llm::AllocatorConfig config;
  config.blocks_num = 5;
  config.block_size = 1024;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);
  allocator.PreAllocateBlocks();

  // 分配一些块
  std::vector<int> allocated_blocks;
  ksana_llm::Status status = allocator.AllocateBlocks(3, allocated_blocks);
  EXPECT_TRUE(status.OK());

  // 分配一些连续内存
  int cont_block_id;
  status = allocator.AllocateContiguous(4096, cont_block_id);
  EXPECT_TRUE(status.OK());

  // 执行清理
  allocator.Clear();

  // 检查所有内存是否已释放
  EXPECT_EQ(allocator.free_blocks_.size(), 0);
  EXPECT_EQ(allocator.used_blocks_.size(), 0);
  EXPECT_EQ(allocator.used_contiguous_.size(), 0);
}

// 测试 AllocateBlocks 超出可用数量的情况
TEST(BaseAllocatorTest, AllocateBlocksExceed) {
  ksana_llm::AllocatorConfig config;
  config.blocks_num = 2;
  config.block_size = 1024;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);
  allocator.PreAllocateBlocks();

  std::vector<int> allocated_blocks;
  ksana_llm::Status status = allocator.AllocateBlocks(3, allocated_blocks);

  // 应该返回失败状态
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), ksana_llm::RET_DEVICE_MEM_ALLOCATE_FAILED);
  EXPECT_EQ(allocator.free_blocks_.size(), 2);
  EXPECT_EQ(allocator.used_blocks_.size(), 0);
}

// 测试 FreeBlocks 对未分配的块进行释放的情况
TEST(BaseAllocatorTest, FreeBlocksNotAllocated) {
  ksana_llm::AllocatorConfig config;
  config.blocks_num = 2;
  config.block_size = 1024;
  config.device = ksana_llm::MEMORY_DEVICE;
  auto context = std::make_shared<ksana_llm::Context>(1, 1);

  TestableAllocator allocator(config, context);
  allocator.PreAllocateBlocks();

  std::vector<int> blocks_to_free = {0};
  ksana_llm::Status status = allocator.FreeBlocks(blocks_to_free);

  // 应该返回失败状态
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), ksana_llm::RET_DEVICE_MEM_FREE_FAILED);
}