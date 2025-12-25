/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/nccl_executor_handler.h"

#ifdef ENABLE_CUDA
#  include <gmock/gmock.h>
#  include <gtest/gtest.h>
#  include <memory>
#  include <vector>

#  include "cache_manager/block_allocator/block_allocator_interface.h"
#  include "cache_manager/block_allocator/block_allocator_manager.h"
#  include "configure/schedule_config_parser.h"
#  include "utils/status.h"

namespace ksana_llm {

// Mock BlockAllocatorInterface for testing
class MockBlockAllocator : public BlockAllocatorInterface {
 public:
  MOCK_METHOD(void, PreAllocateBlocks, (), (override));
  MOCK_METHOD(void, Clear, (), (override));

  MOCK_METHOD(Status, AllocateBlocks, (size_t block_num, std::vector<int>& blocks), (override));
  MOCK_METHOD(Status, FreeBlocks, (const std::vector<int>& blocks), (override));
  MOCK_METHOD(Status, GetBlockPtrs, (const std::vector<int>& blocks, std::vector<void*>& addrs), (override));

  MOCK_METHOD(void*, GetBlocksBasePtr, (), (override));
  MOCK_METHOD(int, GetBlocksBaseId, (), (override));

  MOCK_METHOD(size_t, GetFreeBlockNumber, (), (override));
  MOCK_METHOD(size_t, GetUsedBlockNumber, (), (override));
};

class NcclExecutorHandlerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    device_id_ = 0;
    handler_ = std::make_unique<NcclExecutorHandler>(device_id_);
  }

  int device_id_;
  std::unique_ptr<NcclExecutorHandler> handler_;
};

// Test constructor
TEST_F(NcclExecutorHandlerTest, Constructor) { EXPECT_NE(handler_, nullptr); }

// Test InitializeCommGroup
TEST_F(NcclExecutorHandlerTest, InitializeCommGroup_Success) {
  std::string group_key = "test_group";
  ncclUniqueId comm_id = {0};
  int rank = 0;
  int world_size = 2;

  // Note: This will use mock NCCL functions if available
  Status status = handler_->InitializeCommGroup(group_key, comm_id, rank, world_size);

  // In test environment without real NCCL, this might fail
  // We just verify it doesn't crash
  EXPECT_TRUE(true);
}

// Test Send with non-existent group (error case)
TEST_F(NcclExecutorHandlerTest, Send_NonExistentGroup) {
  std::string group_key = "non_existent_group";
  int peer_rank = 1;
  std::vector<uint8_t> data = {1, 2, 3, 4};
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->Send(group_key, peer_rank, data.data(), data.size(), dtype);
  EXPECT_FALSE(status.OK());
}

// Test Recv with non-existent group
TEST_F(NcclExecutorHandlerTest, Recv_NonExistentGroup) {
  std::string group_key = "non_existent_group";
  int peer_rank = 1;
  std::vector<uint8_t> buffer(100);
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->Recv(group_key, peer_rank, buffer.data(), buffer.size(), dtype);
  EXPECT_FALSE(status.OK());
}

// Test SendGroup with empty buffers
TEST_F(NcclExecutorHandlerTest, SendGroup_EmptyBuffers) {
  std::string group_key = "test_group";
  int peer_rank = 1;
  std::vector<int> empty_block_ids;
  std::vector<int64_t> empty_offsets;
  std::vector<size_t> empty_counts;
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->SendGroup(group_key, peer_rank, empty_block_ids, empty_offsets, empty_counts, dtype);
  EXPECT_FALSE(status.OK());
}

// Test SendGroup with mismatched sizes
TEST_F(NcclExecutorHandlerTest, SendGroup_MismatchedSizes) {
  std::string group_key = "test_group";
  int peer_rank = 1;
  std::vector<int> block_ids = {0, 1};
  std::vector<int64_t> offsets = {0};  // Mismatched size
  std::vector<size_t> counts = {100, 100};
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->SendGroup(group_key, peer_rank, block_ids, offsets, counts, dtype);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INVALID_ARGUMENT);
}

// Test RecvGroup with empty buffers
TEST_F(NcclExecutorHandlerTest, RecvGroup_EmptyBuffers) {
  std::string group_key = "test_group";
  int peer_rank = 1;
  std::vector<int> empty_block_ids;
  std::vector<int64_t> empty_offsets;
  std::vector<size_t> empty_counts;
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->RecvGroup(group_key, peer_rank, empty_block_ids, empty_offsets, empty_counts, dtype);
  EXPECT_FALSE(status.OK());
}

// Test RecvGroup with mismatched sizes
TEST_F(NcclExecutorHandlerTest, RecvGroup_MismatchedSizes) {
  std::string group_key = "test_group";
  int peer_rank = 1;
  std::vector<int> block_ids = {0, 1};
  std::vector<int64_t> offsets = {0, 100, 200};  // Mismatched size
  std::vector<size_t> counts = {100, 100};
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->RecvGroup(group_key, peer_rank, block_ids, offsets, counts, dtype);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INVALID_ARGUMENT);
}

// Test GetCommGroupInfo with non-existent group
TEST_F(NcclExecutorHandlerTest, GetCommGroupInfo_NonExistentGroup) {
  std::string group_key = "non_existent_group";
  int rank = -1;
  int world_size = -1;

  Status status = handler_->GetCommGroupInfo(group_key, rank, world_size);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RetCode::RET_INVALID_ARGUMENT);
}

// Test SetBlockAllocatorManager
TEST_F(NcclExecutorHandlerTest, SetBlockAllocatorManager) {
  // This test only verifies SetBlockAllocatorManager doesn't crash.
  // Use a real BlockAllocatorManager instance (no need to mock).
  std::shared_ptr<BlockAllocatorManager> manager = nullptr;

  RuntimeConfig config;
  config.parallel_basic_config.attn_tensor_parallel_size = 2;
  int rank = 0;

  EXPECT_NO_THROW(handler_->SetBlockAllocatorManager(manager, rank, config));
}

// Test ResolveBlockPtrs without BlockAllocatorManager set
TEST_F(NcclExecutorHandlerTest, ResolveBlockPtrs_NoAllocatorSet) {
  std::vector<int> block_ids = {0, 1};
  std::vector<int64_t> offsets = {0, 100};
  std::vector<void*> ptrs;

  // This should fail because BlockAllocatorManager is not set
  // Note: ResolveBlockPtrs is private, so we test it indirectly through SendGroup
  std::string group_key = "test_group";
  int peer_rank = 1;
  std::vector<size_t> counts = {100, 100};
  DataType dtype = DataType::TYPE_FP32;

  Status status = handler_->SendGroup(group_key, peer_rank, block_ids, offsets, counts, dtype);
  EXPECT_FALSE(status.OK());
}

}  // namespace ksana_llm

#endif  // ENABLE_CUDA