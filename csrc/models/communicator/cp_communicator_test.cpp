/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/communicator/cp_communicator.h"

#include <memory>

#include "device/device_context.h"
#include "test.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif

namespace ksana_llm {

class CpCommunicatorTest : public testing::Test {
 protected:
  void SetUp() override {
    runtime_config_.inter_data_type = DataType::TYPE_FP16;

    context_ = std::make_shared<Context>();
    // CP sizes default to 1, so no sub-communicator is created.
    context_->global.reset(new GlobalContext(/*tensor_parallel_size=*/1, /*attn_data_parallel_size=*/1,
                                             /*max_multi_batch_size=*/1, Singleton<Environment>::GetInstance()));
    context_->device = std::make_shared<DeviceContext>(/*node_device_num=*/1);
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#endif
    communicator_ = std::make_unique<CpCommunicator>(runtime_config_, context_);
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<CpCommunicator> communicator_;
};

// With CP disabled the rank-local tensor is already the full one, so both gathers must be a
// no-op that leaves shape and buffer untouched rather than touching a communicator. The reverse
// index is left empty on purpose: the disabled path must return before ever reading it.
TEST_F(CpCommunicatorTest, AllGatherKvIsIdentityWhenCpDisabled) {
  Tensor local(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {2, 4});
  Tensor full(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {8, 4});
  Tensor token_reverse_index;

  EXPECT_TRUE(communicator_->AllGatherKv(local, full, token_reverse_index, local.shape[0]).OK());
  EXPECT_EQ(full.GetPtr<void>(), local.GetPtr<void>());
  EXPECT_EQ(full.shape, local.shape);
}

TEST_F(CpCommunicatorTest, AllGatherHiddenIsIdentityWhenCpDisabled) {
  Tensor local(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {2, 4});
  Tensor full(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {8, 4});

  EXPECT_TRUE(communicator_->AllGatherHidden(local, full, local.shape[0]).OK());
  EXPECT_EQ(full.GetPtr<void>(), local.GetPtr<void>());
  EXPECT_EQ(full.shape, local.shape);
}

}  // namespace ksana_llm
