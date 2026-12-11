/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "connector/connector.h"

#include <gtest/gtest.h>
#include <memory>

#include "connector/config.h"
#include "transfer/transfer_types.h"

namespace ksana_llm {

class MockEnvironment : public Environment {
 public:
  MockEnvironment() {
    // 设置默认配置
    PipelineConfig pipeline_config;
    GetPipelineConfig(pipeline_config);
    pipeline_config.world_size = 1;
    pipeline_config.node_rank = 0;
    SetPipelineConfig(pipeline_config);
  }
};

class ConnectorPushTaskTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ConnectorConfig config;
    // 可根据需要设置 config 字段
    env_ = std::make_shared<MockEnvironment>();
    connector_ = std::make_unique<Connector>(config, /*attn_tensor_para_size=*/1, /*node_rank=*/0, env_);
  }
  std::shared_ptr<MockEnvironment> env_;
  std::unique_ptr<Connector> connector_;
};

TEST_F(ConnectorPushTaskTest, PushTaskBasic) {
  // 构造一个 TransferTask
  auto task = std::make_shared<TransferTask>();
  task->req_id = 42;
  task->tensor.block_idx = 1;
  task->tensor.layer_idx = 2;
  task->tensor.hash_device_id = 3;
  task->tensor.shape = {1, 2, 3};
  task->tensor.dtype = DataType::TYPE_FP32;
  task->addr = "127.0.0.1:50051";

  // 推送任务
  EXPECT_NO_THROW({ connector_->PushTask(task); });
}

TEST_F(ConnectorPushTaskTest, PushTaskNullptr) {
  // 推送空指针应抛出异常或安全返回
  std::shared_ptr<TransferTask> null_task;
  EXPECT_NO_THROW({ connector_->PushTask(null_task); });
}

TEST_F(ConnectorPushTaskTest, PushTaskPrefixCached) {
  // 构造一个 TransferTask
  auto task = std::make_shared<TransferTask>();
  task->req_id = 43;
  task->is_skipped_task = true;
  task->tensor.block_idx = 1;
  task->tensor.layer_idx = 2;
  task->tensor.hash_device_id = 3;
  task->tensor.shape = {1, 2, 3};
  task->tensor.dtype = DataType::TYPE_FP32;
  task->addr = "127.0.0.1:50051";

  // 推送任务
  EXPECT_NO_THROW({ connector_->PushTask(task); });
}


namespace {

ConnectorConfig MakeConnectorConfig(GroupRole role, CommunicationType type, bool is_pd_v2 = false) {
  ConnectorConfig config;
  config.group_role = role;
  config.communication_type = type;
  config.is_pd_v2 = is_pd_v2;
  return config;
}

// A single-machine run has no setting.connector block at all, so
// Environment::GetConnectorConfigs fails and leaves the caller's struct at its
// defaults. Those defaults must not buy the 704 MiB staging pool.
TEST(ConnectorConfigTest, SingleMachineDeploymentSkipsTheNcclExecutorHandler) {
  EXPECT_FALSE(UsesV1NcclConnector(ConnectorConfig{}));
  EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::NONE, CommunicationType::NCCL)));
}

// V1 PD over NCCL is exactly the deployment whose communicators drive the
// ConnectorNccl* callables, so every role keeps the handler.
TEST(ConnectorConfigTest, V1PdOverNcclKeepsTheNcclExecutorHandler) {
  for (const auto role : {GroupRole::PREFILL, GroupRole::DECODE, GroupRole::BOTH}) {
    EXPECT_TRUE(UsesV1NcclConnector(MakeConnectorConfig(role, CommunicationType::NCCL)));
  }
}

// The V1 connector only routes through the handler when communication_type is
// NCCL; ZMQ/TCP transfer over host buffers instead.
TEST(ConnectorConfigTest, V1PdOverOtherTransportSkipsTheNcclExecutorHandler) {
  for (const auto type : {CommunicationType::TCP, CommunicationType::ZMQ, CommunicationType::MPI,
                          CommunicationType::SHM}) {
    EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::PREFILL, type)));
    EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::DECODE, type)));
    EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::BOTH, type)));
  }
}

// pd_v2 moves KV through Mooncake and never allocates the handler's pool, even
// though it keeps connector_config.group_role set and defaults to NCCL.
TEST(ConnectorConfigTest, PdV2SkipsTheNcclExecutorHandler) {
  EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::PREFILL, CommunicationType::NCCL, true)));
  EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::DECODE, CommunicationType::NCCL, true)));
  EXPECT_FALSE(UsesV1NcclConnector(MakeConnectorConfig(GroupRole::NONE, CommunicationType::NCCL, true)));
}

}  // namespace

}  // namespace ksana_llm
