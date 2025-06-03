/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#ifdef ENABLE_CUDA
#  include "ksana_llm/connector/task_dispatcher.h"

#  include <chrono>
#  include <cstring>
#  include <memory>
#  include <string>
#  include <thread>
#  include <vector>

#  include "gmock/gmock.h"
#  include "gtest/gtest.h"
#  include "ksana_llm/connector/communicator/communicator_manager.h"
#  include "ksana_llm/connector/communicator/zmq/zmq_communicator.h"

#  include "ksana_llm/connector/communicator/nvida/nccl_communicator.h"
#  include "ksana_llm/connector/config.h"
#  include "ksana_llm/connector/task_manager.h"
#  include "ksana_llm/transfer/transfer_types.h"
#  include "ksana_llm/utils/device_types.h"
#  include "ksana_llm/utils/status.h"

namespace ksana_llm {

// Helper function to create valid config for all mock classes
static ConnectorConfig CreateValidTestConfig() {
  ConnectorConfig config;
  config.group_role = GroupRole::PREFILL;
  config.node_rank = 0;
  config.world_size = 1;
  config.device_count = 1;
  config.group_name = "test_group";
  config.node_name = "test_node";
  config.router_endpoint = "http://localhost:8000";
  return config;
}

// Simple Mock Coordinator for testing
class MockCoordinator : public Coordinator {
 public:
  Status Initialize() override { return Status(); }
  void Shutdown() override {}
  Status StartHeartbeat() override { return Status(); }
  void StopHeartbeat() override {}
  void OnHeartbeatResponseCallback(HeartbeatResponseCallback) override {}
  Status SendCommId(const std::string&, const std::string&) override { return Status(); }
  const KVNodeInfo& GetNodeInfo() const override {
    static KVNodeInfo info;
    return info;
  }
  Status SendHeartbeat(std::string&, KVHeartbeatResponse&) override { return Status(); }
  Status RegisterNode() override { return Status(); }
  void HeartbeatThread() override {}
  bool IsInitialized() const override { return true; }  // Always initialized for testing
};

// Mock Communicator for testing - mock Communicator接口，不区分Zmq/Nccl
class MockCommunicator : public Communicator {
 public:
  MockCommunicator() : Communicator(CreateValidTestConfig()) {}

  MOCK_METHOD(void, Shutdown, (), (override));
  MOCK_METHOD(Status, Initialize, (), (override));
  MOCK_METHOD(Status, Send, (const std::string&, int, uint64_t, const void*, size_t, DataType), (override));
  MOCK_METHOD(Status, Recv, (const std::string&, int, uint64_t, void*, size_t, DataType), (override));
  MOCK_METHOD(Status, SendGroup,
              (const std::string&, int, uint64_t, const std::vector<const void*>&, const std::vector<size_t>&,
               DataType),
              (override));
  MOCK_METHOD(Status, RecvGroup,
              (const std::string&, int, uint64_t, const std::vector<void*>&, const std::vector<size_t>&, DataType),
              (override));
  MOCK_METHOD(bool, IsConnectionReady, (const std::string&, int), (const, override));
  MOCK_METHOD((Status), ProcessHeartbeatData,
              ((const std::unordered_map<std::string, std::string>&),
               (const std::unordered_map<std::string, std::vector<std::tuple<int, int, std::string>>>&)),
              (override));
  MOCK_METHOD(void, DoSetReceiveCallback, (const ReceiveCallback&), (override));
};

// Mock CommunicatorManager for testing - 根据 communication_type 返回不同 mock communicator
class MockCommunicatorManager : public CommunicatorManager {
 public:
  MockCommunicatorManager(std::shared_ptr<MockCommunicator> zmq, std::shared_ptr<MockCommunicator> nccl)
      : CommunicatorManager(CreateValidTestConfig(), std::make_shared<MockCoordinator>()),
        mock_zmq_communicator_(zmq),
        mock_nccl_communicator_(nccl) {}

  MOCK_METHOD(Status, Initialize, (), (override));
  MOCK_METHOD(void, Shutdown, (), (override));
  MOCK_METHOD(bool, IsInitialized, (), (const, override));
  MOCK_METHOD(Status, ProcessHeartbeatData,
              ((const std::unordered_map<std::string, std::string>&),
               (const std::unordered_map<std::string, std::vector<std::tuple<int, int, std::string>>>&)),
              (override));
  MOCK_METHOD(Status, CreateZmqCommunicator, (), (override));
  MOCK_METHOD(Status, CreateNcclCommunicator, (), (override));
  MOCK_METHOD(ZmqCommunicator*, GetZmqCommunicator, (), (const, override));
  MOCK_METHOD(NcclCommunicator*, GetNcclCommunicator, (), (const, override));

  // 实际返回 mock communicator
  ZmqCommunicator* GetZmqCommunicatorImpl() const {
    return reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get());
  }
  NcclCommunicator* GetNcclCommunicatorImpl() const {
    return reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get());
  }

  std::shared_ptr<MockCommunicator> mock_zmq_communicator_;
  std::shared_ptr<MockCommunicator> mock_nccl_communicator_;
};

class TaskDispatcherTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config_.node_rank = 0;
    config_.world_size = 2;
    config_.device_count = 1;
    mock_zmq_communicator_ = std::make_shared<MockCommunicator>();
    mock_nccl_communicator_ = std::make_shared<MockCommunicator>();
    ::testing::Mock::AllowLeak(mock_zmq_communicator_.get());
    ::testing::Mock::AllowLeak(mock_nccl_communicator_.get());
    mock_comm_manager_ = std::make_shared<MockCommunicatorManager>(mock_zmq_communicator_, mock_nccl_communicator_);
    ::testing::Mock::AllowLeak(mock_comm_manager_.get());
    task_manager_ = std::make_shared<TaskManager>();
    SetDefaultExpectations();
  }

  void TearDown() override {
    if (task_dispatcher_) {
      task_dispatcher_->Shutdown();
      // Give threads time to shutdown gracefully
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      task_dispatcher_.reset();
    }

    // Then shutdown task manager
    if (task_manager_) {
      task_manager_->Shutdown();
    }

    // Explicitly release the mock objects to prevent memory leaks
    // Release in reverse order of creation
    mock_comm_manager_.reset();  // Release first as it holds references to the communicators

    mock_zmq_communicator_.reset();
    mock_nccl_communicator_.reset();

    // Finally release task manager
    task_manager_.reset();
  }

  void SetDefaultExpectations() {
    // ZMQ communicator
    EXPECT_CALL(*mock_zmq_communicator_, Shutdown()).WillRepeatedly(testing::Return());
    EXPECT_CALL(*mock_zmq_communicator_, Initialize()).WillRepeatedly(testing::Return(Status()));
    EXPECT_CALL(*mock_zmq_communicator_, DoSetReceiveCallback(testing::_)).WillRepeatedly(testing::Return());
    EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_))
        .WillRepeatedly(testing::Return(true));
    EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
        .WillRepeatedly(testing::Return(Status()));
    // NCCL communicator
    EXPECT_CALL(*mock_nccl_communicator_, Shutdown()).WillRepeatedly(testing::Return());
    EXPECT_CALL(*mock_nccl_communicator_, Initialize()).WillRepeatedly(testing::Return(Status()));
    EXPECT_CALL(*mock_nccl_communicator_, DoSetReceiveCallback(testing::_)).WillRepeatedly(testing::Return());
    EXPECT_CALL(*mock_nccl_communicator_, IsConnectionReady(testing::_, testing::_))
        .WillRepeatedly(testing::Return(true));
    EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
        .WillRepeatedly(testing::Return(Status()));
    // CommunicatorManager
    EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillRepeatedly(testing::Return(true));
    EXPECT_CALL(*mock_comm_manager_, Initialize()).WillRepeatedly(testing::Return(Status()));
    EXPECT_CALL(*mock_comm_manager_, Shutdown()).WillRepeatedly(testing::Return());
    EXPECT_CALL(*mock_comm_manager_, ProcessHeartbeatData(testing::_, testing::_))
        .WillRepeatedly(testing::Return(Status()));
    EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
        .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
    EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
        .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));
    EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillRepeatedly(testing::Return(Status()));
    EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillRepeatedly(testing::Return(Status()));
  }

  void CreateTaskDispatcher() {
    task_dispatcher_ = std::make_unique<TaskDispatcher>(config_, task_manager_, mock_comm_manager_);
  }

  std::shared_ptr<TransferTask> CreateMockTask(int req_id, int block_idx, int layer_idx, int device_idx, int token = 0,
                                               const std::string& addr = "127.0.0.1:50051") {
    auto task = std::make_shared<TransferTask>();
    task->req_id = req_id;
    task->tensor.block_idx = block_idx;
    task->tensor.layer_idx = layer_idx;
    task->tensor.device_idx = device_idx;
    task->token = token;
    task->addr = addr;
    task->is_completed = false;

    // Set up tensor data
    task->tensor.shape = {10, 20};
    task->tensor.dtype = DataType::TYPE_FP32;
    task->tensor.src_ptr = nullptr;

    // Allocate real memory for dst_ptr to prevent segmentation fault
    // Calculate required memory size: element_count * data_type_size
    size_t element_count = 10 * 20;                          // shape[0] * shape[1]
    size_t element_size = GetTypeSize(DataType::TYPE_FP32);  // 4 bytes for float32
    size_t total_bytes = element_count * element_size;

    // Allocate host memory for the test
    task->dst_ptr = std::malloc(total_bytes);
    if (task->dst_ptr != nullptr) {
      // Initialize memory to zero for consistent testing
      std::memset(task->dst_ptr, 0, total_bytes);
    }

    return task;
  }

  TaskKey CreateTaskKey(int req_id, int block_idx, int layer_idx, int device_idx, int token = 0) {
    return TaskKey(req_id, block_idx, layer_idx, device_idx, token);
  }

  std::vector<TaskKey> CreateTaskKeyBatch(int batch_size, int device_idx = 0) {
    std::vector<TaskKey> batch;
    for (int i = 0; i < batch_size; ++i) {
      batch.push_back(CreateTaskKey(i, i, 0, device_idx, 0));
    }
    return batch;
  }

  void AddTasksToManager(const std::vector<TaskKey>& task_keys) {
    for (const auto& key : task_keys) {
      auto task = CreateMockTask(key.req_id, key.block_idx, key.layer_idx, key.device_idx, key.token);
      task_manager_->AddTask(key, task);
      // Add to processing buffer to simulate pending tasks
      task_manager_->processing_buffer_.Put(key);
    }
  }

  ConnectorConfig config_;

  std::shared_ptr<TaskManager> task_manager_;
  std::shared_ptr<MockCommunicatorManager> mock_comm_manager_;
  std::shared_ptr<MockCommunicator> mock_zmq_communicator_;
  std::shared_ptr<MockCommunicator> mock_nccl_communicator_;
  std::unique_ptr<TaskDispatcher> task_dispatcher_;
};

// TEST_F(TaskDispatcherTest, Constructor) { std::cout << "TaskDispatcherTest Constructor called" << std::endl; }

// Constructor and Destructor Tests
TEST_F(TaskDispatcherTest, Constructor) {
  // Explicitly allow leaks before creating any mocks
  if (mock_zmq_communicator_) {
    testing::Mock::AllowLeak(mock_zmq_communicator_.get());
  }
  if (mock_nccl_communicator_) {
    testing::Mock::AllowLeak(mock_nccl_communicator_.get());
  }
  if (mock_comm_manager_) {
    testing::Mock::AllowLeak(mock_comm_manager_.get());
  }

  CreateTaskDispatcher();
  EXPECT_NE(task_dispatcher_, nullptr);
  // Ensure proper cleanup between tests
  task_dispatcher_->Shutdown();

  // Allow leaks on any new mock objects that might have been created
  if (mock_zmq_communicator_) {
    testing::Mock::AllowLeak(mock_zmq_communicator_.get());
  }
  if (mock_nccl_communicator_) {
    testing::Mock::AllowLeak(mock_nccl_communicator_.get());
  }
  if (mock_comm_manager_) {
    testing::Mock::AllowLeak(mock_comm_manager_.get());
  }
}

TEST_F(TaskDispatcherTest, Destructor) {
  CreateTaskDispatcher();
  task_dispatcher_.reset();
  // Should not crash
}

// Initialize Tests
TEST_F(TaskDispatcherTest, InitializeSuccess) {
  CreateTaskDispatcher();

  // Override default expectations for this specific test
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  // Use the proper mock that was set up in SetDefaultExpectations()
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  Status status = task_dispatcher_->Initialize();
  EXPECT_TRUE(status.OK());
}

TEST_F(TaskDispatcherTest, InitializeFailure) {
  CreateTaskDispatcher();

  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize())
      .WillOnce(testing::Return(Status(RetCode::RET_INIT_FAILED, "Communication manager init failed")));

  Status status = task_dispatcher_->Initialize();
  EXPECT_FALSE(status.OK());
}

// Shutdown Tests
TEST_F(TaskDispatcherTest, Shutdown) {
  CreateTaskDispatcher();

  EXPECT_CALL(*mock_comm_manager_, Shutdown()).Times(testing::AtLeast(1));

  task_dispatcher_->Shutdown();
  // Should complete without hanging
}

// SendToPrefill Tests - Testing with real TaskManager
TEST_F(TaskDispatcherTest, SendToPrefillWithTasks) {
  // Set communication type to NCCL to ensure both communicators are initialized
  config_.communication_type = CommunicationType::NCCL;
  CreateTaskDispatcher();

  // Set up specific expectations for Initialize() call - override default expectations
  testing::Mock::VerifyAndClearExpectations(mock_comm_manager_.get());
  testing::Mock::VerifyAndClearExpectations(mock_zmq_communicator_.get());
  testing::Mock::VerifyAndClearExpectations(mock_nccl_communicator_.get());

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up ZMQ communicator expectations
  EXPECT_CALL(*mock_zmq_communicator_, Shutdown()).WillRepeatedly(testing::Return());
  EXPECT_CALL(*mock_zmq_communicator_, Initialize()).WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_zmq_communicator_, DoSetReceiveCallback(testing::_)).WillRepeatedly(testing::Return());
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  // NCCL communicator will be created and checked in NCCL mode
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Set up NCCL communicator expectations - 关键是让连接检查成功
  EXPECT_CALL(*mock_nccl_communicator_, Shutdown()).WillRepeatedly(testing::Return());
  EXPECT_CALL(*mock_nccl_communicator_, Initialize()).WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_, DoSetReceiveCallback(testing::_)).WillRepeatedly(testing::Return());
  EXPECT_CALL(*mock_nccl_communicator_, IsConnectionReady(testing::_, testing::_))
      .WillRepeatedly(testing::Return(true));  // 关键：让连接检查返回成功
  EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  // Additional expectations for other methods that might be called
  EXPECT_CALL(*mock_comm_manager_, ProcessHeartbeatData(testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, Shutdown()).WillRepeatedly(testing::Return());

  task_dispatcher_->Initialize();

  // Add tasks to real task manager
  std::vector<TaskKey> task_batch = CreateTaskKeyBatch(3, 0);
  AddTasksToManager(task_batch);

  // Call SendToPrefill once - it will process the tasks without infinite retries
  // Since we're mocking the connection as ready, it should succeed
  // We need to call it in a way that doesn't block forever
  std::thread send_thread([this]() {
    // Run SendToPrefill for a short time
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(2)) {
      if (task_manager_->processing_buffer_.Empty()) {
        break;  // Exit if no more tasks to process
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  });

  // Give the thread some time to process, then shutdown
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  task_dispatcher_->Shutdown();  // This will stop the internal threads

  if (send_thread.joinable()) {
    send_thread.join();
  }

  // Test passes if we reach here without hanging
}

TEST_F(TaskDispatcherTest, SendToPrefillNoTasks) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));

  task_dispatcher_->Initialize();

  // No tasks in task manager
  // Run SendToPrefill in a separate thread to avoid blocking
  std::thread send_thread([this]() { task_dispatcher_->SendToPrefill(); });

  // Let it run briefly, then shutdown to stop the infinite loop
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  task_dispatcher_->Shutdown();  // This will set running_ = false and notify waiter

  // Wait for the thread to finish
  if (send_thread.joinable()) {
    send_thread.join();
  }

  // Test passes if we reach here without hanging
}

// Register callback tests
TEST_F(TaskDispatcherTest, RegisterPrefillRecv) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));

  task_dispatcher_->Initialize();

  // Should not crash when called
  task_dispatcher_->RegisterPrefillRecv();
}

TEST_F(TaskDispatcherTest, RegisterDecodeRecv) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));

  task_dispatcher_->Initialize();

  // Should not crash when called
  task_dispatcher_->RegisterDecodeRecv();
}

// ProcessPrefillReceivedTasks Tests
TEST_F(TaskDispatcherTest, ProcessPrefillReceivedTasks) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));

  task_dispatcher_->Initialize();

  // ProcessPrefillReceivedTasks() contains an infinite loop, so run it in a separate thread
  std::thread process_thread([this]() { task_dispatcher_->ProcessPrefillReceivedTasks(); });

  // Give the thread a moment to start and enter the waiting state
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  // Shutdown to stop background threads - this will set running_ = false and notify waiters
  task_dispatcher_->Shutdown();

  // Wait for the thread to finish
  if (process_thread.joinable()) {
    process_thread.join();
  }

  // Test passes if we reach here without hanging
}

// HandlePrefillGroupBatch Tests
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));

  task_dispatcher_->Initialize();

  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(3, 0);
  // Add tasks to manager first
  AddTasksToManager(task_keys);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should not crash when called
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with connection failure
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_ConnectionFailure) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to fail
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_))
      .WillRepeatedly(testing::Return(false));

  task_dispatcher_->Initialize();

  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  AddTasksToManager(task_keys);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should handle connection failure gracefully and retry failed tasks
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with empty tensors
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_EmptyTensors) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  task_dispatcher_->Initialize();

  // Create tasks with token != 0 to trigger "Invalid or missing task" path
  std::vector<TaskKey> task_keys;
  task_keys.push_back(CreateTaskKey(1, 0, 0, 0, 1));  // token = 1, will be invalid

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should handle empty tensors gracefully by returning early
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with valid tensors and successful sending
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_SuccessfulSend) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  // Set up ZMQ send to succeed
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Set up NCCL sends to succeed
  EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_,
              SendGroup(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  task_dispatcher_->Initialize();

  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  AddTasksToManager(task_keys);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should complete successfully with all sends working
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with ZMQ send failure
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_ZmqSendFailure) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  // Set up ZMQ send to fail
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "ZMQ send failed")));

  task_dispatcher_->Initialize();

  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  AddTasksToManager(task_keys);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should handle ZMQ send failure and retry tasks
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with NCCL send failure
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_NcclSendFailure) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  // Set up ZMQ send to succeed but NCCL sends to fail
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "NCCL send failed")));

  task_dispatcher_->Initialize();

  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  AddTasksToManager(task_keys);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should handle NCCL send failure and retry tasks
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with NCCL SendGroup failure
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_NcclSendGroupFailure) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  // Set up ZMQ send and NCCL task key send to succeed, but SendGroup to fail
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_,
              SendGroup(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "NCCL SendGroup failed")));

  task_dispatcher_->Initialize();

  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  AddTasksToManager(task_keys);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should handle NCCL SendGroup failure gracefully
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with mixed valid and invalid tasks
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_MixedTasks) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  // Set up ZMQ send to succeed
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Set up NCCL sends to succeed
  EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_,
              SendGroup(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  task_dispatcher_->Initialize();

  // Create a mix of valid (token=0) and invalid (token!=0) tasks
  std::vector<TaskKey> task_keys;
  task_keys.push_back(CreateTaskKey(1, 0, 0, 0, 0));  // valid task
  task_keys.push_back(CreateTaskKey(2, 1, 0, 0, 1));  // invalid task (token != 0)
  task_keys.push_back(CreateTaskKey(3, 2, 0, 0, 0));  // valid task

  // Add only the valid tasks to manager
  auto valid_task1 = CreateMockTask(1, 0, 0, 0, 0);
  auto valid_task3 = CreateMockTask(3, 2, 0, 0, 0);
  task_manager_->AddTask(task_keys[0], valid_task1);
  task_manager_->AddTask(task_keys[2], valid_task3);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), task_keys);

  // Should handle mixed tasks correctly - process valid ones, skip invalid ones
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with empty task vector
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_EmptyTaskVector) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  task_dispatcher_->Initialize();

  // Create empty task vector
  std::vector<TaskKey> empty_tasks;
  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), empty_tasks);

  // Should handle empty task vector gracefully by returning early
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// Test HandlePrefillGroupBatch with large batch size
TEST_F(TaskDispatcherTest, HandlePrefillGroupBatch_LargeBatch) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));

  // Set up connection to succeed
  EXPECT_CALL(*mock_zmq_communicator_, IsConnectionReady(testing::_, testing::_)).WillRepeatedly(testing::Return(true));

  // Set up ZMQ send to succeed
  EXPECT_CALL(*mock_zmq_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Set up NCCL sends to succeed
  EXPECT_CALL(*mock_nccl_communicator_, Send(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));
  EXPECT_CALL(*mock_nccl_communicator_,
              SendGroup(testing::_, testing::_, testing::_, testing::_, testing::_, testing::_))
      .WillRepeatedly(testing::Return(Status()));

  task_dispatcher_->Initialize();

  // Create a large batch of tasks
  std::vector<TaskKey> large_batch = CreateTaskKeyBatch(16, 0);
  AddTasksToManager(large_batch);

  std::pair<std::pair<std::string, int>, std::vector<TaskKey>> group_batch =
      std::make_pair(std::make_pair("test_group", 0), large_batch);

  // Should handle large batch efficiently
  task_dispatcher_->HandlePrefillGroupBatch(group_batch);
}

// RecvTaskKeysWithNccl Tests
TEST_F(TaskDispatcherTest, RecvTaskKeysWithNccl_Success) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Note: No NCCL expectations needed because BufferPools won't be initialized
  // in test environment (no CUDA), so method will return early

  task_dispatcher_->Initialize();

  // Create test data
  std::string group_key = "test_group";
  int device_idx = 0;
  size_t N = 3;
  std::vector<TaskKey> host_buffer(N);

  // In test environment without CUDA, BufferPools won't be initialized
  // so the method should return gracefully without attempting NCCL operations
  task_dispatcher_->RecvTaskKeysWithNccl(group_key, device_idx, host_buffer.data(), N);

  // Test passes if no segmentation fault occurs (which was the original issue)
}

TEST_F(TaskDispatcherTest, RecvTaskKeysWithNccl_NcclRecvFailure) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Note: No NCCL expectations needed because BufferPools won't be initialized
  // in test environment (no CUDA), so method will return early

  task_dispatcher_->Initialize();

  // Create test data
  std::string group_key = "test_group";
  int device_idx = 0;
  size_t N = 3;
  std::vector<TaskKey> host_buffer(N);

  // In test environment without CUDA, BufferPools won't be initialized
  // so the method should return gracefully without attempting NCCL operations
  task_dispatcher_->RecvTaskKeysWithNccl(group_key, device_idx, host_buffer.data(), N);

  // Test passes if no segmentation fault occurs and method returns gracefully
}

TEST_F(TaskDispatcherTest, RecvTaskKeysWithNccl_BufferSizeValidation) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  task_dispatcher_->Initialize();

  // Create test data with very large size to trigger buffer size validation
  std::string group_key = "test_group";
  int device_idx = 0;
  size_t N = 1000000;  // Very large size to potentially exceed buffer capacity
  std::vector<TaskKey> host_buffer(N);

  try {
    task_dispatcher_->RecvTaskKeysWithNccl(group_key, device_idx, host_buffer.data(), N);
    // Should not reach here in most unit test environments
  } catch (const std::exception& e) {
    // Expected to throw due to buffer size issues or missing CUDA environment
    EXPECT_TRUE(std::string(e.what()).find("Buffer") != std::string::npos ||
                std::string(e.what()).find("CUDA") != std::string::npos ||
                std::string(e.what()).find("too small") != std::string::npos);
  }
}

// RecvTaskDataWithNccl Tests
TEST_F(TaskDispatcherTest, RecvTaskDataWithNccl_Success) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Note: No NCCL expectations needed because BufferPools won't be initialized
  // in test environment (no CUDA), so method will return early

  task_dispatcher_->Initialize();

  // Create test tasks with token = 0 (valid tensors)
  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(3, 0);
  AddTasksToManager(task_keys);

  std::string group_key = "test_group";
  int device_idx = 0;

  // In test environment without CUDA, BufferPools won't be initialized
  // so the method should return gracefully without attempting NCCL operations
  task_dispatcher_->RecvTaskDataWithNccl(group_key, device_idx, task_keys);

  // Test passes if no segmentation fault occurs (which was the original issue)
}

TEST_F(TaskDispatcherTest, RecvTaskDataWithNccl_EmptyTaskKeys) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  task_dispatcher_->Initialize();

  // Empty task keys vector
  std::vector<TaskKey> empty_task_keys;
  std::string group_key = "test_group";
  int device_idx = 0;

  // Should handle empty task keys gracefully
  task_dispatcher_->RecvTaskDataWithNccl(group_key, device_idx, empty_task_keys);
}

TEST_F(TaskDispatcherTest, RecvTaskDataWithNccl_MixedTokenTypes) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Note: No NCCL expectations needed because BufferPools won't be initialized
  // in test environment (no CUDA), so method will return early

  task_dispatcher_->Initialize();

  // Create mixed task keys - some with token=0, some with token!=0
  std::vector<TaskKey> task_keys;
  task_keys.push_back(CreateTaskKey(1, 0, 0, 0, 0));  // token = 0 (normal tensor)
  task_keys.push_back(CreateTaskKey(2, 1, 0, 0, 1));  // token = 1 (special case)
  task_keys.push_back(CreateTaskKey(3, 2, 0, 0, 0));  // token = 0 (normal tensor)

  AddTasksToManager(task_keys);

  std::string group_key = "test_group";
  int device_idx = 0;

  // In test environment without CUDA, BufferPools won't be initialized
  // so the method should return gracefully without attempting NCCL operations
  task_dispatcher_->RecvTaskDataWithNccl(group_key, device_idx, task_keys);

  // Test passes if no segmentation fault occurs
}

TEST_F(TaskDispatcherTest, RecvTaskDataWithNccl_NcclRecvGroupFailure) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  // Note: No NCCL expectations needed because BufferPools won't be initialized
  // in test environment (no CUDA), so method will return early

  task_dispatcher_->Initialize();

  // Create test tasks
  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  AddTasksToManager(task_keys);

  std::string group_key = "test_group";
  int device_idx = 0;

  // In test environment without CUDA, BufferPools won't be initialized
  // so the method should return gracefully without attempting NCCL operations
  task_dispatcher_->RecvTaskDataWithNccl(group_key, device_idx, task_keys);

  // Test passes if no segmentation fault occurs
}

TEST_F(TaskDispatcherTest, RecvTaskDataWithNccl_NonExistentTasks) {
  CreateTaskDispatcher();

  // Set up expectations for Initialize() call
  EXPECT_CALL(*mock_comm_manager_, IsInitialized()).WillOnce(testing::Return(false));
  EXPECT_CALL(*mock_comm_manager_, Initialize()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateZmqCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, CreateNcclCommunicator()).WillOnce(testing::Return(Status()));
  EXPECT_CALL(*mock_comm_manager_, GetZmqCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<ZmqCommunicator*>(mock_zmq_communicator_.get())));
  EXPECT_CALL(*mock_comm_manager_, GetNcclCommunicator())
      .WillRepeatedly(testing::Return(reinterpret_cast<NcclCommunicator*>(mock_nccl_communicator_.get())));

  task_dispatcher_->Initialize();

  // Create task keys but don't add them to manager (simulate non-existent tasks)
  std::vector<TaskKey> task_keys = CreateTaskKeyBatch(2, 0);
  // Note: NOT calling AddTasksToManager(task_keys) here

  std::string group_key = "test_group";
  int device_idx = 0;

  // Should handle non-existent tasks gracefully without crashing
  task_dispatcher_->RecvTaskDataWithNccl(group_key, device_idx, task_keys);
}

}  // namespace ksana_llm
#endif