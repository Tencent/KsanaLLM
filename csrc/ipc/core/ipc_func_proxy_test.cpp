/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "ipc/core/ipc_func_proxy.h"
#include "ipc/core/ipc_func_types.h"
#include "tests/test.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

// ============================================================================
// Test Helper Classes and Mock Objects
// ============================================================================

// Function IDs for testing
constexpr int TEST_FUNC_SIMPLE = 1000;
constexpr int TEST_FUNC_COMPLEX = 1001;
constexpr int TEST_FUNC_ERROR = 1002;
constexpr int TEST_FUNC_BROADCAST = 1003;

// Global state for synchronization and verification
struct TestState {
  std::mutex mutex;
  std::condition_variable cv;
  bool invoked = false;
  int invoke_count = 0;
  int expected_value = 0;
  int actual_value = 0;
  std::string message;
  bool error_occurred = false;

  void Reset() {
    std::lock_guard<std::mutex> lock(mutex);
    invoked = false;
    invoke_count = 0;
    expected_value = 0;
    actual_value = 0;
    message.clear();
    error_occurred = false;
  }

  void WaitForInvocation(int expected_count = 1, int timeout_ms = 5000) {
    std::unique_lock<std::mutex> lock(mutex);
    auto result = cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                              [this, expected_count] { return invoke_count >= expected_count; });
    if (!result) {
      KLLM_LOG_WARNING << "WaitForInvocation timeout, expected: " << expected_count << ", actual: " << invoke_count;
    }
  }

  void Notify() {
    std::lock_guard<std::mutex> lock(mutex);
    invoked = true;
    invoke_count++;
    cv.notify_all();
  }
};

static TestState g_test_state;

// Simple test request
class SimpleTestRequest : public IpcRequest {
 public:
  int value = 0;
  std::string message;

  Status Serialize(void* ptr, size_t* bytes) const override {
    char* buffer = static_cast<char*>(ptr);
    size_t offset = 0;

    memcpy(buffer + offset, &value, sizeof(value));
    offset += sizeof(value);

    size_t msg_len = message.length();
    memcpy(buffer + offset, &msg_len, sizeof(msg_len));
    offset += sizeof(msg_len);

    if (msg_len > 0) {
      memcpy(buffer + offset, message.c_str(), msg_len);
      offset += msg_len;
    }

    *bytes = offset;
    return Status();
  }

  Status Deserialize(const void* ptr) override {
    const char* buffer = static_cast<const char*>(ptr);
    size_t offset = 0;

    memcpy(&value, buffer + offset, sizeof(value));
    offset += sizeof(value);

    size_t msg_len = 0;
    memcpy(&msg_len, buffer + offset, sizeof(msg_len));
    offset += sizeof(msg_len);

    if (msg_len > 0) {
      message.assign(buffer + offset, msg_len);
    }

    return Status();
  }
};

// Simple test response
class SimpleTestResponse : public IpcResponse {
 public:
  int result = 0;
  bool success = false;

  Status Serialize(void* ptr, size_t* bytes) const override {
    char* buffer = static_cast<char*>(ptr);
    size_t offset = 0;

    memcpy(buffer + offset, &result, sizeof(result));
    offset += sizeof(result);

    memcpy(buffer + offset, &success, sizeof(success));
    offset += sizeof(success);

    *bytes = offset;
    return Status();
  }

  Status Deserialize(const void* ptr) override {
    const char* buffer = static_cast<const char*>(ptr);
    size_t offset = 0;

    memcpy(&result, buffer + offset, sizeof(result));
    offset += sizeof(result);

    memcpy(&success, buffer + offset, sizeof(success));
    offset += sizeof(success);

    return Status();
  }
};

// Simple test callable
class SimpleTestCallable : public IpcCallable {
 public:
  Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override {
    const SimpleTestRequest* req = static_cast<const SimpleTestRequest*>(request);
    SimpleTestResponse* rsp = static_cast<SimpleTestResponse*>(response);

    // Process request
    rsp->result = req->value * 2;
    rsp->success = true;

    // Update test state
    {
      std::lock_guard<std::mutex> lock(g_test_state.mutex);
      g_test_state.actual_value = req->value;
      g_test_state.message = req->message;
      g_test_state.invoked = true;
      g_test_state.invoke_count++;
      g_test_state.cv.notify_all();
    }

    return Status();
  }
};

// Simple test callback
class SimpleTestCallback : public IpcCallback {
 public:
  Status Call(const IpcResponse* response, IpcContext* context) override {
    const SimpleTestResponse* rsp = static_cast<const SimpleTestResponse*>(response);

    // Update test state
    {
      std::lock_guard<std::mutex> lock(g_test_state.mutex);
      g_test_state.actual_value += rsp->result;
      g_test_state.invoked = true;
      g_test_state.invoke_count++;
      g_test_state.cv.notify_all();
    }

    return Status();
  }
};

// Error test callable that simulates errors
class ErrorTestCallable : public IpcCallable {
 public:
  Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override {
    {
      std::lock_guard<std::mutex> lock(g_test_state.mutex);
      g_test_state.error_occurred = true;
      g_test_state.invoke_count++;
      g_test_state.cv.notify_all();
    }
    return Status(RET_RUNTIME_FAILED, "Simulated error in callable");
  }
};

// Error test callback
class ErrorTestCallback : public IpcCallback {
 public:
  Status Call(const IpcResponse* response, IpcContext* context) override {
    {
      std::lock_guard<std::mutex> lock(g_test_state.mutex);
      g_test_state.error_occurred = true;
      g_test_state.invoke_count++;
      g_test_state.cv.notify_all();
    }
    return Status(RET_RUNTIME_FAILED, "Simulated error in callback");
  }
};

// ============================================================================
// Test Fixture
// ============================================================================

class IpcFuncProxyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_test_state.Reset();

    // Generate unique shared memory name for this test
    shm_name_ = "test_ipc_" + std::to_string(getpid()) + "_" + std::to_string(test_counter_++);
    setenv("KSANA_IPC_NAME", shm_name_.c_str(), 1);
  }

  void TearDown() override {
    // Cleanup shared memory
    std::string full_shm_name = "/" + shm_name_;
    shm_unlink(full_shm_name.c_str());
    unsetenv("KSANA_IPC_NAME");
  }

  // Helper function to wait for child process
  bool WaitForChild(pid_t pid, int timeout_sec = 10) {
    int status;
    int count = 0;
    while (count < timeout_sec * 10) {
      pid_t result = waitpid(pid, &status, WNOHANG);
      if (result == pid) {
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      count++;
    }
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
    return false;
  }

 protected:
  static int test_counter_;
  std::string shm_name_;
  const size_t executor_num_ = 2;
};

int IpcFuncProxyTest::test_counter_ = 0;

// ============================================================================
// Basic Functionality Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, ConstructorAndInitialization) {
  // Test Engine mode construction
  EXPECT_NO_THROW({
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    engine_proxy.UnlinkIpcResource();
  });

  // Test Executor mode construction
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.Destroy();
      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    engine_proxy.Destroy();

    // Parent process: wait for child
    EXPECT_TRUE(WaitForChild(pid));
  }
}

TEST_F(IpcFuncProxyTest, SetFuncInfo) {
  IpcFuncProxy proxy(executor_num_, true, 0, false);

  // Test setting function info
  EXPECT_NO_THROW({
    (proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE));
  });

  // Test duplicate function ID should throw
  EXPECT_THROW(
      {
        (proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
            TEST_FUNC_SIMPLE));
      },
      std::exception);

  proxy.UnlinkIpcResource();
}

TEST_F(IpcFuncProxyTest, GetIpcFuncCallable) {
  IpcFuncProxy proxy(executor_num_, true, 0, false);
  proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(TEST_FUNC_SIMPLE);

  // Test getting callable for specific executor
  auto callable = proxy.GetIpcFuncCallable<SimpleTestCallable>(TEST_FUNC_SIMPLE, 0);
  EXPECT_NE(callable, nullptr);

  // Test getting shared callable
  auto shared_callable = proxy.GetSharedIpcFuncCallable<SimpleTestCallable>(TEST_FUNC_SIMPLE);
  EXPECT_NE(shared_callable, nullptr);

  // Test getting non-existent function should throw
  EXPECT_THROW({ proxy.GetIpcFuncCallable<SimpleTestCallable>(9999, 0); }, std::exception);

  proxy.UnlinkIpcResource();
}

TEST_F(IpcFuncProxyTest, GetIpcFuncCallback) {
  IpcFuncProxy proxy(executor_num_, true, 0, false);
  proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(TEST_FUNC_SIMPLE);

  // Test getting callback for specific executor
  auto callback = proxy.GetIpcFuncCallback<SimpleTestCallback>(TEST_FUNC_SIMPLE, 0);
  EXPECT_NE(callback, nullptr);

  // Test getting shared callback
  auto shared_callback = proxy.GetSharedIpcFuncCallback<SimpleTestCallback>(TEST_FUNC_SIMPLE);
  EXPECT_NE(shared_callback, nullptr);

  proxy.UnlinkIpcResource();
}

// ============================================================================
// Synchronous Invocation Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, SyncInvocationEngine2Executor) {
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
          TEST_FUNC_SIMPLE);

      // Wait for invocation
      g_test_state.WaitForInvocation(1);

      // Verify request was received
      EXPECT_EQ(g_test_state.actual_value, 42);
      EXPECT_EQ(g_test_state.message, "test message");

      executor_proxy.Destroy();
      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    // Parent process: Engine
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Prepare request
    SimpleTestRequest request;
    request.value = 42;
    request.message = "test message";

    SimpleTestResponse response;

    IpcContext context;
    context.func_id = TEST_FUNC_SIMPLE;
    context.from_rank = 0;
    context.to_rank = 0;
    context.is_async = false;
    context.is_oneway = false;

    // Invoke synchronously
    Status status = engine_proxy.Invoke(&request, &response, &context);
    EXPECT_TRUE(status.OK());
    EXPECT_EQ(response.result, 84);
    EXPECT_TRUE(response.success);

    engine_proxy.Destroy();
    EXPECT_TRUE(WaitForChild(pid));
  }
}

TEST_F(IpcFuncProxyTest, SyncInvocationExecutor2Engine) {
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
          TEST_FUNC_SIMPLE);

      std::this_thread::sleep_for(std::chrono::milliseconds(200));

      // Prepare request
      SimpleTestRequest request;
      request.value = 100;
      request.message = "executor to engine";

      SimpleTestResponse response;

      IpcContext context;
      context.func_id = TEST_FUNC_SIMPLE;
      context.from_rank = 0;
      context.to_rank = 0;
      context.is_async = false;
      context.is_oneway = false;

      // Invoke synchronously
      Status status = executor_proxy.Invoke(&request, &response, &context);
      EXPECT_TRUE(status.OK());
      EXPECT_EQ(response.result, 200);

      executor_proxy.Destroy();

      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    // Parent process: Engine
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE);

    // Wait for invocation
    g_test_state.WaitForInvocation(1);

    EXPECT_EQ(g_test_state.actual_value, 100);
    EXPECT_EQ(g_test_state.message, "executor to engine");

    // Waiting util executor receiving response.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    engine_proxy.Destroy();
    EXPECT_TRUE(WaitForChild(pid));
  }
}

// ============================================================================
// Asynchronous Invocation Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, AsyncInvocationEngine2Executor) {
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
          TEST_FUNC_SIMPLE);

      // Wait for invocation
      g_test_state.WaitForInvocation(1);

      EXPECT_EQ(g_test_state.actual_value, 55);

      executor_proxy.Destroy();
      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    // Parent process: Engine
    IpcFuncProxy engine_proxy(executor_num_, true, 0);
    engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Prepare request
    SimpleTestRequest request;
    request.value = 55;
    request.message = "async test";

    IpcContext context;
    context.func_id = TEST_FUNC_SIMPLE;
    context.from_rank = 0;
    context.to_rank = 0;
    context.is_async = true;
    context.is_oneway = false;

    // Invoke asynchronously
    Status status = engine_proxy.Invoke(&request, nullptr, &context);
    EXPECT_TRUE(status.OK());

    // Wait for callback
    g_test_state.WaitForInvocation(2);          // 1 for callable, 1 for callback
    EXPECT_EQ(g_test_state.actual_value, 110);  // 55 * 2

    engine_proxy.Destroy();
    EXPECT_TRUE(WaitForChild(pid));
  }
}

// ============================================================================
// Oneway Invocation Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, OnewayInvocation) {
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
          TEST_FUNC_SIMPLE);

      // Wait for invocation
      g_test_state.WaitForInvocation(1);

      EXPECT_EQ(g_test_state.actual_value, 77);
      EXPECT_EQ(g_test_state.message, "oneway message");

      executor_proxy.Destroy();
      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    // Parent process: Engine
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Prepare request
    SimpleTestRequest request;
    request.value = 77;
    request.message = "oneway message";

    IpcContext context;
    context.func_id = TEST_FUNC_SIMPLE;
    context.from_rank = 0;
    context.to_rank = 0;
    context.is_async = true;
    context.is_oneway = true;

    // Invoke oneway
    Status status = engine_proxy.Invoke(&request, nullptr, &context);
    EXPECT_TRUE(status.OK());

    // Give some time for message to be processed
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    engine_proxy.Destroy();
    EXPECT_TRUE(WaitForChild(pid));
  }
}

// ============================================================================
// Broadcast Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, BroadcastInvocation) {
  std::vector<pid_t> child_pids;

  // Create multiple executors
  for (size_t i = 0; i < executor_num_; ++i) {
    pid_t pid = fork();
    ASSERT_NE(pid, -1);

    if (pid == 0) {
      // Child process: Executor
      try {
        // Waiting sometime for engine initialization.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        IpcFuncProxy executor_proxy(executor_num_, false, i, false);
        executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
            TEST_FUNC_BROADCAST);

        // Wait for invocation
        g_test_state.WaitForInvocation(1);

        EXPECT_EQ(g_test_state.actual_value, 99);

        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        executor_proxy.Destroy();
        exit(0);
      } catch (...) {
        exit(1);
      }
    } else {
      child_pids.push_back(pid);
    }
  }

  // Parent process: Engine
  IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
  engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
      TEST_FUNC_BROADCAST);

  std::this_thread::sleep_for(std::chrono::milliseconds(300));

  // Prepare broadcast request
  SimpleTestRequest request;
  request.value = 99;
  request.message = "broadcast message";

  IpcContext context;
  context.func_id = TEST_FUNC_BROADCAST;
  context.from_rank = 0;
  context.to_rank = -1;  // Broadcast to all
  context.is_async = true;
  context.is_oneway = false;

  // Invoke broadcast
  Status status = engine_proxy.Invoke(&request, nullptr, &context);
  EXPECT_TRUE(status.OK());

  // Wait for all callbacks
  g_test_state.WaitForInvocation(executor_num_ * 2);  // callable + callback for each executor

  // Verify accumulated result
  EXPECT_EQ(g_test_state.actual_value, 99 * 2 * executor_num_);

  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  engine_proxy.Destroy();

  // Wait for all children
  for (pid_t pid : child_pids) {
    EXPECT_TRUE(WaitForChild(pid));
  }
}

// ============================================================================
// Error Handling Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, InvalidRankError) {
  IpcFuncProxy proxy(executor_num_, true, 0, false);
  proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(TEST_FUNC_SIMPLE);

  SimpleTestRequest request;
  SimpleTestResponse response;

  IpcContext context;
  context.func_id = TEST_FUNC_SIMPLE;
  context.from_rank = 0;
  context.to_rank = 999;  // Invalid rank
  context.is_async = false;

  Status status = proxy.Invoke(&request, &response, &context);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);

  proxy.Destroy();
}

TEST_F(IpcFuncProxyTest, SyncBroadcastError) {
  IpcFuncProxy proxy(executor_num_, true, 0, false);
  proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(TEST_FUNC_SIMPLE);

  SimpleTestRequest request;
  SimpleTestResponse response;

  IpcContext context;
  context.func_id = TEST_FUNC_SIMPLE;
  context.from_rank = 0;
  context.to_rank = -1;      // Broadcast
  context.is_async = false;  // Sync mode not supported for broadcast

  Status status = proxy.Invoke(&request, &response, &context);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);

  proxy.Destroy();
}

TEST_F(IpcFuncProxyTest, NullResponseInSyncMode) {
  IpcFuncProxy proxy(executor_num_, true, 0, false);
  proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(TEST_FUNC_SIMPLE);

  SimpleTestRequest request;

  IpcContext context;
  context.func_id = TEST_FUNC_SIMPLE;
  context.from_rank = 0;
  context.to_rank = 0;
  context.is_async = false;

  Status status = proxy.Invoke(&request, nullptr, &context);  // nullptr response in sync mode
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);

  proxy.Destroy();
}

// ============================================================================
// Shared Callable/Callback Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, SharedCallableInvocation) {
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
          TEST_FUNC_SIMPLE);

      g_test_state.WaitForInvocation(1);

      executor_proxy.Destroy();
      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    // Parent process: Engine
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    SimpleTestRequest request;
    request.value = 123;

    IpcContext context;
    context.func_id = TEST_FUNC_SIMPLE;
    context.from_rank = 0;
    context.to_rank = 0;
    context.is_async = true;
    context.is_oneway = true;
    context.share_callable = true;

    Status status = engine_proxy.Invoke(&request, nullptr, &context);
    EXPECT_TRUE(status.OK());

    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    engine_proxy.Destroy();
    EXPECT_TRUE(WaitForChild(pid));
  }
}

// ============================================================================
// Stress and Performance Tests
// ============================================================================

TEST_F(IpcFuncProxyTest, MultipleSequentialInvocations) {
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    // Child process: Executor
    try {
      IpcFuncProxy executor_proxy(executor_num_, false, 0, false);
      executor_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
          TEST_FUNC_SIMPLE);

      g_test_state.WaitForInvocation(10);

      executor_proxy.Destroy();
      exit(0);
    } catch (...) {
      exit(1);
    }
  } else {
    // Parent process: Engine
    IpcFuncProxy engine_proxy(executor_num_, true, 0, false);
    engine_proxy.SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(
        TEST_FUNC_SIMPLE);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Send multiple requests
    for (int i = 0; i < 10; ++i) {
      SimpleTestRequest request;
      request.value = i;
      SimpleTestResponse response;

      IpcContext context;
      context.func_id = TEST_FUNC_SIMPLE;
      context.from_rank = 0;
      context.to_rank = 0;
      context.is_async = false;

      Status status = engine_proxy.Invoke(&request, &response, &context);
      EXPECT_TRUE(status.OK());
      EXPECT_EQ(response.result, i * 2);
    }

    engine_proxy.Destroy();
    EXPECT_TRUE(WaitForChild(pid));
  }
}

TEST_F(IpcFuncProxyTest, DestroyAndCleanup) {
  IpcFuncProxy* proxy = new IpcFuncProxy(executor_num_, true, 0, false);
  proxy->SetFuncInfo<SimpleTestCallable, SimpleTestRequest, SimpleTestResponse, SimpleTestCallback>(TEST_FUNC_SIMPLE);

  // Test destroy
  EXPECT_NO_THROW({ proxy->Destroy(); });

  delete proxy;
}

}  // namespace ksana_llm
