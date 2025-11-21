/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>
#include <unistd.h>
#include <thread>

#include "ipc/core/ipc_func_proxy.h"
#include "ipc/core/ipc_func_types.h"

#define IPC_FUNC_SAY_HELLO 500

using namespace ksana_llm;

// Used to wake up waiting process when ipc function is invoked.
static std::mutex s_mutex;
static std::condition_variable s_cv;
static int s_invoke_times;
static bool s_invoked;

// Used to check input and output of a ipc function.
static std::string s_data_str;
static int s_data_int;
static int s_data_ret;

// A simple ipc request/response, used to unit test.
class SayHelloRequest : public IpcRequest {
 public:
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

 public:
  int data_int;
  std::string data_str;
};

class SayHelloResponse : public IpcResponse {
 public:
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

 public:
  int data_ret;
};

class SayHelloCallback : public IpcCallback {
 public:
  virtual Status Call(const IpcResponse* response) override;
};

class SayHelloCallable : public IpcCallable {
 public:
  virtual Status Call(const IpcRequest* request, IpcResponse* response) override;
};

Status SayHelloRequest::Serialize(void* ptr, size_t* bytes) const {
  memcpy(ptr, &data_int, sizeof(int));
  memcpy(reinterpret_cast<uint8_t*>(ptr) + sizeof(int), data_str.c_str(), data_str.length());
  *bytes = sizeof(int) + data_str.length();
  return Status();
}

Status SayHelloRequest::Deserialize(const void* ptr) {
  data_int = *reinterpret_cast<const int*>(ptr);
  data_str = reinterpret_cast<const char*>(ptr) + sizeof(int);
  return Status();
}

Status SayHelloResponse::Serialize(void* ptr, size_t* bytes) const {
  memcpy(ptr, &data_ret, sizeof(int));
  *bytes = sizeof(int);
  return Status();
}

Status SayHelloResponse::Deserialize(const void* ptr) {
  data_ret = *reinterpret_cast<const int*>(ptr);
  return Status();
}

Status SayHelloCallable::Call(const IpcRequest* request, IpcResponse* response) {
  const SayHelloRequest* real_req = reinterpret_cast<const SayHelloRequest*>(request);
  SayHelloResponse* real_rsp = reinterpret_cast<SayHelloResponse*>(response);

  real_rsp->data_ret = real_req->data_int * 2;

  // Update state and notify waiting.
  {
    std::unique_lock<std::mutex> lock(s_mutex);
    s_data_int = real_req->data_int;
    s_data_str = real_req->data_str;
    s_data_ret = real_rsp->data_ret;
    s_invoked = true;
    s_cv.notify_all();
  }

  return Status();
}

Status SayHelloCallback::Call(const IpcResponse* response) {
  const SayHelloResponse* real_rsp = reinterpret_cast<const SayHelloResponse*>(response);

  {
    std::unique_lock<std::mutex> lock(s_mutex);
    // For broadcast, accumulate all executor ret data.
    s_data_ret += real_rsp->data_ret;
    s_invoke_times += 1;
    s_invoked = true;
    s_cv.notify_all();
  }

  return Status();
}

enum IpcTestMode { IPC_TEST_ONEWAY, IPC_TEST_SYNC, IPC_TEST_ASYNC, IPC_TEST_BROADCAST };

class IpcFuncTest : public testing::Test {
 protected:
  void SetUp() override {
    // // Iniialize ipc func manager.
    // ipc_func_proxy_ = std::make_shared<IpcFuncProxy>(executor_num_);

    // ipc_func_proxy_->SetFuncInfo<SayHelloCallable, SayHelloRequest, SayHelloResponse, SayHelloCallback>(
    //     IPC_FUNC_SAY_HELLO);
  }

  void TearDown() override {}

  // Reset all helper state.
  void ResetHelperState() {
    s_invoke_times = 0;
    s_invoked = false;
    s_data_str = "";
    s_data_int = 0;
    s_data_ret = 0;
  }

  void CommonIpcFuncTest(IpcDirect test_direct, IpcTestMode test_mode) {
    ResetHelperState();

    int data_int = 3;
    int data_ret = data_int * 2;
    std::string data_str = "hello ksana, this is a ipc message.";

    auto caller_fn = [=]() {
      // Setup context.
      IpcContext* context = new IpcContext();
      context->func_id = IPC_FUNC_SAY_HELLO;
      if (test_mode == IpcTestMode::IPC_TEST_ONEWAY) {
        // oneway
        context->call_direct = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
        context->is_oneway = true;
        context->from_rank = 0;
        context->to_rank = 0;
      } else if (test_mode == IpcTestMode::IPC_TEST_SYNC) {
        // sync
        context->call_direct = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
        context->is_oneway = false;
        context->from_rank = 0;
        context->to_rank = 0;
        context->is_async = false;
      } else if (test_mode == IpcTestMode::IPC_TEST_ASYNC) {
        // async
        context->call_direct = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
        context->is_oneway = false;
        context->from_rank = 0;
        context->to_rank = 0;
        context->is_async = true;
      } else if (test_mode == IpcTestMode::IPC_TEST_BROADCAST) {
        // broadcast
        context->call_direct = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
        context->is_oneway = false;
        context->from_rank = 0;
        context->to_rank = -1;
        context->is_async = true;
      }

      SayHelloRequest* request = new SayHelloRequest();
      request->data_int = data_int;
      request->data_str = data_str;

      // response is needed only in sync mode.
      SayHelloResponse* response = nullptr;
      if (test_mode == IpcTestMode::IPC_TEST_SYNC) {
        response = new SayHelloResponse();
      }

      Status status = ipc_func_proxy_->Invoke(request, response, context);
      if (!status.OK()) {
      }

      EXPECT_TRUE(status.OK());

      if (test_mode == IpcTestMode::IPC_TEST_ONEWAY) {
        // Wait 100ms, make sure the request is sent to executor process.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        // one way, everything should not be modified.
        EXPECT_EQ(s_data_int, 0);
        EXPECT_EQ(s_data_str, "");
        EXPECT_EQ(s_data_ret, 0);
      } else if (test_mode == IpcTestMode::IPC_TEST_SYNC) {
        // sync, no state is changed, and no need more waiting.
        EXPECT_EQ(s_data_int, 0);
        EXPECT_EQ(s_data_str, "");
        EXPECT_EQ(s_data_ret, 0);
      } else if (test_mode == IpcTestMode::IPC_TEST_ASYNC) {
        // async, wait callback invoked.
        std::unique_lock<std::mutex> lock(s_mutex);
        s_cv.wait(lock, [] { return s_invoked; });
        EXPECT_EQ(s_data_ret, data_ret);
      } else if (test_mode == IpcTestMode::IPC_TEST_BROADCAST) {
        // broadcast, wait all callback invoked.
        std::unique_lock<std::mutex> lock(s_mutex);
        s_cv.wait(lock, [] { return s_invoked && s_invoke_times == 2; });
        EXPECT_EQ(s_data_ret, data_ret * 2);
      }

      delete request;
      delete context;
    };

    auto callee_fn = [=]() {
      {
        // wait until function invoked.
        std::unique_lock<std::mutex> lock(s_mutex);

        if (test_mode == IpcTestMode::IPC_TEST_ONEWAY) {
          // one way, wait func invoked.
          s_cv.wait(lock, [] { return s_invoked; });
        } else {
          // sync & async & broadcast, wait func invoked, and more 100ms, make sure response is sent back.
          s_cv.wait(lock, [] { return s_invoked; });
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
      }

      // function info.
      EXPECT_EQ(s_data_int, data_int);
      EXPECT_EQ(s_data_str, data_str);
      EXPECT_EQ(s_data_ret, data_ret);
    };

    for (size_t executor_id = 0; executor_id < executor_num_; ++executor_id) {
      // Only broadcast need two executors for test.
      if (executor_id > 0 && test_mode != IpcTestMode::IPC_TEST_BROADCAST) {
        break;
      }

      pid_t pid = fork();
      if (pid == 0) {
        // executor

        ipc_func_proxy_ = std::make_shared<IpcFuncProxy>(executor_num_);
        ipc_func_proxy_->SetFuncInfo<SayHelloCallable, SayHelloRequest, SayHelloResponse, SayHelloCallback>(
            IPC_FUNC_SAY_HELLO);

        ipc_func_proxy_->SetProcessRole(IpcRole::IPC_ROLE_EXECUTOR, executor_num_, executor_id);
        ipc_func_proxy_->Initialize();

        if (test_direct == IpcDirect::IPC_ENGINE_TO_EXECUTOR) {
          callee_fn();
        } else {
          caller_fn();
        }

        ipc_func_proxy_->Destroy();

        // Must return for executor process.
        return;
      }
    }

    // engine

    ipc_func_proxy_ = std::make_shared<IpcFuncProxy>(executor_num_);
    ipc_func_proxy_->SetFuncInfo<SayHelloCallable, SayHelloRequest, SayHelloResponse, SayHelloCallback>(
        IPC_FUNC_SAY_HELLO);

    ipc_func_proxy_->SetProcessRole(IpcRole::IPC_ROLE_ENGINE, executor_num_);
    ipc_func_proxy_->Initialize();

    if (test_direct == IpcDirect::IPC_ENGINE_TO_EXECUTOR) {
      caller_fn();
    } else {
      callee_fn();
    }

    ipc_func_proxy_->Destroy();
  }

 protected:
  // Assume we have two executors.
  size_t executor_num_ = 2;

  // The func proxy.
  std::shared_ptr<IpcFuncProxy> ipc_func_proxy_ = nullptr;
};

// TEST_F(IpcFuncTest, TestEngine2ExecutorOnewayFunc) {
//   CommonIpcFuncTest(IpcDirect::IPC_ENGINE_TO_EXECUTOR, IpcTestMode::IPC_TEST_ONEWAY);
// }

// TEST_F(IpcFuncTest, TestExecutor2EngineOnewayFunc) {
//   CommonIpcFuncTest(IpcDirect::IPC_EXECUTOR_TO_ENGINE, IpcTestMode::IPC_TEST_ONEWAY);
// }

// TEST_F(IpcFuncTest, TestEngine2ExecutorSyncFunc) {
//   CommonIpcFuncTest(IpcDirect::IPC_ENGINE_TO_EXECUTOR, IpcTestMode::IPC_TEST_SYNC);
// }

// TEST_F(IpcFuncTest, TestExecutor2EngineSyncFunc) {
//   CommonIpcFuncTest(IpcDirect::IPC_EXECUTOR_TO_ENGINE, IpcTestMode::IPC_TEST_SYNC);
// }

// TEST_F(IpcFuncTest, TestEngine2ExecutorAsyncFunc) {
//   CommonIpcFuncTest(IpcDirect::IPC_ENGINE_TO_EXECUTOR, IpcTestMode::IPC_TEST_ASYNC);
// }

// TEST_F(IpcFuncTest, TestExecutor2EngineAsyncFunc) {
//   CommonIpcFuncTest(IpcDirect::IPC_EXECUTOR_TO_ENGINE, IpcTestMode::IPC_TEST_ASYNC);
// }

// Only engine to executor func support broadcase mode.
TEST_F(IpcFuncTest, TestEngine2ExecutorBroadcastFunc) {
  CommonIpcFuncTest(IpcDirect::IPC_ENGINE_TO_EXECUTOR, IpcTestMode::IPC_TEST_BROADCAST);
}
