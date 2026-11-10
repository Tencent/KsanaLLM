/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "ipc/functions/load_model.h"
#include "ipc/functions/load_weight.h"

namespace ksana_llm {
namespace {

template <class Response, class Callback>
void CheckFailureFeedback(const Response& response) {
  std::vector<char> wire(4096);
  size_t bytes = 0;
  ASSERT_TRUE(response.Serialize(wire.data(), &bytes).OK());
  ASSERT_GT(bytes, 0);
  Response decoded;
  ASSERT_TRUE(decoded.Deserialize(wire.data()).OK());
  EXPECT_EQ(decoded.result_status.GetCode(), response.result_status.GetCode());
  EXPECT_EQ(decoded.result_status.GetMessage(), response.result_status.GetMessage());
  Callback callback;
  callback.Reset(1);
  IpcContext context;
  ASSERT_TRUE(callback.Call(&decoded, &context).OK());
  callback.Wait();
  EXPECT_EQ(callback.load_status.GetCode(), response.result_status.GetCode());
  EXPECT_EQ(callback.load_status.GetMessage(), response.result_status.GetMessage());
}

TEST(LoadFailureTest, WeightFailureUsesExistingResponseAndNextInvocationCanSucceed) {
  LoadWeightCallable callable;
  LoadWeightRequest request;
  LoadWeightResponse response;
  IpcContext context;
  callable.SetWeightLoader([] { throw std::runtime_error("lower weight operation is unsupported"); });
  ASSERT_TRUE(callable.Call(&request, &response, &context).OK());
  ASSERT_EQ(response.result_status.GetCode(), RET_RUNTIME_FAILED);
  CheckFailureFeedback<LoadWeightResponse, LoadWeightCallback>(response);
  bool executed = false;
  callable.SetWeightLoader([&executed] { executed = true; });
  ASSERT_TRUE(callable.Call(&request, &response, &context).OK());
  EXPECT_TRUE(executed);
  EXPECT_TRUE(response.result_status.OK());
}

TEST(LoadFailureTest, UnknownWeightExceptionStillCompletesFeedback) {
  LoadWeightCallable callable;
  LoadWeightRequest request;
  LoadWeightResponse response;
  IpcContext context;
  callable.SetWeightLoader([] { throw 7; });
  ASSERT_TRUE(callable.Call(&request, &response, &context).OK());
  ASSERT_EQ(response.result_status.GetCode(), RET_RUNTIME_FAILED);
  CheckFailureFeedback<LoadWeightResponse, LoadWeightCallback>(response);
}

TEST(LoadFailureTest, ActualModelDispatchExceptionReturnsThroughExistingWireStatus) {
  auto env = std::make_shared<Environment>();
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 1, env);
  auto config = std::make_shared<BaseModelConfig>();
  config->type = "unsupported_load_failure_fixture";
  LoadModelCallable callable;
  callable.SetModelInstance(std::make_shared<ModelInstance>(RuntimeConfig{}, context, config));
  LoadModelRequest request;
  LoadModelResponse response;
  IpcContext ipc_context;
  ASSERT_TRUE(callable.Call(&request, &response, &ipc_context).OK());
  ASSERT_EQ(response.result_status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_NE(response.result_status.GetMessage().find(config->type), std::string::npos);
  CheckFailureFeedback<LoadModelResponse, LoadModelCallback>(response);
}

}  // namespace
}  // namespace ksana_llm
