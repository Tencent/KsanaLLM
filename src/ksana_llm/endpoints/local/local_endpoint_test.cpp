/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <filesystem>

#include "msgpack.hpp"
#include "tests/test.h"

#include "ksana_llm/endpoints/endpoint_factory.h"
#include "ksana_llm/endpoints/local/local_endpoint.h"
#include "ksana_llm/service/inference_engine.h"
#include "ksana_llm/utils/request_serial.h"

namespace ksana_llm {

class LocalEndpointTest : public testing::Test {
 protected:
  void SetUp() override {
#ifndef ENABLE_CUDA
    return;
#endif
    // Parse the yaml config file.
    const auto& env = Singleton<Environment>::GetInstance();
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();
    env->ParseConfig(config_path);

#ifdef ENABLE_TOPS
    return;
#endif
    // Init and start inference engine.
    inference_engine_ = std::make_shared<InferenceEngine>(request_queue_);

    inference_engine_->Start();

    // Init local endpoint.
    EndpointConfig endpoint_config;
    local_endpoint_ = EndpointFactory::CreateLocalEndpoint(endpoint_config, request_queue_);
  }

  void TearDown() override {
#ifndef ENABLE_CUDA
    return;
#endif
#ifdef ENABLE_TOPS
    return;
#endif
    // Stop inference engine.
    inference_engine_->Stop();
  }

 private:
  // The inference engine.
  std::shared_ptr<InferenceEngine> inference_engine_;

  // The local endpoint of this service.
  std::shared_ptr<LocalEndpoint> local_endpoint_;

  // The channel between endpoint and inference engine.
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue_;
};

TEST_F(LocalEndpointTest, HandleForwardTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP_("Ascend or Zixiao not support this test temporary.");
#endif
  pybind11::gil_scoped_release release;
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  msgpack::sbuffer sbuf;
  BatchRequestSerial batch_req;
  RequestSerial request;
  request.input_tokens = {1, 1, 1};
  request.request_target.push_back(
      TargetRequestSerial{"logits", std::vector<int>{}, std::vector<std::pair<int, int>>{{0, 1}}, "GATHER_TOKEN_ID"});
  batch_req.requests.push_back(std::move(request));
  msgpack::pack(sbuf, batch_req);
  std::string request_bytes(sbuf.data(), sbuf.size());
  std::string response_bytes;
  EXPECT_TRUE(local_endpoint_->HandleForward(request_bytes, req_ctx, response_bytes).OK());

  // Construct a bad request with wrong slice position.
  batch_req.requests[0].request_target[0].slice_pos[0] = std::make_pair<int, int>(0, 10);
  sbuf.clear();
  msgpack::pack(sbuf, batch_req);
  request_bytes.assign(sbuf.data(), sbuf.size());
  EXPECT_NE(local_endpoint_->HandleForward(request_bytes, req_ctx, response_bytes)
                .GetMessage()
                .find("The end position of interval [0, 10] exceeds the total number of input tokens (3)."),
            std::string::npos);

  // Construct a very long request that should be rejected immediately.
  batch_req.requests[0].input_tokens = std::vector<int>(1000000, 1);
  sbuf.clear();
  msgpack::pack(sbuf, batch_req);
  request_bytes.assign(sbuf.data(), sbuf.size());
  EXPECT_NE(local_endpoint_->HandleForward(request_bytes, req_ctx, response_bytes)
                .GetMessage()
                .find("input length or logits_custom_length exceeds the limit."),
            std::string::npos);
}

}  // namespace ksana_llm
