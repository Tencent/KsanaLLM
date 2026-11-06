/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <memory>
#include <string>
#include <thread>

#include "endpoints/local/local_endpoint.h"
#include "endpoints/wrapper/trpc/trpc_endpoint.h"
#include "msgpack.hpp"
#include "tests/test.h"
#include "utils/channel.h"
#include "utils/request.h"
#include "utils/request_serial.h"

namespace ksana_llm {

class TrpcEndpointTest : public testing::Test {
 protected:
  void SetUp() override {
    local_endpoint_ = std::make_shared<LocalEndpoint>(endpoint_config_, request_queue_);
    fake_engine_thread_ = std::thread([this]() { RunFakeEngine(); });
  }

  void TearDown() override {
    request_queue_.Close();
    fake_engine_thread_.join();
  }

  // Stands in for the inference engine: takes each queued request as finished successfully and notifies its waiter.
  void RunFakeEngine() {
    std::pair<Status, std::shared_ptr<Request>> item;
    while (request_queue_.Read(&item, 1) == 1) {
      item.second->waiter->Notify();
    }
  }

  // The endpoint configuration.
  EndpointConfig endpoint_config_;

  // The channel between the local endpoint and the (fake) inference engine.
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue_;

  // The local endpoint under test, backed by the request queue above.
  std::shared_ptr<LocalEndpoint> local_endpoint_;

  // Runs RunFakeEngine().
  std::thread fake_engine_thread_;
};

TEST_F(TrpcEndpointTest, ForwardHandlerTest) {
  auto forward_handler = std::make_shared<ForwardHandler>(endpoint_config_, local_endpoint_);

  // Create the service context.
  trpc::STransportReqMsg req_msg;
  req_msg.basic_info = trpc::object_pool::MakeLwShared<trpc::BasicInfo>();
  req_msg.basic_info->addr.ip = "127.0.0.1";
  req_msg.basic_info->addr.port = 12345;
  trpc::ServerContextPtr ctx = trpc::MakeRefCounted<trpc::ServerContext>(req_msg);

  // Test case 1. Construct a normal forward request.
  trpc::http::HttpRequestPtr req = std::make_shared<trpc::http::HttpRequest>();
  req->SetMethodType(trpc::http::POST);
  req->SetUrl("/forward");
  req->SetVersion("1.1");
  req->SetHeader("Content-Type", "application/x-msgpack");
  msgpack::sbuffer sbuf;
  BatchRequestSerial batch_req;
  RequestSerial request;
  request.input_tokens = {1, 1, 1};
  request.request_target.push_back(TargetRequestSerial{"logits", std::vector<int>{}, std::vector<int>{},
                                                       std::vector<std::pair<int, int>>{{0, 1}}, "GATHER_TOKEN_ID"});
  batch_req.requests.push_back(std::move(request));
  msgpack::pack(sbuf, batch_req);
  std::string request_bytes(sbuf.data(), sbuf.size());
  req->SetContent(request_bytes);
  req->SetHeader("Content-Length", std::to_string(request_bytes.size()));

  // Post the request and get the response.
  trpc::http::HttpResponse rsp;
  forward_handler->Post(ctx, req, &rsp);

  // Verify the forward response.
  EXPECT_EQ(rsp.GetHeaderValues("Content-Type")[0], "application/x-msgpack");
  EXPECT_EQ(rsp.GetStatus(), trpc::http::HttpResponse::StatusCode::kOk);
  std::string response_bytes = rsp.GetContent();
  auto handle = msgpack::unpack(response_bytes.data(), response_bytes.size());
  auto object = handle.get();
  auto batch_rsp = object.as<BatchResponseSerial>();
  EXPECT_EQ(batch_rsp.responses.size(), 1ul);
  EXPECT_TRUE(batch_rsp.message.empty());
  EXPECT_EQ(batch_rsp.code, 0);

  // Test case 2. Construct a bad forward request. The interval [0, 2] overlaps the existing [0, 1], so the request is
  // rejected while being built, before it reaches the engine.
  batch_req.requests[0].request_target[0].slice_pos.push_back(std::make_pair(0, 2));
  sbuf.clear();
  msgpack::pack(sbuf, batch_req);
  request_bytes.assign(sbuf.data(), sbuf.size());
  req->SetContent(request_bytes);
  req->SetHeader("Content-Length", std::to_string(request_bytes.size()));

  // Post the request and get the response.
  forward_handler->Post(ctx, req, &rsp);

  // Verify the forward response.
  EXPECT_EQ(rsp.GetHeaderValues("Content-Type")[0], "application/x-msgpack");
  EXPECT_EQ(rsp.GetStatus(), trpc::http::HttpResponse::StatusCode::kInternalServerError);
  response_bytes = rsp.GetContent();
  handle = msgpack::unpack(response_bytes.data(), response_bytes.size());
  object = handle.get();
  batch_rsp = object.as<BatchResponseSerial>();
  EXPECT_EQ(batch_rsp.responses.size(), 0ul);
  EXPECT_NE(batch_rsp.message.find("overlaps with the previous interval"), std::string::npos);
  EXPECT_EQ(batch_rsp.code, static_cast<int>(RET_INVALID_ARGUMENT));
}

}  // namespace ksana_llm
