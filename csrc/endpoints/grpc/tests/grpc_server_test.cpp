/* Copyright 2026 Tencent Inc.  All rights reserved.

GrpcServer (ksana.engine.KsanaEngine) against a fake EnginePort.
==============================================================================*/
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>

#include <atomic>
#include <functional>
#include <future>
#include <map>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "endpoints/grpc/grpc_server.h"
#include "ksana_engine.grpc.pb.h"  // NOLINT(build/include_subdir): protoc output

namespace ksana_llm::grpc_endpoint {
namespace {

namespace pb = ::ksana::engine;

// Emits `tokens` one per Poll, then finishes; Abort() releases immediately.
class FakeStream final : public EngineStream {
 public:
  FakeStream(std::vector<uint32_t> tokens, uint32_t prompt, std::function<void()> notify,
             std::shared_future<void> finish_gate)
      : tokens_(std::move(tokens)), prompt_(prompt), notify_(std::move(notify)) {
    worker_ = std::thread([this, finish_gate = std::move(finish_gate)] {
      for (size_t i = 0; i < tokens_.size(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (aborted_) break;
          produced_ = i + 1;
        }
        notify_();
      }
      if (finish_gate.valid()) finish_gate.wait();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        done_ = true;
      }
      notify_();
    });
  }
  ~FakeStream() override {
    // After the server stopped, the last notify pumps inline on the worker
    // thread and may drop the final reference there; the worker is done then.
    if (!worker_.joinable()) return;
    if (worker_.get_id() == std::this_thread::get_id()) {
      worker_.detach();
    } else {
      worker_.join();
    }
  }

  void Poll(StreamPoll* poll) override {
    std::lock_guard<std::mutex> lock(mutex_);
    poll->prompt_tokens = prompt_;
    if (produced_ > emitted_) {
      ChoiceDelta delta;
      delta.index = 0;
      delta.token_offset = emitted_;
      delta.token_ids.assign(tokens_.begin() + emitted_, tokens_.begin() + produced_);
      poll->deltas.push_back(std::move(delta));
      emitted_ = produced_;
    }
    if (done_) {
      poll->released = true;
      if (!aborted_) {
        poll->finished = true;
        poll->finish_reasons = {"length"};
        poll->output_tokens = {static_cast<uint32_t>(emitted_)};
        poll->cached_tokens = 7;
      }
    }
  }
  void Abort() override {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
  }

 private:
  std::vector<uint32_t> tokens_;
  uint32_t prompt_;
  std::function<void()> notify_;
  std::mutex mutex_;
  size_t produced_ = 0;
  size_t emitted_ = 0;
  bool done_ = false;
  bool aborted_ = false;
  std::thread worker_;
};

class FakePort final : public EnginePort {
 public:
  uint64_t InstanceEpoch() const override { return 42; }
  std::string DescriptorJson() const override { return "{\"model_id\":\"fake\"}"; }
  std::string ServingState() const override { return draining_.load() ? "draining" : "ready"; }
  bool SetRequestPlane(const std::string& json, std::string* error) override {
    if (reject_plane_) {
      *error = "rejected";
      return false;
    }
    plane_ = json;
    return true;
  }
  void SetServingState(const std::string& state) override { draining_.store(state == "draining"); }
  bool Submit(GenerateSubmission&& submission, std::function<void()> notify, std::unique_ptr<EngineStream>* stream,
              EngineFailureInfo* failure) override {
    last_ = submission;
    if (submission.input_ids.size() == 1 && submission.input_ids[0] == 999) {
      failure->kind = FailureKind::kResourceExhausted;
      failure->message = "full";
      return false;
    }
    const uint32_t max = submission.sampling.max_tokens.value_or(4);
    std::vector<uint32_t> tokens;
    for (uint32_t i = 0; i < max; ++i) tokens.push_back(100 + i);
    *stream = std::make_unique<FakeStream>(tokens, submission.input_ids.size(), std::move(notify), finish_gate_);
    return true;
  }
  std::shared_future<void> finish_gate_;
  GenerateSubmission last_;
  bool reject_plane_ = false;
  std::string plane_;
  std::atomic<bool> draining_{false};
};

class GrpcServerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    port_ = std::make_shared<FakePort>();
    GrpcServerOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    server_ = std::make_unique<GrpcServer>(options, port_);
    std::string error;
    ASSERT_TRUE(server_->Start(&error)) << error;
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(server_->port()),
                                       grpc::InsecureChannelCredentials());
    stub_ = pb::KsanaEngine::NewStub(channel);
  }
  void TearDown() override { server_->Stop(); }

  std::shared_ptr<FakePort> port_;
  std::unique_ptr<GrpcServer> server_;
  std::unique_ptr<pb::KsanaEngine::Stub> stub_;
};

TEST_F(GrpcServerTest, StreamsChunksThenComplete) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("a1");
  request.set_stream(true);
  for (uint32_t id : {1u, 2u, 3u}) request.mutable_tokenized()->add_input_ids(id);
  request.mutable_sampling_params()->set_max_tokens(5);
  request.mutable_sampling_params()->set_top_k(1);
  auto reader = stub_->Generate(&context, request);
  std::vector<uint32_t> tokens;
  pb::GenerateResponse response;
  bool complete = false;
  while (reader->Read(&response)) {
    if (response.has_chunk()) {
      EXPECT_EQ(response.chunk().token_offset(), tokens.size());
      for (uint32_t t : response.chunk().token_ids()) tokens.push_back(t);
    } else {
      complete = true;
      EXPECT_EQ(response.complete().finish_reason(), "length");
      EXPECT_EQ(response.complete().completion_tokens(), 5u);
      EXPECT_EQ(response.complete().prompt_tokens(), 3u);
      EXPECT_EQ(response.complete().cached_tokens(), 7u);
    }
  }
  EXPECT_TRUE(reader->Finish().ok());
  EXPECT_TRUE(complete);
  EXPECT_EQ(tokens, (std::vector<uint32_t>{100, 101, 102, 103, 104}));
  EXPECT_EQ(port_->last_.request_id, "a1");
  EXPECT_EQ(port_->last_.sampling.top_k, 1u);
  const auto epoch = context.GetServerInitialMetadata().find("x-ksana-instance-epoch");
  ASSERT_NE(epoch, context.GetServerInitialMetadata().end());
  EXPECT_EQ(std::string(epoch->second.data(), epoch->second.size()), "42");
}

TEST_F(GrpcServerTest, NonStreamingReturnsOutputIds) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("a2");
  request.set_stream(false);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(3);
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  int completes = 0;
  while (reader->Read(&response)) {
    ASSERT_TRUE(response.has_complete());
    ++completes;
    EXPECT_EQ(response.complete().output_ids_size(), 3);
  }
  EXPECT_TRUE(reader->Finish().ok());
  EXPECT_EQ(completes, 1);
}

TEST_F(GrpcServerTest, EngineAdmissionFailureMapsToResourceExhausted) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("a3");
  request.mutable_tokenized()->add_input_ids(999);
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  while (reader->Read(&response)) {
  }
  EXPECT_EQ(reader->Finish().error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED);

  grpc::ClientContext retry_context;
  request.mutable_tokenized()->set_input_ids(0, 1);
  auto retry = stub_->Generate(&retry_context, request);
  EXPECT_TRUE(retry->Read(&response));
  EXPECT_TRUE(retry->Finish().ok());
}

TEST_F(GrpcServerTest, DuplicateIdIsRejectedWhileOriginalStreamRemainsActive) {
  std::promise<void> finish;
  port_->finish_gate_ = finish.get_future().share();
  pb::GenerateRequest request;
  request.set_request_id("same-id");
  request.set_stream(true);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(1);
  grpc::ClientContext original_context;
  auto original = stub_->Generate(&original_context, request);
  pb::GenerateResponse response;
  ASSERT_TRUE(original->Read(&response));

  grpc::ClientContext duplicate_context;
  duplicate_context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(2));
  auto duplicate = stub_->Generate(&duplicate_context, request);
  EXPECT_FALSE(duplicate->Read(&response));
  EXPECT_EQ(duplicate->Finish().error_code(), grpc::StatusCode::ALREADY_EXISTS);
  EXPECT_EQ(server_->Counters().accepted, 1u);

  finish.set_value();
  EXPECT_TRUE(original->Read(&response));
  EXPECT_TRUE(response.has_complete());
  EXPECT_TRUE(original->Finish().ok());
}

TEST_F(GrpcServerTest, EmptyInputIsInvalid) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("a4");
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  while (reader->Read(&response)) {
  }
  EXPECT_EQ(reader->Finish().error_code(), grpc::StatusCode::INVALID_ARGUMENT);
}

TEST_F(GrpcServerTest, ClientCancelAbortsEngine) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("a5");
  request.set_stream(true);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(200);
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  ASSERT_TRUE(reader->Read(&response));
  context.TryCancel();
  while (reader->Read(&response)) {
  }
  EXPECT_EQ(reader->Finish().error_code(), grpc::StatusCode::CANCELLED);
}

TEST_F(GrpcServerTest, ServerInfoAndHealth) {
  {
    grpc::ClientContext context;
    pb::GetServerInfoResponse info;
    ASSERT_TRUE(stub_->GetServerInfo(&context, pb::GetServerInfoRequest(), &info).ok());
    EXPECT_EQ(info.instance_epoch(), 42u);
    EXPECT_EQ(info.descriptor_json(), "{\"model_id\":\"fake\"}");
    EXPECT_EQ(info.serving_state(), "ready");
  }
  {
    grpc::ClientContext context;
    pb::HealthCheckResponse health;
    ASSERT_TRUE(stub_->HealthCheck(&context, pb::HealthCheckRequest(), &health).ok());
    EXPECT_TRUE(health.healthy());
  }
  EXPECT_NE(port_->plane_.find("\"grpc_port\":" + std::to_string(server_->port())), std::string::npos);
}

TEST_F(GrpcServerTest, AbortRpcCancelsLiveRequest) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("a6");
  request.set_stream(true);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(500);
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  ASSERT_TRUE(reader->Read(&response));

  grpc::ClientContext abort_context;
  pb::AbortRequest abort;
  abort.add_request_ids("a6");
  abort.add_request_ids("unknown");
  pb::AbortResponse aborted;
  ASSERT_TRUE(stub_->Abort(&abort_context, abort, &aborted).ok());
  ASSERT_EQ(aborted.aborted_size(), 1);
  EXPECT_EQ(aborted.aborted(0), "a6");
  while (reader->Read(&response)) {
  }
  EXPECT_EQ(reader->Finish().error_code(), grpc::StatusCode::CANCELLED);
}

TEST(GrpcServerStandaloneTest, MaxOpenRequestsRejectsWithResourceExhausted) {
  auto port = std::make_shared<FakePort>();
  GrpcServerOptions options;
  options.host = "127.0.0.1";
  options.max_open_requests = 1;
  GrpcServer server(options, port);
  std::string error;
  ASSERT_TRUE(server.Start(&error)) << error;
  auto stub = pb::KsanaEngine::NewStub(
      grpc::CreateChannel("127.0.0.1:" + std::to_string(server.port()), grpc::InsecureChannelCredentials()));

  grpc::ClientContext first_context;
  pb::GenerateRequest first;
  first.set_request_id("open-1");
  first.set_stream(true);
  first.mutable_tokenized()->add_input_ids(1);
  first.mutable_sampling_params()->set_max_tokens(500);
  auto first_reader = stub->Generate(&first_context, first);
  pb::GenerateResponse response;
  ASSERT_TRUE(first_reader->Read(&response));

  grpc::ClientContext second_context;
  pb::GenerateRequest second = first;
  second.set_request_id("open-2");
  auto second_reader = stub->Generate(&second_context, second);
  while (second_reader->Read(&response)) {
  }
  EXPECT_EQ(second_reader->Finish().error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(server.Counters().rejected, 1u);

  first_context.TryCancel();
  while (first_reader->Read(&response)) {
  }
  first_reader->Finish();
  server.Stop();
}

TEST(GrpcServerStandaloneTest, RejectedRequestPlaneFailsStart) {
  auto port = std::make_shared<FakePort>();
  port->reject_plane_ = true;
  GrpcServerOptions options;
  options.host = "127.0.0.1";
  GrpcServer server(options, port);
  std::string error;
  EXPECT_FALSE(server.Start(&error));
  EXPECT_NE(error.find("rejected"), std::string::npos);
}

TEST(GrpcServerStandaloneTest, RejectsOutputThatExceedsTheResponseBudget) {
  auto port = std::make_shared<FakePort>();
  GrpcServerOptions options;
  options.max_message_bytes = 1024;
  GrpcServer server(options, port);
  std::string error;
  ASSERT_TRUE(server.Start(&error)) << error;
  auto stub = pb::KsanaEngine::NewStub(
      grpc::CreateChannel("127.0.0.1:" + std::to_string(server.port()), grpc::InsecureChannelCredentials()));

  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
  pb::GenerateRequest request;
  request.set_request_id("response-too-large");
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(600);
  auto reader = stub->Generate(&context, request);
  pb::GenerateResponse response;
  EXPECT_FALSE(reader->Read(&response));
  const auto status = reader->Finish();
  EXPECT_EQ(status.error_code(), grpc::StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(status.error_message(), "response buffer limit reached");
  EXPECT_EQ(server.Counters().failed, 1u);
}

// Engine callbacks may fire after the server stopped and was destroyed (a late
// abort completion); they must not touch freed server state.
TEST(GrpcServerStandaloneTest, EngineCallbackAfterServerDestroyedIsSafe) {
  auto port = std::make_shared<FakePort>();
  GrpcServerOptions options;
  options.host = "127.0.0.1";
  options.shutdown_grace_ms = 0;
  auto server = std::make_unique<GrpcServer>(options, port);
  std::string error;
  ASSERT_TRUE(server->Start(&error)) << error;
  auto stub = pb::KsanaEngine::NewStub(
      grpc::CreateChannel("127.0.0.1:" + std::to_string(server->port()), grpc::InsecureChannelCredentials()));
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("late");
  request.set_stream(true);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(500);
  auto reader = stub->Generate(&context, request);
  pb::GenerateResponse response;
  ASSERT_TRUE(reader->Read(&response));
  server->Stop();
  server.reset();
  while (reader->Read(&response)) {
  }
  reader->Finish();
  // The fake engine keeps notifying until its abort completes.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

TEST_F(GrpcServerTest, SamplingConstraintsAndLogprobsReachTheEngine) {
  struct Case {
    pb::SamplingParams::ConstraintCase expected;
    std::function<void(pb::SamplingParams*)> set;
  };
  const std::vector<Case> cases = {
      {pb::SamplingParams::kJsonSchema, [](pb::SamplingParams* s) { s->set_json_schema("{\"type\":\"object\"}"); }},
      {pb::SamplingParams::kRegex, [](pb::SamplingParams* s) { s->set_regex("[0-9]+"); }},
      {pb::SamplingParams::kGrammar, [](pb::SamplingParams* s) { s->set_grammar("root ::= x"); }},
      {pb::SamplingParams::kStructuralTag, [](pb::SamplingParams* s) { s->set_structural_tag("{\"a\":1}"); }},
      {pb::SamplingParams::CONSTRAINT_NOT_SET, [](pb::SamplingParams*) {}},
  };
  for (const auto& item : cases) {
    grpc::ClientContext context;
    pb::GenerateRequest request;
    request.set_request_id("constraint");
    request.set_stream(false);
    request.mutable_tokenized()->add_input_ids(1);
    auto* sampling = request.mutable_sampling_params();
    sampling->set_max_tokens(2);
    sampling->set_logprobs(2);
    sampling->set_top_p(0.8f);
    sampling->set_repetition_penalty(1.2f);
    sampling->set_ignore_eos(true);
    sampling->add_stop("\n");
    sampling->add_stop_token_ids(9);
    sampling->set_grammar_from_first_token(true);
    item.set(sampling);
    auto reader = stub_->Generate(&context, request);
    pb::GenerateResponse response;
    while (reader->Read(&response)) {
    }
    ASSERT_TRUE(reader->Finish().ok());
    EXPECT_EQ(port_->last_.sampling.json_schema.empty() && port_->last_.sampling.regex.empty() &&
                  port_->last_.sampling.grammar.empty() && port_->last_.sampling.structural_tag.empty(),
              item.expected == pb::SamplingParams::CONSTRAINT_NOT_SET);
    EXPECT_FLOAT_EQ(port_->last_.sampling.top_p, 0.8f);
    EXPECT_FLOAT_EQ(port_->last_.sampling.repetition_penalty, 1.2f);
    EXPECT_TRUE(port_->last_.sampling.ignore_eos);
    EXPECT_EQ(port_->last_.sampling.stop, (std::vector<std::string>{"\n"}));
    EXPECT_EQ(port_->last_.sampling.stop_token_ids, (std::vector<uint32_t>{9}));
    EXPECT_TRUE(port_->last_.sampling.grammar_from_first_token);
    ASSERT_TRUE(port_->last_.sampling.logprobs.has_value());
    EXPECT_EQ(*port_->last_.sampling.logprobs, 2);
  }
}

TEST_F(GrpcServerTest, ClientMetadataIsForwardedAsRequestContext) {
  grpc::ClientContext context;
  context.AddMetadata("x-request-check-id", "pair-1");
  context.AddMetadata("traceparent", "00-abc");
  context.AddMetadata("ignored", "value");
  pb::GenerateRequest request;
  request.set_request_id("ctx");
  request.set_stream(false);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_sampling_params()->set_max_tokens(1);
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  while (reader->Read(&response)) {
  }
  ASSERT_TRUE(reader->Finish().ok());
  std::map<std::string, std::string> ctx(port_->last_.context.begin(), port_->last_.context.end());
  EXPECT_EQ(ctx["x-request-check-id"], "pair-1");
  EXPECT_EQ(ctx["traceparent"], "00-abc");
  EXPECT_EQ(ctx.find("ignored"), ctx.end());
}

TEST_F(GrpcServerTest, ChunksCarryOffsetsAndCompletionTokens) {
  grpc::ClientContext context;
  pb::GenerateRequest request;
  request.set_request_id("offsets");
  request.set_stream(true);
  request.mutable_tokenized()->add_input_ids(1);
  request.mutable_tokenized()->add_input_ids(2);
  request.mutable_sampling_params()->set_max_tokens(6);
  auto reader = stub_->Generate(&context, request);
  pb::GenerateResponse response;
  uint32_t expected_offset = 0;
  uint32_t last_completion = 0;
  int chunks = 0;
  while (reader->Read(&response)) {
    if (!response.has_chunk()) continue;
    ++chunks;
    EXPECT_EQ(response.chunk().token_offset(), expected_offset);
    EXPECT_EQ(response.chunk().prompt_tokens(), 2u);
    EXPECT_EQ(response.chunk().completion_tokens(),
              last_completion + static_cast<uint32_t>(response.chunk().token_ids_size()));
    expected_offset += static_cast<uint32_t>(response.chunk().token_ids_size());
    last_completion = response.chunk().completion_tokens();
  }
  ASSERT_TRUE(reader->Finish().ok());
  EXPECT_GE(chunks, 1);
  EXPECT_EQ(last_completion, 6u);
}

class ShutdownGraceTest : public ::testing::TestWithParam<bool> {};

TEST_P(ShutdownGraceTest, RejectsNewRequestsWhileDrainingAnActiveStream) {
  const bool finish_during_grace = GetParam();
  std::promise<void> finish;
  auto port = std::make_shared<FakePort>();
  port->finish_gate_ = finish.get_future().share();
  GrpcServerOptions options;
  options.host = "127.0.0.1";
  options.shutdown_grace_ms = finish_during_grace ? 3000 : 600;
  auto server = std::make_unique<GrpcServer>(options, port);
  std::string error;
  ASSERT_TRUE(server->Start(&error)) << error;
  auto stub = pb::KsanaEngine::NewStub(
      grpc::CreateChannel("127.0.0.1:" + std::to_string(server->port()), grpc::InsecureChannelCredentials()));
  grpc::ClientContext active_context;
  active_context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
  pb::GenerateRequest active;
  active.set_request_id("active-at-shutdown");
  active.set_stream(true);
  active.mutable_tokenized()->add_input_ids(1);
  active.mutable_sampling_params()->set_max_tokens(1);
  auto active_reader = stub->Generate(&active_context, active);
  pb::GenerateResponse active_response;
  ASSERT_TRUE(active_reader->Read(&active_response));

  auto stopping = std::async(std::launch::async, [&] {
    const auto start = std::chrono::steady_clock::now();
    server->Stop();
    return std::chrono::steady_clock::now() - start;
  });
  // Stop() flips the state before waiting for in-flight requests.
  for (int i = 0; i < 100 && port->ServingState() != "draining"; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(port->ServingState(), "draining");
  {
    grpc::ClientContext context;
    pb::HealthCheckResponse health;
    EXPECT_TRUE(stub->HealthCheck(&context, pb::HealthCheckRequest(), &health).ok());
    EXPECT_FALSE(health.healthy());
  }
  {
    grpc::ClientContext context;
    pb::GetServerInfoResponse info;
    EXPECT_TRUE(stub->GetServerInfo(&context, pb::GetServerInfoRequest(), &info).ok());
    EXPECT_EQ(info.serving_state(), "draining");
  }
  {
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(2));
    pb::GenerateRequest request;
    request.set_request_id("after-stop");
    request.mutable_tokenized()->add_input_ids(1);
    auto reader = stub->Generate(&context, request);
    pb::GenerateResponse response;
    while (reader->Read(&response)) {
    }
    const auto status = reader->Finish();
    EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAVAILABLE);
    EXPECT_EQ(status.error_message(), "engine is draining");
  }
  if (finish_during_grace) finish.set_value();
  bool completed = false;
  while (active_reader->Read(&active_response)) {
    completed |= active_response.has_complete();
  }
  EXPECT_EQ(completed, finish_during_grace);
  const auto status = active_reader->Finish();
  if (!finish_during_grace) finish.set_value();
  const auto elapsed = stopping.get();
  const auto grace = std::chrono::milliseconds(options.shutdown_grace_ms);
  if (finish_during_grace) {
    EXPECT_TRUE(status.ok());
    EXPECT_LT(elapsed, grace);
  } else {
    EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAVAILABLE);
    EXPECT_EQ(status.error_message(), "engine is shutting down");
    EXPECT_GE(elapsed, grace);
    EXPECT_LT(elapsed, grace + std::chrono::seconds(2));
  }
  EXPECT_EQ(port->plane_, "null");
  EXPECT_EQ(server->port(), 0);
}

INSTANTIATE_TEST_SUITE_P(ActiveStream, ShutdownGraceTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "FinishesDuringGrace" : "CancelledAfterGrace";
                         });

}  // namespace
}  // namespace ksana_llm::grpc_endpoint
