/* Copyright 2026 Tencent Inc.  All rights reserved.

KsanaEnginePort (ksana_engine_port.cpp): the gRPC request plane's adapter onto
LocalEndpoint / Request. Plain KsanaLLM types only, so this test needs no gRPC
and builds without WITH_GRPC_ENDPOINT.
==============================================================================*/
#include "endpoints/grpc/ksana_engine_port.h"

#include <cmath>
#include <thread>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "endpoints/local/local_endpoint.h"
#include "endpoints/streaming/streaming_iterator.h"
#include "endpoints/rpc/rpc_endpoint_host.h"
#include "gtest/gtest.h"
#include "utils/channel.h"
#include "utils/request.h"
#include "utils/request_check.h"
#include "utils/status.h"

namespace ksana_llm::grpc_endpoint {
namespace {

using RequestChannel = Channel<std::pair<Status, std::shared_ptr<Request>>>;

class FakeHost final : public RpcEndpointHost {
 public:
  uint64_t InstanceEpoch() const override { return 9; }
  std::string DescriptorJson() const override { return "{\"model_id\":\"fake\"}"; }
  Status SetRequestPlane(const std::string& json) override {
    if (json == "bad") return Status(RET_INVALID_ARGUMENT, "rejected plane");
    plane = json;
    return Status();
  }
  std::string ServingState() const override { return state; }
  void SetServingState(const std::string& value) override { state = value; }

  std::string plane;
  std::string state = "ready";
};

// ---------------------------------------------------------------------------
// MapSamplingParams
// ---------------------------------------------------------------------------

TEST(MapSamplingParamsTest, DefaultsMatchThePythonEndpoint) {
  SamplingConfig out;
  MapSamplingParams(SamplingParams(), &out);
  // top_k unset -> 1 -> greedy: top_p / temperature are normalized to 1.
  EXPECT_EQ(out.topk, 1);
  EXPECT_FLOAT_EQ(out.topp, 1.0f);
  EXPECT_FLOAT_EQ(out.temperature, 1.0f);
  EXPECT_FLOAT_EQ(out.repetition_penalty, 1.0f);
  EXPECT_FLOAT_EQ(out.length_penalty, 1.0f);
  EXPECT_EQ(out.num_beams, 1);
  EXPECT_EQ(out.num_return_sequences, 1);
  EXPECT_EQ(out.max_new_tokens, -1);
  EXPECT_EQ(out.logprobs_num, 0);
  EXPECT_EQ(out.ptp_token_num, -1);
  EXPECT_FALSE(out.enable_structured_output);
  EXPECT_TRUE(out.enable_thinking);
}

TEST(MapSamplingParamsTest, CopiesSamplingAndConstraintFields) {
  SamplingParams in;
  in.top_k = 20;
  in.top_p = 0.9f;
  in.temperature = 0.5f;
  in.repetition_penalty = 1.1f;
  in.max_tokens = 100;
  in.logprobs = 3;
  in.stop = {"</s>"};
  in.stop_token_ids = {2, 3};
  in.ignore_eos = true;
  in.json_schema = "{\"type\":\"object\"}";
  in.grammar_from_first_token = true;
  SamplingConfig out;
  MapSamplingParams(in, &out);
  EXPECT_EQ(out.topk, 20);
  EXPECT_FLOAT_EQ(out.topp, 0.9f);
  EXPECT_FLOAT_EQ(out.temperature, 0.5f);
  EXPECT_FLOAT_EQ(out.repetition_penalty, 1.1f);
  EXPECT_EQ(out.max_new_tokens, 100);
  EXPECT_EQ(out.logprobs_num, 3);
  EXPECT_EQ(out.stop_strings, (std::vector<std::string>{"</s>"}));
  EXPECT_EQ(out.stop_token_ids, (std::vector<int>{2, 3}));
  EXPECT_TRUE(out.ignore_eos);
  EXPECT_EQ(out.json_schema, "{\"type\":\"object\"}");
  EXPECT_TRUE(out.enable_structured_output);
  EXPECT_FALSE(out.enable_thinking);
}

TEST(MapSamplingParamsTest, TemperatureDefaultsAndGreedyFolding) {
  SamplingParams sampled;
  sampled.top_k = 20;
  SamplingConfig out;
  MapSamplingParams(sampled, &out);
  EXPECT_FLOAT_EQ(out.temperature, 0.7f);  // request_converter default_temperature
  EXPECT_EQ(out.topk, 20);

  SamplingParams greedy = sampled;
  greedy.temperature = 0.0f;
  greedy.top_p = 0.5f;
  MapSamplingParams(greedy, &out);
  EXPECT_EQ(out.topk, 1);
  EXPECT_FLOAT_EQ(out.topp, 1.0f);
  EXPECT_FLOAT_EQ(out.temperature, 1.0f);
}

TEST(MapSamplingParamsTest, TemperatureWithoutTopKUsesTheDefaultGreedyMode) {
  SamplingParams in;
  in.temperature = 0.8f;
  SamplingConfig out;
  MapSamplingParams(in, &out);
  EXPECT_EQ(out.topk, 1);
  EXPECT_FLOAT_EQ(out.topp, 1.0f);
  EXPECT_FLOAT_EQ(out.temperature, 1.0f);
}

TEST(MapSamplingParamsTest, ClampsOutOfRangeIntegers) {
  SamplingParams in;
  in.top_k = std::numeric_limits<uint32_t>::max();
  in.max_tokens = std::numeric_limits<uint32_t>::max();
  in.logprobs = -4;
  in.regex = "a+";
  SamplingConfig out;
  MapSamplingParams(in, &out);
  EXPECT_EQ(out.topk, std::numeric_limits<int>::max());
  EXPECT_EQ(out.max_new_tokens, std::numeric_limits<int>::max());
  EXPECT_EQ(out.logprobs_num, 0);
  EXPECT_EQ(out.regex, "a+");
  EXPECT_TRUE(out.enable_structured_output);
}

TEST(NextGrpcRequestIdTest, UsesTheReservedBitAndChoiceBits) {
  const int64_t first = NextGrpcRequestId();
  const int64_t second = NextGrpcRequestId();
  for (const int64_t id : {first, second}) {
    EXPECT_GT(id, 0);
    EXPECT_NE(id & (int64_t{1} << kGrpcRequestIdBit), 0);
    EXPECT_EQ(id & ((int64_t{1} << IdGenerator::kSubIdBits) - 1), 0);
  }
  EXPECT_GT(second, first);
}

// ---------------------------------------------------------------------------
// KsanaEnginePort
// ---------------------------------------------------------------------------

class KsanaEnginePortTest : public ::testing::Test {
 protected:
  void SetUp() override {
    local_ = std::make_shared<LocalEndpoint>(EndpointConfig(), channel_);
    port_ = MakeKsanaEnginePort(local_);
  }

  static GenerateSubmission Submission(std::vector<uint32_t> ids = {1, 2, 3}) {
    GenerateSubmission submission;
    submission.request_id = "attempt-1";
    submission.input_ids = std::move(ids);
    submission.sampling.top_k = 4;
    submission.sampling.temperature = 0.8f;
    submission.sampling.max_tokens = 8;
    submission.context = {{"traceparent", "00-abc"}, {kRequestCheckIdKey, "check-1"}};
    return submission;
  }

  // Submits and returns the Request the engine would receive.
  std::shared_ptr<Request> SubmitOk(GenerateSubmission submission, std::unique_ptr<EngineStream>* stream) {
    EngineFailureInfo failure;
    const bool ok = port_->Submit(std::move(submission), [this]() { ++notified_; }, stream, &failure);
    EXPECT_TRUE(ok) << failure.message;
    std::pair<Status, std::shared_ptr<Request>> item;
    EXPECT_TRUE(channel_.Read(&item));
    return item.second;
  }

  EngineFailureInfo SubmitFail(GenerateSubmission submission) {
    EngineFailureInfo failure;
    std::unique_ptr<EngineStream> stream;
    EXPECT_FALSE(port_->Submit(std::move(submission), []() {}, &stream, &failure));
    EXPECT_EQ(stream, nullptr);
    return failure;
  }

  // Appends generated tokens (after the prompt) to choice 0.
  static void Produce(const std::shared_ptr<Request>& request, const std::vector<int>& tokens,
                      std::vector<std::vector<std::pair<int, float>>> rows = {}) {
    std::lock_guard<std::mutex> lock(request->output_mutex);
    auto& output = std::get<0>(request->output_group[0]);
    output.insert(output.end(), tokens.begin(), tokens.end());
    auto& logprobs = std::get<1>(request->output_group[0]);
    logprobs.insert(logprobs.end(), rows.begin(), rows.end());
  }

  static void Finish(const std::shared_ptr<Request>& request, const std::string& reason, Status status = Status()) {
    std::lock_guard<std::mutex> lock(request->output_mutex);
    request->finish_reasons[0] = reason;
    request->finish_status = status;
    request->finisheds[0] = true;
  }

  RequestChannel channel_;
  std::shared_ptr<LocalEndpoint> local_;
  std::shared_ptr<EnginePort> port_;
  int notified_ = 0;
};

TEST_F(KsanaEnginePortTest, HostServicesFallBackWithoutHost) {
  EXPECT_EQ(port_->InstanceEpoch(), 0u);
  EXPECT_EQ(port_->DescriptorJson(), "{}");
  EXPECT_EQ(port_->ServingState(), "draining");
  std::string error;
  EXPECT_FALSE(port_->SetRequestPlane("{}", &error));
  EXPECT_EQ(error, "RPC endpoint host is not available");
  port_->SetServingState("draining");  // no-op
}

TEST_F(KsanaEnginePortTest, HostServicesDelegateToHost) {
  auto host = std::make_shared<FakeHost>();
  local_->SetRpcEndpointHost(host);
  EXPECT_EQ(local_->GetRpcEndpointHost(), host);
  EXPECT_EQ(port_->InstanceEpoch(), 9u);
  EXPECT_EQ(port_->DescriptorJson(), "{\"model_id\":\"fake\"}");
  std::string error;
  EXPECT_TRUE(port_->SetRequestPlane("{\"grpc_port\":1}", &error));
  EXPECT_EQ(host->plane, "{\"grpc_port\":1}");
  EXPECT_FALSE(port_->SetRequestPlane("bad", &error));
  EXPECT_EQ(error, "rejected plane");
  port_->SetServingState("draining");
  EXPECT_EQ(port_->ServingState(), "draining");
}

TEST_F(KsanaEnginePortTest, RejectsInvalidSubmissions) {
  EXPECT_EQ(SubmitFail(Submission({})).kind, FailureKind::kInvalidArgument);
  EXPECT_EQ(SubmitFail(Submission({1, 0x80000000u})).kind, FailureKind::kInvalidArgument);

  auto many = Submission();
  many.sampling.n = 2;
  EXPECT_EQ(SubmitFail(std::move(many)).kind, FailureKind::kInvalidArgument);

  auto wide_top_k = Submission();
  wide_top_k.sampling.top_k = 5000;
  EXPECT_EQ(SubmitFail(std::move(wide_top_k)).kind, FailureKind::kInvalidArgument);

  auto two_constraints = Submission();
  two_constraints.sampling.json_schema = "{}";
  two_constraints.sampling.regex = "a";
  EXPECT_EQ(SubmitFail(std::move(two_constraints)).kind, FailureKind::kInvalidArgument);
}

TEST_F(KsanaEnginePortTest, ClosedQueueIsUnavailable) {
  channel_.Close();
  const auto failure = SubmitFail(Submission());
  EXPECT_EQ(failure.kind, FailureKind::kUnavailable);
}

TEST_F(KsanaEnginePortTest, SubmitBuildsTheEngineRequest) {
  std::unique_ptr<EngineStream> stream;
  const auto request = SubmitOk(Submission(), &stream);
  ASSERT_NE(request, nullptr);
  ASSERT_NE(stream, nullptr);
  EXPECT_EQ(request->input_tokens, (std::vector<int>{1, 2, 3}));
  EXPECT_FALSE(request->return_cache_stat);
  EXPECT_EQ(request->sampling_config.topk, 4);
  EXPECT_FLOAT_EQ(request->sampling_config.temperature, 0.8f);
  EXPECT_EQ(request->sampling_config.max_new_tokens, 8);
  ASSERT_NE(request->req_ctx, nullptr);
  const auto& ctx = *request->req_ctx;
  EXPECT_EQ(ctx.at(kRequestSourceKey), "grpc");
  EXPECT_EQ(ctx.at("attempt-id"), "attempt-1");
  EXPECT_EQ(ctx.at("traceparent"), "00-abc");
  EXPECT_EQ(ctx.at(kRequestCheckIdKey), "check-1");
  EXPECT_FALSE(ctx.at("request-id").empty());
  ASSERT_NE(request->step_waiter, nullptr);
  ASSERT_NE(request->abort_waiter, nullptr);
}

TEST_F(KsanaEnginePortTest, StreamReportsDeltasThenCompletion) {
  auto submission = Submission();
  submission.sampling.logprobs = 2;
  std::unique_ptr<EngineStream> stream;
  const auto request = SubmitOk(std::move(submission), &stream);
  ASSERT_NE(request, nullptr);

  StreamPoll empty;
  stream->Poll(&empty);
  EXPECT_TRUE(empty.deltas.empty());
  EXPECT_FALSE(empty.finished);
  EXPECT_FALSE(empty.released);
  EXPECT_EQ(empty.prompt_tokens, 3u);

  const float nan = std::nanf("");
  Produce(request, {7, 8}, {{{7, -0.1f}, {9, -2.0f}}, {{8, -0.2f}, {-1, -1.0f}, {5, nan}}});
  request->step_waiter->Notify();
  EXPECT_EQ(notified_, 1);
  StreamPoll first;
  stream->Poll(&first);
  ASSERT_EQ(first.deltas.size(), 1u);
  EXPECT_EQ(first.deltas[0].token_offset, 0u);
  EXPECT_EQ(first.deltas[0].token_ids, (std::vector<uint32_t>{7, 8}));
  ASSERT_EQ(first.deltas[0].logprobs.size(), 2u);
  EXPECT_EQ(first.deltas[0].logprobs[0].token_ids, (std::vector<uint32_t>{7, 9}));
  // Negative ids and NaN values are dropped.
  EXPECT_EQ(first.deltas[0].logprobs[1].token_ids, (std::vector<uint32_t>{8}));

  Produce(request, {9});
  request->prefix_cache_hit_tokens = 2;
  Finish(request, "EOS");
  StreamPoll last;
  stream->Poll(&last);
  ASSERT_EQ(last.deltas.size(), 1u);
  EXPECT_EQ(last.deltas[0].token_offset, 2u);
  // No logprob row for the third token: an empty entry keeps positions aligned.
  ASSERT_EQ(last.deltas[0].logprobs.size(), 1u);
  EXPECT_TRUE(last.deltas[0].logprobs[0].token_ids.empty());
  EXPECT_TRUE(last.finished);
  EXPECT_TRUE(last.released);
  EXPECT_EQ(last.finish_reasons, (std::vector<std::string>{"eos"}));
  EXPECT_EQ(last.output_tokens, (std::vector<uint32_t>{3}));
  EXPECT_EQ(last.cached_tokens, 2u);
}

TEST_F(KsanaEnginePortTest, FinishReasonNames) {
  for (const auto& [raw, expected] : std::vector<std::pair<std::string, std::string>>{
           {"length", "length"}, {"Length", "length"}, {"stop", "stop"}, {"abort", "stop"}, {"", "stop"}}) {
    std::unique_ptr<EngineStream> stream;
    const auto request = SubmitOk(Submission(), &stream);
    Finish(request, raw);
    StreamPoll poll;
    stream->Poll(&poll);
    ASSERT_TRUE(poll.finished);
    EXPECT_EQ(poll.finish_reasons, (std::vector<std::string>{expected})) << raw;
  }
}

TEST_F(KsanaEnginePortTest, EngineFailuresMapToFailureKinds) {
  const std::vector<std::pair<RetCode, FailureKind>> cases = {
      {RET_INVALID_ARGUMENT, FailureKind::kInvalidArgument},
      {RET_INPUT_LENGTH_EXCEEDED, FailureKind::kInvalidArgument},
      {RET_EXCEED_CAPACITY, FailureKind::kResourceExhausted},
      {RET_OUT_OF_DEVICE_MEMORY, FailureKind::kResourceExhausted},
      {RET_SERVICE_TERMINATED, FailureKind::kUnavailable},
      {RET_REQUEST_TIMEOUT, FailureKind::kDeadlineExceeded},
      {RET_REQUEST_TERMINATED, FailureKind::kCancelled},
      {RET_RUNTIME_FAILED, FailureKind::kInternal},
  };
  for (const auto& [code, kind] : cases) {
    std::unique_ptr<EngineStream> stream;
    const auto request = SubmitOk(Submission(), &stream);
    Finish(request, "stop", Status(code, "boom"));
    StreamPoll poll;
    stream->Poll(&poll);
    ASSERT_TRUE(poll.failure.has_value()) << static_cast<int>(code);
    EXPECT_EQ(poll.failure->kind, kind) << static_cast<int>(code);
    EXPECT_NE(poll.failure->message.find("boom"), std::string::npos);
    EXPECT_TRUE(poll.released);
  }
}

TEST_F(KsanaEnginePortTest, CorruptOutputFailsTheStream) {
  std::unique_ptr<EngineStream> stream;
  auto request = SubmitOk(Submission(), &stream);
  Produce(request, {-5});
  StreamPoll negative;
  stream->Poll(&negative);
  ASSERT_TRUE(negative.failure.has_value());
  EXPECT_EQ(negative.failure->kind, FailureKind::kInternal);
  // A failed stream stays failed and reports nothing more.
  StreamPoll after;
  stream->Poll(&after);
  EXPECT_FALSE(after.failure.has_value());
  EXPECT_TRUE(after.deltas.empty());

  request = SubmitOk(Submission(), &stream);
  Produce(request, {7, 8});
  StreamPoll ok;
  stream->Poll(&ok);
  ASSERT_EQ(ok.deltas.size(), 1u);
  {
    std::lock_guard<std::mutex> lock(request->output_mutex);
    std::get<0>(request->output_group[0]).pop_back();
  }
  StreamPoll regressed;
  stream->Poll(&regressed);
  ASSERT_TRUE(regressed.failure.has_value());
  EXPECT_EQ(regressed.failure->kind, FailureKind::kInternal);
}

TEST_F(KsanaEnginePortTest, AbortCompletesThroughTheAbortWaiter) {
  std::unique_ptr<EngineStream> stream;
  const auto request = SubmitOk(Submission(), &stream);
  stream->Abort();
  EXPECT_TRUE(request->aborted.load());
  StreamPoll pending;
  stream->Poll(&pending);
  EXPECT_FALSE(pending.released);

  request->abort_waiter->Notify();  // the engine released the aborted request
  EXPECT_EQ(notified_, 1);
  StreamPoll released;
  stream->Poll(&released);
  EXPECT_TRUE(released.released);
  EXPECT_FALSE(released.finished);
  EXPECT_TRUE(released.finish_reasons.empty());
}

TEST(LocalEndpointSubmitStreamingTest, RejectsNullArguments) {
  RequestChannel channel;
  LocalEndpoint local(EndpointConfig(), channel);
  std::shared_ptr<Request> request;
  EXPECT_EQ(local.SubmitStreamingAsync(nullptr, nullptr, []() {}, []() {}, &request).GetCode(),
            RET_INVALID_ARGUMENT);
  EXPECT_EQ(local.SubmitStreamingAsync(std::make_shared<KsanaPythonInput>(), nullptr, []() {}, []() {}, nullptr)
                .GetCode(),
            RET_INVALID_ARGUMENT);
}

TEST(LocalEndpointSubmitStreamingTest, MarksStopStringRequests) {
  RequestChannel channel;
  LocalEndpoint local(EndpointConfig(), channel);
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {1};
  input->sampling_config.stop_strings = {"\n"};
  std::shared_ptr<Request> request;
  ASSERT_TRUE(local.SubmitStreamingAsync(input, nullptr, []() {}, []() {}, &request).OK());
  ASSERT_NE(request, nullptr);
  EXPECT_TRUE(request->has_stop_strings);
}

// Drives LocalEndpoint::Handle / HandleStreaming from a fake engine thread: the
// request that arrives on the channel is completed like a scheduler would.
class LocalEndpointHandleTest : public ::testing::Test {
 protected:
  void StartEngine() {
    engine_ = std::thread([this] {
      std::pair<Status, std::shared_ptr<Request>> item;
      while (channel_.Read(&item)) {
        const auto& request = item.second;
        {
          std::lock_guard<std::mutex> lock(request->output_mutex);
          std::get<0>(request->output_group[0]).push_back(5);
          request->finish_reasons[0] = "stop";
          request->finisheds.assign(request->finisheds.size(), true);
        }
        if (request->waiter) request->waiter->Notify();
        if (request->step_waiter) request->step_waiter->Notify();
        if (request->abort_waiter) request->abort_waiter->Notify();
      }
    });
  }
  void TearDown() override {
    channel_.Close();
    if (engine_.joinable()) engine_.join();
  }

  RequestChannel channel_;
  std::thread engine_;
};

TEST_F(LocalEndpointHandleTest, HandleReturnsTheEngineResult) {
  LocalEndpoint local(EndpointConfig(), channel_);
  StartEngine();
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {1, 2};
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  (*ctx)[kRequestSourceKey] = "python";
  KsanaPythonOutput output;
  ASSERT_TRUE(local.Handle(input, ctx, output).OK());
  ASSERT_EQ(output.output_tokens.size(), 1u);
  // output_tokens holds the generated tokens only (no prompt).
  EXPECT_EQ(output.output_tokens[0], (std::vector<int>{5}));
  EXPECT_EQ(output.finish_reasons, (std::vector<std::string>{"stop"}));
}

TEST_F(LocalEndpointHandleTest, HandleStreamingRetiresItsIterator) {
  LocalEndpoint local(EndpointConfig(), channel_);
  StartEngine();
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {3};
  std::shared_ptr<StreamingIterator> iterator;
  ASSERT_TRUE(local.HandleStreaming(input, nullptr, iterator).OK());
  ASSERT_NE(iterator, nullptr);
  KsanaPythonOutput output;
  ASSERT_TRUE(iterator->GetNext(output).OK());
  EXPECT_EQ(output.output_tokens[0], (std::vector<int>{5}));
  KsanaPythonOutput ended;
  EXPECT_EQ(iterator->GetNext(ended).GetCode(), RET_STOP_ITERATION);
}

}  // namespace
}  // namespace ksana_llm::grpc_endpoint
