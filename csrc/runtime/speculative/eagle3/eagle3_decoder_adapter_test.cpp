/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/speculative/eagle3/eagle3_decoder_adapter.h"

#include <gtest/gtest.h>

#include <memory>
#include <mutex>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "models/base/forwarding_context.h"
#include "models/base/model_delegate.h"
#include "runtime/executor_infer_request.h"
#include "runtime/speculative/common/speculative_resource_profile.h"
#include "runtime/speculative/eagle3/eagle3_decoder.h"
#include "utils/waiter.h"

namespace ksana_llm {
namespace {

class FakeModelDelegate : public ModelDelegate {
 public:
  explicit FakeModelDelegate(ForwardingContext* forwarding_context = nullptr)
      : forwarding_context_(forwarding_context) {}

  ForwardingContext* GetForwardingContext() override { return forwarding_context_; }

 private:
  ForwardingContext* forwarding_context_;
};

class NamedFakeDecoder : public SpeculativeDecoderInterface {
 public:
  explicit NamedFakeDecoder(const char* name) : name_(name) {}

  const char* GetName() const override { return name_; }
  SpecSchedulingInfo GetSchedulingInfo() const override { return {}; }
  void BeforeForward(SpecContext&) override {}
  void ExecuteForward(SpecContext&) override {}
  void AfterForward(SpecContext&) override {}
  void Verify(SpecContext&) override {}
  bool IsCombinableWith(const SpeculativeDecoderInterface*) const override { return true; }

 private:
  const char* name_;
};

TEST(Eagle3DecoderAdapterTest, RunsAsTheOnlySpeculativeDecoder) {
  Eagle3DecoderAdapter adapter(nullptr, nullptr, nullptr, nullptr);
  NamedFakeDecoder mtp("MTP");

  EXPECT_TRUE(adapter.IsCombinableWith(nullptr));
  EXPECT_FALSE(adapter.IsCombinableWith(&mtp));
}

TEST(Eagle3DecoderTest, SchedulingInfoHandlesZeroOneAndMultipleSteps) {
  auto zero = Eagle3Decoder::ComputeSchedulingInfo(0);
  EXPECT_EQ(zero.extra_kv_tokens, 0u);
  EXPECT_EQ(zero.extra_token_capacity, 0u);
  EXPECT_EQ(zero.workload_multiplier, 0u);

  auto one = Eagle3Decoder::ComputeSchedulingInfo(1);
  EXPECT_EQ(one.extra_kv_tokens, 1u);
  EXPECT_EQ(one.extra_token_capacity, 0u);
  EXPECT_EQ(one.workload_multiplier, 1u);

  auto multiple = Eagle3Decoder::ComputeSchedulingInfo(4);
  EXPECT_EQ(multiple.extra_kv_tokens, 4u);
  EXPECT_EQ(multiple.extra_token_capacity, 3u);
  EXPECT_EQ(multiple.workload_multiplier, 4u);
}

TEST(Eagle3DecoderTest, GettersAndRepeatedShutdownAreSafe) {
  std::mutex infer_req_mutex;
  FakeModelDelegate delegate;
  Eagle3Decoder decoder(3, false, &delegate, &infer_req_mutex);

  EXPECT_FALSE(decoder.IsSerializationRequired());
  EXPECT_NE(decoder.GetPreviousDraftDoneWaiter(), nullptr);
  const auto info = decoder.GetSchedulingInfo();
  EXPECT_EQ(info.extra_kv_tokens, 3u);
  EXPECT_EQ(info.extra_token_capacity, 2u);
  EXPECT_EQ(info.workload_multiplier, 3u);

  decoder.Shutdown();
  decoder.Shutdown();
}

TEST(Eagle3DecoderTest, ExecuteForwardReturnsBeforeGpuDependenciesForZeroStepsOrNoRequests) {
  std::mutex infer_req_mutex;
  FakeModelDelegate delegate;

  Eagle3Decoder disabled(/*step_num=*/0, /*serialize_main_draft=*/false, &delegate, &infer_req_mutex);
  std::vector<std::shared_ptr<ExecutorInferRequest>> one_req = {std::make_shared<ExecutorInferRequest>()};
  EXPECT_TRUE(disabled.ExecuteForward(one_req, nullptr, nullptr, nullptr, nullptr, nullptr).OK());

  Eagle3Decoder empty(/*step_num=*/2, /*serialize_main_draft=*/false, &delegate, &infer_req_mutex);
  std::vector<std::shared_ptr<ExecutorInferRequest>> no_reqs;
  EXPECT_TRUE(empty.ExecuteForward(no_reqs, nullptr, nullptr, nullptr, nullptr, nullptr).OK());
}

TEST(Eagle3DecoderTest, EarlyReturnReleasesSerializedWaiterAndForwardingContext) {
  std::mutex infer_req_mutex;
  ForwardingContext forwarding_context{};
  forwarding_context.buffers_ = nullptr;
  FakeModelDelegate delegate(&forwarding_context);
  Eagle3Decoder decoder(/*step_num=*/0, /*serialize_main_draft=*/true, &delegate, &infer_req_mutex);
  auto waiter = decoder.GetPreviousDraftDoneWaiter();
  ASSERT_NE(waiter, nullptr);
  waiter->Reset(1);

  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  EXPECT_TRUE(decoder.ExecuteForward(reqs, nullptr, nullptr, nullptr, nullptr, nullptr).OK());
  EXPECT_EQ(waiter->Cnt(), 0);
}

TEST(Eagle3DecoderTest, PrepareForMainForwardIgnoresMissingBuffers) {
  std::mutex infer_req_mutex;
  FakeModelDelegate delegate;
  Eagle3Decoder decoder(/*step_num=*/1, /*serialize_main_draft=*/false, &delegate, &infer_req_mutex);
  ForwardingContext forwarding_context{};
  forwarding_context.buffers_ = nullptr;

  EXPECT_NO_THROW(decoder.PrepareForMainForward(forwarding_context));
}

TEST(Eagle3DecoderAdapterTest, NameSchedulingAndNoopHooks) {
  std::mutex infer_req_mutex;
  FakeModelDelegate delegate;
  auto decoder = std::make_shared<Eagle3Decoder>(3, false, &delegate, &infer_req_mutex);
  Eagle3DecoderAdapter adapter(decoder, nullptr, nullptr, nullptr);
  SpecContext ctx;

  EXPECT_STREQ(adapter.GetName(), "EAGLE3");
  const auto info = adapter.GetSchedulingInfo();
  EXPECT_EQ(info.extra_kv_tokens, 3u);
  EXPECT_EQ(info.extra_token_capacity, 2u);
  EXPECT_EQ(info.workload_multiplier, 3u);
  EXPECT_NO_THROW(adapter.BeforeForward(ctx));
  EXPECT_NO_THROW(adapter.AfterForward(ctx));

  Eagle3DecoderAdapter empty_adapter(nullptr, nullptr, nullptr, nullptr);
  const auto empty = empty_adapter.GetSchedulingInfo();
  EXPECT_EQ(empty.extra_kv_tokens, 0u);
  EXPECT_EQ(empty.extra_token_capacity, 0u);
  EXPECT_EQ(empty.workload_multiplier, 0u);
}

TEST(Eagle3DecoderAdapterTest, ExecuteForwardReturnsForMissingContextMembers) {
  std::mutex infer_req_mutex;
  FakeModelDelegate delegate;
  auto decoder = std::make_shared<Eagle3Decoder>(2, false, &delegate, &infer_req_mutex);
  Eagle3DecoderAdapter adapter(decoder, nullptr, nullptr, nullptr);
  SpecContext ctx;

  EXPECT_NO_THROW(adapter.ExecuteForward(ctx));
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  ctx.reqs = &reqs;
  EXPECT_NO_THROW(adapter.ExecuteForward(ctx));

  Eagle3DecoderAdapter empty_adapter(nullptr, nullptr, nullptr, nullptr);
  EXPECT_NO_THROW(empty_adapter.ExecuteForward(ctx));
}

TEST(Eagle3DecoderAdapterTest, VerifyFiltersEveryRequestAndHandlesMissingRequests) {
  Eagle3DecoderAdapter adapter(nullptr, nullptr, nullptr, nullptr);
  auto first = std::make_shared<ExecutorInferRequest>();
  first->spec_state.draft_tokens.mtp = {10, 20};
  first->sampling_result_tokens = {10, 20, 30};
  auto second = std::make_shared<ExecutorInferRequest>();
  second->spec_state.draft_tokens.mtp = {40, 50};
  second->sampling_result_tokens = {40, 99, 60};
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {first, second};
  SpecContext ctx = SpecContext::ForVerify(&reqs);

  adapter.Verify(ctx);

  EXPECT_EQ(first->spec_state.accepted_tokens, (std::vector<int>{10, 20}));
  ASSERT_EQ(first->generated_tokens.size(), 1u);
  EXPECT_EQ(first->generated_tokens[0], 30);
  EXPECT_EQ(second->spec_state.accepted_tokens, (std::vector<int>{40}));
  ASSERT_EQ(second->generated_tokens.size(), 1u);
  EXPECT_EQ(second->generated_tokens[0], 99);

  SpecContext empty_ctx;
  EXPECT_NO_THROW(adapter.Verify(empty_ctx));
}

TEST(Eagle3DecoderAdapterTest, PreMainForwardCoversNullNonSerializedAndSerializedPaths) {
  SpecContext ctx;
  Eagle3DecoderAdapter empty_adapter(nullptr, nullptr, nullptr, nullptr);
  EXPECT_NO_THROW(empty_adapter.PreMainForward(ctx));

  std::mutex infer_req_mutex;
  FakeModelDelegate delegate;
  auto non_serialized = std::make_shared<Eagle3Decoder>(1, false, &delegate, &infer_req_mutex);
  Eagle3DecoderAdapter non_serialized_adapter(non_serialized, nullptr, nullptr, nullptr);
  ForwardingContext forwarding_context{};
  forwarding_context.buffers_ = nullptr;
  ctx.forwarding_context = &forwarding_context;
  EXPECT_NO_THROW(non_serialized_adapter.PreMainForward(ctx));

  auto serialized = std::make_shared<Eagle3Decoder>(1, true, &delegate, &infer_req_mutex);
  Eagle3DecoderAdapter serialized_adapter(serialized, nullptr, nullptr, nullptr);
  ctx.forwarding_context = nullptr;
  EXPECT_NO_THROW(serialized_adapter.PreMainForward(ctx));
  EXPECT_EQ(serialized->GetPreviousDraftDoneWaiter()->Cnt(), 1);
  serialized_adapter.Shutdown();
  serialized_adapter.Shutdown();
  EXPECT_NO_THROW(empty_adapter.Shutdown());
}

TEST(Eagle3DecoderAdapterTest, RegistryEstimatesEagle3ResourcesWithoutConstructingModel) {
  BatchSchedulerConfig config;
  config.eagle3_step_num = 0;
  const auto disabled = SpeculativeRegistry::Get().Aggregate(config);

  config.eagle3_step_num = 4;
  const auto enabled = SpeculativeRegistry::Get().Aggregate(config);

  EXPECT_EQ(enabled.extra_decode_tokens_per_req, disabled.extra_decode_tokens_per_req + 4);
  EXPECT_EQ(enabled.workload_multiplier, disabled.workload_multiplier + 4);
  EXPECT_EQ(enabled.extra_token_capacity, disabled.extra_token_capacity + 3);
  EXPECT_EQ(enabled.extra_kv_tokens, disabled.extra_kv_tokens + 4);
}

}  // namespace
}  // namespace ksana_llm
