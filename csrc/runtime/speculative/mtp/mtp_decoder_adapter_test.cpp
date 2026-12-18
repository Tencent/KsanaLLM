/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/speculative/mtp/mtp_decoder_adapter.h"

#include <gtest/gtest.h>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

#include "runtime/executor_infer_request.h"
#include "runtime/speculative/common/draft_generator_interface.h"
#include "runtime/speculative/mtp/mtp_decoder.h"
#include "utils/waiter.h"

namespace ksana_llm {

class MtpDecoderAdapterTest : public testing::Test {
 protected:
  void SetUp() override {
    // MtpDecoder with trivial (null) dependencies — the adapter shell tests only
    // exercise paths that don't call into the real MtpDecoder::ExecuteForward.
    decoder_ =
        std::make_shared<MtpDecoder>(/*draft_model=*/nullptr, /*mtp_step_num=*/2,
                                     /*serialize_main_mtp=*/false, /*model_delegate=*/nullptr, &infer_req_mutex_);
    adapter_ = std::make_unique<MtpDecoderAdapter>(decoder_, /*model_executor=*/nullptr,
                                                   /*model_sampler=*/nullptr, /*model_builder=*/nullptr);
  }

  std::shared_ptr<MtpDecoder> decoder_;
  std::unique_ptr<MtpDecoderAdapter> adapter_;
  std::mutex infer_req_mutex_;
};

TEST_F(MtpDecoderAdapterTest, GetNameReturnsMTP) { EXPECT_STREQ(adapter_->GetName(), "MTP"); }

TEST_F(MtpDecoderAdapterTest, ShutdownCancelsWaitingMainWithoutArmingAnotherBatch) {
  auto decoder = std::make_shared<MtpDecoder>(nullptr, 3, true, nullptr, &infer_req_mutex_);
  MtpDecoderAdapter adapter(decoder, nullptr, nullptr, nullptr);
  SpecContext first;
  adapter.PreMainForward(first);
  ASSERT_TRUE(first.execution_status.OK());
  ASSERT_EQ(decoder->GetPrevMtpDoneWaiter()->Cnt(), 1);
  auto next = std::async(std::launch::async, [&]() {
    SpecContext ctx;
    adapter.PreMainForward(ctx);
    return ctx.execution_status;
  });
  EXPECT_EQ(next.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
  adapter.Shutdown();
  ASSERT_EQ(next.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  EXPECT_EQ(next.get().GetCode(), RET_SERVICE_TERMINATED);
  EXPECT_EQ(decoder->GetPrevMtpDoneWaiter()->Cnt(), 1);
  adapter.AfterForward(first);
  EXPECT_EQ(decoder->GetPrevMtpDoneWaiter()->Cnt(), 0);
}

// GetSchedulingInfo delegates to MtpDecoder: extra_kv_tokens=step_num, extra_token_capacity=step_num-1,
// workload_multiplier=step_num.
TEST_F(MtpDecoderAdapterTest, GetSchedulingInfoDelegatesToDecoder) {
  auto info = adapter_->GetSchedulingInfo();
  EXPECT_EQ(info.extra_kv_tokens, 2u);
  EXPECT_EQ(info.extra_token_capacity, 1u);  // step_num - 1
  EXPECT_EQ(info.workload_multiplier, 2u);
}

// GetSchedulingInfo returns empty struct when mtp_decoder_ is null.
TEST_F(MtpDecoderAdapterTest, GetSchedulingInfoEmptyWhenNoDecoder) {
  MtpDecoderAdapter empty_adapter(/*mtp_decoder=*/nullptr, nullptr, nullptr, nullptr);
  auto info = empty_adapter.GetSchedulingInfo();
  EXPECT_EQ(info.extra_kv_tokens, 0u);
  EXPECT_EQ(info.extra_token_capacity, 0u);
  EXPECT_EQ(info.workload_multiplier, 0u);
}

// IsCombinableWith always returns true for any other decoder (including nullptr).
TEST_F(MtpDecoderAdapterTest, IsCombinableWithAlwaysTrue) {
  EXPECT_TRUE(adapter_->IsCombinableWith(nullptr));
  // Even with a fake decoder, MTP accepts everything.
}

// BeforeForward is currently a no-op (TODO in mtp_decoder_adapter.cpp:53).
TEST_F(MtpDecoderAdapterTest, BeforeForwardIsNoOp) {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 1;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {req};
  SpecContext ctx = SpecContext::ForDraftGen(&reqs, nullptr);
  adapter_->BeforeForward(ctx);
  SUCCEED();
}

// AfterForward is a no-op.
TEST_F(MtpDecoderAdapterTest, AfterForwardIsNoOp) {
  SpecContext ctx;
  adapter_->AfterForward(ctx);
  SUCCEED();
}

// ExecuteForward returns early when ctx.reqs/hidden_unit/schedule_output are null.
TEST_F(MtpDecoderAdapterTest, ExecuteForwardEarlyReturnWhenNullCtxMembers) {
  SpecContext ctx;
  ctx.reqs = nullptr;
  adapter_->ExecuteForward(ctx);
  SUCCEED();

  auto req = std::make_shared<ExecutorInferRequest>();
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {req};
  ctx.reqs = &reqs;
  ctx.hidden_unit = nullptr;
  ctx.schedule_output = nullptr;
  adapter_->ExecuteForward(ctx);
  SUCCEED();
}

// Verify delegates to DefaultFilterDraftTokens for every request.
TEST_F(MtpDecoderAdapterTest, VerifyDelegatesToDefaultFilterDraftTokens) {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 1;
  req->spec_state.draft_tokens.mtp = {10, 20};
  req->sampling_result_tokens = {10, 20, 30};
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {req};
  SpecContext ctx = SpecContext::ForVerify(&reqs);

  adapter_->Verify(ctx);

  EXPECT_EQ(req->spec_state.accepted_tokens.size(), 2u);
  EXPECT_EQ(req->generated_tokens[0], 30);
}

TEST_F(MtpDecoderAdapterTest, VerifyRejectsAllDrafts) {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 1;
  req->spec_state.draft_tokens.mtp = {10, 20};
  req->sampling_result_tokens = {99, 20, 30};
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {req};
  SpecContext ctx = SpecContext::ForVerify(&reqs);

  adapter_->Verify(ctx);

  EXPECT_TRUE(req->spec_state.accepted_tokens.empty());
}

// Verify is a no-op when ctx.reqs is null.
TEST_F(MtpDecoderAdapterTest, VerifyNoopWhenReqsNull) {
  SpecContext ctx;
  ctx.reqs = nullptr;
  adapter_->Verify(ctx);
  SUCCEED();
}

// PreMainForward returns early when mtp_decoder_ is null.
TEST_F(MtpDecoderAdapterTest, PreMainForwardEarlyReturnWhenNoDecoder) {
  MtpDecoderAdapter empty_adapter(/*mtp_decoder=*/nullptr, nullptr, nullptr, nullptr);
  SpecContext ctx;
  empty_adapter.PreMainForward(ctx);
  SUCCEED();
}

// PreMainForward with a valid decoder: serialize_main_mtp is false,
// so the Wait/Reset branch is skipped. forwarding_context is null,
// so PrepareForMainForward is skipped as well.
TEST_F(MtpDecoderAdapterTest, PreMainForwardWithValidDecoderNoSerialization) {
  SpecContext ctx;
  ctx.forwarding_context = nullptr;
  adapter_->PreMainForward(ctx);
  SUCCEED();
}

TEST_F(MtpDecoderAdapterTest, VerifyReservesTargetTokenWithinOneAndTwoTokenBudgets) {
  for (int budget : {1, 2}) {
    auto req = std::make_shared<ExecutorInferRequest>();
    req->input_tokens = {1, 2, 3};
    req->forwarding_tokens = {1, 2, 3, 10, 20};
    req->spec_state.forwarding_tokens_draft_num = 2;
    req->spec_state.draft_tokens.mtp = {10, 20};
    req->sampling_result_tokens = {10, 20, 30};
    req->sampling_config.max_new_tokens = budget;
    std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {req};
    SpecContext ctx = SpecContext::ForVerify(&reqs);
    adapter_->Verify(ctx);
    EXPECT_EQ(req->spec_state.accepted_tokens.size(), static_cast<size_t>(budget - 1));
    EXPECT_EQ(req->generated_tokens, (std::vector<int>{budget == 1 ? 10 : 20}));
  }
}

TEST_F(MtpDecoderAdapterTest, VerifyStopsAtFirstMismatchAndUsesCorrespondingTargetToken) {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->spec_state.draft_tokens.mtp = {10, 20};
  req->sampling_result_tokens = {10, 99, 30};
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {req};
  SpecContext ctx = SpecContext::ForVerify(&reqs);
  adapter_->Verify(ctx);
  EXPECT_EQ(req->spec_state.accepted_tokens, (std::vector<int>{10}));
  EXPECT_EQ(req->generated_tokens, (std::vector<int>{99}));
}

}  // namespace ksana_llm

namespace ksana_llm {

// FillPrefillCache is the prefill-store entry point added with GLM5 MTP: it must be a no-op unless both a decoder
// and a request batch are present, and it must surface a missing forward resource as an error instead of silently
// skipping the store.
TEST_F(MtpDecoderAdapterTest, FillPrefillCacheWithoutDecoderIsANoOp) {
  MtpDecoderAdapter adapter(/*mtp_decoder=*/nullptr, /*model_executor=*/nullptr, /*model_sampler=*/nullptr,
                            /*model_builder=*/nullptr);
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  reqs.push_back(std::make_shared<ExecutorInferRequest>());
  EXPECT_TRUE(adapter.FillPrefillCache(reqs, /*hidden_unit=*/nullptr, /*schedule_output=*/nullptr).OK());
}

TEST_F(MtpDecoderAdapterTest, FillPrefillCacheWithAnEmptyBatchIsANoOp) {
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  EXPECT_TRUE(adapter_->FillPrefillCache(reqs, /*hidden_unit=*/nullptr, /*schedule_output=*/nullptr).OK());
}

TEST_F(MtpDecoderAdapterTest, FillPrefillCacheWithoutForwardResourcesReturnsAStatus) {
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  reqs.push_back(std::make_shared<ExecutorInferRequest>());
  // The decoder is wired with null dependencies, so a real batch cannot be stored. The adapter must forward the
  // call (not swallow it) and the decoder must report the failure as a Status: throwing here escaped the
  // postprocess thread and terminated the process for what is a per-request data condition.
  const Status status = adapter_->FillPrefillCache(reqs, /*hidden_unit=*/nullptr, /*schedule_output=*/nullptr);
  EXPECT_FALSE(status.OK());
  EXPECT_FALSE(status.GetMessage().empty());
}


// The decoder itself must treat an empty batch as "nothing to store" before touching any forward resource.
TEST_F(MtpDecoderAdapterTest, DecoderFillPrefillCacheWithAnEmptyBatchIsANoOp) {
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  EXPECT_TRUE(decoder_->FillPrefillCache(reqs, /*hidden_unit=*/nullptr, /*schedule_output=*/nullptr,
                                         /*model_executor=*/nullptr, /*model_builder=*/nullptr)
                  .OK());
}

}  // namespace ksana_llm
