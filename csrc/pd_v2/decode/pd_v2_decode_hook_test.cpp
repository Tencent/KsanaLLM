/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Unit test for PdV2DecodeHook (Decode-side EDS schedule hook). Drives Process
// across its bypass branches (warmup / empty / kDecode / no-residual /
// threshold), the RouteRequest decline + kLocal paths, the empty-blocks
// guard, and the SubmitPrefillRequest success/failure paths — plus the
// OnPrefillComplete trampoline + UpdateAsyncResult drain — against a mock
// PdV2ConnectorInterface. No real connector, no engine.
#include "pd_v2/decode/pd_v2_decode_hook.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/schedule_context.h"
#include "configure/environment.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "runtime/infer_request.h"
#include "utils/request.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace pd_v2 {
namespace {

// Mock connector: only the Decode-side methods the hook calls are meaningful.
class MockDecodeConnector : public PdV2ConnectorInterface {
 public:
  std::optional<RouteArm> route_result = RouteArm::kRemotePeer;
  bool submit_ok = true;
  int submit_calls = 0;
  int release_calls = 0;
  PdRequestCompleteCb captured_cb = nullptr;
  void* captured_ctx = nullptr;
  uint64_t last_req_id = 0;
  // Last SubmitPrefillRequest arguments the hook handed over.
  PdV2SwaC128Submit last_swa_c128;
  uint32_t last_cached_block_count = 0;
  uint32_t last_decode_prefix_cache_offset = 0;

  bool CanAccept(uint64_t, uint32_t) override { return route_result.has_value(); }
  std::optional<RouteArm> RouteRequest(uint64_t, const LocalArmContext&) override { return route_result; }
  Status SubmitPrefillRequest(uint64_t req_id, const std::vector<int>&, const std::vector<int>&,
                              const SamplingConfigWire&, const DecodeTopologyLite& decode_topology,
                              PdRequestCompleteCb on_complete, void* ctx) override {
    ++submit_calls;
    captured_cb = on_complete;
    captured_ctx = ctx;
    last_req_id = req_id;
    last_swa_c128.swa_kv_block_ids = decode_topology.swa_kv_block_ids;
    last_swa_c128.swa_block_idx_offsets = decode_topology.swa_block_idx_offsets;
    last_swa_c128.swa_cached_block_count = decode_topology.swa_cached_block_count;
    last_cached_block_count = decode_topology.cached_block_count;
    last_decode_prefix_cache_offset = decode_topology.decode_prefix_cache_offset;
    return submit_ok ? Status() : Status(RET_RUNTIME_FAILED, "mock submit fail");
  }
  Status Release(uint64_t) override {
    ++release_calls;
    return Status();
  }

  // Unused pure virtuals.
  Status Initialize(const PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }
  void RegisterIncomingHook(PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string&, uint64_t, PdCompleteStatus, const std::vector<int>&, const PeerHealth&,
                             const PdPrefillMetrics&) override {
    return Status();
  }
  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }
};

// Keep Requests alive for the InferRequest references.
std::vector<std::shared_ptr<Request>> g_alive;

std::shared_ptr<InferRequest> MakeReq(int64_t req_id, int prefill_token_num, bool with_blocks = true) {
  auto input = std::make_shared<KsanaPythonInput>();
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, ctx);
  g_alive.push_back(request);
  auto req = std::make_shared<InferRequest>(request, 0);
  req->req_id = req_id;
  req->infer_stage = InferStage::kContext;
  req->block_token_num = 16;
  req->attn_dp_group_id = 0;
  req->prefix_cache_len = 0;
  for (int i = 0; i < prefill_token_num; ++i) req->output_tokens.push_back(i + 1);
  req->ResetPrefillingTokens();  // prefilling_tokens_ = output_tokens
  if (with_blocks) req->kv_cache_blocks = {0, 1, 2};
  return req;
}

std::shared_ptr<MockDecodeConnector> MakeConnector() { return std::make_shared<MockDecodeConnector>(); }

PdV2DecodeHook MakeHook(std::shared_ptr<MockDecodeConnector> conn, int threshold = 0) {
  return PdV2DecodeHook(conn, /*hook_idx=*/1, threshold, SelectorPolicy::kRoundRobin, {});
}

}  // namespace

TEST(PdV2DecodeHookTest, EmptyRequestsReturnEmpty) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  EXPECT_TRUE(hook.Process({}, ctx).empty());
}

TEST(PdV2DecodeHookTest, WarmupRequestBypassed) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(/*req_id=*/-1, 10);
  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());  // no NextStep entry -> runs locally
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, EmptyPrefillingBypassed) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(1, /*prefill_token_num=*/0);
  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, DecodeStageBypassed) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(1, 10);
  req->infer_stage = InferStage::kDecode;  // global cache full hit
  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, NoResidualBypassed) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(1, 8);
  req->prefix_cache_len = 8;  // remaining = 8 - 8 = 0 -> bypass
  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, ThresholdBypassed) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn, /*threshold=*/100);
  ScheduleContext ctx;
  auto req = MakeReq(1, 10);  // remaining 10 <= 100 -> local
  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, RouteDeclinedFailsRequest) {
  auto conn = MakeConnector();
  conn->route_result = std::nullopt;  // no healthy peer
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(42, 50);
  auto result = hook.Process({req}, ctx);
  ASSERT_EQ(result.count(42), 1u);
  EXPECT_EQ(result[42].action, NextStepAction::kFailAndEnd);
}

TEST(PdV2DecodeHookTest, RouteLocalRunsLocally) {
  auto conn = MakeConnector();
  conn->route_result = RouteArm::kLocal;
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(7, 50);
  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());  // kLocal -> no entry, runs locally
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, EmptyKvBlocksFails) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(9, 50, /*with_blocks=*/false);
  auto result = hook.Process({req}, ctx);
  ASSERT_EQ(result.count(9), 1u);
  EXPECT_EQ(result[9].action, NextStepAction::kFailAndEnd);
  EXPECT_EQ(conn->submit_calls, 0);
}

TEST(PdV2DecodeHookTest, SubmitSuccessWaitsAsync) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(11, 50);
  auto result = hook.Process({req}, ctx);
  ASSERT_EQ(result.count(11), 1u);
  EXPECT_EQ(result[11].action, NextStepAction::kWaitAsyncResult);
  EXPECT_EQ(conn->submit_calls, 1);
  EXPECT_TRUE(req->pd_v2.awaiting_prefill);
  ASSERT_NE(conn->captured_cb, nullptr);
}

TEST(PdV2DecodeHookTest, SubmitFailureFailsAndReleases) {
  auto conn = MakeConnector();
  conn->submit_ok = false;
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(13, 50);
  auto result = hook.Process({req}, ctx);
  ASSERT_EQ(result.count(13), 1u);
  EXPECT_EQ(result[13].action, NextStepAction::kFailAndEnd);
  EXPECT_EQ(conn->release_calls, 1);
}

namespace {
// Mirror the field resets EventDrivenScheduleProcessor::HandlePdV2DecodeRestart
// applies when a state-C (awaiting_prefill) Decode request is preempted and
// re-submitted through the hook chain. Keeps this unit test independent of the
// schedule processor while pinning the invariant the hook relies on: after a
// restart the pd_v2 flags are pristine.
void SimulatePdV2DecodeRestart(const std::shared_ptr<InferRequest>& req) {
  req->pd_v2.kv_from_remote = false;
  req->pd_v2.awaiting_prefill = false;
  req->pd_v2.pending_stop = false;
  req->infer_stage = InferStage::kContext;
  req->kv_cached_token_num = 0;
}
}  // namespace

// P1-6 regression: a request that reached state-C (submitted to a peer,
// awaiting_prefill=true), then got preempted + restarted (flags cleared), and
// on its re-run through the hook now qualifies for the short-request bypass
// (prefix cache covers the whole prompt). The bypass branch must NOT re-arm
// awaiting_prefill — otherwise the backend's RDMA-flight invariant check would
// fire on a request that has no in-flight peer Prefill.
TEST(PdV2DecodeHookTest, BypassAfterRestartKeepsAwaitingPrefillFalse) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(60, 50);

  // 1. First pass: forwarded to a peer, parked in state-C.
  auto first = hook.Process({req}, ctx);
  ASSERT_EQ(first.count(60), 1u);
  EXPECT_EQ(first[60].action, NextStepAction::kWaitAsyncResult);
  EXPECT_TRUE(req->pd_v2.awaiting_prefill);
  EXPECT_EQ(conn->submit_calls, 1);

  // 2. Preempt + restart clears the pd_v2 flags (as the schedule processor does).
  SimulatePdV2DecodeRestart(req);
  // 3. On re-run the Decode-side prefix cache now covers the whole prompt, so
  //    the no-residual fast path bypasses the peer round-trip.
  req->prefix_cache_len = 50;  // remaining = 50 - 50 = 0 -> bypass

  auto second = hook.Process({req}, ctx);
  EXPECT_TRUE(second.empty());                // bypass -> no NextStep entry, runs locally
  EXPECT_EQ(conn->submit_calls, 1);           // no second SubmitPrefillRequest
  EXPECT_FALSE(req->pd_v2.awaiting_prefill);  // bypass path must not re-arm the flag
}

// P1-6 companion: an abort/cancel arrived while the request sat in state-C
// (pending_stop=true), then the restart cleared it. A subsequent bypass must
// leave both pending_stop and awaiting_prefill false — the bypass path is a
// clean local run with no peer state to unwind.
TEST(PdV2DecodeHookTest, BypassAfterRestartWithPriorPendingStopStaysClean) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(61, 50);

  hook.Process({req}, ctx);
  EXPECT_TRUE(req->pd_v2.awaiting_prefill);
  req->pd_v2.pending_stop = true;  // user cancel / EDS timeout while waiting on the peer

  SimulatePdV2DecodeRestart(req);
  req->prefix_cache_len = 50;  // force the no-residual bypass on the re-run

  auto result = hook.Process({req}, ctx);
  EXPECT_TRUE(result.empty());
  EXPECT_EQ(conn->submit_calls, 1);
  EXPECT_FALSE(req->pd_v2.awaiting_prefill);
  EXPECT_FALSE(req->pd_v2.pending_stop);
}

TEST(PdV2DecodeHookTest, OnPrefillCompleteStashesResult) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  hook.SetAsyncTaskFinishedCallback([](const EventAsyncTaskFinishedInfo&) {});
  ScheduleContext ctx;
  auto req = MakeReq(21, 50);
  hook.Process({req}, ctx);
  ASSERT_NE(conn->captured_cb, nullptr);
  EXPECT_EQ(hook.PendingCountForTest(), 0u);

  // Fire the completion trampoline (as the connector dispatch thread would).
  PdPrefillMetrics metrics;
  conn->captured_cb(21, PdCompleteStatus::kOk, {555, 556}, metrics, "peer:1", conn->captured_ctx);
  EXPECT_EQ(hook.PendingCountForTest(), 1u);

  // UpdateAsyncResult drains; with no ScheduleState the req isn't resolvable,
  // but the drain path is exercised.
  hook.UpdateAsyncResult({}, ctx);
}

// ---- UpdateAsyncResult splice path: req IS resolvable via ctx.id_to_req ----

namespace {
// Submit a req through Process, register it in the schedule state so
// UpdateAsyncResult can resolve it via GetReqById, then stash a completion via
// the captured trampoline. `state` must outlive the subsequent UpdateAsyncResult
// call (GetReqById reads schedule_state_->req_id_to_req_ptr).
void SubmitAndComplete(PdV2DecodeHook& hook, std::shared_ptr<MockDecodeConnector> conn, ScheduleContext& ctx,
                       ScheduleState& state, const std::shared_ptr<InferRequest>& req, PdCompleteStatus status,
                       const std::vector<int>& tokens, const std::string& peer = "peer:1",
                       const std::vector<int>& draft_tokens = {}) {
  ctx.SetScheduleState(&state);
  state.req_id_to_req_ptr[req->req_id] = req;
  hook.Process({req}, ctx);
  ASSERT_NE(conn->captured_cb, nullptr);
  PdPrefillMetrics metrics;
  metrics.draft_tokens = draft_tokens;
  conn->captured_cb(static_cast<uint64_t>(req->req_id), status, tokens, metrics, peer, conn->captured_ctx);
}

// RAII: set this node's speculative step count (mtp_step_num) and restore the previous
// BatchSchedulerConfig on scope exit (other tests share the Environment singleton).
class ScopedMtpStepNum {
 public:
  explicit ScopedMtpStepNum(size_t mtp_step_num) {
    auto env = Singleton<Environment>::GetInstance();
    env->GetBatchSchedulerConfig(prev_);
    BatchSchedulerConfig cfg = prev_;
    cfg.mtp_step_num = mtp_step_num;
    cfg.eagle3_step_num = 0;
    env->SetBatchSchedulerConfig(cfg);
  }
  ~ScopedMtpStepNum() { Singleton<Environment>::GetInstance()->SetBatchSchedulerConfig(prev_); }

 private:
  BatchSchedulerConfig prev_;
};

// RAII: set both speculative step counts (an EAGLE3 node runs eagle3_step_num with mtp at 0).
class ScopedSpecStepNum {
 public:
  ScopedSpecStepNum(size_t mtp_step_num, size_t eagle3_step_num) {
    auto env = Singleton<Environment>::GetInstance();
    env->GetBatchSchedulerConfig(prev_);
    BatchSchedulerConfig cfg = prev_;
    cfg.mtp_step_num = mtp_step_num;
    cfg.eagle3_step_num = eagle3_step_num;
    env->SetBatchSchedulerConfig(cfg);
  }
  ~ScopedSpecStepNum() { Singleton<Environment>::GetInstance()->SetBatchSchedulerConfig(prev_); }

 private:
  BatchSchedulerConfig prev_;
};

// RAII: set the global output-length limit the hook enforces on the Prefill-returned token(s).
class ScopedMaxTokenLen {
 public:
  explicit ScopedMaxTokenLen(size_t max_token_len) {
    auto env = Singleton<Environment>::GetInstance();
    env->GetBatchSchedulerConfig(prev_);
    BatchSchedulerConfig cfg = prev_;
    cfg.max_token_len = max_token_len;
    env->SetBatchSchedulerConfig(cfg);
  }
  ~ScopedMaxTokenLen() { Singleton<Environment>::GetInstance()->SetBatchSchedulerConfig(prev_); }

 private:
  BatchSchedulerConfig prev_;
};
}  // namespace

TEST(PdV2DecodeHookTest, UpdateAsyncResultSplicesSingleToken) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(50, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999});

  auto result = hook.UpdateAsyncResult({}, ctx);
  EXPECT_FALSE(req->pd_v2.awaiting_prefill);
  EXPECT_EQ(req->infer_stage, InferStage::kDecode);
  EXPECT_TRUE(req->pd_v2.kv_from_remote);
  ASSERT_FALSE(req->output_tokens.empty());
  EXPECT_EQ(req->output_tokens.back(), 999);
  EXPECT_EQ(req->forwarding_tokens, req->GetPrefillingTokens());
  ASSERT_EQ(result.count(50), 1u);
  EXPECT_EQ(result[50].action, NextStepAction::kContinue);
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultSplicesPrefillDrafts) {
  ScopedMtpStepNum mtp(2);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(51, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  hook.UpdateAsyncResult({}, ctx);
  EXPECT_EQ(req->output_tokens.back(), 999);  // drafts are not output
  EXPECT_EQ(req->generated_tokens, (std::vector<int>{999}));
  EXPECT_EQ(req->draft_tokens.mtp, (std::vector<int>{1001, 1002}));
  // The first decode step verifies the drafts, so they are part of its workload.
  EXPECT_EQ(req->GetRemainingWorkload().generated_token_num, 1u);
  EXPECT_EQ(req->GetRemainingWorkload().draft_token_num, 2u);
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultTruncatesDraftsToLocalStepNum) {
  ScopedMtpStepNum mtp(1);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(53, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  hook.UpdateAsyncResult({}, ctx);
  EXPECT_EQ(req->draft_tokens.mtp, (std::vector<int>{1001}));
  EXPECT_EQ(req->GetRemainingWorkload().draft_token_num, 1u);
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultDropsDraftsWithoutLocalSpeculation) {
  ScopedMtpStepNum mtp(0);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(54, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  hook.UpdateAsyncResult({}, ctx);
  EXPECT_TRUE(req->draft_tokens.mtp.empty());
  EXPECT_EQ(req->GetRemainingWorkload().draft_token_num, 0u);
}

// The token Prefill sampled never goes through a local sampling step, so the hook must apply
// the stop-token check itself; otherwise a request whose first token is EOS decodes past it.
TEST(PdV2DecodeHookTest, UpdateAsyncResultStopsWhenFirstTokenIsStopToken) {
  ScopedMtpStepNum mtp(2);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(56, 10);
  req->sampling_config.stop_token_ids = {1};
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {1}, "peer:1", {1001, 1002});

  auto result = hook.UpdateAsyncResult({}, ctx);
  EXPECT_EQ(req->output_tokens.back(), 1);
  // The flag the scheduler reads to keep an OK status must be the dedicated one: a local
  // stop-token step also sets is_eos_generated_, so that one cannot distinguish this case.
  EXPECT_TRUE(req->IsCompletedBeforeDecode());
  // is_eos_generated_ means "a sampling step produced a stop token" and drives the local
  // stop-vs-length wording; this path has no sampling step and writes finish_reason itself.
  EXPECT_FALSE(req->IsEosGenerated());
  EXPECT_EQ(req->finish_reason, "stop") << "a completed request must not report an empty reason";
  EXPECT_TRUE(req->draft_tokens.mtp.empty()) << "no drafts after a stop token";
  // The request is complete at the handoff: it must end instead of running a decode step.
  ASSERT_EQ(result.count(56), 1u);
  EXPECT_EQ(result[56].action, NextStepAction::kFailAndEnd);
}

// max_new_tokens is the other finish condition the local path checks after a sampling step.
TEST(PdV2DecodeHookTest, UpdateAsyncResultEndsWhenPrefillTokenReachesMaxNewTokens) {
  ScopedMtpStepNum mtp(2);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(58, 10);
  req->sampling_config.max_new_tokens = 1;
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  auto result = hook.UpdateAsyncResult({}, ctx);
  EXPECT_EQ(req->output_tokens.back(), 999);
  EXPECT_TRUE(req->draft_tokens.mtp.empty());
  EXPECT_TRUE(req->IsCompletedBeforeDecode());
  EXPECT_EQ(req->finish_reason, "length") << "ending on the token budget reports length, not stop";
  ASSERT_EQ(result.count(58), 1u);
  EXPECT_EQ(result[58].action, NextStepAction::kFailAndEnd);
}

// The third finish condition request_finish_checker.h applies after a sampling step is the
// global max_token_len. Without it here a request already at the limit decodes one more token.
TEST(PdV2DecodeHookTest, UpdateAsyncResultEndsWhenPrefillTokenReachesMaxTokenLen) {
  ScopedMtpStepNum mtp(2);
  ScopedMaxTokenLen max_len(11);  // MakeReq seeds 10 prompt tokens; the Prefill token makes 11
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(61, 10);
  req->sampling_config.max_new_tokens = 0;  // only the global limit applies
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  auto result = hook.UpdateAsyncResult({}, ctx);
  EXPECT_TRUE(req->IsCompletedBeforeDecode());
  EXPECT_EQ(req->finish_reason, "length");
  EXPECT_TRUE(req->draft_tokens.mtp.empty());
  ASSERT_EQ(result.count(61), 1u);
  EXPECT_EQ(result[61].action, NextStepAction::kFailAndEnd);
}

// EAGLE3 verifies draft_tokens.spec, but Prefill ships its drafts in the .mtp slot, so an
// EAGLE3-only node must keep none of them: counting eagle3_step_num would make the request
// claim a draft workload its decoder never verifies.
TEST(PdV2DecodeHookTest, UpdateAsyncResultDropsDraftsOnEagle3OnlyNode) {
  ScopedSpecStepNum spec(/*mtp_step_num=*/0, /*eagle3_step_num=*/3);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(62, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  hook.UpdateAsyncResult({}, ctx);
  EXPECT_TRUE(req->draft_tokens.mtp.empty());
  EXPECT_EQ(req->GetRemainingWorkload().draft_token_num, 0u);
}

// A genuine Prefill failure must stay a failure even when the request already stopped locally:
// is_eos_generated_ alone cannot tell the two apart, which is why the dedicated flag exists.
TEST(PdV2DecodeHookTest, PrefillFailureOnEosRequestIsNotMarkedCompleted) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(59, 10);
  req->is_eos_generated_ = true;  // as a local stop-token step would leave it (-fno-access-control)
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kFailed, {});

  auto result = hook.UpdateAsyncResult({}, ctx);
  EXPECT_FALSE(req->IsCompletedBeforeDecode());
  ASSERT_EQ(result.count(59), 1u);
  EXPECT_EQ(result[59].action, NextStepAction::kFailAndEnd);
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultKeepsDecodingAfterNonStopToken) {
  ScopedMtpStepNum mtp(2);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(57, 10);
  req->sampling_config.stop_token_ids = {1};
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "peer:1", {1001, 1002});

  auto result = hook.UpdateAsyncResult({}, ctx);
  EXPECT_FALSE(req->IsEosGenerated());
  EXPECT_FALSE(req->IsCompletedBeforeDecode());
  EXPECT_EQ(req->draft_tokens.mtp, (std::vector<int>{1001, 1002}));
  ASSERT_EQ(result.count(57), 1u);
  EXPECT_EQ(result[57].action, NextStepAction::kContinue);
}

// A peer that still samples several tokens returns real output tokens, not drafts:
// all of them must reach output_tokens, or the model context (forwarding_tokens) and
// the user-visible output diverge.
TEST(PdV2DecodeHookTest, UpdateAsyncResultKeepsEveryGeneratedTokenAsOutput) {
  ScopedMtpStepNum mtp(2);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(55, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999, 1001, 1002}, "peer:1", {7, 8});

  hook.UpdateAsyncResult({}, ctx);
  ASSERT_GE(req->output_tokens.size(), 3u);
  EXPECT_EQ(std::vector<int>(req->output_tokens.end() - 3, req->output_tokens.end()),
            (std::vector<int>{999, 1001, 1002}));
  EXPECT_EQ(req->generated_tokens, (std::vector<int>{999, 1001, 1002}));
  EXPECT_TRUE(req->draft_tokens.mtp.empty()) << "drafts only follow a single sampled token";
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultRecordsPeerInReqCtx) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(52, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999}, "prefill-node-7");

  hook.UpdateAsyncResult({}, ctx);
  ASSERT_NE(req->req_ctx, nullptr);
  EXPECT_EQ((*req->req_ctx)["pd_v2_prefill_peer"], "prefill-node-7");
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultFailedStatusFails) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(53, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kFailed, {999});

  auto result = hook.UpdateAsyncResult({}, ctx);
  ASSERT_EQ(result.count(53), 1u);
  EXPECT_EQ(result[53].action, NextStepAction::kFailAndEnd);
  EXPECT_FALSE(req->pd_v2.awaiting_prefill);
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultEmptyTokensFails) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(54, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {});  // OK but no tokens

  auto result = hook.UpdateAsyncResult({}, ctx);
  ASSERT_EQ(result.count(54), 1u);
  EXPECT_EQ(result[54].action, NextStepAction::kFailAndEnd);
}

TEST(PdV2DecodeHookTest, UpdateAsyncResultPendingStopFails) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  ScheduleState state;
  auto req = MakeReq(55, 10);
  SubmitAndComplete(hook, conn, ctx, state, req, PdCompleteStatus::kOk, {999});
  req->pd_v2.pending_stop = true;  // user cancel / EDS timeout while waiting

  auto result = hook.UpdateAsyncResult({}, ctx);
  ASSERT_EQ(result.count(55), 1u);
  EXPECT_EQ(result[55].action, NextStepAction::kFailAndEnd);
  EXPECT_FALSE(req->pd_v2.pending_stop);  // reset by the terminal path
}

// ---- OnPrefillComplete trampoline edge cases ----

TEST(PdV2DecodeHookTest, OnPrefillCompleteNullCtxIsSafe) {
  PdPrefillMetrics metrics;
  // ctx == nullptr: logs an error and returns without dereferencing.
  PdV2DecodeHook::OnPrefillComplete(1, PdCompleteStatus::kOk, {1}, metrics, "peer", nullptr);
  SUCCEED();
}

TEST(PdV2DecodeHookTest, OnPrefillCompleteWithoutCallbackStillStashes) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);  // no SetAsyncTaskFinishedCallback -> async_callback_ is null
  ScheduleContext ctx;
  auto req = MakeReq(56, 10);
  hook.Process({req}, ctx);
  ASSERT_NE(conn->captured_cb, nullptr);
  PdPrefillMetrics metrics;
  conn->captured_cb(56, PdCompleteStatus::kOk, {999}, metrics, "peer:1", conn->captured_ctx);
  EXPECT_EQ(hook.PendingCountForTest(), 1u);  // stashed even with no wake callback
}

// ---- MakeWireSamplingConfig (private static; reached via -fno-access-control) ----

TEST(PdV2DecodeHookTest, MakeWireSamplingConfigPinsOneTokenWithPtp) {
  SamplingConfig sc;
  sc.topk = 5;
  sc.topp = 0.9f;
  sc.temperature = 0.7f;
  sc.repetition_penalty = 1.1f;
  sc.ptp_token_num = 3;
  sc.stop_token_ids = {2, 3};
  sc.structural_tag = R"({"type":"structural_tag","format":{"type":"const_string","value":""}})";
  auto w = PdV2DecodeHook::MakeWireSamplingConfig(sc);
  // PTP placeholders are not sampled tokens: Prefill samples exactly one.
  EXPECT_EQ(w.max_new_tokens, 1);
  EXPECT_EQ(w.topk, 5);
  EXPECT_FLOAT_EQ(w.topp, 0.9f);
  EXPECT_EQ(w.ptp_token_num, 3);
  EXPECT_EQ(w.stop_token_ids, (std::vector<int32_t>{2, 3}));
  EXPECT_EQ(w.structural_tag, sc.structural_tag);
}

TEST(PdV2DecodeHookTest, MakeWireSamplingConfigPtpUnsetPinsOneToken) {
  SamplingConfig sc;
  sc.ptp_token_num = -1;  // "use global default" is passed through untouched
  auto w = PdV2DecodeHook::MakeWireSamplingConfig(sc);
  EXPECT_EQ(w.max_new_tokens, 1);
  EXPECT_EQ(w.ptp_token_num, -1);
}

// ---- Release wiring on request destruction ----

TEST(PdV2DecodeHookTest, SubmitRegistersReleaseOnDestroy) {
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(60, 50);
  hook.Process({req}, ctx);
  EXPECT_EQ(conn->submit_calls, 1);
  EXPECT_EQ(conn->release_calls, 0);
  // Dropping the InferRequest fires the AddOnDestroy hook -> connector->Release.
  req.reset();
  EXPECT_EQ(conn->release_calls, 1);
}

// ---- SWA / compressor-state (DSV4-attn) submit payload ----

namespace {

// RAII: inject use_dsv4_attn=true into the Environment singleton and restore
// the previous config on scope exit (other tests in this binary read it).
class ScopedDsv4AttnConfig {
 public:
  explicit ScopedDsv4AttnConfig(bool use_dsv4_attn) {
    auto env = Singleton<Environment>::GetInstance();
    prev_ = env->GetBaseModelConfig();
    auto mc = std::make_shared<DeepSeekV4Config>();
    if (use_dsv4_attn) {
      mc->dsv4_attn = &mc->dsv4_attn_config;
    }
    env->SetBaseModelConfig(mc);
  }
  ~ScopedDsv4AttnConfig() { Singleton<Environment>::GetInstance()->SetBaseModelConfig(prev_); }

 private:
  std::shared_ptr<BaseModelConfig> prev_;
};

}  // namespace

// A request with SWA blocks on a non-DSV4-attn model: the swa_c128 payload
// still carries the SWA block ids (the hook does not gate on model type),
// and the prefix hints flow through unchanged.
TEST(PdV2DecodeHookTest, SubmitCarriesSwaBlocksNonDsv4) {
  ScopedDsv4AttnConfig dsv4(/*use_dsv4_attn=*/false);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(70, 50);
  req->swa_kv_cache_blocks = {5, 6};
  req->swa_kv_cache_block_idx_offsets = {0, 1};
  req->prefix_cache_len = 16;  // 1 block of 16 -> cached_block_count=1, swa_cached=1
  auto result = hook.Process({req}, ctx);
  ASSERT_EQ(conn->submit_calls, 1);
  EXPECT_EQ(conn->last_swa_c128.swa_kv_block_ids, (std::vector<int>{5, 6}));
  EXPECT_EQ(conn->last_swa_c128.swa_cached_block_count, 1u);
  EXPECT_EQ(conn->last_cached_block_count, 1u);
  EXPECT_EQ(conn->last_decode_prefix_cache_offset, 16u);
}

// DSV4-attn 模型：prefix cache 复用【开启】（历史上的强制归零已被移除）—— hook 原样透传前缀
// 提示，让 peer Prefill 跳过 Decode 已持有的 block：prefix_cache_len=16 token →
// cached_block_count=1 / decode_prefix_cache_offset=16，SWA 跳过块数则由（本测试环境未裁剪、
// W=0 的）offsets 推导得出。
TEST(PdV2DecodeHookTest, SubmitDsv4ReportsPrefixHintsAsIs) {
  ScopedDsv4AttnConfig dsv4(/*use_dsv4_attn=*/true);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(71, 50);
  req->swa_kv_cache_blocks = {7, 8, 9};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};
  req->prefix_cache_len = 16;  // 16 tokens / block_token_num 16 → 1 cached block
  auto result = hook.Process({req}, ctx);
  ASSERT_EQ(conn->submit_calls, 1);
  // SWA block ids carried (no trim in this test env: SwaWindowBlockNum()==0)...
  EXPECT_EQ(conn->last_swa_c128.swa_kv_block_ids, (std::vector<int>{7, 8, 9}));
  EXPECT_EQ(conn->last_swa_c128.swa_block_idx_offsets, (std::vector<uint32_t>{0, 1, 2}));
  // ...with the prefix/skip hints reported as-is (no force-zero).
  EXPECT_EQ(conn->last_swa_c128.swa_cached_block_count, 1u);
  EXPECT_EQ(conn->last_cached_block_count, 1u);
  EXPECT_EQ(conn->last_decode_prefix_cache_offset, 16u);
}

// Non-DSV4 model with no SWA blocks: the swa_c128 payload is empty and the
// connector treats the request as a plain FA-only transfer.
TEST(PdV2DecodeHookTest, SubmitNonDsv4NoSwaLeavesPayloadEmpty) {
  ScopedDsv4AttnConfig dsv4(/*use_dsv4_attn=*/false);
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(72, 50);
  hook.Process({req}, ctx);
  ASSERT_EQ(conn->submit_calls, 1);
  EXPECT_TRUE(conn->last_swa_c128.swa_kv_block_ids.empty());
  EXPECT_EQ(conn->last_swa_c128.swa_cached_block_count, 0u);
  EXPECT_EQ(conn->last_swa_c128.decode_compressor_slot_ids.empty(), true);
}

// ---- SWA 尾部收敛：派发前的 DropUnbackedSwaBlocks 调用 ----
//
// SwaWindowBlockNum() 每次实时读 Environment 的 CacheManagerConfig：默认配置下
// sliding_window_size == 0 ⇒ W == 0 ⇒ 裁剪分支永不进入（上面几个用例正是在该环境下固定
// 「不裁剪」的行为）。这里用 ScopedSwaWindowConfig 注入 W > 0 的配置来覆盖该分支。

namespace {
using ::testing::_;
using ::testing::Invoke;

// RAII: inject an SWA window config (sliding_window_size / block_token_num) and
// restore the previous one on scope exit (other tests share the Environment
// singleton).
class ScopedSwaWindowConfig {
 public:
  ScopedSwaWindowConfig(size_t sliding_window_size, size_t block_token_num) {
    auto env = Singleton<Environment>::GetInstance();
    env->GetCacheManagerConfig(prev_);
    CacheManagerConfig cfg = prev_;
    cfg.sliding_window_size = sliding_window_size;
    cfg.block_token_num = block_token_num;
    env->SetCacheManagerConfig(cfg);
  }
  ~ScopedSwaWindowConfig() { Singleton<Environment>::GetInstance()->SetCacheManagerConfig(prev_); }

 private:
  CacheManagerConfig prev_;
};

// CacheManagerInterface stand-in whose DropUnbackedSwaBlocks has real semantics:
// it records the call and (on success) rebuilds the two arrays the way the real
// prefix / direct managers do — keeping the tail window and dropping every entry
// bound to an FA block below keep_start_block_idx. Only the methods the hook
// reaches are meaningful; the rest are stubs so the abstract base can be built.
class SwaTrimCacheManager : public CacheManagerInterface {
 public:
  MOCK_METHOD(void, InitializeCachedBlocks, (), (override));
  MOCK_METHOD(std::shared_ptr<BlockAllocatorGroupInterface>, GetBlockAllocatorGroup, (), (const, override));
  MOCK_METHOD(size_t, GetUsableBlockNumber, (), (override));
  MOCK_METHOD(size_t, GetHostFreeBlockNumber, (), (override));
  MOCK_METHOD(size_t, GetUsedBlockNumber, (), (override));
  MOCK_METHOD(size_t, GetRequestStepBlockNumber, (int64_t, size_t, size_t), (override));
  MOCK_METHOD(size_t, GetRequestStepBlockNumberForOneNextToken, (int64_t), (override));
  MOCK_METHOD(size_t, GetRequestUsableBlockNumber, (int64_t), (override));
  MOCK_METHOD(Status, GetRequestPrefixBlockNumber,
              (int64_t, const std::vector<int>&, size_t, size_t&, size_t&, size_t&), (override));
  MOCK_METHOD(Status, GetRequestPrefixBlockNumberBeforeRemoteCacheLoading,
              (int64_t, const std::vector<int>&, size_t, size_t&, size_t&, size_t&, size_t&, size_t&, size_t&),
              (override));
  MOCK_METHOD(Status, AllocateBlocksForRemoteCache,
              (int64_t, std::vector<int>&, size_t, size_t, std::vector<int>&, std::vector<int>&), (override));
  MOCK_METHOD(Status, ConfirmRemoteCacheLoadingResult,
              (int64_t, const std::vector<int>&, size_t, const std::vector<size_t>&), (override));
  MOCK_METHOD(Status, AllocateRequestBlocks,
              (int64_t, size_t, std::vector<int>&, std::vector<int>&, std::vector<size_t>&, int&), (override));
  MOCK_METHOD(void, UpdateFlexibleCache,
              (int64_t, const std::vector<int>&, int, std::vector<FlexibleCachedCopyTask>&, size_t&), (override));
  MOCK_METHOD(Status, UpdateRequestTokens,
              (int64_t, const std::vector<int>&, size_t, std::vector<int>&, bool&, std::vector<int>&,
               std::vector<size_t>&, bool),
              (override));
  MOCK_METHOD(Status, DropUnbackedSwaBlocks, (int64_t, size_t, std::vector<int>&, std::vector<size_t>&), (override));
  MOCK_METHOD(void, BeginSwaPutHold, (int64_t), (override));
  MOCK_METHOD(void, EndSwaPutHold, (int64_t), (override));
  MOCK_METHOD(void, DestroyFinishedRequest, (int64_t), (override));
  MOCK_METHOD(bool, IsPrefixCachingEnabled, (), (override));
  MOCK_METHOD(void, AddBatchShared, (int64_t, const std::vector<int>&, size_t, size_t, size_t, std::vector<int64_t>&),
              (override));
  MOCK_METHOD(void, ClearBatchShared, (), (override));

  // Install the default action: record + (on success) rebuild the tail window /
  // (when fail_drop) report failure so the hook takes the fallback branch.
  void InstallDefaults() {
    ON_CALL(*this, DropUnbackedSwaBlocks(_, _, _, _))
        .WillByDefault(Invoke([this](int64_t req_id, size_t keep_start_block_idx, std::vector<int>& swa_req_block_ids,
                                     std::vector<size_t>& swa_block_idx_offsets) -> Status {
          ++drop_calls;
          last_req_id = req_id;
          last_keep_start = keep_start_block_idx;
          if (fail_drop) return Status(RET_RUNTIME_FAILED, "mock DropUnbackedSwaBlocks failure");
          std::vector<int> kept_ids;
          std::vector<size_t> kept_offsets;
          for (size_t i = 0; i < swa_block_idx_offsets.size(); ++i) {
            if (swa_block_idx_offsets[i] >= keep_start_block_idx) {
              kept_ids.push_back(swa_req_block_ids[i]);
              kept_offsets.push_back(swa_block_idx_offsets[i]);
            }
          }
          swa_req_block_ids = std::move(kept_ids);
          swa_block_idx_offsets = std::move(kept_offsets);
          return Status();
        }));
  }

  int drop_calls = 0;
  int64_t last_req_id = -1;
  size_t last_keep_start = 0;
  bool fail_drop = false;
};

}  // namespace

// 6 个 SWA block、W=3：只保留尾部 3 块（keep_start = offsets[6-3] = 3），前缀 3 块的
// 绑定交给 cache manager 释放，且下发 wire 的 swa_c128 是【裁剪后】的尾部窗口 ——
// ids 与 FA 索引一一对应（Prefill 端按索引配对的唯一依据）。
TEST(PdV2DecodeHookTest, SubmitTrimsSwaTailBeyondWindow) {
  ScopedSwaWindowConfig swa_cfg(/*sliding_window_size=*/32, /*block_token_num=*/16);  // W = ceil(32/16)+1 = 3
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(80, 50);
  auto cache = std::make_shared<SwaTrimCacheManager>();
  cache->InstallDefaults();
  req->cache_manager = cache;
  req->swa_kv_cache_blocks = {10, 11, 12, 13, 14, 15};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2, 3, 4, 5};

  auto result = hook.Process({req}, ctx);

  ASSERT_EQ(result.count(80), 1u);
  EXPECT_EQ(result[80].action, NextStepAction::kWaitAsyncResult);
  EXPECT_EQ(cache->drop_calls, 1);
  EXPECT_EQ(cache->last_req_id, 80);
  EXPECT_EQ(cache->last_keep_start, 3u);
  ASSERT_EQ(conn->submit_calls, 1);
  // wire 带的是裁剪后的尾部窗口；FA block 0/1/2 的 SWA 绑定已被释放。
  EXPECT_EQ(conn->last_swa_c128.swa_kv_block_ids, (std::vector<int>{13, 14, 15}));
  EXPECT_EQ(conn->last_swa_c128.swa_block_idx_offsets, (std::vector<uint32_t>{3, 4, 5}));
  // 出参已回写到请求上（后续 decode step 不能再引用被释放的 SWA block）。
  EXPECT_EQ(req->swa_kv_cache_blocks, (std::vector<int>{13, 14, 15}));
  EXPECT_EQ(req->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{3, 4, 5}));
}

// 总量正好等于 W（3 == 3）：不触发裁剪（条件要求 swa_total_before > W），全量下发。
TEST(PdV2DecodeHookTest, SubmitKeepsSwaTailWhenWithinWindow) {
  ScopedSwaWindowConfig swa_cfg(32, 16);  // W = 3
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(81, 50);
  auto cache = std::make_shared<SwaTrimCacheManager>();
  cache->InstallDefaults();
  req->cache_manager = cache;
  req->swa_kv_cache_blocks = {20, 21, 22};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};

  auto result = hook.Process({req}, ctx);

  ASSERT_EQ(result.count(81), 1u);
  EXPECT_EQ(cache->drop_calls, 0);  // 未进入裁剪分支
  EXPECT_EQ(conn->last_swa_c128.swa_kv_block_ids, (std::vector<int>{20, 21, 22}));
  EXPECT_EQ(conn->last_swa_c128.swa_block_idx_offsets, (std::vector<uint32_t>{0, 1, 2}));
}

// W > 0 但请求没有 cache manager（例如该部署未启用 cache manager）：跳过裁剪，
// 请求照常下发（不是错误路径）。
TEST(PdV2DecodeHookTest, SubmitSkipsSwaTrimWithoutCacheManager) {
  ScopedSwaWindowConfig swa_cfg(32, 16);  // W = 3
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(83, 50);  // cache_manager 保持 nullptr
  req->swa_kv_cache_blocks = {40, 41, 42, 43};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2, 3};

  auto result = hook.Process({req}, ctx);

  ASSERT_EQ(result.count(83), 1u);
  EXPECT_EQ(result[83].action, NextStepAction::kWaitAsyncResult);
  EXPECT_EQ(conn->last_swa_c128.swa_kv_block_ids, (std::vector<int>{40, 41, 42, 43}));
}

// DropUnbackedSwaBlocks 失败 ⇒ 退化为全量 SWA 传输（功能仍正确，只是传输量回到优化前），
// 请求【不阻断】：仍 kWaitAsyncResult，且 wire 上 ids/offsets 依然一一对应。
TEST(PdV2DecodeHookTest, SubmitFallsBackToFullSwaTransferOnTrimFailure) {
  ScopedSwaWindowConfig swa_cfg(32, 16);  // W = 3
  auto conn = MakeConnector();
  auto hook = MakeHook(conn);
  ScheduleContext ctx;
  auto req = MakeReq(82, 50);
  auto cache = std::make_shared<SwaTrimCacheManager>();
  cache->InstallDefaults();
  cache->fail_drop = true;
  req->cache_manager = cache;
  req->swa_kv_cache_blocks = {30, 31, 32, 33};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2, 3};

  auto result = hook.Process({req}, ctx);

  ASSERT_EQ(result.count(82), 1u);
  EXPECT_EQ(result[82].action, NextStepAction::kWaitAsyncResult);
  EXPECT_EQ(cache->drop_calls, 1);
  // 裁剪失败 ⇒ 入参未被重建，wire 原样带全量 4 块。
  EXPECT_EQ(conn->last_swa_c128.swa_kv_block_ids, (std::vector<int>{30, 31, 32, 33}));
  EXPECT_EQ(conn->last_swa_c128.swa_block_idx_offsets, (std::vector<uint32_t>{0, 1, 2, 3}));
}

}  // namespace pd_v2
}  // namespace ksana_llm
