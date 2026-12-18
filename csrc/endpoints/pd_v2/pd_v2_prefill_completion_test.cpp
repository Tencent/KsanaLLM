/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Unit test for PdV2PrefillCompletion. Drives the two completion gates
// (barrier report + sampler/token ready) against a fake PdV2ConnectorInterface
// and locally constructed Request objects. Relies on -fno-access-control
// (set by the cpp_test cmake macro) to reach the private static helpers
// DoSendPrefillComplete / TryCompleteUnlocked / OnRequestFinished directly.
#include "endpoints/pd_v2/pd_v2_prefill_completion.h"

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "pd_v2/public/pd_v2_connector.h"
#include "pd_v2/public/pd_v2_types.h"
#include "utils/request.h"
#include "utils/waiter.h"

namespace ksana_llm {
namespace pd_v2 {
namespace {

// Records every SendPrefillComplete so tests can assert the completion
// chokepoint fired with the expected status/tokens. All other interface
// methods are no-op (engine/executor surfaces unused by the completion path).
class FakeConnector : public PdV2ConnectorInterface {
 public:
  Status Initialize(const PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }
  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }
  bool CanAccept(uint64_t, uint32_t) override { return true; }
  Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&, const SamplingConfigWire&,
                              const DecodeTopologyLite&, PdRequestCompleteCb, void*) override {
    return Status();
  }
  Status Release(uint64_t req_id) override {
    ++release_calls;
    last_release_req_id = req_id;
    return Status();
  }
  void RegisterIncomingHook(PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string& peer_addr, uint64_t req_id, PdCompleteStatus status,
                             const std::vector<int>& generated_tokens, const PeerHealth& snapshot,
                             const PdPrefillMetrics& prefill_metrics) override {
    ++send_calls;
    last_peer_addr = peer_addr;
    last_req_id = req_id;
    last_status = status;
    last_tokens = generated_tokens;
    last_health = snapshot;
    last_metrics = prefill_metrics;
    return send_status;
  }

  int send_calls = 0;
  int release_calls = 0;
  uint64_t last_release_req_id = 0;
  std::string last_peer_addr;
  uint64_t last_req_id = 0;
  PdCompleteStatus last_status = PdCompleteStatus::kOk;
  std::vector<int> last_tokens;
  PeerHealth last_health;
  PdPrefillMetrics last_metrics;
  Status send_status = Status();
};

std::shared_ptr<Request> MakeRequest(int64_t req_id, std::vector<int> input_tokens) {
  return std::make_shared<Request>(req_id, std::move(input_tokens), SamplingConfig{});
}

// Append generated tokens past the prompt so OnRequestFinished extracts a
// non-empty generated-token suffix (output_tokens references output_group[0],
// initialized to the input tokens by the Request ctor).
void AppendGenerated(const std::shared_ptr<Request>& req, const std::vector<int>& gen) {
  for (int t : gen) req->output_tokens.push_back(t);
}

PdV2PrefillCompletion::Deps MakeDeps(std::shared_ptr<FakeConnector> conn,
                                     std::function<PeerHealth()> snapshot_fn = {}) {
  PdV2PrefillCompletion::Deps deps;
  deps.connector = std::move(conn);
  deps.snapshot_fn = std::move(snapshot_fn);
  return deps;
}

}  // namespace

class PdV2PrefillCompletionTest : public ::testing::Test {
 protected:
  std::shared_ptr<FakeConnector> conn_ = std::make_shared<FakeConnector>();
};

// Admit bookkeeping: alive + admitted counters move, completed stays 0.
TEST_F(PdV2PrefillCompletionTest, AdmitTracksState) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(1, {10, 11, 12});
  c.Admit(1, req, "decode:1", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);
  EXPECT_EQ(c.NumAdmittedForTest(), 1u);
  EXPECT_EQ(c.NumAliveForTest(), 1u);
  EXPECT_EQ(c.NumCompletedForTest(), 0u);
}

// OnBarrierDone for a req_id never admitted: warns and returns, no state change.
TEST_F(PdV2PrefillCompletionTest, OnBarrierDoneUnknownReqIsNoop) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  c.OnBarrierDone(999, 0);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
  EXPECT_EQ(conn_->send_calls, 0);
}

// expected_barrier_reports=2: first report does not complete the barrier gate;
// tokens gate still open so no send.
TEST_F(PdV2PrefillCompletionTest, BarrierPartialDoesNotComplete) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(2, {1, 2});
  c.Admit(2, req, "decode:2", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/2);
  c.OnBarrierDone(2, 0);
  EXPECT_EQ(conn_->send_calls, 0);
  EXPECT_EQ(c.NumAliveForTest(), 1u);
  // Second report closes the barrier gate, but tokens gate still open.
  c.OnBarrierDone(2, 0);
  EXPECT_EQ(conn_->send_calls, 0);
  EXPECT_EQ(c.NumAliveForTest(), 1u);
}

// Non-zero barrier status marks the aggregated barrier_status as failed.
TEST_F(PdV2PrefillCompletionTest, BarrierFailStatusAggregates) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(3, {1, 2, 3});
  c.Admit(3, req, "decode:3", 1, 1);
  c.OnBarrierDone(3, /*status=*/1);  // barrier_done, but tokens not ready -> no send
  EXPECT_EQ(conn_->send_calls, 0);
  // Now fire tokens gate (OK output) -> completes, but final status is kFailed
  // because barrier_status aggregated a failure.
  AppendGenerated(req, {77});
  auto cb = c.MakeRequestFinishedCallback(3);
  cb();
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
  EXPECT_EQ(c.NumCompletedForTest(), 1u);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
}

// Barrier-first then tokens: send fires on the tokens-ready callback.
TEST_F(PdV2PrefillCompletionTest, BarrierFirstThenTokensCompletes) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(4, {5, 6, 7});
  AppendGenerated(req, {100, 101});
  c.Admit(4, req, "decode:4", 1, 1);
  c.OnBarrierDone(4, 0);
  EXPECT_EQ(conn_->send_calls, 0);  // tokens gate still open
  auto cb = c.MakeRequestFinishedCallback(4);
  cb();
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kOk);
  EXPECT_EQ(conn_->last_tokens, (std::vector<int>{100, 101}));
  EXPECT_EQ(conn_->last_peer_addr, "decode:4");
  EXPECT_EQ(conn_->last_req_id, 4u);
}

// Tokens-first then barrier: send fires on the barrier-done call.
TEST_F(PdV2PrefillCompletionTest, TokensFirstThenBarrierCompletes) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(5, {9});
  AppendGenerated(req, {200});
  c.Admit(5, req, "decode:5", 1, 1);
  auto cb = c.MakeRequestFinishedCallback(5);
  cb();
  EXPECT_EQ(conn_->send_calls, 0);  // barrier gate still open
  c.OnBarrierDone(5, 0);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kOk);
  EXPECT_EQ(conn_->last_tokens, (std::vector<int>{200}));
}

// finish_status not OK: tokens gate AND barrier gate are both force-set, so a
// single callback completes with kFailed.
TEST_F(PdV2PrefillCompletionTest, RequestFinishedWithFailedStatus) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(6, {1, 2, 3});
  req->finish_status = Status(RET_RUNTIME_FAILED, "boom");
  c.Admit(6, req, "decode:6", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/3);
  auto cb = c.MakeRequestFinishedCallback(6);
  cb();
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
  EXPECT_EQ(c.NumCompletedForTest(), 1u);
}

// finish_status OK but output_tokens == input (no generated suffix): token gate
// flags kFailed (empty tokens), completes kFailed once barrier closes.
TEST_F(PdV2PrefillCompletionTest, RequestFinishedEmptyOutputIsFailed) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(7, {1, 2, 3});  // no AppendGenerated
  c.Admit(7, req, "decode:7", 1, 1);
  c.OnBarrierDone(7, 0);
  auto cb = c.MakeRequestFinishedCallback(7);
  cb();
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
  EXPECT_TRUE(conn_->last_tokens.empty());
}

// Callback after the completion object is destroyed: weak_ptr lock fails, no
// crash, no send.
TEST_F(PdV2PrefillCompletionTest, CallbackAfterDestroyIsSafe) {
  std::function<void()> cb;
  {
    auto c = std::make_shared<PdV2PrefillCompletion>(MakeDeps(conn_));
    auto req = MakeRequest(8, {1});
    AppendGenerated(req, {2});
    c->Admit(8, req, "decode:8", 1, 1);
    cb = c->MakeRequestFinishedCallback(8);
  }  // c destroyed -> SharedState weak_ptr expires
  cb();  // must not crash
  EXPECT_EQ(conn_->send_calls, 0);
}

// Callback for a req_id not present in the alive table: warns and drops.
TEST_F(PdV2PrefillCompletionTest, CallbackForUnknownReqDropped) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(9, {1, 2});
  c.Admit(9, req, "decode:9", 1, 1);
  auto cb = c.MakeRequestFinishedCallback(/*req_id=*/4242);  // different id
  cb();
  EXPECT_EQ(conn_->send_calls, 0);
  EXPECT_EQ(c.NumAliveForTest(), 1u);  // req 9 still alive
}

// snapshot_fn provided: DoSendPrefillComplete fills health from it.
TEST_F(PdV2PrefillCompletionTest, SnapshotFnSuppliesHealth) {
  bool called = false;
  auto snapshot = [&called]() {
    called = true;
    PeerHealth h;
    h.healthy = true;
    h.free_kv_blocks = 123;
    return h;
  };
  PdV2PrefillCompletion c(MakeDeps(conn_, snapshot));
  auto req = MakeRequest(10, {1});
  AppendGenerated(req, {2});
  c.Admit(10, req, "decode:10", 1, 1);
  c.OnBarrierDone(10, 0);
  c.MakeRequestFinishedCallback(10)();
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_TRUE(called);
  EXPECT_EQ(conn_->last_health.free_kv_blocks, 123u);
}

// SendPrefillComplete returning an error hits the warning branch (no throw).
TEST_F(PdV2PrefillCompletionTest, SendFailureIsLogged) {
  conn_->send_status = Status(RET_RUNTIME_FAILED, "send failed");
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(11, {1});
  AppendGenerated(req, {2});
  c.Admit(11, req, "decode:11", 1, 1);
  c.OnBarrierDone(11, 0);
  c.MakeRequestFinishedCallback(11)();
  EXPECT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(c.NumCompletedForTest(), 1u);
}

// ---- Direct calls into private static helpers (via -fno-access-control) ----

// DoSendPrefillComplete fallback: status kOk + empty tokens + non-null request
// pulls tokens from request->output_tokens.
TEST_F(PdV2PrefillCompletionTest, DoSendFallbackPullsOutputTokens) {
  auto req = MakeRequest(12, {1, 2});
  req->output_tokens.push_back(3);  // output_tokens = {1,2,3}
  PdV2PrefillCompletion::DoSendPrefillComplete(conn_, /*snapshot_fn=*/{}, req, "decode:12", PdCompleteStatus::kOk,
                                               /*tokens=*/{}, 12);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_tokens, (std::vector<int>{1, 2, 3}));
  // No snapshot_fn + kOk -> health.healthy derived true.
  EXPECT_TRUE(conn_->last_health.healthy);
}

// DoSendPrefillComplete on kOk ships the drafts Prefill proposed, so Decode can
// verify them on its first step instead of starting speculation a step late.
TEST_F(PdV2PrefillCompletionTest, DoSendForwardsDraftTokensOnOk) {
  auto req = MakeRequest(31, {1, 2});
  req->output_tokens.push_back(3);
  req->pd_v2_prefill_draft_tokens = {41, 42};
  req->prefix_cache_hit_tokens = 7;
  PdV2PrefillCompletion::DoSendPrefillComplete(conn_, /*snapshot_fn=*/{}, req, "decode:31", PdCompleteStatus::kOk,
                                               /*tokens=*/{}, 31);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_metrics.draft_tokens, (std::vector<int>{41, 42}));
  EXPECT_EQ(conn_->last_metrics.prefix_cache_hit_tokens, 7);
}

// A failed request carries no tokens and no drafts (Decode drops both), but its
// timing still travels so Decode's access log can show where the time went.
TEST_F(PdV2PrefillCompletionTest, DoSendFailedStatusKeepsTimingDropsDrafts) {
  auto req = MakeRequest(32, {1, 2});
  req->output_tokens.push_back(3);
  req->pd_v2_prefill_draft_tokens = {41, 42};
  req->prefix_cache_hit_tokens = 5;
  req->timestamp_in_us = 1000;
  req->scheduled_time_us.store(1500);
  req->finish_time_us.store(2200);
  PdV2PrefillCompletion::DoSendPrefillComplete(conn_, /*snapshot_fn=*/{}, req, "decode:32", PdCompleteStatus::kFailed,
                                               /*tokens=*/{}, 32);
  ASSERT_EQ(conn_->send_calls, 1);
  // Not kOk: neither the output-token fallback nor the drafts run.
  EXPECT_TRUE(conn_->last_tokens.empty());
  EXPECT_TRUE(conn_->last_metrics.draft_tokens.empty());
  // Timing and prefix-cache numbers are still reported.
  EXPECT_EQ(conn_->last_metrics.prefix_cache_hit_tokens, 5);
  EXPECT_EQ(conn_->last_metrics.queue_us, 500u);   // scheduled - arrive
  EXPECT_EQ(conn_->last_metrics.compute_us, 700u);  // finish - scheduled
  EXPECT_FALSE(conn_->last_health.healthy);
}

// An unfinished stage reports 0 rather than a wrapped-around duration.
TEST_F(PdV2PrefillCompletionTest, DoSendZeroTimestampsYieldZeroDurations) {
  auto req = MakeRequest(33, {1});
  req->output_tokens.push_back(2);
  req->timestamp_in_us = 1000;
  // scheduled_time_us / finish_time_us left at 0: the request never got that far.
  PdV2PrefillCompletion::DoSendPrefillComplete(conn_, /*snapshot_fn=*/{}, req, "decode:33", PdCompleteStatus::kOk,
                                               /*tokens=*/{}, 33);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_metrics.queue_us, 0u);
  EXPECT_EQ(conn_->last_metrics.compute_us, 0u);
  EXPECT_EQ(conn_->last_metrics.send_us, 0u);
}

// DoSendPrefillComplete with a null connector must not crash and not send.
TEST_F(PdV2PrefillCompletionTest, DoSendNullConnectorIsSafe) {
  auto req = MakeRequest(13, {1});
  PdV2PrefillCompletion::DoSendPrefillComplete(/*connector=*/nullptr, /*snapshot_fn=*/{}, req, "decode:13",
                                               PdCompleteStatus::kOk, {9}, 13);
  EXPECT_EQ(conn_->send_calls, 0);
}

// DoSendPrefillComplete with a null request + failed status: no fallback, health
// derived from status (unhealthy), still sends.
TEST_F(PdV2PrefillCompletionTest, WorkerKvDoneFailureSendsKFailed) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(20, {1});
  AppendGenerated(req, {9});
  c.Admit(20, req, "decode:20", /*expected_node_reports=*/2, /*expected_local_barrier_reports=*/1);
  c.OnBarrierDone(20, 0);
  c.MakeRequestFinishedCallback(20)();
  EXPECT_EQ(conn_->send_calls, 0);
  c.OnWorkerKvDone(20, /*node_rank=*/1, /*status=*/1);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
}

// PP=3: a replayed kv-done from stage 1 must not stand in for stage 2. Only once
// every distinct stage has reported may the barrier close.
TEST_F(PdV2PrefillCompletionTest, DuplicatedWorkerKvDoneDoesNotCloseBarrier) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(24, {1});
  AppendGenerated(req, {9});
  c.Admit(24, req, "decode:24", /*expected_node_reports=*/3, /*expected_local_barrier_reports=*/1);
  c.OnBarrierDone(24, 0);
  c.MakeRequestFinishedCallback(24)();
  c.OnWorkerKvDone(24, /*node_rank=*/1, /*status=*/0);
  c.OnWorkerKvDone(24, /*node_rank=*/1, /*status=*/0);
  EXPECT_EQ(conn_->send_calls, 0) << "stage 2 has not reported yet";
  EXPECT_EQ(c.NumAliveForTest(), 1u);
  c.OnWorkerKvDone(24, /*node_rank=*/2, /*status=*/0);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kOk);
}

// A worker must never report as rank 0 (the entry) or beyond the PP world size;
// such reports are dropped rather than counted toward the barrier.
TEST_F(PdV2PrefillCompletionTest, OutOfRangeWorkerNodeRankIgnored) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(25, {1});
  AppendGenerated(req, {9});
  c.Admit(25, req, "decode:25", /*expected_node_reports=*/2, /*expected_local_barrier_reports=*/1);
  c.MakeRequestFinishedCallback(25)();
  c.OnWorkerKvDone(25, /*node_rank=*/0, /*status=*/0);
  c.OnWorkerKvDone(25, /*node_rank=*/2, /*status=*/1);
  EXPECT_EQ(conn_->send_calls, 0);
  // The entry's own barrier still counts as rank 0, and rank 1 closes it; the
  // ignored out-of-range failure must not have leaked into the final status.
  c.OnBarrierDone(25, 0);
  c.OnWorkerKvDone(25, /*node_rank=*/1, /*status=*/0);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kOk);
}

TEST_F(PdV2PrefillCompletionTest, DoSendNullRequestFailedStatus) {
  PdV2PrefillCompletion::DoSendPrefillComplete(conn_, /*snapshot_fn=*/{}, /*request=*/nullptr, "decode:14",
                                               PdCompleteStatus::kFailed, {}, 14);
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
  EXPECT_FALSE(conn_->last_health.healthy);
}

// Before compute-finish, the KV-done window is NOT armed: even a tiny
// kv_done_timeout must not fire. Only the (here effectively infinite) admit
// backstop applies, so a long-queued/slow prefill is not spuriously failed.
TEST_F(PdV2PrefillCompletionTest, KvDoneTimeoutMeasuredFromComputeFinishNotAdmit) {
  auto deps = MakeDeps(conn_);
  deps.kv_done_timeout = std::chrono::milliseconds(80);
  deps.overall_timeout = std::chrono::milliseconds(100000);  // backstop effectively never
  PdV2PrefillCompletion c(std::move(deps));
  auto req = MakeRequest(21, {1, 2});
  c.Admit(21, req, "decode:21", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);
  // kv_done_timeout (80ms) elapsed since admit, but compute not finished -> no timeout.
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  EXPECT_EQ(conn_->send_calls, 0);
  EXPECT_EQ(c.NumAliveForTest(), 1u);
  // Compute finishes (tokens_ready) but barrier never closes -> KV window arms now.
  AppendGenerated(req, {99});
  c.MakeRequestFinishedCallback(21)();
  EXPECT_EQ(conn_->send_calls, 0);                              // barrier still open
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // > kv_done_timeout
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
}

// The default overall_timeout (milliseconds::max()) means "never": a sweep must not
// reap an in-flight entry whose compute has not finished yet.
TEST_F(PdV2PrefillCompletionTest, DefaultOverallTimeoutNeverFires) {
  PdV2PrefillCompletion c(MakeDeps(conn_));
  auto req = MakeRequest(26, {1, 2});
  c.Admit(26, req, "decode:26", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // > one sweep period
  EXPECT_EQ(conn_->send_calls, 0);
  EXPECT_EQ(c.NumAliveForTest(), 1u);
}

// If compute never finishes, the absolute admit backstop still reaps the entry.
TEST_F(PdV2PrefillCompletionTest, OverallBackstopFiresWhenComputeNeverFinishes) {
  auto deps = MakeDeps(conn_);
  deps.overall_timeout = std::chrono::milliseconds(80);
  deps.kv_done_timeout = std::chrono::milliseconds(100000);  // KV window effectively never
  PdV2PrefillCompletion c(std::move(deps));
  auto req = MakeRequest(22, {1, 2});
  c.Admit(22, req, "decode:22", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // > overall_timeout
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(conn_->last_status, PdCompleteStatus::kFailed);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
}

// Worker with a partial local barrier: the KV-done window (not the overall backstop)
// arms at the first local report, and expiry reports kFailed to the entry instead of
// silently dropping the entry. A worker never sends PrefillComplete itself.
TEST_F(PdV2PrefillCompletionTest, WorkerKvDoneTimeoutReportsFailureToEntry) {
  std::mutex reports_mu;
  std::vector<std::pair<uint64_t, uint8_t>> reports;
  auto deps = MakeDeps(conn_);
  deps.is_entry = false;
  deps.expected_local_barrier_reports = 2;
  deps.kv_done_timeout = std::chrono::milliseconds(80);
  deps.overall_timeout = std::chrono::milliseconds(100000);  // backstop effectively never
  deps.report_kv_done_fn = [&reports_mu, &reports](uint64_t req_id, uint8_t status) {
    std::lock_guard<std::mutex> lk(reports_mu);
    reports.emplace_back(req_id, status);
  };
  PdV2PrefillCompletion c(std::move(deps));
  c.OnBarrierDone(23, 0);  // 1/2 local reports; the second never arrives
  {
    std::lock_guard<std::mutex> lk(reports_mu);
    EXPECT_TRUE(reports.empty());
  }
  EXPECT_EQ(c.NumAliveForTest(), 1u);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // > kv_done_timeout
  std::lock_guard<std::mutex> lk(reports_mu);
  ASSERT_EQ(reports.size(), 1u);
  EXPECT_EQ(reports[0].first, 23u);
  EXPECT_EQ(reports[0].second, PdV2PrefillCompletion::kKvDoneFailedNotSettled);
  EXPECT_EQ(c.NumAliveForTest(), 1u);
  EXPECT_EQ(conn_->send_calls, 0);
}

TEST_F(PdV2PrefillCompletionTest, WorkerReportsTerminalFailureAfterTimedOutTransferSettles) {
  std::mutex reports_mu;
  std::vector<std::pair<uint64_t, uint8_t>> reports;
  auto deps = MakeDeps(conn_);
  deps.is_entry = false;
  deps.expected_local_barrier_reports = 2;
  deps.kv_done_timeout = std::chrono::milliseconds(80);
  deps.overall_timeout = std::chrono::milliseconds(100000);
  deps.report_kv_done_fn = [&reports_mu, &reports](uint64_t req_id, uint8_t status) {
    std::lock_guard<std::mutex> lk(reports_mu);
    reports.emplace_back(req_id, status);
  };
  PdV2PrefillCompletion c(std::move(deps));
  c.OnBarrierDone(24, 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // > kv_done_timeout
  c.OnBarrierDone(24, 0);                                       // late straggler
  c.OnBarrierDone(24, 0);
  std::lock_guard<std::mutex> lk(reports_mu);
  ASSERT_EQ(reports.size(), 2u);
  EXPECT_EQ(reports[0].second, PdV2PrefillCompletion::kKvDoneFailedNotSettled);
  EXPECT_EQ(reports[1].second, PdV2PrefillCompletion::kKvDoneFailed);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
}

// A worker reports each req_id to the entry at most once. The entry counts node
// reports without knowing which stage sent them, so a second report from the same
// stage would close its barrier gate before another stage's KV has landed.
TEST_F(PdV2PrefillCompletionTest, WorkerRepeatedBarrierDoneReportsOnce) {
  std::vector<std::pair<uint64_t, uint8_t>> reports;
  auto deps = MakeDeps(conn_);
  deps.is_entry = false;
  deps.expected_local_barrier_reports = 1;
  deps.report_kv_done_fn = [&reports](uint64_t req_id, uint8_t status) { reports.emplace_back(req_id, status); };
  PdV2PrefillCompletion c(std::move(deps));
  c.OnBarrierDone(30, 0);
  ASSERT_EQ(reports.size(), 1u);
  EXPECT_EQ(c.NumAliveForTest(), 0u);

  c.OnBarrierDone(30, 0);  // would previously re-create the entry and report again
  EXPECT_EQ(reports.size(), 1u);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
  EXPECT_EQ(c.NumAdmittedForTest(), 1u);
}

TEST_F(PdV2PrefillCompletionTest, WorkerTimeoutReportDoesNotReplaceTerminalBarrierReport) {
  std::mutex reports_mu;
  std::vector<std::pair<uint64_t, uint8_t>> reports;
  auto deps = MakeDeps(conn_);
  deps.is_entry = false;
  deps.expected_local_barrier_reports = 2;
  deps.kv_done_timeout = std::chrono::milliseconds(80);
  deps.overall_timeout = std::chrono::milliseconds(100000);
  deps.report_kv_done_fn = [&reports_mu, &reports](uint64_t req_id, uint8_t status) {
    std::lock_guard<std::mutex> lk(reports_mu);
    reports.emplace_back(req_id, status);
  };
  PdV2PrefillCompletion c(std::move(deps));
  c.OnBarrierDone(31, 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // > kv_done_timeout
  {
    std::lock_guard<std::mutex> lk(reports_mu);
    ASSERT_EQ(reports.size(), 1u);
    EXPECT_EQ(reports[0].second, PdV2PrefillCompletion::kKvDoneFailedNotSettled);
  }

  c.OnBarrierDone(31, 0);  // the missing TP rank finally reports
  EXPECT_EQ(c.NumAliveForTest(), 0u);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  std::lock_guard<std::mutex> lk(reports_mu);
  ASSERT_EQ(reports.size(), 2u);
  EXPECT_EQ(reports[1].second, PdV2PrefillCompletion::kKvDoneFailed);
}

// ========================= kv_settle (Prefill KV block hold) =========================

class PdV2PrefillKvSettleTest : public PdV2PrefillCompletionTest {
 protected:
  PdV2PrefillCompletion::Deps MakeSettleDeps() {
    auto deps = MakeDeps(conn_);
    deps.on_kv_settled_fn = [this](uint64_t req_id) {
      std::lock_guard<std::mutex> lk(settled_mu_);
      settled_.push_back(req_id);
    };
    return deps;
  }
  std::vector<uint64_t> Settled() {
    std::lock_guard<std::mutex> lk(settled_mu_);
    return settled_;
  }

  std::mutex settled_mu_;
  std::vector<uint64_t> settled_;
};

TEST_F(PdV2PrefillKvSettleTest, KvSettleFiresAfterAllLocalReports) {
  PdV2PrefillCompletion c(MakeSettleDeps());
  auto req = MakeRequest(40, {1});
  c.Admit(40, req, "decode:40", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/2);
  c.OnBarrierDone(40, 0);
  EXPECT_TRUE(Settled().empty());
  c.OnBarrierDone(40, 0);
  EXPECT_EQ(Settled(), std::vector<uint64_t>({40}));
  c.OnBarrierDone(40, 0);  // straggler after settle
  EXPECT_EQ(Settled().size(), 1u);
}

TEST_F(PdV2PrefillKvSettleTest, KvSettleWaitsForWorkerNodes) {
  PdV2PrefillCompletion c(MakeSettleDeps());
  auto req = MakeRequest(41, {1});
  c.Admit(41, req, "decode:41", /*expected_node_reports=*/2, /*expected_local_barrier_reports=*/1);
  c.OnBarrierDone(41, 0);
  EXPECT_TRUE(Settled().empty());
  c.OnWorkerKvDone(41, /*node_rank=*/5, /*status=*/0);  // out of range
  c.OnWorkerKvDone(41, /*node_rank=*/0, /*status=*/0);  // entry rank is never a worker
  EXPECT_TRUE(Settled().empty());
  c.OnWorkerKvDone(41, /*node_rank=*/1, PdV2PrefillCompletion::kKvDoneFailedNotSettled);
  EXPECT_TRUE(Settled().empty());
  c.OnWorkerKvDone(41, /*node_rank=*/1, PdV2PrefillCompletion::kKvDoneFailed);
  EXPECT_EQ(Settled(), std::vector<uint64_t>({41}));
  c.OnWorkerKvDone(41, /*node_rank=*/1, /*status=*/0);  // duplicate
  EXPECT_EQ(Settled().size(), 1u);
}

// The failure branch of OnRequestFinished erases alive before the barrier lands;
// the settle signal must still fire once the KV has actually left.
TEST_F(PdV2PrefillKvSettleTest, KvSettleSurvivesAliveEraseOnFailure) {
  PdV2PrefillCompletion c(MakeSettleDeps());
  auto req = MakeRequest(42, {1, 2});
  req->finish_status = Status(RET_RUNTIME_FAILED, "boom");
  c.Admit(42, req, "decode:42", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/2);
  c.MakeRequestFinishedCallback(42)();
  ASSERT_EQ(conn_->send_calls, 1);
  EXPECT_EQ(c.NumAliveForTest(), 0u);
  EXPECT_TRUE(Settled().empty());
  c.OnBarrierDone(42, 0);
  c.OnBarrierDone(42, 0);
  EXPECT_EQ(Settled(), std::vector<uint64_t>({42}));
}

TEST_F(PdV2PrefillKvSettleTest, KvSettleTimeoutRetainsResourcesUntilLateBarrier) {
  auto deps = MakeSettleDeps();
  deps.kv_done_timeout = std::chrono::milliseconds(50);
  deps.overall_timeout = std::chrono::milliseconds(100000);
  PdV2PrefillCompletion c(std::move(deps));
  auto req = MakeRequest(43, {1});
  AppendGenerated(req, {7});
  c.Admit(43, req, "decode:43", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);
  c.MakeRequestFinishedCallback(43)();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!c.KvSettleTimedOutForTest(43) && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(c.KvSettleTimedOutForTest(43));
  EXPECT_TRUE(Settled().empty());
  c.OnBarrierDone(43, 1);
  EXPECT_EQ(Settled(), std::vector<uint64_t>({43}));
}

TEST_F(PdV2PrefillKvSettleTest, OverallTimeoutBeforeComputeDoesNotSettle) {
  auto deps = MakeSettleDeps();
  deps.kv_done_timeout = std::chrono::milliseconds(100000);
  deps.overall_timeout = std::chrono::milliseconds(50);
  PdV2PrefillCompletion c(std::move(deps));
  auto req = MakeRequest(46, {1});
  c.Admit(46, req, "decode:46", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!c.KvSettleTimedOutForTest(46) && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(c.KvSettleTimedOutForTest(46));
  EXPECT_TRUE(Settled().empty());

  c.OnBarrierDone(46, 0);
  EXPECT_EQ(Settled(), std::vector<uint64_t>({46}));
}

TEST_F(PdV2PrefillKvSettleTest, KvSettleNotTrackedOnWorkerOrWithoutCallback) {
  {
    auto deps = MakeSettleDeps();
    deps.is_entry = false;
    PdV2PrefillCompletion c(std::move(deps));
    c.OnBarrierDone(44, 0);
    EXPECT_TRUE(Settled().empty());
  }
  {
    PdV2PrefillCompletion c(MakeDeps(conn_));
    auto req = MakeRequest(45, {1});
    AppendGenerated(req, {7});
    c.Admit(45, req, "decode:45", /*expected_node_reports=*/1, /*expected_local_barrier_reports=*/1);
    c.OnBarrierDone(45, 0);
    c.MakeRequestFinishedCallback(45)();
    EXPECT_EQ(conn_->send_calls, 1);
    EXPECT_EQ(c.NumAliveForTest(), 0u);
  }
  EXPECT_TRUE(Settled().empty());
}

}  // namespace pd_v2
}  // namespace ksana_llm
