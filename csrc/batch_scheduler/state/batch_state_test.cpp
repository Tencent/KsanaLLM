/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

// BatchState::CollectLiveReqIdsUnderLock is the producer of
// ScheduleOutput::live_req_ids, which the executor's SweepStale consults before reclaiming
// a slot. A missing id is not a missed optimisation: it is the false reclaim that trips
// the prefix_len % block_token_num assertion.

#include <gtest/gtest.h>

#include <memory>
#include <set>
#include <vector>

#include "batch_scheduler/state/batch_state.h"
#include "configure/schedule_config_parser.h"
#include "runtime/infer_request.h"
#include "runtime/schedule_output.h"

namespace ksana_llm {
namespace {

class BatchStateLiveSetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config_.max_batch_size = 8;
    config_.max_waiting_queue_len = 16;
  }

  // InferRequest copies req_id from the owning Request; override it so the test does not
  // depend on Request/IdGenerator bookkeeping.
  std::shared_ptr<InferRequest> MakeReq(int64_t id) {
    auto ksana_python_input = std::make_shared<KsanaPythonInput>();
    auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto request = std::make_shared<Request>(ksana_python_input, req_ctx);
    auto req = std::make_shared<InferRequest>(request, 0);
    req->req_id = id;
    return req;
  }

  std::shared_ptr<BatchState> MakeState(size_t multi_batch_id = 0) {
    auto pool = std::make_shared<ScheduleOutputPool>();
    return std::make_shared<BatchState>(multi_batch_id, config_, pool);
  }

  // The live set is unordered by contract; compare as a set.
  static std::set<int64_t> AsSet(const std::vector<int64_t>& ids) { return {ids.begin(), ids.end()}; }

  BatchSchedulerConfig config_{};
};

// Every container a request can be parked in between two scheduling steps must contribute;
// omitting one is the false reclaim described above.
TEST_F(BatchStateLiveSetTest, CollectsEveryContainerHoldingARequest) {
  auto state = MakeState();
  state->schedule_output->running_reqs.push_back(MakeReq(101));
  state->waiting_queue.push_back(MakeReq(102));  // 续块 / chunked prefill / recompute 重入
  state->mock_queue.push_back(MakeReq(103));
  state->transfer_queue.push_back(MakeReq(104));  // PD kv transfer 在途
  state->decoding_queue.push_back(MakeReq(105));
  state->async_stoped_reqs.emplace(106, BatchState::StoppedReqInfo{});
  state->async_recomputed_reqs.emplace(107, MakeReq(107));
  state->pending_recompute_after_put.emplace(108, MakeReq(108));

  std::vector<int64_t> live;
  state->CollectLiveReqIdsUnderLock(live);

  EXPECT_EQ(AsSet(live), std::set<int64_t>({101, 102, 103, 104, 105, 106, 107, 108}));
}

// nullptr entries are legal (RebuildScheduleOutput pushes them on resolve failure) and must
// not contribute a bogus id.
TEST_F(BatchStateLiveSetTest, NullRequestsAreSkipped) {
  auto state = MakeState();
  state->schedule_output->running_reqs.push_back(nullptr);
  state->waiting_queue.push_back(nullptr);
  state->decoding_queue.push_back(MakeReq(201));

  std::vector<int64_t> live;
  state->CollectLiveReqIdsUnderLock(live);

  EXPECT_EQ(AsSet(live), std::set<int64_t>({201}));
}

// Ids are appended without de-duplication: a decode request legitimately appears in both
// decoding_queue and running_reqs. The only consumer (LiveRequestSet) de-duplicates.
TEST_F(BatchStateLiveSetTest, DuplicateIdsAreAppendedNotCollapsed) {
  auto state = MakeState();
  auto shared = MakeReq(301);
  state->schedule_output->running_reqs.push_back(shared);
  state->decoding_queue.push_back(shared);

  std::vector<int64_t> live;
  state->CollectLiveReqIdsUnderLock(live);

  EXPECT_EQ(live.size(), 2u);
  EXPECT_EQ(AsSet(live), std::set<int64_t>({301}));
}

// Empty state is an answer, not an unknown: it appends nothing and leaves the
// caller-owned vector's prior contents intact (FillLiveReqIds appends into one accumulator).
TEST_F(BatchStateLiveSetTest, EmptyStateAppendsNothing) {
  auto state = MakeState();
  std::vector<int64_t> live = {900};

  state->CollectLiveReqIdsUnderLock(live);

  EXPECT_EQ(live, std::vector<int64_t>({900}));
}

// FillLiveReqIds unions every (dp, multi_batch) batch state; a request held by another PP
// batch must stay live while this batch's output launches.
TEST_F(BatchStateLiveSetTest, UnionAcrossMultiBatches) {
  auto batch0 = MakeState(0);
  auto batch1 = MakeState(1);
  batch0->schedule_output->running_reqs.push_back(MakeReq(401));
  batch1->schedule_output->running_reqs.push_back(MakeReq(402));
  batch1->waiting_queue.push_back(MakeReq(403));

  std::vector<int64_t> live;
  for (const auto& state : {batch0, batch1}) {
    std::lock_guard<std::mutex> guard(state->queue_mutex);
    state->CollectLiveReqIdsUnderLock(live);
  }

  EXPECT_EQ(AsSet(live), std::set<int64_t>({401, 402, 403}));
}

}  // namespace
}  // namespace ksana_llm
