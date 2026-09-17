/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================
 */

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/event_driven_state.h"
#include "batch_scheduler/event_driven_scheduler/schedule_context.h"
#include "batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.h"
#include "runtime/infer_request.h"
#include "runtime/infer_stage.h"
#include "tests/test.h"
#include "utils/request.h"

namespace ksana_llm {
namespace {

class BasicWorkloadBalancerTest : public testing::Test {
 protected:
  std::shared_ptr<InferRequest> CreateInferRequest(int64_t req_id, size_t planning_query_len,
                                                   size_t sampling_token_num) {
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens.assign(planning_query_len, 1);
    auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto request = std::make_shared<Request>(input, req_ctx);
    auto infer_req = std::make_shared<InferRequest>(request, 0);
    infer_req->req_id = req_id;
    infer_req->sampling_token_num = sampling_token_num;
    infer_req->output_tokens.resize(planning_query_len);  // Prepare for prefilling_tokens.
    infer_req->ResetPrefillingTokens();

    ScheduleTaskWorkload planning_workload;
    planning_workload.prefill_token_num = planning_query_len;
    planning_workload.sampling_token_num = sampling_token_num;
    infer_req->SetRemainingWorkload(planning_workload);
    infer_req->SetPlanningWorkload(planning_workload);

    input_holders_.push_back(std::move(input));
    request_holders_.push_back(std::move(request));
    return infer_req;
  }

  std::shared_ptr<InferRequest> CreateSplitFuseContinuation(int64_t req_id) {
    auto infer_req = CreateInferRequest(req_id, /*planning_query_len=*/1, /*sampling_token_num=*/1);
    infer_req->infer_stage = InferStage::kContext;
    infer_req->kv_cache_blocks.push_back(1);
    return infer_req;
  }

 private:
  std::vector<std::shared_ptr<KsanaPythonInput>> input_holders_;
  std::vector<std::shared_ptr<Request>> request_holders_;
};

// S6: default holding=0; two first chunks fill GPU (and occupancy) cap, third rejected.
TEST_F(BasicWorkloadBalancerTest, SingleDpBatchAssembleRespectsBatchLimits) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/10);

  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(1);
  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> requests;
  requests.push_back(CreateInferRequest(/*req_id=*/1001, /*planning_query_len=*/4, /*sampling_token_num=*/1));
  requests.push_back(CreateInferRequest(/*req_id=*/1002, /*planning_query_len=*/3, /*sampling_token_num=*/2));
  requests.push_back(CreateInferRequest(/*req_id=*/1003, /*planning_query_len=*/4, /*sampling_token_num=*/2));

  balancer.AddInferRequests(requests, context);
  for (const auto& req : requests) {
    ASSERT_NE(req, nullptr);
    EXPECT_EQ(req->attn_dp_group_id, 0u);
  }

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  WorkloadQuota quota{0, 10};

  ASSERT_TRUE(balancer.IsRequestAcceptable(requests[0], batch, quota, /*seq_token_num=*/4,
                                           /*per_dp_step_token_num=*/4));
  batch.AddRunningReq(0, requests[0]);
  ASSERT_TRUE(balancer.IsRequestAcceptable(requests[1], batch, quota, /*seq_token_num=*/3,
                                           /*per_dp_step_token_num=*/3));
  batch.AddRunningReq(0, requests[1]);

  // The 3rd request should be rejected because max_batch_size is reached.
  EXPECT_FALSE(balancer.IsRequestAcceptable(requests[2], batch, quota, /*seq_token_num=*/4,
                                            /*per_dp_step_token_num=*/4));
}

TEST_F(BasicWorkloadBalancerTest, MultiDpAssignAndQuotaFollowLoadBalance) {
  BasicWorkloadBalancer balancer(/*dp_num=*/3, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12);

  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(3);
  schedule_state.schedule_states[0][0].decoding_reqs.push_back(CreateInferRequest(1, 1, 1));
  schedule_state.schedule_states[0][0].decoding_reqs.push_back(CreateInferRequest(2, 1, 1));
  schedule_state.schedule_states[0][2].decoding_reqs.push_back(CreateInferRequest(3, 1, 1));

  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> incoming;
  incoming.push_back(CreateInferRequest(100, 2, 1));
  incoming.push_back(CreateInferRequest(101, 2, 1));
  incoming.push_back(CreateInferRequest(102, 2, 1));
  incoming.push_back(CreateInferRequest(103, 2, 1));

  balancer.AddInferRequests(incoming, context);
  ASSERT_EQ(incoming.size(), 4u);
  EXPECT_EQ(incoming[0]->attn_dp_group_id, 1u);
  EXPECT_EQ(incoming[1]->attn_dp_group_id, 2u);
  EXPECT_EQ(incoming[2]->attn_dp_group_id, 1u);
  EXPECT_EQ(incoming[3]->attn_dp_group_id, 0u);

  PlanningBatch batch;
  batch.dp_batches.resize(3);
  batch.dp_batches[0].running_step_token_num = 6;
  batch.dp_batches[1].running_step_token_num = 2;
  batch.dp_batches[2].running_step_token_num = 4;

  const auto quotas = balancer.GetDpSchedulingOrderAndQuota(batch, context, InferStage::kDecode);
  ASSERT_EQ(quotas.size(), 6u);

  // small_quota = max_step_token_num / (dp_num * 2) = 12 / 6 = 2
  EXPECT_EQ(quotas[0].dp_idx, 1u);
  EXPECT_EQ(quotas[1].dp_idx, 2u);
  EXPECT_EQ(quotas[2].dp_idx, 0u);
  EXPECT_EQ(quotas[0].step_token_limit, 2);
  EXPECT_EQ(quotas[1].step_token_limit, 2);
  EXPECT_EQ(quotas[2].step_token_limit, 2);

  // large_quota = max_step_token_num / dp_num = 12 / 3 = 4
  EXPECT_EQ(quotas[3].dp_idx, 1u);
  EXPECT_EQ(quotas[4].dp_idx, 2u);
  EXPECT_EQ(quotas[5].dp_idx, 0u);
  EXPECT_EQ(quotas[3].step_token_limit, 4);
  EXPECT_EQ(quotas[4].step_token_limit, 4);
  EXPECT_EQ(quotas[5].step_token_limit, 4);
}

TEST_F(BasicWorkloadBalancerTest, MultiDpEqualLengthSplitAcrossGroups) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12);
  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(2);
  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> incoming;
  incoming.push_back(CreateInferRequest(/*req_id=*/10, /*planning_query_len=*/16, /*sampling_token_num=*/1));
  incoming.push_back(CreateInferRequest(/*req_id=*/11, /*planning_query_len=*/16, /*sampling_token_num=*/1));

  balancer.AddInferRequests(incoming, context);
  ASSERT_EQ(incoming.size(), 2u);
  EXPECT_NE(incoming[0]->attn_dp_group_id, incoming[1]->attn_dp_group_id);
}

TEST_F(BasicWorkloadBalancerTest, MultiDpMixedLengthPrefersLongerFirstAcrossGroups) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12);
  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(2);
  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> incoming;
  incoming.push_back(CreateInferRequest(/*req_id=*/300, /*planning_query_len=*/300, /*sampling_token_num=*/1));
  incoming.push_back(CreateInferRequest(/*req_id=*/32000, /*planning_query_len=*/32000, /*sampling_token_num=*/1));
  const int64_t short_req_id = incoming[0]->req_id;

  balancer.AddInferRequests(incoming, context);
  ASSERT_EQ(incoming.size(), 2u);
  EXPECT_EQ(incoming[0]->req_id, short_req_id);
  EXPECT_EQ(incoming[0]->attn_dp_group_id, 1u);
  EXPECT_EQ(incoming[1]->attn_dp_group_id, 0u);
}

TEST_F(BasicWorkloadBalancerTest, MultiDpCountImbalanceIgnoresTokenWhenCountsDiffer) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12);
  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(2);
  schedule_state.schedule_states[0][0].decoding_reqs.push_back(
      CreateInferRequest(/*req_id=*/1, /*planning_query_len=*/8000, /*sampling_token_num=*/1));
  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> incoming;
  incoming.push_back(CreateInferRequest(/*req_id=*/2, /*planning_query_len=*/8, /*sampling_token_num=*/1));

  balancer.AddInferRequests(incoming, context);
  ASSERT_EQ(incoming.size(), 1u);
  EXPECT_EQ(incoming[0]->attn_dp_group_id, 1u);
}

TEST_F(BasicWorkloadBalancerTest, MultiDpTiedCountPicksMinInflightTokens) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12);
  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(2);
  schedule_state.schedule_states[0][0].decoding_reqs.push_back(
      CreateInferRequest(/*req_id=*/1, /*planning_query_len=*/8000, /*sampling_token_num=*/1));
  schedule_state.schedule_states[0][1].decoding_reqs.push_back(
      CreateInferRequest(/*req_id=*/2, /*planning_query_len=*/8, /*sampling_token_num=*/1));
  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> incoming;
  incoming.push_back(CreateInferRequest(/*req_id=*/3, /*planning_query_len=*/4000, /*sampling_token_num=*/1));

  balancer.AddInferRequests(incoming, context);
  ASSERT_EQ(incoming.size(), 1u);
  EXPECT_EQ(incoming[0]->attn_dp_group_id, 1u);
}

TEST_F(BasicWorkloadBalancerTest, MultiDpNonPositiveRemainingTokensCountAsOne) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12);
  ScheduleState schedule_state;
  schedule_state.schedule_states.resize(1);
  schedule_state.schedule_states[0].resize(2);
  // Counts tie at 1/1, so the token sum decides. DP1 holds a request whose
  // remaining tokens are negative: counted as 1 it keeps DP1 the lighter side,
  // while an unclamped subtraction wraps to a huge value and DP1 looks heaviest.
  schedule_state.schedule_states[0][0].decoding_reqs.push_back(
      CreateInferRequest(/*req_id=*/1, /*planning_query_len=*/2, /*sampling_token_num=*/1));
  auto negative_remaining = CreateInferRequest(/*req_id=*/2, /*planning_query_len=*/8, /*sampling_token_num=*/1);
  negative_remaining->forwarding_tokens = {1, 2};
  negative_remaining->kv_cached_token_num = 10;
  schedule_state.schedule_states[0][1].decoding_reqs.push_back(negative_remaining);
  ScheduleContext context;
  context.SetScheduleState(&schedule_state);

  std::vector<std::shared_ptr<InferRequest>> incoming;
  incoming.push_back(CreateInferRequest(/*req_id=*/3, /*planning_query_len=*/16, /*sampling_token_num=*/1));

  balancer.AddInferRequests(incoming, context);
  ASSERT_EQ(incoming.size(), 1u);
  EXPECT_EQ(incoming[0]->attn_dp_group_id, 1u);
}

TEST_F(BasicWorkloadBalancerTest, MultiDpRejectWhenGlobalPlanningBatchQuotaExceeded) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/10);

  auto req = CreateInferRequest(/*req_id=*/2001, /*planning_query_len=*/3, /*sampling_token_num=*/1);
  ASSERT_NE(req, nullptr);

  WorkloadQuota quota{/*dp_idx=*/1, /*step_token_limit=*/5};

  auto req_dp1_ok = CreateInferRequest(/*req_id=*/2002, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  auto req_dp1_reject = CreateInferRequest(/*req_id=*/2005, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  auto req_dp0_ok = CreateInferRequest(/*req_id=*/2003, /*planning_query_len=*/6, /*sampling_token_num=*/1);
  auto req_dp0_reject = CreateInferRequest(/*req_id=*/2004, /*planning_query_len=*/7, /*sampling_token_num=*/1);
  ASSERT_NE(req_dp1_ok, nullptr);
  ASSERT_NE(req_dp1_reject, nullptr);
  ASSERT_NE(req_dp0_ok, nullptr);
  ASSERT_NE(req_dp0_reject, nullptr);

  PlanningBatch batch_ok;
  batch_ok.dp_batches.resize(2);
  batch_ok.AddRunningReq(/*dp_idx=*/1, req_dp1_ok);  // dp1 running_step_token_num = 1
  batch_ok.AddRunningReq(/*dp_idx=*/0, req_dp0_ok);  // global running_step_token_num = 7

  // Within dp quota: 1 + 3 <= 5, and within global planning batch quota: 7 + 3 <= 10.
  EXPECT_TRUE(balancer.IsRequestAcceptable(req, batch_ok, quota, /*seq_token_num=*/3,
                                           /*per_dp_step_token_num=*/3));

  PlanningBatch batch_reject;
  batch_reject.dp_batches.resize(2);
  batch_reject.AddRunningReq(/*dp_idx=*/1, req_dp1_reject);  // dp1 running_step_token_num = 1
  batch_reject.AddRunningReq(/*dp_idx=*/0, req_dp0_reject);  // global running_step_token_num = 8

  // Still within dp quota, but exceeds global planning batch quota: 8 + 3 > 10.
  EXPECT_FALSE(balancer.IsRequestAcceptable(req, batch_reject, quota, /*seq_token_num=*/3,
                                            /*per_dp_step_token_num=*/3));
}

TEST_F(BasicWorkloadBalancerTest, MultiDpRejectWhenGlobalRunningReqNumReachedMaxBatchSize) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/10);

  auto req_dp0 = CreateInferRequest(/*req_id=*/3001, /*planning_query_len=*/2, /*sampling_token_num=*/1);
  auto req_dp1 = CreateInferRequest(/*req_id=*/3002, /*planning_query_len=*/2, /*sampling_token_num=*/1);
  auto req_new = CreateInferRequest(/*req_id=*/3003, /*planning_query_len=*/2, /*sampling_token_num=*/1);
  ASSERT_NE(req_dp0, nullptr);
  ASSERT_NE(req_dp1, nullptr);
  ASSERT_NE(req_new, nullptr);

  PlanningBatch batch;
  batch.dp_batches.resize(2);
  batch.AddRunningReq(/*dp_idx=*/0, req_dp0);
  batch.AddRunningReq(/*dp_idx=*/1, req_dp1);

  // total running reqs across all dp batches is already 2, equal to max_batch_size.
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/10};
  EXPECT_FALSE(balancer.IsRequestAcceptable(req_new, batch, quota, /*seq_token_num=*/2,
                                            /*per_dp_step_token_num=*/2));
}

// 单请求豁免: per-dp quota 只约束「本条装得下却被挤掉」。dp 空，或本条原子块已超过限额时，
// 只受全局 max_step_token_num 约束 —— 否则 seq > max_step/dp 的请求被死拒，路上有 decode 时
// split-fuse chunk 进不去，EDS 触发 recompute 活锁(standalone 永久死锁)。
TEST_F(BasicWorkloadBalancerTest, SingleRequestExemptFromPerDpQuotaWhenDpEmpty) {
  BasicWorkloadBalancer balancer(/*dp_num=*/8, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/65536);
  auto big_req = CreateInferRequest(/*req_id=*/4001, /*planning_query_len=*/9000, /*sampling_token_num=*/1);
  ASSERT_NE(big_req, nullptr);

  // per-dp large_quota = max_step_token_num / dp_num = 65536 / 8 = 8192 < 9000。
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/8192};

  // dp 空: 单请求成批 → 豁免 per-dp quota, 只受全局 65536 约束, 9000 可接受。
  PlanningBatch batch_empty;
  batch_empty.dp_batches.resize(8);
  EXPECT_TRUE(balancer.IsRequestAcceptable(big_req, batch_empty, quota, /*seq_token_num=*/9000,
                                           /*per_dp_step_token_num=*/9000));

  // dp 非空但本条 9000 已超过限额: 跳过 per-DP, 1 + 9000 < 65536 → 接受。
  PlanningBatch batch_busy;
  batch_busy.dp_batches.resize(8);
  auto occupant = CreateInferRequest(/*req_id=*/4002, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  batch_busy.AddRunningReq(/*dp_idx=*/0, occupant);
  EXPECT_TRUE(balancer.IsRequestAcceptable(big_req, batch_busy, quota, /*seq_token_num=*/9000,
                                           /*per_dp_step_token_num=*/9000));
}

// (a)(b): 非空 DP 上 8192 原子块放行；同 DP 第二条 8192 由全局门拒绝。
TEST_F(BasicWorkloadBalancerTest, OversizedChunkAdmittedOnBusyDpUntilGlobalBudgetExhausted) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12288);
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/6144};

  auto occupant = CreateInferRequest(/*req_id=*/5001, /*planning_query_len=*/330, /*sampling_token_num=*/1);
  auto first_chunk = CreateInferRequest(/*req_id=*/5002, /*planning_query_len=*/8192, /*sampling_token_num=*/1);
  auto second_chunk = CreateInferRequest(/*req_id=*/5003, /*planning_query_len=*/8192, /*sampling_token_num=*/1);

  PlanningBatch batch;
  batch.dp_batches.resize(2);
  batch.AddRunningReq(/*dp_idx=*/0, occupant);

  EXPECT_TRUE(balancer.IsRequestAcceptable(first_chunk, batch, quota, /*seq_token_num=*/8192,
                                           /*per_dp_step_token_num=*/8192));
  batch.AddRunningReq(/*dp_idx=*/0, first_chunk);

  // 跳过 per-DP（8192 > 6144），全局 330+8192+8192 > 12288 → 拒绝。
  EXPECT_FALSE(balancer.IsRequestAcceptable(second_chunk, batch, quota, /*seq_token_num=*/8192,
                                            /*per_dp_step_token_num=*/8192));
}

// 先扫先得：两 DP 都有 decode 后，先准入的 DP 吃下 8k，另一 DP 的 8k 被全局门拒绝。
TEST_F(BasicWorkloadBalancerTest, OversizedChunkFirstScanWinsAcrossDp) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12288);
  WorkloadQuota quota_dp0{/*dp_idx=*/0, /*step_token_limit=*/6144};
  WorkloadQuota quota_dp1{/*dp_idx=*/1, /*step_token_limit=*/6144};

  auto occ0 = CreateInferRequest(/*req_id=*/5101, /*planning_query_len=*/330, /*sampling_token_num=*/1);
  auto occ1 = CreateInferRequest(/*req_id=*/5102, /*planning_query_len=*/330, /*sampling_token_num=*/1);
  auto chunk0 = CreateInferRequest(/*req_id=*/5103, /*planning_query_len=*/8192, /*sampling_token_num=*/1);
  auto chunk1 = CreateInferRequest(/*req_id=*/5104, /*planning_query_len=*/8192, /*sampling_token_num=*/1);

  PlanningBatch batch;
  batch.dp_batches.resize(2);
  batch.AddRunningReq(/*dp_idx=*/0, occ0);
  batch.AddRunningReq(/*dp_idx=*/1, occ1);

  EXPECT_TRUE(balancer.IsRequestAcceptable(chunk0, batch, quota_dp0, /*seq_token_num=*/8192,
                                           /*per_dp_step_token_num=*/8192));
  batch.AddRunningReq(/*dp_idx=*/0, chunk0);

  EXPECT_FALSE(balancer.IsRequestAcceptable(chunk1, batch, quota_dp1, /*seq_token_num=*/8192,
                                            /*per_dp_step_token_num=*/8192));
}

// (c) 未超限短请求仍走 per-DP：4000 + 3000 > 6144 且 3000 <= 6144 → 拒绝。
TEST_F(BasicWorkloadBalancerTest, ShortRequestStillRejectedByPerDpPackingQuota) {
  BasicWorkloadBalancer balancer(/*dp_num=*/2, /*max_batch_size=*/8, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/12288);
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/6144};

  auto occupant = CreateInferRequest(/*req_id=*/5201, /*planning_query_len=*/4000, /*sampling_token_num=*/1);
  auto short_req = CreateInferRequest(/*req_id=*/5202, /*planning_query_len=*/3000, /*sampling_token_num=*/1);

  PlanningBatch batch;
  batch.dp_batches.resize(2);
  batch.AddRunningReq(/*dp_idx=*/0, occupant);

  EXPECT_FALSE(balancer.IsRequestAcceptable(short_req, batch, quota, /*seq_token_num=*/3000,
                                            /*per_dp_step_token_num=*/3000));
}

// S1: waiting 续块已把 max_batch_size 占满后, decode 仍要占名额 → 拒。GetRunningReqNum() 仍是 0。
TEST_F(BasicWorkloadBalancerTest, DecodeRejectedWhenSlotOccupancyFull) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/100);
  auto decode_req = CreateInferRequest(/*req_id=*/6001, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  decode_req->infer_stage = InferStage::kDecode;

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  batch.slot_occupancy_num = 2;
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/100};

  EXPECT_EQ(batch.GetRunningReqNum(), 0u);
  EXPECT_FALSE(balancer.IsRequestAcceptable(decode_req, batch, quota, /*seq_token_num=*/1,
                                            /*per_dp_step_token_num=*/1));
}

// S1b: 名额满时新 prefill（alloc 前 kv 空）同样被拒。
TEST_F(BasicWorkloadBalancerTest, NewPrefillRejectedWhenSlotOccupancyFull) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/100);
  auto new_prefill = CreateInferRequest(/*req_id=*/6011, /*planning_query_len=*/1, /*sampling_token_num=*/1);

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  batch.slot_occupancy_num = 2;
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/100};

  EXPECT_TRUE(new_prefill->kv_cache_blocks.empty());
  EXPECT_EQ(batch.GetRunningReqNum(), 0u);
  EXPECT_FALSE(balancer.IsRequestAcceptable(new_prefill, batch, quota, /*seq_token_num=*/1,
                                            /*per_dp_step_token_num=*/1));
}

// S2: 续块名额已计入 slot_occupancy_num，满时仍可进，且不占第二次。
TEST_F(BasicWorkloadBalancerTest, SplitFuseContinuationSkipsSlotOccupancy) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/100);
  auto continuation = CreateSplitFuseContinuation(/*req_id=*/6002);

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  batch.slot_occupancy_num = 2;
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/100};

  EXPECT_TRUE(IsEdsSplitFuseSlotHolder(*continuation));
  EXPECT_TRUE(balancer.IsRequestAcceptable(continuation, batch, quota, /*seq_token_num=*/1,
                                           /*per_dp_step_token_num=*/1));
  batch.AddRunningReq(/*dp_idx=*/0, continuation, /*consume_slot=*/false);
  EXPECT_EQ(batch.slot_occupancy_num, 2u);
  EXPECT_EQ(batch.GetRunningReqNum(), 1u);
}

// S3: 首块 (alloc 前 kv 空) 占一个名额。
TEST_F(BasicWorkloadBalancerTest, FirstPrefillChunkConsumesSlotOccupancy) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/100);
  auto first_chunk = CreateInferRequest(/*req_id=*/6003, /*planning_query_len=*/1, /*sampling_token_num=*/1);

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/100};

  EXPECT_FALSE(IsEdsSplitFuseSlotHolder(*first_chunk));
  EXPECT_TRUE(balancer.IsRequestAcceptable(first_chunk, batch, quota, /*seq_token_num=*/1,
                                           /*per_dp_step_token_num=*/1));
  const bool consume_slot = !IsEdsSplitFuseSlotHolder(*first_chunk);
  batch.AddRunningReq(/*dp_idx=*/0, first_chunk, consume_slot);
  EXPECT_EQ(batch.slot_occupancy_num, 1u);
}

// S3b: AllocateRequestBlocks 会填 kv_cache_blocks，之后新 prefill 看起来就是续块。
// consume_slot 必须在 alloc 之前求值，否则新 req_id 不占名额。
TEST_F(BasicWorkloadBalancerTest, NewPrefillStillConsumesSlotAfterBlocksAllocated) {
  auto new_prefill = CreateInferRequest(/*req_id=*/6012, /*planning_query_len=*/1, /*sampling_token_num=*/1);

  // alloc 前判定: 空 kv → 占名额。
  const bool consume_slot = !IsEdsSplitFuseSlotHolder(*new_prefill);
  EXPECT_TRUE(consume_slot);

  // 模拟 AllocateRequestBlocks 写回 block id, 此后就地判定会误判成 holder。
  new_prefill->kv_cache_blocks.push_back(1);
  EXPECT_TRUE(IsEdsSplitFuseSlotHolder(*new_prefill));

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  batch.AddRunningReq(/*dp_idx=*/0, new_prefill, consume_slot);
  EXPECT_EQ(batch.slot_occupancy_num, 1u);
}

// S4: GPU 单步人数上限对 holder 仍然生效。
TEST_F(BasicWorkloadBalancerTest, SplitFuseHolderStillRejectedWhenGpuBatchFull) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/100);
  auto holder0 = CreateSplitFuseContinuation(/*req_id=*/6004);
  auto holder1 = CreateSplitFuseContinuation(/*req_id=*/6005);
  auto holder2 = CreateSplitFuseContinuation(/*req_id=*/6006);

  PlanningBatch batch;
  batch.dp_batches.resize(1);
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/100};
  batch.AddRunningReq(/*dp_idx=*/0, holder0, /*consume_slot=*/false);
  batch.AddRunningReq(/*dp_idx=*/0, holder1, /*consume_slot=*/false);
  EXPECT_EQ(batch.GetRunningReqNum(), 2u);
  EXPECT_EQ(batch.slot_occupancy_num, 0u);
  EXPECT_FALSE(balancer.IsRequestAcceptable(holder2, batch, quota, /*seq_token_num=*/1,
                                            /*per_dp_step_token_num=*/1));
}

// S4b: 两个 decode 占满 max_batch_size，第三个被拒。
TEST_F(BasicWorkloadBalancerTest, DecodeFillsSlotOccupancyThenRejectsThird) {
  BasicWorkloadBalancer balancer(/*dp_num=*/1, /*max_batch_size=*/2, /*max_decode_tokens_per_req=*/4,
                                 /*max_step_token_num=*/100);
  PlanningBatch batch;
  batch.dp_batches.resize(1);
  WorkloadQuota quota{/*dp_idx=*/0, /*step_token_limit=*/100};

  for (int64_t i = 0; i < 2; ++i) {
    auto decode_req = CreateInferRequest(/*req_id=*/6020 + i, /*planning_query_len=*/1, /*sampling_token_num=*/1);
    decode_req->infer_stage = InferStage::kDecode;
    ASSERT_TRUE(balancer.IsRequestAcceptable(decode_req, batch, quota, /*seq_token_num=*/1,
                                             /*per_dp_step_token_num=*/1));
    batch.AddRunningReq(/*dp_idx=*/0, decode_req, /*consume_slot=*/true);
  }
  EXPECT_EQ(batch.slot_occupancy_num, 2u);

  auto third = CreateInferRequest(/*req_id=*/6022, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  third->infer_stage = InferStage::kDecode;
  EXPECT_FALSE(
      balancer.IsRequestAcceptable(third, batch, quota, /*seq_token_num=*/1, /*per_dp_step_token_num=*/1));
}

// S4c: stop/recompute 把人拿出 batch 后名额要还回去, 否则同一步重试会少进请求。
TEST_F(BasicWorkloadBalancerTest, RemoveRunningReqReleasesSlotOccupancy) {
  PlanningBatch batch;
  batch.dp_batches.resize(1);

  auto consumer = CreateInferRequest(/*req_id=*/6030, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  auto holder = CreateSplitFuseContinuation(/*req_id=*/6031);
  batch.slot_occupancy_num = 1;  // waiting 续块已占一次名额
  batch.AddRunningReq(/*dp_idx=*/0, holder, /*consume_slot=*/false);
  batch.AddRunningReq(/*dp_idx=*/0, consumer, /*consume_slot=*/true);
  EXPECT_EQ(batch.slot_occupancy_num, 2u);

  EXPECT_TRUE(batch.RemoveRunningReq(/*dp_idx=*/0, consumer->req_id));
  EXPECT_EQ(batch.slot_occupancy_num, 1u);

  // 续块加入时 consume_slot=false，移除不得减掉 Schedule 开头计入的名额。
  EXPECT_TRUE(batch.RemoveRunningReq(/*dp_idx=*/0, holder->req_id));
  EXPECT_EQ(batch.slot_occupancy_num, 1u);
}

// S5: continuation = kContext + nonempty kv (Batch waiting); decode with kv is not a holder.
TEST_F(BasicWorkloadBalancerTest, SlotHolderIsPrefillWithKvNotDecode) {
  auto continuation = CreateSplitFuseContinuation(/*req_id=*/6007);
  EXPECT_TRUE(IsEdsSplitFuseSlotHolder(*continuation));

  auto decode_with_kv = CreateInferRequest(/*req_id=*/6008, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  decode_with_kv->infer_stage = InferStage::kDecode;
  decode_with_kv->kv_cache_blocks.push_back(1);
  EXPECT_FALSE(IsEdsSplitFuseSlotHolder(*decode_with_kv));

  auto first_chunk = CreateInferRequest(/*req_id=*/6009, /*planning_query_len=*/1, /*sampling_token_num=*/1);
  EXPECT_TRUE(first_chunk->kv_cache_blocks.empty());
  EXPECT_FALSE(IsEdsSplitFuseSlotHolder(*first_chunk));
}

}  // namespace
}  // namespace ksana_llm
