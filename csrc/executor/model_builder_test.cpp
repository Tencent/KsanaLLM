/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_builder.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/executor_infer_request.h"
#include "tests/test.h"

using namespace ksana_llm;

namespace {

std::shared_ptr<ExecutorInferRequest> MakeReq() {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 0;
  req->logits_custom_length = 0;
  req->sampling_token_num = 1;
  req->own_logits_row_num = 1;
  return req;
}

}  // namespace

TEST(DecoderReplayReorderTest, ShortPrefillPrecedesPagedBucketsAndHasZeroLogits) {
  ModelBuilder builder(nullptr);
  auto prefill = MakeReq();
  prefill->req_id = 3;
  prefill->infer_stage = InferStage::kContext;
  prefill->forwarding_tokens.assign(513, 0);
  prefill->kv_cached_token_num = 512;
  prefill->prefix_cache_len = 512;
  prefill->sampling_token_num = 0;
  auto decode = MakeReq();
  decode->req_id = 2;
  decode->infer_stage = InferStage::kDecode;
  decode->forwarding_tokens.assign(515, 0);
  decode->kv_cached_token_num = decode->prefix_cache_len = 514;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs{decode, prefill};
  builder.ReorderInferRequests(reqs, true);
  ASSERT_EQ(reqs.front(), prefill);
  EXPECT_EQ(prefill->own_logits_row_num, 0u);
  EXPECT_EQ(decode->own_logits_row_num, 1u);
  EXPECT_EQ(decode->logits_offset, 0u);
}

// A GLM5 prefix-cache hit with a small number of remaining tokens classifies as kPage (input length within the
// decode threshold and kv_cached > 0), but BuildModelInput forces it to flash and ForwardRequest::GetType() then
// reports kFlash. The sorter has to use the same criterion, or the request sorts into the paged/decode segment
// while attention routes it as flash, and the segment row split reads the wrong token ranges.
TEST(MtpReorderTest, PrefixHitTailSortsAsFlashWhenForced) {
  ModelBuilder builder(nullptr);

  // Context tail extending a cached prefix: 1 new token -> kPage unless forced, kFlash when forced.
  auto hit_tail = MakeReq();
  hit_tail->req_id = 9;
  hit_tail->infer_stage = InferStage::kContext;
  hit_tail->forwarding_tokens.assign(513, 0);
  hit_tail->kv_cached_token_num = 512;
  hit_tail->prefix_cache_len = 512;

  // A paged decode request with the same token count and skip: the same class ties through to req_id, so the
  // smaller id goes first and the two cases are distinguishable.
  auto decode = MakeReq();
  decode->req_id = 3;
  decode->infer_stage = InferStage::kDecode;
  decode->forwarding_tokens.assign(513, 0);
  decode->kv_cached_token_num = decode->prefix_cache_len = 512;

  // Without the hit flag both are paged, so the req_id tie-break decides.
  {
    std::vector<std::shared_ptr<ExecutorInferRequest>> reqs{hit_tail, decode};
    builder.ReorderInferRequests(reqs, /*replay_prefill=*/false, /*force_flash_hit_context=*/false);
    EXPECT_EQ(reqs.front(), decode) << "control: a prefix-hit tail must classify as paged without the force flag";
  }
  // With the flag the tail is flash and must come first, matching GetType().
  {
    std::vector<std::shared_ptr<ExecutorInferRequest>> reqs{decode, hit_tail};
    builder.ReorderInferRequests(reqs, /*replay_prefill=*/false, /*force_flash_hit_context=*/true);
    EXPECT_EQ(reqs.front(), hit_tail)
        << "a forced-flash prefix-hit tail must sort into the prefill segment, else the row split is wrong";
  }
}

TEST(MtpReorderTest, ReclassifiesUpdatedQueriesIntoContiguousAttentionLayouts) {
  ModelBuilder builder(nullptr);
  auto q2_a = MakeReq();
  q2_a->req_id = 1;
  q2_a->forwarding_tokens.assign(102, 0);
  q2_a->kv_cached_token_num = q2_a->prefix_cache_len = 100;
  auto q2_b = MakeReq();
  q2_b->req_id = 2;
  q2_b->forwarding_tokens.assign(202, 0);
  q2_b->kv_cached_token_num = q2_b->prefix_cache_len = 200;
  auto q1 = MakeReq();
  q1->req_id = 3;
  q1->forwarding_tokens.assign(301, 0);
  q1->kv_cached_token_num = q1->prefix_cache_len = 300;
  auto q3 = MakeReq();
  q3->req_id = 4;
  q3->forwarding_tokens.assign(403, 0);
  q3->kv_cached_token_num = q3->prefix_cache_len = 400;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs{q2_a, q2_b, q1, q3};

  builder.ReorderInferRequests(reqs, /*replay_prefill=*/false);

  EXPECT_EQ(reqs, (std::vector<std::shared_ptr<ExecutorInferRequest>>{q3, q2_a, q2_b, q1}));
  for (size_t i = 0; i < reqs.size(); ++i) {
    EXPECT_EQ(reqs[i]->own_logits_row_num, 1u);
    EXPECT_EQ(reqs[i]->logits_offset, i);
  }
}

// ---------------------------------------------------------------------------
// IsBatchSharedEligible
// ---------------------------------------------------------------------------

TEST(IsBatchSharedEligibleTest, EmptyBatch) {
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs;
  EXPECT_TRUE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, AllNonScoringEligible) {
  auto r1 = MakeReq();
  auto r2 = MakeReq();
  r2->req_id = 1;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1, r2};
  EXPECT_TRUE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, AllScoringEligible) {
  auto r1 = MakeReq();
  r1->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  auto r2 = MakeReq();
  r2->req_id = 1;
  r2->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1, r2};
  EXPECT_TRUE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, MixedScoringAndNonScoringNotEligible) {
  auto r1 = MakeReq();
  r1->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  auto r2 = MakeReq();
  r2->req_id = 1;
  // r2 has empty request_target → nonscoring
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1, r2};
  EXPECT_FALSE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, GatherAllIsNonScoring) {
  auto r1 = MakeReq();
  r1->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_ALL;
  auto r2 = MakeReq();
  r2->req_id = 1;
  // r2 no target → nonscoring; r1 GATHER_ALL → nonscoring. Both nonscoring → eligible.
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1, r2};
  EXPECT_TRUE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, GatherAllWithGatherTokenIdNotEligible) {
  auto r1 = MakeReq();
  r1->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_ALL;
  auto r2 = MakeReq();
  r2->req_id = 1;
  r2->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1, r2};
  // GATHER_ALL → nonscoring, GATHER_TOKEN_ID → scoring. Mixed → not eligible.
  EXPECT_FALSE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, InputRefitNotEligible) {
  auto r1 = MakeReq();
  r1->input_refit_embedding.pos = {0, 1};
  auto r2 = MakeReq();
  r2->req_id = 1;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1, r2};
  EXPECT_FALSE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, InputRefitShortCircuitsBeforeScoringCheck) {
  auto r1 = MakeReq();
  r1->input_refit_embedding.pos = {0};
  r1->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1};
  EXPECT_FALSE(ModelBuilder::IsBatchSharedEligible(reqs));
}

TEST(IsBatchSharedEligibleTest, MultipleTargetsInOneRequest) {
  auto r1 = MakeReq();
  r1->request_target["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  r1->request_target["embedding_lookup"].token_reduce_mode = TokenReduceMode::GATHER_ALL;
  // GATHER_TOKEN_ID → scoring, GATHER_ALL → nonscoring. Same req has both → batch mixed.
  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {r1};
  EXPECT_FALSE(ModelBuilder::IsBatchSharedEligible(reqs));
}

// ---------------------------------------------------------------------------
// ComputeExecutionSamplingTokenNum
// ---------------------------------------------------------------------------

TEST(ComputeExecutionSamplingTokenNumTest, NoCustomLogits) {
  auto req = MakeReq();
  req->logits_custom_length = 0;
  req->sampling_token_num = 5;
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 5u);
}

TEST(ComputeExecutionSamplingTokenNumTest, EmptySharedReqIds) {
  auto req = MakeReq();
  req->logits_custom_length = 3;
  req->sampling_token_num = 3;
  // shared_req_ids empty → returns sampling_token_num
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 3u);
}

TEST(ComputeExecutionSamplingTokenNumTest, NoLogitsTarget) {
  auto req = MakeReq();
  req->logits_custom_length = 3;
  req->sampling_token_num = 3;
  req->shared_req_ids = {100, 200};
  // no "logits" in request_target → returns sampling_token_num
  req->request_target["embedding_lookup"].token_reduce_mode = TokenReduceMode::GATHER_ALL;
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 3u);
}

TEST(ComputeExecutionSamplingTokenNumTest, AllPositionsOwn) {
  // slice_pos covers positions [2,4], shared_prefix = 2.
  // Positions 2,3,4 are all >= shared_prefix (2), so own_num = 3.
  auto req = MakeReq();
  req->logits_custom_length = 5;
  req->sampling_token_num = 5;
  req->shared_req_ids = {100, 200};
  req->request_target["logits"].slice_pos = {{2, 4}};
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 3u);
}

TEST(ComputeExecutionSamplingTokenNumTest, MixedSharedAndOwn) {
  // slice_pos covers [0,4], shared_prefix = 2 (positions 0,1 shared; 2,3,4 own).
  // own_num = 3.
  auto req = MakeReq();
  req->logits_custom_length = 5;
  req->sampling_token_num = 5;
  req->shared_req_ids = {100, 200};
  req->request_target["logits"].slice_pos = {{0, 4}};
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 3u);
}

TEST(ComputeExecutionSamplingTokenNumTest, AllPositionsShared) {
  // slice_pos covers [0,1], shared_prefix = 3.
  // All positions < 3, so own_num = 0.
  auto req = MakeReq();
  req->logits_custom_length = 3;
  req->sampling_token_num = 3;
  req->shared_req_ids = {100, 200, 300};
  req->request_target["logits"].slice_pos = {{0, 1}};
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 0u);
}

TEST(ComputeExecutionSamplingTokenNumTest, MultipleSlices) {
  // slice_pos: [0,2] and [4,5]. shared_prefix = 3.
  // [0,2]: r=2 < 3 → 0 own. [4,5]: 4>=3, 5>=3 → 2 own.
  auto req = MakeReq();
  req->logits_custom_length = 6;
  req->sampling_token_num = 6;
  req->shared_req_ids = {10, 20, 30};
  req->request_target["logits"].slice_pos = {{0, 2}, {4, 5}};
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 2u);
}

TEST(ComputeExecutionSamplingTokenNumTest, SliceCrossesSharedBoundary) {
  // slice_pos: [1,3]. shared_prefix = 2.
  // Position 1 < 2 (shared). Positions 2,3 >= 2 (own).
  // own_num = 2.
  auto req = MakeReq();
  req->logits_custom_length = 4;
  req->sampling_token_num = 4;
  req->shared_req_ids = {10, 20};
  req->request_target["logits"].slice_pos = {{1, 3}};
  EXPECT_EQ(ModelBuilder::ComputeExecutionSamplingTokenNum(req), 2u);
}

TEST(ReorderInferRequestsTest, UsesRemoteKvClassificationPriority) {
  auto kv_from_remote = MakeReq();
  kv_from_remote->req_id = 10;
  kv_from_remote->forwarding_tokens = {1, 2, 3, 4, 5};
  kv_from_remote->kv_cached_token_num = 4;
  kv_from_remote->kv_from_remote = true;

  auto kv_to_remote = MakeReq();
  kv_to_remote->req_id = 20;
  kv_to_remote->forwarding_tokens = {1, 2, 3, 4, 5};
  kv_to_remote->kv_cached_token_num = 4;
  kv_to_remote->pd_v2_decode_topology.stages.emplace_back();

  std::vector<std::shared_ptr<ExecutorInferRequest>> reqs = {kv_from_remote, kv_to_remote};
  ModelBuilder(nullptr).ReorderInferRequests(reqs);

  ASSERT_EQ(reqs.size(), 2u);
  EXPECT_EQ(reqs[0]->req_id, kv_to_remote->req_id) << "kv_to_remote must remain in the Flash partition";
  EXPECT_EQ(reqs[1]->req_id, kv_from_remote->req_id) << "kv_from_remote must remain in the Paged partition";
}
