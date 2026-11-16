/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <memory>
#include <vector>

#include "executor/executor_request_manager.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"
#include "runtime/speculative/common/speculative_state.h"
#include "test.h"

namespace ksana_llm {
namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

std::shared_ptr<ExecutorInferRequest> MakeSimpleRequest(int64_t req_id) {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = req_id;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->spec_state.forwarding_tokens_draft_num = 0;
  req->kv_cached_token_num = 0;
  req->prefix_cache_len = 0;
  req->sampling_token_num = 1;
  return req;
}

std::shared_ptr<InferRequestPatch> MakePatch(int64_t req_id, InferStage stage, int step,
                                             std::vector<int> delta_forwarding_tokens, size_t forwarding_tokens_offset,
                                             std::vector<int> delta_kv_cache_blocks, size_t kv_cache_blocks_offset) {
  auto patch = std::make_shared<InferRequestPatch>();
  patch->req_id = req_id;
  patch->infer_stage = stage;
  patch->step = step;
  patch->forwarding_tokens_draft_num = 0;
  patch->kv_cached_token_num = 0;
  patch->prefix_cache_len = 0;
  patch->sampling_token_num = 1;
  patch->delta_forwarding_tokens = std::move(delta_forwarding_tokens);
  patch->forwarding_tokens_offset = forwarding_tokens_offset;
  patch->delta_kv_cache_blocks = std::move(delta_kv_cache_blocks);
  patch->kv_cache_blocks_offset = kv_cache_blocks_offset;
  return patch;
}

// ---------------------------------------------------------------------------
// Basic CRUD tests
// ---------------------------------------------------------------------------

TEST(ExecutorRequestManagerTest, AddAndGet) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  mgr.AddInferRequest(1, req);

  auto got = mgr.GetInferRequest(1);
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got->req_id, 1);
}

TEST(ExecutorRequestManagerTest, GetNonExistent) {
  ExecutorRequestManager mgr;
  EXPECT_EQ(mgr.GetInferRequest(999), nullptr);
}

TEST(ExecutorRequestManagerTest, EraseRequest) {
  ExecutorRequestManager mgr;
  mgr.AddInferRequest(1, MakeSimpleRequest(1));
  ASSERT_NE(mgr.GetInferRequest(1), nullptr);

  mgr.EraseRequest(1);
  EXPECT_EQ(mgr.GetInferRequest(1), nullptr);
}

TEST(ExecutorRequestManagerTest, AddOverwrite) {
  ExecutorRequestManager mgr;
  auto req1 = MakeSimpleRequest(1);
  req1->step = 10;
  mgr.AddInferRequest(1, req1);

  auto req2 = MakeSimpleRequest(1);
  req2->step = 20;
  mgr.AddInferRequest(1, req2);

  auto got = mgr.GetInferRequest(1);
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got->step, 20);
}

// ---------------------------------------------------------------------------
// UpdateInferRequest basic fields
// ---------------------------------------------------------------------------

TEST(ExecutorRequestManagerTest, UpdateBasicFields) {
  ExecutorRequestManager mgr;
  mgr.AddInferRequest(1, MakeSimpleRequest(1));

  auto patch = MakePatch(1, InferStage::kDecode, /*step=*/5,
                         /*delta_forwarding_tokens=*/{100},
                         /*forwarding_tokens_offset=*/0,
                         /*delta_kv_cache_blocks=*/{10},
                         /*kv_cache_blocks_offset=*/0);
  patch->forwarding_tokens_draft_num = 3;
  patch->kv_cached_token_num = 42;
  patch->prefix_cache_len = 7;
  patch->sampling_token_num = 2;

  mgr.UpdateInferRequest(1, patch);

  auto got = mgr.GetInferRequest(1);
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got->infer_stage, InferStage::kDecode);
  EXPECT_EQ(got->step, 5);
  EXPECT_EQ(got->spec_state.forwarding_tokens_draft_num, 3u);
  EXPECT_EQ(got->kv_cached_token_num, 42u);
  EXPECT_EQ(got->prefix_cache_len, 7);
  EXPECT_EQ(got->sampling_token_num, 2u);
  // Admitted with prefix 0, so a later prefix must not be copied into the NextN ledger.
  EXPECT_EQ(got->spec_state.nextn_cached_token_num, 0u);
  EXPECT_TRUE(got->spec_state.nextn_prefix_hit_applied);
}

TEST(ExecutorRequestManagerTest, PrefixHitInheritsNextnOnce) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  req->prefix_cache_len = 64;
  mgr.AddInferRequest(1, req);
  auto got = mgr.GetInferRequest(1);
  ASSERT_NE(got, nullptr);
  // Row 63 embeds token[64], which the hit did not match.
  EXPECT_EQ(got->spec_state.nextn_cached_token_num, 63u);

  auto patch = MakePatch(1, InferStage::kContext, /*step=*/1, /*delta_forwarding_tokens=*/{1},
                         /*forwarding_tokens_offset=*/0, /*delta_kv_cache_blocks=*/{1},
                         /*kv_cache_blocks_offset=*/0);
  patch->prefix_cache_len = 128;
  patch->kv_cached_token_num = 128;
  mgr.UpdateInferRequest(1, patch);
  EXPECT_EQ(got->spec_state.nextn_cached_token_num, 63u);
  EXPECT_FALSE(NoteNextnCacheWrite(got->spec_state, got->req_id, /*write_pos=*/64, /*count=*/64).OK());
  EXPECT_TRUE(NoteNextnCacheWrite(got->spec_state, got->req_id, /*write_pos=*/63, /*count=*/1).OK());
  EXPECT_EQ(got->spec_state.nextn_cached_token_num, 64u);
  EXPECT_TRUE(NoteNextnCacheWrite(got->spec_state, got->req_id, /*write_pos=*/64, /*count=*/64).OK());
  EXPECT_EQ(got->spec_state.nextn_cached_token_num, 128u);
  const Status hole = NoteNextnCacheWrite(got->spec_state, got->req_id, /*write_pos=*/256, /*count=*/1);
  EXPECT_EQ(hole.GetCode(), RET_INVALID_ARGUMENT);
}

// ---------------------------------------------------------------------------
// Incremental forwarding_tokens update
// ---------------------------------------------------------------------------

TEST(ExecutorRequestManagerTest, UpdateForwardingTokens_FullReplace) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  req->forwarding_tokens = {1, 2, 3};
  mgr.AddInferRequest(1, req);

  // offset=0 means full replacement via move.
  auto patch = MakePatch(1, InferStage::kContext, 0,
                         /*delta_forwarding_tokens=*/{10, 20, 30, 40},
                         /*forwarding_tokens_offset=*/0,
                         /*delta_kv_cache_blocks=*/{},
                         /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch);

  auto got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->forwarding_tokens, (std::vector<int>{10, 20, 30, 40}));
}

TEST(ExecutorRequestManagerTest, UpdateForwardingTokens_IncrementalAppend) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  req->forwarding_tokens = {1, 2, 3};
  mgr.AddInferRequest(1, req);

  // offset=3 means keep first 3 tokens, append delta at position 3.
  auto patch = MakePatch(1, InferStage::kDecode, 1,
                         /*delta_forwarding_tokens=*/{4, 5},
                         /*forwarding_tokens_offset=*/3,
                         /*delta_kv_cache_blocks=*/{},
                         /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch);

  auto got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->forwarding_tokens, (std::vector<int>{1, 2, 3, 4, 5}));
}

// A patch offset smaller than the cached size means the scheduler re-sent from
// a safe prefix (draft-token rejection): resize() must drop the stale tail
// before the delta is copied in, instead of keeping rejected draft tokens.
TEST(ExecutorRequestManagerTest, UpdateForwardingTokens_TruncatesStaleTail) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  // Executor previously synced 8 tokens, of which the last 3 were drafts later
  // rejected; the patch re-sends from offset 5 with new tokens.
  req->forwarding_tokens = {10, 20, 30, 40, 50, 60, 70, 80};
  mgr.AddInferRequest(1, req);

  auto patch = MakePatch(1, InferStage::kDecode, 1,
                         /*delta_forwarding_tokens=*/{65, 75},
                         /*forwarding_tokens_offset=*/5,
                         /*delta_kv_cache_blocks=*/{},
                         /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch);

  auto got = mgr.GetInferRequest(1);
  // Stale tail {60, 70, 80} is dropped by resize(); the delta lands at offset 5.
  EXPECT_EQ(got->forwarding_tokens, (std::vector<int>{10, 20, 30, 40, 50, 65, 75}));
}

// ---------------------------------------------------------------------------
// kv_cache_blocks update (always transferred in full)
// ---------------------------------------------------------------------------

TEST(ExecutorRequestManagerTest, UpdateKvCacheBlocks_FullReplace) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  req->kv_cache_blocks = {100, 200};
  mgr.AddInferRequest(1, req);

  auto patch = MakePatch(1, InferStage::kContext, 0,
                         /*delta_forwarding_tokens=*/{},
                         /*forwarding_tokens_offset=*/0,
                         /*delta_kv_cache_blocks=*/{300, 400, 500},
                         /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch);

  auto got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->kv_cache_blocks, (std::vector<int>{300, 400, 500}));
}

TEST(ExecutorRequestManagerTest, UpdateKvCacheBlocks_IgnoresOffset) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  req->kv_cache_blocks = {100, 200};
  mgr.AddInferRequest(1, req);

  // kv_cache_blocks are not transferred incrementally: the delta always carries
  // the full list and replaces whatever was cached, regardless of offset.
  auto patch = MakePatch(1, InferStage::kDecode, 1,
                         /*delta_forwarding_tokens=*/{},
                         /*forwarding_tokens_offset=*/0,
                         /*delta_kv_cache_blocks=*/{300},
                         /*kv_cache_blocks_offset=*/2);
  mgr.UpdateInferRequest(1, patch);

  auto got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->kv_cache_blocks, (std::vector<int>{300}));
}

// ---------------------------------------------------------------------------
// Multi-step incremental updates (simulate realistic decode flow)
// ---------------------------------------------------------------------------

TEST(ExecutorRequestManagerTest, UpdateIncrementalMultipleSteps) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  mgr.AddInferRequest(1, req);

  // Step 0: context decode - full replacement (offset=0).
  auto patch0 = MakePatch(1, InferStage::kContext, 0,
                          /*delta_forwarding_tokens=*/{10, 20, 30},
                          /*forwarding_tokens_offset=*/0,
                          /*delta_kv_cache_blocks=*/{1, 2},
                          /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch0);

  auto got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->forwarding_tokens, (std::vector<int>{10, 20, 30}));
  EXPECT_EQ(got->kv_cache_blocks, (std::vector<int>{1, 2}));

  // Step 1: decode - incremental append for forwarding_tokens; kv_cache_blocks
  // always carries the full list.
  auto patch1 = MakePatch(1, InferStage::kDecode, 1,
                          /*delta_forwarding_tokens=*/{40},
                          /*forwarding_tokens_offset=*/3,
                          /*delta_kv_cache_blocks=*/{1, 2, 3},
                          /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch1);

  got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->forwarding_tokens, (std::vector<int>{10, 20, 30, 40}));
  EXPECT_EQ(got->kv_cache_blocks, (std::vector<int>{1, 2, 3}));

  // Step 2: another incremental append for forwarding_tokens; kv_cache_blocks
  // is re-sent in full (unchanged content).
  auto patch2 = MakePatch(1, InferStage::kDecode, 2,
                          /*delta_forwarding_tokens=*/{50, 60},
                          /*forwarding_tokens_offset=*/4,
                          /*delta_kv_cache_blocks=*/{1, 2, 3},
                          /*kv_cache_blocks_offset=*/0);
  mgr.UpdateInferRequest(1, patch2);

  got = mgr.GetInferRequest(1);
  EXPECT_EQ(got->forwarding_tokens, (std::vector<int>{10, 20, 30, 40, 50, 60}));
  EXPECT_EQ(got->kv_cache_blocks, (std::vector<int>{1, 2, 3}));
}

// ---------------------------------------------------------------------------
// Error handling
// ---------------------------------------------------------------------------

TEST(ExecutorRequestManagerTest, UpdateNonExistentThrows) {
  ExecutorRequestManager mgr;
  auto patch = MakePatch(999, InferStage::kContext, 0, {}, 0, {}, 0);
  EXPECT_ANY_THROW(mgr.UpdateInferRequest(999, patch));
}

TEST(ExecutorRequestManagerTest, UpdateAfterEraseThrows) {
  ExecutorRequestManager mgr;
  auto req = MakeSimpleRequest(1);
  req->forwarding_tokens = {1, 2, 3};
  mgr.AddInferRequest(1, req);

  // Recompute/finish signal evicts the cache on both sides.
  mgr.EraseRequest(1);

  // A stale patch (engine already switched to patch mode before the finish)
  // arrives for the erased req: must throw, not resurrect/update state.
  auto patch = MakePatch(1, InferStage::kDecode, 5, /*delta_forwarding_tokens=*/{4},
                         /*forwarding_tokens_offset=*/3, /*delta_kv_cache_blocks=*/{},
                         /*kv_cache_blocks_offset=*/0);
  EXPECT_ANY_THROW(mgr.UpdateInferRequest(1, patch));

  // The erased entry must not have been resurrected by the failed update.
  EXPECT_EQ(mgr.GetInferRequest(1), nullptr);
}

// The NextN ledger starts one short of a cross-request hit: row P-1 embeds token P, which the hit did not
// match, so the hitter recomputes that row into a private copy of the block.
TEST(NextnPrefixHitLedgerTest, LedgerLengthIsOneShortAndNeverNegative) {
  EXPECT_EQ(NextnLedgerLengthForPrefixHit(0), 0u);
  EXPECT_EQ(NextnLedgerLengthForPrefixHit(-3), 0u);
  EXPECT_EQ(NextnLedgerLengthForPrefixHit(1), 0u);
  EXPECT_EQ(NextnLedgerLengthForPrefixHit(64), 63u);
}

// The NextN boundary page is taken from the hit prefix exactly once: the block that ends the matched prefix.
// It must also stay frozen afterwards -- a later, longer prefix would point at a page this request has already
// overwritten, and the int8 sidecar copy would then clobber freshly written KV.
TEST(NextnPrefixHitLedgerTest, BoundaryDstBlockComesFromTheAlignedPrefixAndStaysFrozen) {
  ExecutorInferRequest req;
  req.prefix_cache_len = 128;
  req.block_token_num = 64;
  req.kv_cache_blocks = {7, 8, 9};
  req.nextn_boundary_src_block = 8;
  req.nextn_boundary_dst_block = -1;

  ForwardRequest* fr = req.GetForwardRequest(/*attn_dp_group_id_local=*/0, /*attn_dp_rank_id=*/0,
                                             /*layer_num=*/1);
  ASSERT_NE(fr, nullptr);
  // 128 / 64 - 1 == 1 -> the second block of this request's own list.
  EXPECT_EQ(fr->nextn_boundary_dst_block, 8);

  req.prefix_cache_len = 192;  // would map to block 2 if it were recomputed
  fr = req.GetForwardRequest(0, 0, 1);
  ASSERT_NE(fr, nullptr);
  EXPECT_EQ(fr->nextn_boundary_dst_block, 8);
}

// Chunked prefill writes the ledger in overlapping steps (write_pos < cached is normal, only write_pos > cached
// is a hole). An overlap must move the ledger forward, never back.
TEST(NextnPrefixHitLedgerTest, OverlappingWriteAdvancesWithoutRegressing) {
  SpeculativeState state;
  EXPECT_TRUE(NoteNextnCacheWrite(state, /*req_id=*/1, /*write_pos=*/0, /*count=*/64).OK());
  EXPECT_EQ(state.nextn_cached_token_num, 64u);
  // write_pos 32 < 64 -> overlap, not a hole: end (96) must extend the ledger.
  EXPECT_TRUE(NoteNextnCacheWrite(state, /*req_id=*/1, /*write_pos=*/32, /*count=*/64).OK());
  EXPECT_EQ(state.nextn_cached_token_num, 96u);
  // A fully contained write leaves the ledger untouched.
  EXPECT_TRUE(NoteNextnCacheWrite(state, /*req_id=*/1, /*write_pos=*/0, /*count=*/16).OK());
  EXPECT_EQ(state.nextn_cached_token_num, 96u);
}

// Inherit is applied once per request: a later call must not paper over a hole that the first one exposed.
TEST(NextnPrefixHitLedgerTest, InheritIsWrittenOnceAndOnlyIntoAnEmptyLedger) {
  {
    SpeculativeState state;
    InheritNextnCacheFromPrefixHit(state, 128);
    EXPECT_TRUE(state.nextn_prefix_hit_applied);
    EXPECT_EQ(state.nextn_cached_token_num, 127u);
    // A second hit (new prefix length) is ignored: the ledger was already seeded for this request.
    InheritNextnCacheFromPrefixHit(state, 200);
    EXPECT_EQ(state.nextn_cached_token_num, 127u);
  }
  {
    // No prefix: the flag still latches, but the ledger stays untouched.
    SpeculativeState state;
    InheritNextnCacheFromPrefixHit(state, 0);
    EXPECT_TRUE(state.nextn_prefix_hit_applied);
    EXPECT_EQ(state.nextn_cached_token_num, 0u);
  }
  {
    // A non-empty ledger belongs to earlier NextN writes and must not be overwritten by a hit.
    SpeculativeState state;
    state.nextn_cached_token_num = 40;
    InheritNextnCacheFromPrefixHit(state, 128);
    EXPECT_TRUE(state.nextn_prefix_hit_applied);
    EXPECT_EQ(state.nextn_cached_token_num, 40u);
  }
}

}  // namespace
}  // namespace ksana_llm
