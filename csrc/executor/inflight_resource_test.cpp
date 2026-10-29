/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>

#include "configure/schedule_config_parser.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "runtime/executor_infer_request.h"
#include "runtime/schedule_output.h"

namespace ksana_llm {
namespace {

// ---------------------------------------------------------------------------
// CompressorSlotResource
// ---------------------------------------------------------------------------

class CompressorSlotResourceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // max_batch_size=32, max_pp_batch_num=1 → slot_pool_capacity=32
    config_.max_batch_size = 32;
    config_.max_pp_batch_num = 1;
    resource_ = std::make_shared<CompressorSlotResource>();
    resource_->Init(config_);
  }

  RuntimeConfig config_{};
  std::shared_ptr<CompressorSlotResource> resource_;
};

TEST_F(CompressorSlotResourceTest, InitCreatesFullPool) {
  // All 32 slots should be free after Init.
  EXPECT_FALSE(resource_->Has(0));
  EXPECT_FALSE(resource_->Has(100));
}

TEST_F(CompressorSlotResourceTest, AllocAssignsSlot) {
  resource_->Alloc(42);
  EXPECT_TRUE(resource_->Has(42));
  // The pool uses LIFO (vector stack); the specific slot index is implementation-defined.
  // Assert only that a valid slot in [0, slot_pool_capacity) is assigned.
  int slot = resource_->Get(42);
  EXPECT_GE(slot, 0);
  EXPECT_LT(slot, 32);  // pool capacity = max_batch_size * max_pp_batch_num = 32 * 1
}

TEST_F(CompressorSlotResourceTest, AllocIsIdempotent) {
  resource_->Alloc(1);
  int first = resource_->Get(1);
  resource_->Alloc(1);  // second call: no-op
  EXPECT_EQ(first, resource_->Get(1));
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotAdoptsExactSlot) {
  // pd_v2 PP cross-stage: a remote decode executor adopts the chief-chosen slot.
  EXPECT_TRUE(resource_->AllocWithSlot(7, 5));
  EXPECT_TRUE(resource_->Has(7));
  EXPECT_EQ(5, resource_->Get(7));
  EXPECT_EQ(0u, resource_->AdoptConflictCount());
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotIsIdempotent) {
  EXPECT_TRUE(resource_->AllocWithSlot(7, 5));
  EXPECT_TRUE(resource_->AllocWithSlot(7, 5));  // re-adopt across PP micro-batches: no-op
  EXPECT_EQ(5, resource_->Get(7));
  EXPECT_EQ(0u, resource_->AdoptConflictCount());
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotRemovesFromFreeList) {
  // The adopted slot must leave the free-list so a later plain Alloc cannot hand
  // out the same index (keeps the free-set mirroring the chief authority).
  EXPECT_TRUE(resource_->AllocWithSlot(7, 5));
  resource_->Alloc(8);
  EXPECT_NE(5, resource_->Get(8));
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotRejectsOutOfRange) {
  // Refusals must NOT throw: the only caller runs in the preprocess thread, whose
  // caller (model_runner.cpp) has no try/catch — an exception would kill the executor.
  EXPECT_FALSE(resource_->AllocWithSlot(7, 32));  // one past the end of the pool
  EXPECT_FALSE(resource_->AllocWithSlot(7, 33));
  EXPECT_FALSE(resource_->AllocWithSlot(7, -1));
  EXPECT_FALSE(resource_->Has(7));  // nothing recorded for the request
  EXPECT_EQ(3u, resource_->AdoptConflictCount());
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotRejectsAlreadyTakenSlot) {
  // Slot taken by a plain Alloc is no longer free; a divergent adopt must fail loud
  // (return false + count), not throw and not silently succeed.
  resource_->Alloc(1);
  int taken = resource_->Get(1);
  EXPECT_FALSE(resource_->AllocWithSlot(2, taken));
  EXPECT_FALSE(resource_->Has(2));
  EXPECT_EQ(taken, resource_->Get(1));  // the incumbent keeps its slot
  EXPECT_EQ(1u, resource_->AdoptConflictCount());
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotRejectsDivergentExistingSlot) {
  // The corruption the chief-authority design exists to prevent: this node already gave
  // the request slot X (self-allocated before K arrived) while Prefill wrote to K. The
  // old code returned silently here, so Get() kept returning X → stale state, no logs.
  resource_->Alloc(7);
  const int self_allocated = resource_->Get(7);
  const int chief_slot = (self_allocated == 5) ? 6 : 5;
  EXPECT_FALSE(resource_->AllocWithSlot(7, chief_slot));
  EXPECT_EQ(self_allocated, resource_->Get(7));  // mapping untouched
  EXPECT_EQ(1u, resource_->AdoptConflictCount());
  // The refused slot must stay free — a refusal may not consume pool capacity.
  EXPECT_TRUE(resource_->AllocWithSlot(8, chief_slot));
  EXPECT_EQ(chief_slot, resource_->Get(8));
}

TEST_F(CompressorSlotResourceTest, AllocWithSlotThenFreeRecycles) {
  EXPECT_TRUE(resource_->AllocWithSlot(7, 5));
  resource_->Free(7);
  EXPECT_FALSE(resource_->Has(7));
  EXPECT_TRUE(resource_->AllocWithSlot(9, 5));  // slot 5 free again after Free
  EXPECT_EQ(5, resource_->Get(9));
}

TEST_F(CompressorSlotResourceTest, AllocReturnsDistinctSlots) {
  resource_->Alloc(10);
  resource_->Alloc(20);
  resource_->Alloc(30);
  // The pool now uses LIFO (vector stack), so specific slot indices depend on
  // pool initialisation order. Only assert that each request gets a distinct slot.
  EXPECT_NE(resource_->Get(10), resource_->Get(20));
  EXPECT_NE(resource_->Get(20), resource_->Get(30));
  EXPECT_NE(resource_->Get(10), resource_->Get(30));
}

TEST_F(CompressorSlotResourceTest, FreeRecyclesSlot) {
  resource_->Alloc(7);
  resource_->Free(7);
  EXPECT_FALSE(resource_->Has(7));
  // The freed slot must be recycled back into the pool so a new alloc can succeed.
  resource_->Alloc(99);
  EXPECT_TRUE(resource_->Has(99));
}

TEST_F(CompressorSlotResourceTest, FreeUnknownIdIsNoop) { EXPECT_NO_FATAL_FAILURE(resource_->Free(999)); }

TEST_F(CompressorSlotResourceTest, ExhaustPoolRefusesTryAlloc) {
  for (int i = 0; i < 32; ++i) {  // pool capacity
    resource_->Alloc(1000 + i);
  }
  EXPECT_EQ(0u, resource_->AllocExhaustedCount());
  // TryAlloc reports the failure instead of throwing: its caller (the pd_v2 IPC reserve
  // path) can fail the single request cleanly before it is ever submitted.
  EXPECT_FALSE(resource_->TryAlloc(2000));
  EXPECT_FALSE(resource_->Has(2000));
  EXPECT_EQ(1u, resource_->AllocExhaustedCount());
}

TEST_F(CompressorSlotResourceTest, GetAndHasAreConsistent) {
  resource_->Alloc(123);
  EXPECT_TRUE(resource_->Has(123));
  resource_->Free(123);
  EXPECT_FALSE(resource_->Has(123));
}

TEST_F(CompressorSlotResourceTest, TailPreparedMovedToCompressorShared) {
  // tail_prepared_req_ids_ has been moved out of CompressorSlotResource.
  // Verify that Alloc/Free/Get work independently of tail-bookkeeping.
  resource_->Alloc(1);
  resource_->Free(1);
  resource_->Alloc(1);  // re-use the freed slot
  EXPECT_TRUE(resource_->Has(1));
}

// ---------------------------------------------------------------------------
// InflightResourceManager
// ---------------------------------------------------------------------------

class InflightResourceManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    mgr_ = std::make_shared<InflightResourceManager>();
    // Use a small pool so the reuse tests make sense: 4 slots.
    RuntimeConfig cfg;
    cfg.max_batch_size = 4;
    cfg.max_pp_batch_num = 1;
    auto res = std::make_shared<CompressorSlotResource>();
    res->Init(cfg);
    slot_res_ = res.get();
    mgr_->RegisterResource("compressor_slot", std::move(res));
  }

  // Helper: create one ExecutorInferRequest with the given req_id.
  static std::shared_ptr<ExecutorInferRequest> MakeReq(int64_t req_id) {
    auto req = std::make_shared<ExecutorInferRequest>();
    req->req_id = req_id;
    return req;
  }

  // Helper: a pd_v2 request whose decode topology advertises the chief-chosen slot.
  // On a remote PP worker this scalar is the only carrier of K.
  static std::shared_ptr<ExecutorInferRequest> MakeReqWithChiefSlot(int64_t req_id, int slot) {
    auto req = MakeReq(req_id);
    req->pd_v2_decode_topology.pd_v2_compressor_slot = slot;
    return req;
  }

  static std::shared_ptr<ExecutorInferRequest> MakeReqWithStageSlot(int64_t req_id, int slot) {
    auto req = MakeReq(req_id);
    req->pd_v2_decode_topology.stages.resize(1);
    req->pd_v2_decode_topology.stages[0].state_targets.resize(1);
    req->pd_v2_decode_topology.stages[0].state_targets[0].decode_compressor_slot_id = slot;
    return req;
  }

  // Helper: a ScheduleOutput carrying exactly one pre-built running request.
  static ScheduleOutput MakeSOWithReq(std::shared_ptr<ExecutorInferRequest> req) {
    ScheduleOutput so;
    so.executor_running_reqs.push_back(std::move(req));
    so.finish_req_ids.push_back({});
    so.recompute_req_ids.push_back({});
    return so;
  }

  // Helper: build a simple ScheduleOutput with running / finish / recompute lists.
  static ScheduleOutput MakeSO(std::vector<int64_t> running_ids, std::vector<int64_t> finish_ids = {},
                               std::vector<int64_t> recompute_ids = {}) {
    ScheduleOutput so;
    for (auto id : running_ids) so.executor_running_reqs.push_back(MakeReq(id));
    if (!finish_ids.empty()) {
      so.finish_req_ids.push_back(finish_ids);
      so.recompute_req_ids.push_back({});
    } else if (!recompute_ids.empty()) {
      so.finish_req_ids.push_back({});
      so.recompute_req_ids.push_back(recompute_ids);
    } else {
      so.finish_req_ids.push_back({});
      so.recompute_req_ids.push_back({});
    }
    return so;
  }

  std::shared_ptr<InflightResourceManager> mgr_;
  CompressorSlotResource* slot_res_ = nullptr;  // non-owning, for direct assertions
};

TEST_F(InflightResourceManagerTest, ProcessAllocAssignsSlots) {
  auto so = MakeSO({10, 20});
  mgr_->ProcessScheduleOutput(so);
  EXPECT_TRUE(slot_res_->Has(10));
  EXPECT_TRUE(slot_res_->Has(20));
  EXPECT_NE(slot_res_->Get(10), slot_res_->Get(20));
}

TEST_F(InflightResourceManagerTest, ProcessAllocIdempotentAcrossCalls) {
  auto so1 = MakeSO({1});
  mgr_->ProcessScheduleOutput(so1);
  int slot = slot_res_->Get(1);

  auto so2 = MakeSO({1});  // same req
  mgr_->ProcessScheduleOutput(so2);
  EXPECT_EQ(slot, slot_res_->Get(1));  // slot unchanged
}

TEST_F(InflightResourceManagerTest, ProcessAdoptsChiefAdvertisedSlot) {
  // pd_v2 PP cross-stage: the manager must route "compressor_slot" through AllocWithSlot
  // so the slot this node uses equals the slot Prefill RDMA-wrote to.
  mgr_->ProcessScheduleOutput(MakeSOWithReq(MakeReqWithChiefSlot(11, 2)));
  EXPECT_EQ(2, slot_res_->Get(11));
  EXPECT_EQ(0u, slot_res_->AdoptConflictCount());
}

TEST_F(InflightResourceManagerTest, ProcessFallsBackToStageAdvertisedSlot) {
  mgr_->ProcessScheduleOutput(MakeSOWithReq(MakeReqWithStageSlot(12, 1)));
  EXPECT_EQ(1, slot_res_->Get(12));
  EXPECT_EQ(0u, slot_res_->AdoptConflictCount());
}

TEST_F(InflightResourceManagerTest, HeaderSlotTakesPrecedenceOverStageSlot) {
  auto req = MakeReqWithStageSlot(13, 1);
  req->pd_v2_decode_topology.pd_v2_compressor_slot = 2;

  mgr_->ProcessScheduleOutput(MakeSOWithReq(req));
  EXPECT_EQ(2, slot_res_->Get(13));
  EXPECT_EQ(0u, slot_res_->AdoptConflictCount());
}

TEST_F(InflightResourceManagerTest, NonCompressorResourceNameDoesNotAdoptAdvertisedSlot) {
  InflightResourceManager mgr;
  RuntimeConfig cfg;
  cfg.max_batch_size = 4;
  cfg.max_pp_batch_num = 1;
  auto resource = std::make_shared<CompressorSlotResource>();
  resource->Init(cfg);
  auto* resource_ptr = resource.get();
  mgr.RegisterResource("mamba_slot", std::move(resource));

  mgr.ProcessScheduleOutput(MakeSOWithReq(MakeReqWithChiefSlot(14, 0)));
  EXPECT_TRUE(resource_ptr->Has(14));
  EXPECT_NE(resource_ptr->Get(14), 0);
}

TEST_F(InflightResourceManagerTest, NullResourceRegistrationIsIgnored) {
  InflightResourceManager mgr;
  mgr.RegisterResource("null", nullptr);

  EXPECT_EQ(mgr.GetTypedResource<CompressorSlotResource>("null"), nullptr);
  EXPECT_NO_FATAL_FAILURE(mgr.ProcessScheduleOutput(MakeSO({15})));
}

TEST_F(InflightResourceManagerTest, AdoptConflictFallsBackWithoutThrowing) {
  // Free-sets diverged: this node self-allocated for req 11 before K arrived. The adopt
  // must be refused, recorded, and degraded to the incumbent slot — NOT thrown out of the
  // preprocess thread (model_runner.cpp has no try/catch; an exception kills the executor).
  mgr_->ProcessScheduleOutput(MakeSO({11}));
  const int self_allocated = slot_res_->Get(11);
  const int chief_slot = (self_allocated == 0) ? 1 : 0;

  EXPECT_NO_THROW(mgr_->ProcessScheduleOutput(MakeSOWithReq(MakeReqWithChiefSlot(11, chief_slot))));
  EXPECT_EQ(self_allocated, slot_res_->Get(11));
  EXPECT_EQ(1u, slot_res_->AdoptConflictCount());
}

TEST_F(InflightResourceManagerTest, ProcessFreeReturnsSlot) {
  auto so_alloc = MakeSO({5});
  mgr_->ProcessScheduleOutput(so_alloc);
  EXPECT_TRUE(slot_res_->Has(5));

  auto so_free = MakeSO({}, {5});
  mgr_->ProcessScheduleOutput(so_free);
  EXPECT_FALSE(slot_res_->Has(5));
}

TEST_F(InflightResourceManagerTest, ProcessFreeUnknownIsNoop) {
  auto so = MakeSO({}, {999});
  EXPECT_NO_FATAL_FAILURE(mgr_->ProcessScheduleOutput(so));
}

TEST_F(InflightResourceManagerTest, ProcessRecomputeReturnsSlot) {
  auto so_alloc = MakeSO({7});
  mgr_->ProcessScheduleOutput(so_alloc);
  EXPECT_TRUE(slot_res_->Has(7));

  auto so_rec = MakeSO({}, {}, {7});
  mgr_->ProcessScheduleOutput(so_rec);
  EXPECT_FALSE(slot_res_->Has(7));
}

TEST_F(InflightResourceManagerTest, ExhaustThenFreeAllowsReuse) {
  // Fill all 4 slots.
  auto so_fill = MakeSO({0, 1, 2, 3});
  mgr_->ProcessScheduleOutput(so_fill);

  // Free one and allocate again: the freed slot must be reusable.
  mgr_->ProcessScheduleOutput(MakeSO({}, {0}));
  EXPECT_NO_THROW(mgr_->ProcessScheduleOutput(MakeSO({5})));
  EXPECT_TRUE(slot_res_->Has(5));
}

TEST_F(InflightResourceManagerTest, FreeAndAllocInSameSO) {
  // Fill all 4 slots (mirrors max_pp_batch_num=2 with full batches).
  mgr_->ProcessScheduleOutput(MakeSO({0, 1, 2, 3}));

  // A single SO that simultaneously finishes {0, 1} and adds new requests {4, 5}
  // while keeping {2, 3} running.  The slot pool (capacity=4) would be exhausted
  // if Alloc ran before Free; Free-first must allow this to succeed.
  EXPECT_NO_THROW(mgr_->ProcessScheduleOutput(MakeSO({2, 3, 4, 5}, {0, 1})));

  EXPECT_FALSE(slot_res_->Has(0));
  EXPECT_FALSE(slot_res_->Has(1));
  EXPECT_TRUE(slot_res_->Has(2));
  EXPECT_TRUE(slot_res_->Has(3));
  EXPECT_TRUE(slot_res_->Has(4));
  EXPECT_TRUE(slot_res_->Has(5));
}

TEST_F(InflightResourceManagerTest, GetTypedResourceReturnsCorrectPointer) {
  auto* p = mgr_->GetTypedResource<CompressorSlotResource>("compressor_slot");
  EXPECT_EQ(slot_res_, p);
}

TEST_F(InflightResourceManagerTest, GetTypedResourceMissingNameReturnsNull) {
  EXPECT_EQ(nullptr, mgr_->GetTypedResource<CompressorSlotResource>("nonexistent"));
}

// LiveRequestSet 必须把 running / finish / recompute 三类都算作 live：漏掉任何一类，
// SweepStale 都会把还在收尾的请求的槽位回收掉。
TEST_F(InflightResourceManagerTest, LiveRequestSetSeesRunningFinishAndRecompute) {
  // MakeSO 只允许 finish / recompute 二选一，这里手搭三个列表都在的 ScheduleOutput。
  ScheduleOutput so;
  so.executor_running_reqs.push_back(MakeReq(1));
  so.finish_req_ids.push_back({2});
  so.recompute_req_ids.push_back({3});
  LiveRequestSet live(so);
  EXPECT_TRUE(live.Contains(1));
  EXPECT_TRUE(live.Contains(2));
  EXPECT_TRUE(live.Contains(3));
  EXPECT_FALSE(live.Contains(4));
}

// 池子耗尽时（free*8 < capacity）对账：不在本轮 live 集合里的请求（块分配失败、
// 传输失败、全局 cache 准入丢弃等路径离开 running）必须被回收，否则槽位永久泄漏。
TEST_F(InflightResourceManagerTest, SweepStaleReclaimsLeakedSlotsWhenPoolExhausted) {
  mgr_->ProcessScheduleOutput(MakeSO({1, 2, 3, 4}));
  EXPECT_TRUE(slot_res_->Has(1));
  EXPECT_TRUE(slot_res_->Has(4));

  // 下一轮 running/finish/recompute 都不含 1..4：全部是泄漏槽位，池子已无空闲。
  mgr_->ProcessScheduleOutput(MakeSO({}));
  EXPECT_FALSE(slot_res_->Has(1));
  EXPECT_FALSE(slot_res_->Has(4));

  // 回收后池子可再次分配满。
  EXPECT_NO_THROW(mgr_->ProcessScheduleOutput(MakeSO({7, 8, 9, 10})));
  EXPECT_TRUE(slot_res_->Has(7));
  EXPECT_TRUE(slot_res_->Has(10));
}

// 对账不能误伤仍在 running 的请求。
TEST_F(InflightResourceManagerTest, SweepStaleKeepsLiveRequestSlots) {
  mgr_->ProcessScheduleOutput(MakeSO({1, 2, 3, 4}));
  mgr_->ProcessScheduleOutput(MakeSO({1, 2, 3, 4}));
  EXPECT_TRUE(slot_res_->Has(1));
  EXPECT_TRUE(slot_res_->Has(2));
  EXPECT_TRUE(slot_res_->Has(3));
  EXPECT_TRUE(slot_res_->Has(4));
}

TEST_F(InflightResourceManagerTest, ProcessWithNoResourcesIsNoop) {
  auto empty_mgr = std::make_shared<InflightResourceManager>();
  auto so = MakeSO({1, 2});
  EXPECT_NO_FATAL_FAILURE(empty_mgr->ProcessScheduleOutput(so));
}

}  // namespace
}  // namespace ksana_llm
