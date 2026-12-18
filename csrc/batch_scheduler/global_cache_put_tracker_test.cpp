/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "batch_scheduler/global_cache_put_tracker.h"
#include "cache_manager/cache_manager_interface.h"
#include "ipc/functions/global_cache_put_done.h"
#include "loguru.hpp"
#include "runtime/infer_request.h"
#include "utils/request.h"

namespace ksana_llm {
namespace {

class MaxLogVerbosityEnv : public ::testing::Environment {
 public:
  void SetUp() override { loguru::g_stderr_verbosity = loguru::Verbosity_MAX; }
};
static auto* unused_log_env = ::testing::AddGlobalTestEnvironment(new MaxLogVerbosityEnv());

class MockCacheManager : public CacheManagerInterface {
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
};

std::shared_ptr<InferRequest> MakeInferRequest(int64_t req_id, InferStage stage) {
  auto input = std::make_shared<KsanaPythonInput>();
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = req_id;
  infer_req->infer_stage = stage;
  return infer_req;
}

class PutTrackerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    mock_cm_ = std::make_shared<testing::NiceMock<MockCacheManager>>();
    tracker_ = std::make_unique<GlobalCachePutTracker>(kDeviceCount, mock_cm_);
  }

  static constexpr int kDeviceCount = 2;
  std::shared_ptr<testing::NiceMock<MockCacheManager>> mock_cm_;
  std::unique_ptr<GlobalCachePutTracker> tracker_;
};

TEST_F(PutTrackerTest, DecodeRequestNotTracked) {
  auto req = MakeInferRequest(100, InferStage::kDecode);
  tracker_->OnBatchDispatched({req});
  EXPECT_FALSE(tracker_->DeferDestructionIfNeeded(100));
}

TEST_F(PutTrackerTest, PrefillRequestTracked) {
  auto req = MakeInferRequest(200, InferStage::kContext);
  tracker_->OnBatchDispatched({req});
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(200));
  EXPECT_TRUE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, AllDevicesDoneTriggersDestroyFinishedRequest) {
  auto req = MakeInferRequest(300, InferStage::kContext);
  req->cache_manager = mock_cm_;  // Drain 时按 pending_cache_managers 调 EndSwaPutHold
  tracker_->OnBatchDispatched({req});
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(300));
  EXPECT_TRUE(tracker_->HasDeferredRequests());

  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(300)).Times(1);
  EXPECT_CALL(*mock_cm_, EndSwaPutHold(300)).Times(1);

  tracker_->OnDevicePutDone(0, 300);
  EXPECT_TRUE(tracker_->HasDeferredRequests());
  EXPECT_EQ(tracker_->DrainPutCompletions(), 0u);  // 未齐

  tracker_->OnDevicePutDone(1, 300);
  EXPECT_TRUE(tracker_->HasPendingCompletions());
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);
  EXPECT_FALSE(tracker_->HasDeferredRequests());
  EXPECT_FALSE(tracker_->HasPendingCompletions());
}

TEST_F(PutTrackerTest, NoDeferWhenAllDoneBeforeReset) {
  auto req = MakeInferRequest(400, InferStage::kContext);
  req->cache_manager = mock_cm_;
  tracker_->OnBatchDispatched({req});

  EXPECT_CALL(*mock_cm_, EndSwaPutHold(400)).Times(1);
  tracker_->OnDevicePutDone(0, 400);
  tracker_->OnDevicePutDone(1, 400);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);

  EXPECT_FALSE(tracker_->DeferDestructionIfNeeded(400));
  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, UnknownReqIdPutDoneIgnored) { tracker_->OnDevicePutDone(0, 999); }

TEST_F(PutTrackerTest, MultiplePrefillRequests) {
  auto req1 = MakeInferRequest(500, InferStage::kContext);
  auto req2 = MakeInferRequest(501, InferStage::kContext);
  auto req3 = MakeInferRequest(502, InferStage::kDecode);
  req1->cache_manager = mock_cm_;
  req2->cache_manager = mock_cm_;
  tracker_->OnBatchDispatched({req1, req2, req3});

  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(500));
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(501));
  EXPECT_FALSE(tracker_->DeferDestructionIfNeeded(502));

  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(500)).Times(1);
  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(501)).Times(1);
  EXPECT_CALL(*mock_cm_, EndSwaPutHold(500)).Times(1);
  EXPECT_CALL(*mock_cm_, EndSwaPutHold(501)).Times(1);

  tracker_->OnDevicePutDone(0, 500);
  tracker_->OnDevicePutDone(1, 500);
  tracker_->OnDevicePutDone(0, 501);
  tracker_->OnDevicePutDone(1, 501);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 2u);

  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, DpCacheManagersUsedWhenSet) {
  auto dp_cm0 = std::make_shared<testing::NiceMock<MockCacheManager>>();
  auto dp_cm1 = std::make_shared<testing::NiceMock<MockCacheManager>>();
  tracker_->SetDpCacheManagers({dp_cm0, dp_cm1});

  auto req = MakeInferRequest(600, InferStage::kContext);
  tracker_->OnBatchDispatched({req});
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(600, /*dp_idx=*/1));

  EXPECT_CALL(*dp_cm1, DestroyFinishedRequest(600)).Times(1);
  EXPECT_CALL(*dp_cm0, DestroyFinishedRequest(testing::_)).Times(0);
  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(testing::_)).Times(0);
  EXPECT_CALL(*dp_cm1, EndSwaPutHold(600)).Times(0);  // OnBatch 未设 cache_manager，无 EndHold
  // pending_cache_managers 来自 req->cache_manager；测试 req 未设，completion.cache_manager 为空。

  tracker_->OnDevicePutDone(0, 600);
  tracker_->OnDevicePutDone(1, 600);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);
}

TEST_F(PutTrackerTest, PartialDoneNoDefer) {
  auto req = MakeInferRequest(700, InferStage::kContext);
  tracker_->OnBatchDispatched({req});

  // 只有一个设备完成，pending 仍存在
  tracker_->OnDevicePutDone(0, 700);
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(700));

  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(700)).Times(1);
  tracker_->OnDevicePutDone(1, 700);
  EXPECT_TRUE(tracker_->HasPendingCompletions());
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);
  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, DpCacheManagersDpIdxOutOfRangeFallsBackToSingleManager) {
  // 设置了 dp_cache_managers_，但 dp_idx 超出其范围，应回退到 cache_manager_
  auto dp_cm0 = std::make_shared<testing::NiceMock<MockCacheManager>>();
  tracker_->SetDpCacheManagers({dp_cm0});  // 只有 1 个 dp manager，index 只有 0

  auto req = MakeInferRequest(800, InferStage::kContext);
  tracker_->OnBatchDispatched({req});

  // dp_idx=5 超出范围（dp_cache_managers_.size() == 1），应回退到 mock_cm_
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(800, /*dp_idx=*/5));

  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(800)).Times(1);
  EXPECT_CALL(*dp_cm0, DestroyFinishedRequest(testing::_)).Times(0);

  tracker_->OnDevicePutDone(0, 800);
  tracker_->OnDevicePutDone(1, 800);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);
  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, DuplicateDevicePutDoneIgnored) {
  auto req = MakeInferRequest(900, InferStage::kContext);
  req->cache_manager = mock_cm_;
  tracker_->OnBatchDispatched({req});
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(900));

  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(900)).Times(1);
  EXPECT_CALL(*mock_cm_, EndSwaPutHold(900)).Times(1);

  tracker_->OnDevicePutDone(0, 900);
  tracker_->OnDevicePutDone(0, 900);
  EXPECT_TRUE(tracker_->HasDeferredRequests());
  EXPECT_EQ(tracker_->DrainPutCompletions(), 0u);

  tracker_->OnDevicePutDone(1, 900);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);
  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, IncompletePrefillNotRegistered) {
  auto req = MakeInferRequest(1000, InferStage::kContext);
  ScheduleTaskWorkload remaining;
  remaining.prefill_token_num = 128;  // SetPlanningTask 后仍有剩余 → 中间 chunk
  remaining.prefill_start_offset = 256;
  req->SetRemainingWorkload(remaining);

  tracker_->OnBatchDispatched({req});
  EXPECT_FALSE(tracker_->DeferDestructionIfNeeded(1000));
  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, MidPrefillSkippedThenLastPrefillRegistered) {
  auto req = MakeInferRequest(1100, InferStage::kContext);
  req->cache_manager = mock_cm_;

  ScheduleTaskWorkload mid;
  mid.prefill_token_num = 64;
  mid.prefill_start_offset = 0;
  req->SetRemainingWorkload(mid);
  tracker_->OnBatchDispatched({req});
  EXPECT_FALSE(tracker_->DeferDestructionIfNeeded(1100));

  ScheduleTaskWorkload last;
  last.prefill_token_num = 0;  // 本步已扣完 remaining
  last.prefill_start_offset = 320;
  req->SetRemainingWorkload(last);
  tracker_->OnBatchDispatched({req});
  EXPECT_TRUE(tracker_->DeferDestructionIfNeeded(1100));

  EXPECT_CALL(*mock_cm_, DestroyFinishedRequest(1100)).Times(1);
  EXPECT_CALL(*mock_cm_, EndSwaPutHold(1100)).Times(1);
  tracker_->OnDevicePutDone(0, 1100);
  tracker_->OnDevicePutDone(1, 1100);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);
  EXPECT_FALSE(tracker_->HasDeferredRequests());
}

TEST_F(PutTrackerTest, FaAndSwaPutBlocksSumAcrossDevices) {
  auto req = MakeInferRequest(1200, InferStage::kContext);
  req->cache_manager = mock_cm_;
  tracker_->OnBatchDispatched({req});

  EXPECT_CALL(*mock_cm_, EndSwaPutHold(1200)).Times(1);
  // 主 KV 分片上传：各卡上报子集，请求级应对 FA/SWA 均累加。
  tracker_->OnDevicePutDone(/*device_id=*/0, 1200, /*fa_put_blocks=*/4, /*swa_put_blocks=*/1);
  tracker_->OnDevicePutDone(/*device_id=*/1, 1200, /*fa_put_blocks=*/3, /*swa_put_blocks=*/2);
  EXPECT_EQ(tracker_->DrainPutCompletions(), 1u);

  EXPECT_EQ(req->global_cache_put_fa_blocks.load(std::memory_order_relaxed), 7);
  EXPECT_EQ(req->global_cache_put_swa_blocks.load(std::memory_order_relaxed), 3);
}

TEST(PutTrackerPpExpandTest, FourDevicesRequiredBeforeEndSwaPutHold) {
  auto mock_cm = std::make_shared<testing::NiceMock<MockCacheManager>>();
  GlobalCachePutTracker tracker(/*device_count=*/4, mock_cm);
  auto req = MakeInferRequest(1300, InferStage::kContext);
  req->cache_manager = mock_cm;
  req->swa_kv_cache_blocks = {1, 2};
  EXPECT_CALL(*mock_cm, EndSwaPutHold(1300)).Times(1);
  tracker.OnBatchDispatched({req});

  tracker.OnDevicePutDone(0, 1300);
  tracker.OnDevicePutDone(1, 1300);
  tracker.OnDevicePutDone(2, 1300);
  EXPECT_EQ(tracker.DrainPutCompletions(), 0u);
  tracker.OnDevicePutDone(3, 1300);
  EXPECT_EQ(tracker.DrainPutCompletions(), 1u);
}

TEST(PutTrackerPpExpandTest, RemappedWorkerDeviceIdsCountTowardFour) {
  auto mock_cm = std::make_shared<testing::NiceMock<MockCacheManager>>();
  GlobalCachePutTracker tracker(/*device_count=*/4, mock_cm);
  auto req = MakeInferRequest(1600, InferStage::kContext);
  req->cache_manager = mock_cm;
  req->swa_kv_cache_blocks = {1, 2};
  EXPECT_CALL(*mock_cm, EndSwaPutHold(1600)).Times(1);
  tracker.OnBatchDispatched({req});

  tracker.OnDevicePutDone(/*device_id=*/0, 1600);
  tracker.OnDevicePutDone(/*device_id=*/1, 1600);
  constexpr int kPpRank = 1;
  constexpr int kTpSize = 2;
  tracker.OnDevicePutDone(kPpRank * kTpSize + 0, 1600);
  EXPECT_EQ(tracker.DrainPutCompletions(), 0u);
  tracker.OnDevicePutDone(kPpRank * kTpSize + 1, 1600);
  EXPECT_EQ(tracker.DrainPutCompletions(), 1u);
}

TEST(PutDoneRequestSerializeTest, RoundTrip) {
  GlobalCachePutDoneRequest req;
  req.device_id = 3;
  req.req_id = 99;
  req.fa_put_blocks = 5;
  req.swa_put_blocks = 2;
  std::vector<uint8_t> buf(256);
  size_t bytes = 0;
  ASSERT_TRUE(req.Serialize(buf.data(), &bytes).OK());
  EXPECT_GT(bytes, 0u);
  GlobalCachePutDoneRequest out;
  ASSERT_TRUE(out.Deserialize(buf.data()).OK());
  EXPECT_EQ(out.device_id, 3);
  EXPECT_EQ(out.req_id, 99);
  EXPECT_EQ(out.fa_put_blocks, 5);
  EXPECT_EQ(out.swa_put_blocks, 2);
}

TEST(PutDoneCallableForwarderTest, ForwardsWhenTrackerMissing) {
  int seen_device = -1;
  int64_t seen_req = -1;
  int seen_fa = -1;
  int seen_swa = -1;
  GlobalCachePutDoneCallable callable;
  callable.SetPutDoneForwarder([&](int device_id, int64_t req_id, int fa_put_blocks, int swa_put_blocks) {
    seen_device = device_id;
    seen_req = req_id;
    seen_fa = fa_put_blocks;
    seen_swa = swa_put_blocks;
  });

  GlobalCachePutDoneRequest req;
  req.device_id = 1;
  req.req_id = 1400;
  req.fa_put_blocks = 4;
  req.swa_put_blocks = 2;
  ASSERT_TRUE(callable.Call(&req, nullptr, nullptr).OK());
  EXPECT_EQ(seen_device, 1);
  EXPECT_EQ(seen_req, 1400);
  EXPECT_EQ(seen_fa, 4);
  EXPECT_EQ(seen_swa, 2);
}

TEST(PutDoneCallableForwarderTest, TrackerWinsOverForwarder) {
  auto mock_cm = std::make_shared<testing::NiceMock<MockCacheManager>>();
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/1, mock_cm);
  auto req = MakeInferRequest(1500, InferStage::kContext);
  req->cache_manager = mock_cm;
  EXPECT_CALL(*mock_cm, EndSwaPutHold(1500)).Times(1);
  tracker->OnBatchDispatched({req});

  bool forwarded = false;
  GlobalCachePutDoneCallable callable;
  callable.SetGlobalCachePutTracker(tracker);
  callable.SetPutDoneForwarder([&](int, int64_t, int, int) { forwarded = true; });

  GlobalCachePutDoneRequest done;
  done.device_id = 0;
  done.req_id = 1500;
  ASSERT_TRUE(callable.Call(&done, nullptr, nullptr).OK());
  EXPECT_FALSE(forwarded);
  EXPECT_EQ(tracker->DrainPutCompletions(), 1u);
}

TEST(PutDoneCallableForwarderTest, NeitherTrackerNorForwarderStillOk) {
  GlobalCachePutDoneCallable callable;
  GlobalCachePutDoneRequest req;
  req.device_id = 0;
  req.req_id = 1700;
  EXPECT_TRUE(callable.Call(&req, nullptr, nullptr).OK());
}

}  // namespace
}  // namespace ksana_llm
