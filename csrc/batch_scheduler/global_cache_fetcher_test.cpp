/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "batch_scheduler/global_cache_fetcher.h"
#include "cache_manager/cache_manager_interface.h"
#include "configure/environment.h"
#include "distributed/control_message.h"
#include "distributed/packet_type.h"
#include "distributed/packet_util.h"
#include "ipc/functions/global_cache_query.h"
#include "ipc/functions/global_cache_query_done.h"
#include "ipc/ipc_func_wrapper.h"
#include "loguru.hpp"
#include "profiler/timer.h"
#include "runtime/infer_request.h"
#include "global_cache_connector/global_cache_circuit_breaker.h"
#include "utils/request.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"
#include "utils/status.h"

namespace ksana_llm {
namespace {

class MaxLogVerbosityEnv : public ::testing::Environment {
 public:
  void SetUp() override { loguru::g_stderr_verbosity = loguru::Verbosity_MAX; }
};
static auto* unused_log_env = ::testing::AddGlobalTestEnvironment(new MaxLogVerbosityEnv());

// InferRequest 的 finished/output_tokens 等成员是对 Request 对象的引用，
// 必须保证 Request 的生命周期不短于 InferRequest。
std::vector<std::shared_ptr<Request>> g_alive_requests;

// 只记录 DropUnbackedSwaBlocks 的入参，并按 keep_start 过滤 InferRequest 上的 SWA 列表。
class DropRecordingCacheManager : public CacheManagerInterface {
 public:
  int drop_calls = 0;
  int64_t last_req_id = -1;
  size_t last_keep_start = 0;

  Status DropUnbackedSwaBlocks(int64_t req_id, size_t keep_start_block_idx, std::vector<int>& swa_req_block_ids,
                               std::vector<size_t>& swa_block_idx_offsets) override {
    ++drop_calls;
    last_req_id = req_id;
    last_keep_start = keep_start_block_idx;
    std::vector<int> kept_ids;
    std::vector<size_t> kept_offs;
    for (size_t i = 0; i < swa_block_idx_offsets.size(); ++i) {
      if (swa_block_idx_offsets[i] >= keep_start_block_idx) {
        kept_ids.push_back(swa_req_block_ids[i]);
        kept_offs.push_back(swa_block_idx_offsets[i]);
      }
    }
    swa_req_block_ids.swap(kept_ids);
    swa_block_idx_offsets.swap(kept_offs);
    return Status();
  }

  void InitializeCachedBlocks() override {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup() const override { return nullptr; }
  size_t GetUsableBlockNumber() override { return 0; }
  size_t GetHostFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }
  size_t GetRequestStepBlockNumber(int64_t, size_t, size_t) override { return 0; }
  size_t GetRequestStepBlockNumberForOneNextToken(int64_t) override { return 0; }
  size_t GetRequestUsableBlockNumber(int64_t) override { return 0; }
  Status GetRequestPrefixBlockNumber(int64_t, const std::vector<int>&, size_t, size_t&, size_t&, size_t&) override {
    return Status();
  }
  Status GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(int64_t, const std::vector<int>&, size_t, size_t&, size_t&,
                                                             size_t&, size_t&, size_t&, size_t&) override {
    return Status();
  }
  Status AllocateBlocksForRemoteCache(int64_t, std::vector<int>&, size_t, size_t, std::vector<int>&,
                                      std::vector<int>&) override {
    return Status();
  }
  Status ConfirmRemoteCacheLoadingResult(int64_t, const std::vector<int>&, size_t,
                                         const std::vector<size_t>&) override {
    return Status();
  }
  Status AllocateRequestBlocks(int64_t, size_t, std::vector<int>&, std::vector<int>&, std::vector<size_t>&,
                               int&) override {
    return Status();
  }
  void UpdateFlexibleCache(int64_t, const std::vector<int>&, int, std::vector<FlexibleCachedCopyTask>&,
                           size_t&) override {}
  Status UpdateRequestTokens(int64_t, const std::vector<int>&, size_t, std::vector<int>&, bool&, std::vector<int>&,
                             std::vector<size_t>&, bool) override {
    return Status();
  }
  void BeginSwaPutHold(int64_t) override {}
  void EndSwaPutHold(int64_t) override {}
  void DestroyFinishedRequest(int64_t) override {}
  bool IsPrefixCachingEnabled() override { return false; }
  void AddBatchShared(int64_t, const std::vector<int>&, const size_t, const size_t, const size_t,
                      std::vector<int64_t>&) override {}
  void ClearBatchShared() override {}
};

std::shared_ptr<InferRequest> MakeFetcherTestRequest(int64_t req_id, InferStage stage, int token_num = 10) {
  auto input = std::make_shared<KsanaPythonInput>();
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  g_alive_requests.push_back(request);
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = req_id;
  infer_req->infer_stage = stage;
  infer_req->block_token_num = 16;
  for (int i = 0; i < token_num; ++i) {
    infer_req->output_tokens.push_back(i + 100);
  }
  infer_req->ResetPrefillingTokens();
  return infer_req;
}

// ==================== GetAllDevicesContiguousPrefixLen 测试 ====================

class ContiguousPrefixLenTest : public ::testing::Test {
 protected:
  static size_t Compute(const std::vector<std::vector<int>>& ranges, size_t local_cached) {
    return GlobalCacheFetcher::GetAllDevicesContiguousPrefixLen(ranges, local_cached);
  }
};

TEST_F(ContiguousPrefixLenTest, EmptyDeviceRanges) { EXPECT_EQ(Compute({}, 0), 0u); }

TEST_F(ContiguousPrefixLenTest, SingleDeviceSingleRange) {
  // 设备 0 覆盖 [0, 9]，从位置 0 开始
  EXPECT_EQ(Compute({{0, 9}}, 0), 10u);
}

TEST_F(ContiguousPrefixLenTest, SingleDeviceWithLocalCachedOffset) {
  // 本地已缓存 5 个 token，设备覆盖 [5, 14]
  EXPECT_EQ(Compute({{5, 14}}, 5), 10u);
}

TEST_F(ContiguousPrefixLenTest, SingleDeviceGapAfterLocalCached) {
  // 本地已缓存 5 个，但设备从 7 开始（gap at pos 5-6）
  EXPECT_EQ(Compute({{7, 14}}, 5), 0u);
}

TEST_F(ContiguousPrefixLenTest, MultiDeviceIntersection) {
  // 设备 0: [0, 9]，设备 1: [0, 7]，交集连续前缀为 8
  EXPECT_EQ(Compute({{0, 9}, {0, 7}}, 0), 8u);
}

TEST_F(ContiguousPrefixLenTest, MultiDeviceWithGapOnOneDevice) {
  // 设备 0: [0, 9]，设备 1: [0, 3, 6, 9]（gap at 4,5）
  // 从 0 开始：min_end = min(9, 3) = 3，推进到 4
  // 设备 1 从 cursor 跳到 [6,9]，但 6 > 4，终止
  EXPECT_EQ(Compute({{0, 9}, {0, 3, 6, 9}}, 0), 4u);
}

TEST_F(ContiguousPrefixLenTest, MultiDeviceAllCover) {
  // 两个设备都完全覆盖 [10, 19]
  EXPECT_EQ(Compute({{10, 19}, {10, 19}}, 10), 10u);
}

TEST_F(ContiguousPrefixLenTest, ThreeDevicesMinimumRange) {
  // 设备 0: [0, 19], 设备 1: [0, 9], 设备 2: [0, 14]
  // 交集连续前缀 = min(19, 9, 14) + 1 = 10
  EXPECT_EQ(Compute({{0, 19}, {0, 9}, {0, 14}}, 0), 10u);
}

TEST_F(ContiguousPrefixLenTest, NoDeviceCoverPosition) {
  // 所有设备的区间从 5 开始，但 local_cached 是 0
  EXPECT_EQ(Compute({{5, 9}}, 0), 0u);
}

TEST_F(ContiguousPrefixLenTest, MultipleContiguousRanges) {
  // 单个设备的多段连续区间 [0,3] [4,7] [8,11]
  EXPECT_EQ(Compute({{0, 3, 4, 7, 8, 11}}, 0), 12u);
}

// ==================== GlobalCacheFetcher 同步模式测试 ====================

class FetcherSyncTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // ipc_func_wrapper = nullptr → 同步模式
    fetcher_ = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr);
    fetcher_->Start();
  }

  void TearDown() override { fetcher_->Stop(); }

  std::unique_ptr<GlobalCacheFetcher> fetcher_;
};

TEST_F(FetcherSyncTest, IsAsyncReturnsFalseWithoutIpc) { EXPECT_FALSE(fetcher_->IsAsync()); }

TEST_F(FetcherSyncTest, SubmitRequestSyncCompletesImmediately) {
  auto req = MakeFetcherTestRequest(100, InferStage::kContext);
  fetcher_->SubmitRequest(req);

  auto completed = fetcher_->TakeCompletedRequests();
  ASSERT_EQ(completed.size(), 1u);
  EXPECT_EQ(completed[0]->req_id, 100);
}

TEST_F(FetcherSyncTest, HasPendingAfterSubmit) {
  // 同步模式下 SubmitRequest 后请求直接进入 completed 队列
  auto req = MakeFetcherTestRequest(200, InferStage::kContext);
  fetcher_->SubmitRequest(req);
  EXPECT_TRUE(fetcher_->HasPendingRequests());

  fetcher_->TakeCompletedRequests();
  EXPECT_FALSE(fetcher_->HasPendingRequests());
}

TEST_F(FetcherSyncTest, MultipleSubmitsAccumulate) {
  for (int i = 0; i < 5; ++i) {
    auto req = MakeFetcherTestRequest(300 + i, InferStage::kContext);
    fetcher_->SubmitRequest(req);
  }
  auto completed = fetcher_->TakeCompletedRequests();
  EXPECT_EQ(completed.size(), 5u);
}

TEST_F(FetcherSyncTest, TakeCompletedClearsList) {
  auto req = MakeFetcherTestRequest(400, InferStage::kContext);
  fetcher_->SubmitRequest(req);

  fetcher_->TakeCompletedRequests();
  auto second = fetcher_->TakeCompletedRequests();
  EXPECT_TRUE(second.empty());
}

TEST_F(FetcherSyncTest, TakeRejectedEmpty) {
  auto rejected = fetcher_->TakeRejectedRequests();
  EXPECT_TRUE(rejected.empty());
}

// ==================== Prefill 角色测试 ====================

TEST(FetcherPrefillRole, SetsMaxNewTokensToOne) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(1, nullptr, "prefill");
  fetcher->Start();

  auto req = MakeFetcherTestRequest(500, InferStage::kContext);
  req->sampling_config.max_new_tokens = 100;
  fetcher->SubmitRequest(req);

  auto completed = fetcher->TakeCompletedRequests();
  ASSERT_EQ(completed.size(), 1u);
  EXPECT_EQ(completed[0]->sampling_config.max_new_tokens, 1u);
  fetcher->Stop();
}

// ==================== OnDeviceComplete 测试 ====================

class FetcherAsyncSimTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // 模拟 2 设备的异步模式，但不实际发 IPC
    fetcher_ = std::make_unique<GlobalCacheFetcher>(2, nullptr);
    fetcher_->Start();
  }

  void TearDown() override { fetcher_->Stop(); }

  // 手动将请求插入 pending 队列（模拟异步提交后的状态）
  void InsertPending(std::shared_ptr<InferRequest> req) {
    GlobalCacheFetcher::PendingRequest pending;
    pending.req = req;
    pending.devices_completed = 0;
    pending.total_devices = 2;
    pending.device_done_us.assign(2, -1);
    fetcher_->pending_requests_[req->req_id] = std::move(pending);
  }

  std::unique_ptr<GlobalCacheFetcher> fetcher_;
};

TEST_F(FetcherAsyncSimTest, OnDeviceCompleteUnknownReqIgnored) {
  GlobalCacheQueryResult result;
  result.req_id = 999;
  result.device_id = 0;
  result.success = true;
  // 不应崩溃
  fetcher_->OnDeviceComplete(result);
}

TEST_F(FetcherAsyncSimTest, AllDevicesCompletedMovesToCompleted) {
  auto req = MakeFetcherTestRequest(600, InferStage::kContext, 20);
  InsertPending(req);

  // 设备 0 成功，覆盖 [0, 9]
  GlobalCacheQueryResult r0;
  r0.req_id = 600;
  r0.device_id = 0;
  r0.success = true;
  r0.matched_ranges = {0, 9};
  fetcher_->OnDeviceComplete(r0);
  EXPECT_TRUE(fetcher_->TakeCompletedRequests().empty());

  // 设备 1 成功，覆盖 [0, 9]
  GlobalCacheQueryResult r1;
  r1.req_id = 600;
  r1.device_id = 1;
  r1.success = true;
  r1.matched_ranges = {0, 9};
  fetcher_->OnDeviceComplete(r1);

  auto completed = fetcher_->TakeCompletedRequests();
  EXPECT_EQ(completed.size(), 1u);
}

TEST_F(FetcherAsyncSimTest, DuplicateDeviceIdDoesNotFinalizeEarly) {
  auto req = MakeFetcherTestRequest(610, InferStage::kContext, 20);
  InsertPending(req);

  GlobalCacheQueryResult r0;
  r0.req_id = 610;
  r0.device_id = 0;
  r0.success = true;
  r0.matched_ranges = {0, 9};
  fetcher_->OnDeviceComplete(r0);
  fetcher_->OnDeviceComplete(r0);
  EXPECT_TRUE(fetcher_->TakeCompletedRequests().empty());
  EXPECT_EQ(fetcher_->pending_requests_[610].devices_completed, 1);

  GlobalCacheQueryResult r1;
  r1.req_id = 610;
  r1.device_id = 1;
  r1.success = true;
  r1.matched_ranges = {0, 9};
  fetcher_->OnDeviceComplete(r1);

  auto completed = fetcher_->TakeCompletedRequests();
  EXPECT_EQ(completed.size(), 1u);
}

TEST_F(FetcherAsyncSimTest, OneDeviceFailedStillCompletes) {
  auto req = MakeFetcherTestRequest(700, InferStage::kContext, 20);
  InsertPending(req);

  GlobalCacheQueryResult r0;
  r0.req_id = 700;
  r0.device_id = 0;
  r0.success = false;
  fetcher_->OnDeviceComplete(r0);

  GlobalCacheQueryResult r1;
  r1.req_id = 700;
  r1.device_id = 1;
  r1.success = true;
  r1.matched_ranges = {0, 9};
  fetcher_->OnDeviceComplete(r1);

  auto completed = fetcher_->TakeCompletedRequests();
  EXPECT_EQ(completed.size(), 1u);
}

// 真实的单卡失败会把 engine 侧熔断器打开。
TEST_F(FetcherAsyncSimTest, RealDeviceFailureTripsEngineBreaker) {
  GlobalCacheCircuitBreaker::Instance().SetConfigForTest(/*enabled=*/true, /*cooldown_ms=*/60000);
  auto req = MakeFetcherTestRequest(710, InferStage::kContext, 20);
  InsertPending(req);

  GlobalCacheQueryResult r0;
  r0.req_id = 710;
  r0.device_id = 0;
  r0.success = false;
  fetcher_->OnDeviceComplete(r0);

  GlobalCacheQueryResult r1;
  r1.req_id = 710;
  r1.device_id = 1;
  r1.success = true;
  r1.matched_ranges = {0, 9};
  fetcher_->OnDeviceComplete(r1);

  EXPECT_TRUE(GlobalCacheCircuitBreaker::Instance().IsOpen());
}

TEST_F(FetcherAsyncSimTest, CachedTokensCollectedFromFirstDevice) {
  auto req = MakeFetcherTestRequest(800, InferStage::kContext, 10);
  InsertPending(req);

  GlobalCacheQueryResult r0;
  r0.req_id = 800;
  r0.device_id = 0;
  r0.success = true;
  r0.matched_ranges = {0, 9};
  r0.cached_tokens = {42, 43};
  r0.has_cached_tokens = true;
  fetcher_->OnDeviceComplete(r0);

  // 验证 pending 状态已记录 cached_tokens
  auto& pending = fetcher_->pending_requests_[800];
  EXPECT_TRUE(pending.has_cached_tokens);
  EXPECT_EQ(pending.cached_tokens, (std::vector<int>{42, 43}));

  GlobalCacheQueryResult r1;
  r1.req_id = 800;
  r1.device_id = 1;
  r1.matched_ranges = {0, 9};
  r1.success = true;
  fetcher_->OnDeviceComplete(r1);
}

TEST_F(FetcherAsyncSimTest, CompletionCallbackFired) {
  int64_t cb_req_id = -1;
  bool cb_success = false;
  fetcher_->SetCompletionCallback([&](int64_t req_id, bool success) {
    cb_req_id = req_id;
    cb_success = success;
  });

  auto req = MakeFetcherTestRequest(900, InferStage::kContext, 20);
  InsertPending(req);

  GlobalCacheQueryResult r0;
  r0.req_id = 900;
  r0.device_id = 0;
  r0.matched_ranges = {0, 9};
  r0.success = true;
  fetcher_->OnDeviceComplete(r0);
  GlobalCacheQueryResult r1;
  r1.req_id = 900;
  r1.device_id = 1;
  r1.matched_ranges = {0, 9};
  r1.success = true;
  fetcher_->OnDeviceComplete(r1);

  EXPECT_EQ(cb_req_id, 900);
  EXPECT_TRUE(cb_success);
}

// ==================== UpdateRequestWorkload 测试 ====================

class UpdateWorkloadTest : public ::testing::Test {
 protected:
  void SetUp() override { fetcher_ = std::make_unique<GlobalCacheFetcher>(1, nullptr); }

  void CallUpdate(std::shared_ptr<InferRequest>& req, size_t new_cached_len, const std::vector<int>& cached_tokens = {},
                  bool has_cached_tokens = false) {
    fetcher_->UpdateRequestWorkload(req, new_cached_len, cached_tokens, has_cached_tokens);
  }

  std::unique_ptr<GlobalCacheFetcher> fetcher_;
};

TEST_F(UpdateWorkloadTest, ZeroCachedLenNonDecodeNoOp) {
  auto req = MakeFetcherTestRequest(1000, InferStage::kContext, 20);
  auto workload_before = req->GetPlanningWorkload();
  CallUpdate(req, 0);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_token_num, workload_before.prefill_token_num);
}

TEST_F(UpdateWorkloadTest, PartialHitUpdatesWorkload) {
  auto req = MakeFetcherTestRequest(1100, InferStage::kContext, 20);
  // 初始 workload: prefill_start_offset=0, prefill_token_num=20
  CallUpdate(req, 10);

  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 10u);
  EXPECT_EQ(planning.prefill_token_num, 10u);

  auto remaining = req->GetRemainingWorkload();
  EXPECT_EQ(remaining.prefill_start_offset, 10u);
  EXPECT_EQ(remaining.prefill_token_num, 10u);
}

TEST_F(UpdateWorkloadTest, FullHitWithoutTokensCapsToSeqMinusOne) {
  auto req = MakeFetcherTestRequest(1200, InferStage::kContext, 20);
  CallUpdate(req, 20);

  // 无 tokens：命中硬上限 seq-1，不 flip decode。
  EXPECT_EQ(req->infer_stage, InferStage::kContext);
  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 19u);
  EXPECT_EQ(planning.prefill_token_num, 1u);
}

TEST_F(UpdateWorkloadTest, SwaFullHitWithoutTokensBlockAligns) {
  // SWA + GlobalCache 全覆盖无 tokens：seq-1 后再按 block 下取整（同旧 FullHit）。
  auto req = MakeFetcherTestRequest(1201, InferStage::kContext, 20);
  req->swa_kv_cache_blocks = {1};  // 非空即视为 SWA
  req->block_token_num = 16;
  CallUpdate(req, 20);

  EXPECT_EQ(req->infer_stage, InferStage::kContext);
  auto planning = req->GetPlanningWorkload();
  // usable = min(20, 19) = 19 → floor(19/16)*16 = 16
  EXPECT_EQ(planning.prefill_start_offset, 16u);
  EXPECT_EQ(planning.prefill_token_num, 4u);
}

TEST_F(UpdateWorkloadTest, SwaFullHitAlignedLeavesOneBlock) {
  auto req = MakeFetcherTestRequest(1202, InferStage::kContext, 16);
  req->swa_kv_cache_blocks = {1};
  req->block_token_num = 16;
  CallUpdate(req, 16);

  EXPECT_EQ(req->infer_stage, InferStage::kContext);
  // usable = 15 → floor = 0，不更新 workload（仍为初始全量 prefill）
  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 0u);
  EXPECT_EQ(planning.prefill_token_num, 16u);
}

TEST_F(UpdateWorkloadTest, FullHitWithTokensAppends) {
  auto req = MakeFetcherTestRequest(1300, InferStage::kContext, 20);
  size_t output_before = req->output_tokens.size();
  CallUpdate(req, 20, {42, 43}, true);

  EXPECT_EQ(req->infer_stage, InferStage::kDecode);
  EXPECT_EQ(req->output_tokens.size(), output_before + 2);
  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 20u);
  EXPECT_EQ(planning.prefill_token_num, 2u);
}

// ==================== PD-disagg Prefill（seq-1 硬上限，不 flip kDecode）====================

class PdDisaggPrefillUpdateWorkloadTest : public ::testing::Test {
 protected:
  void SetUp() override { fetcher_ = std::make_unique<GlobalCacheFetcher>(1, nullptr, /*role=*/"pd_v2_prefill"); }

  void CallUpdate(std::shared_ptr<InferRequest>& req, size_t new_cached_len, const std::vector<int>& cached_tokens = {},
                  bool has_cached_tokens = false) {
    fetcher_->UpdateRequestWorkload(req, new_cached_len, cached_tokens, has_cached_tokens);
  }

  std::unique_ptr<GlobalCacheFetcher> fetcher_;
};

TEST_F(PdDisaggPrefillUpdateWorkloadTest, RemoteFullCoverStaysContextCapsToSeqMinusOne) {
  auto req = MakeFetcherTestRequest(1400, InferStage::kContext, 20);
  CallUpdate(req, 20, {42, 43}, true);

  EXPECT_EQ(req->infer_stage, InferStage::kContext);
  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 19u);
  EXPECT_EQ(planning.prefill_token_num, 1u);
  EXPECT_EQ(req->output_tokens.size(), 20u);
}

// ==================== Decode 角色 Reject 测试 ====================

TEST(FetcherDecodeRole, RejectsWhenNotFullHit) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(1, nullptr, "decode");
  fetcher->Start();

  auto req = MakeFetcherTestRequest(1400, InferStage::kContext, 20);
  fetcher->SubmitRequest(req);

  auto completed = fetcher->TakeCompletedRequests();
  EXPECT_TRUE(completed.empty());

  auto rejected = fetcher->TakeRejectedRequests();
  ASSERT_EQ(rejected.size(), 1u);
  EXPECT_TRUE(rejected[0]->finished);
  fetcher->Stop();
}

TEST(FetcherDecodeRole, RejectsFullHitWithoutTokens) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(1, nullptr, "decode");
  auto req = MakeFetcherTestRequest(1500, InferStage::kContext, 10);

  // 手动插入 pending 并模拟全命中但无 tokens
  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.devices_completed = 0;
  pending.total_devices = 1;
  pending.device_done_us.assign(1, -1);
  fetcher->pending_requests_[1500] = std::move(pending);

  GlobalCacheQueryResult r0;
  r0.req_id = 1500;
  r0.device_id = 0;
  r0.success = true;
  r0.matched_ranges = {0, 9};
  r0.has_cached_tokens = false;
  fetcher->OnDeviceComplete(r0);

  auto rejected = fetcher->TakeRejectedRequests();
  ASSERT_EQ(rejected.size(), 1u);
  EXPECT_TRUE(rejected[0]->finished);
}

// ==================== AppendCachedTokens 测试 ====================

TEST(AppendCachedTokensTest, AppendsToOutputAndPrefilling) {
  auto req = MakeFetcherTestRequest(1600, InferStage::kContext, 10);
  size_t output_before = req->output_tokens.size();
  size_t prefilling_before = req->GetPrefillingTokens().size();

  req->AppendCachedTokens({42, 43, 44});

  EXPECT_EQ(req->output_tokens.size(), output_before + 3);
  EXPECT_EQ(req->GetPrefillingTokens().size(), prefilling_before + 3);
  EXPECT_EQ(req->output_tokens.back(), 44);
}

TEST(AppendCachedTokensTest, EmptyTokensNoOp) {
  auto req = MakeFetcherTestRequest(1700, InferStage::kContext, 5);
  size_t output_before = req->output_tokens.size();

  req->AppendCachedTokens({});

  EXPECT_EQ(req->output_tokens.size(), output_before);
}

// ==================== SetPlanningWorkload/SetRemainingWorkload 测试 ==

TEST(WorkloadSetterTest, SetPlanningWorkload) {
  auto req = MakeFetcherTestRequest(1800, InferStage::kContext, 10);
  ScheduleTaskWorkload wl;
  wl.prefill_start_offset = 5;
  wl.prefill_token_num = 5;

  req->SetPlanningWorkload(wl);
  auto got = req->GetPlanningWorkload();
  EXPECT_EQ(got.prefill_start_offset, 5u);
  EXPECT_EQ(got.prefill_token_num, 5u);
}

TEST(WorkloadSetterTest, SetRemainingWorkload) {
  auto req = MakeFetcherTestRequest(1900, InferStage::kContext, 10);
  ScheduleTaskWorkload wl;
  wl.prefill_start_offset = 3;
  wl.prefill_token_num = 7;

  req->SetRemainingWorkload(wl);
  auto got = req->GetRemainingWorkload();
  EXPECT_EQ(got.prefill_start_offset, 3u);
  EXPECT_EQ(got.prefill_token_num, 7u);
}

// ==================== Decode 角色 UpdateRequestWorkload 成功路径 ====================
// 已有测试覆盖了 decode 角色的两种拒绝场景，此处补充全命中成功的路径。

class DecodeRoleUpdateWorkloadTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // decode 角色，无 IPC（同步模式）
    fetcher_ = std::make_unique<GlobalCacheFetcher>(1, nullptr, "decode");
  }

  void CallUpdate(std::shared_ptr<InferRequest>& req, size_t new_cached_len, const std::vector<int>& cached_tokens = {},
                  bool has_cached_tokens = false) {
    fetcher_->UpdateRequestWorkload(req, new_cached_len, cached_tokens, has_cached_tokens);
  }

  std::unique_ptr<GlobalCacheFetcher> fetcher_;
};

TEST_F(DecodeRoleUpdateWorkloadTest, FullHitWithTokensSwitchesToDecode) {
  // 远端覆盖满 seq + tokens 就绪 → 切换 kDecode（短路，本地不算 Q）
  auto req = MakeFetcherTestRequest(2000, InferStage::kContext, 10);
  CallUpdate(req, /*new_cached_len=*/10, /*cached_tokens=*/{42, 43}, /*has_cached_tokens=*/true);

  EXPECT_FALSE(req->finished);
  EXPECT_EQ(req->infer_stage, InferStage::kDecode);
  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 10u);
  EXPECT_EQ(planning.prefill_token_num, 2u);
}

// 无 tokens 的 seq-1 上限已由 UpdateWorkloadTest::FullHitWithoutTokensCapsToSeqMinusOne 覆盖；
// decode 角色无 tokens 的 reject 已由 FetcherDecodeRole::RejectsFullHitWithoutTokens 覆盖。

// ==================== SWA 对齐边界测试 ====================

TEST(SwaWindowBlockNumTest, DefaultsToOneBlockWhenWindowUnset) {
  GlobalCacheFetcher fetcher(1, nullptr);
  EXPECT_EQ(fetcher.SwaWindowBlockNum(16), 1u);
}

TEST(SwaWindowBlockNumTest, CeilDivideByBlockTokenNum) {
  GlobalCacheFetcher fetcher(1, nullptr);
  fetcher.SetSlidingWindowSize(4096);
  EXPECT_EQ(fetcher.SwaWindowBlockNum(16), 256u);

  fetcher.SetSlidingWindowSize(100);
  EXPECT_EQ(fetcher.SwaWindowBlockNum(16), 7u);
}

TEST(SwaWindowBlockNumTest, ZeroBlockTokenNumFallsBackToOne) {
  GlobalCacheFetcher fetcher(1, nullptr);
  fetcher.SetSlidingWindowSize(4096);
  EXPECT_EQ(fetcher.SwaWindowBlockNum(0), 1u);
}

// SWA 请求走两卡汇总，验证 L 一致 / 不一致两条路径。
class SwaFinalizeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    fetcher_ = std::make_unique<GlobalCacheFetcher>(2, nullptr);
    fetcher_->SetSlidingWindowSize(16);
    fetcher_->Start();
  }

  void TearDown() override { fetcher_->Stop(); }

  // 造一个已分配 SWA block 的 SWA 请求，并按异步提交后的状态插入 pending。
  std::shared_ptr<InferRequest> InsertSwaPending(int64_t req_id, int token_num,
                                                 std::shared_ptr<CacheManagerInterface> cache_manager = nullptr) {
    auto req = MakeFetcherTestRequest(req_id, InferStage::kContext, token_num);
    req->swa_kv_cache_blocks = {10, 20, 30};
    req->swa_kv_cache_block_idx_offsets = {0, 1, 2};
    req->cache_manager = std::move(cache_manager);

    GlobalCacheFetcher::PendingRequest pending;
    pending.req = req;
    pending.devices_completed = 0;
    pending.total_devices = 2;
    pending.device_done_us.assign(2, -1);
    pending.swa_enabled = true;
    fetcher_->pending_requests_[req_id] = std::move(pending);
    return req;
  }

  void CompleteDevice(int64_t req_id, int device_id, const std::vector<int>& ranges, size_t swa_aligned_hit_len) {
    GlobalCacheQueryResult result;
    result.req_id = req_id;
    result.device_id = device_id;
    result.success = true;
    result.matched_ranges = ranges;
    result.swa_aligned_hit_len = swa_aligned_hit_len;
    fetcher_->OnDeviceComplete(result);
  }

  std::unique_ptr<GlobalCacheFetcher> fetcher_;
};

TEST_F(SwaFinalizeTest, ConsistentAlignedHitAdopted) {
  auto req = InsertSwaPending(3000, 48);
  CompleteDevice(3000, 0, {0, 31}, 32);
  CompleteDevice(3000, 1, {0, 31}, 32);

  ASSERT_EQ(fetcher_->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 32u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 32u);
  // 无 cache_manager 时 drop 跳过，SWA 列表保持 Prepare 时的分配。
  EXPECT_EQ(req->swa_kv_cache_blocks, (std::vector<int>{10, 20, 30}));
  EXPECT_EQ(req->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{0, 1, 2}));
}

TEST_F(SwaFinalizeTest, AdoptedHitDropsSwaBeforeKeepStart) {
  // L=32、block=16、W=1 → hit_block_num=2，keep_start=1：只丢掉命中范围内未写入的 idx=0。
  auto cm = std::make_shared<DropRecordingCacheManager>();
  auto req = InsertSwaPending(3010, 48, cm);
  CompleteDevice(3010, 0, {0, 31}, 32);
  CompleteDevice(3010, 1, {0, 31}, 32);

  // Finalize 只把 L 记在 req 上；drop 等调度器 Take，避免 IPC 线程改无锁 cache 池。
  EXPECT_EQ(cm->drop_calls, 0);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 32u);
  ASSERT_EQ(fetcher_->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(cm->drop_calls, 1);
  EXPECT_EQ(cm->last_req_id, 3010);
  EXPECT_EQ(cm->last_keep_start, 1u);
  EXPECT_EQ(req->swa_kv_cache_blocks, (std::vector<int>{20, 30}));
  EXPECT_EQ(req->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{1, 2}));
}

TEST_F(SwaFinalizeTest, AdoptedHitKeepStartZeroWhenWindowCoversHit) {
  // L=16 只覆盖 1 个 block，W=1 → keep_start=0，Drop 被调用但列表不变。
  auto cm = std::make_shared<DropRecordingCacheManager>();
  auto req = InsertSwaPending(3020, 48, cm);
  CompleteDevice(3020, 0, {0, 15}, 16);
  CompleteDevice(3020, 1, {0, 15}, 16);

  ASSERT_EQ(fetcher_->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 16u);
  EXPECT_EQ(cm->drop_calls, 1);
  EXPECT_EQ(cm->last_keep_start, 0u);
  EXPECT_EQ(req->swa_kv_cache_blocks, (std::vector<int>{10, 20, 30}));
  EXPECT_EQ(req->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{0, 1, 2}));
}

TEST_F(SwaFinalizeTest, InconsistentAlignedHitAbandoned) {
  auto cm = std::make_shared<DropRecordingCacheManager>();
  auto req = InsertSwaPending(3100, 48, cm);
  // 两卡对齐边界不同：取小值会让命中点落在缺 SWA 的卡上，只能整体放弃。
  CompleteDevice(3100, 0, {0, 31}, 32);
  CompleteDevice(3100, 1, {0, 31}, 16);

  ASSERT_EQ(fetcher_->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 0u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 0u);
  EXPECT_EQ(cm->drop_calls, 0);
  EXPECT_EQ(req->swa_kv_cache_blocks, (std::vector<int>{10, 20, 30}));
}

TEST_F(SwaFinalizeTest, ZeroAlignedHitFromOneDeviceAbandoned) {
  auto cm = std::make_shared<DropRecordingCacheManager>();
  auto req = InsertSwaPending(3200, 48, cm);
  CompleteDevice(3200, 0, {0, 31}, 32);
  CompleteDevice(3200, 1, {0, 31}, 0);

  ASSERT_EQ(fetcher_->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 0u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 0u);
  EXPECT_EQ(cm->drop_calls, 0);
}

TEST_F(SwaFinalizeTest, AlignedHitMismatchesContiguousPrefixAbandoned) {
  auto cm = std::make_shared<DropRecordingCacheManager>();
  auto req = InsertSwaPending(3300, 48, cm);
  // 主 KV 连续前缀只有 16，但报回的对齐边界是 32：两个信号对不上即放弃。
  CompleteDevice(3300, 0, {0, 15}, 32);
  CompleteDevice(3300, 1, {0, 15}, 32);

  ASSERT_EQ(fetcher_->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 0u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 0u);
  EXPECT_EQ(cm->drop_calls, 0);
}

TEST_F(UpdateWorkloadTest, SwaAlignedHitTruncatedByCapAbandoned) {
  // 对齐边界等于 seq_len 时会被 seq-1 上限改写，说明边界与「有 SWA 的位置」不再对应，放弃全局命中。
  auto req = MakeFetcherTestRequest(3400, InferStage::kContext, 32);
  req->swa_kv_cache_blocks = {1, 2};
  req->block_token_num = 16;

  fetcher_->UpdateRequestWorkload(req, /*new_cached_len=*/32, /*cached_tokens=*/{}, /*has_cached_tokens=*/false,
                                  /*swa_aligned_hit_len=*/32);

  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 0u);
  EXPECT_EQ(planning.prefill_token_num, 32u);
}

TEST_F(UpdateWorkloadTest, SwaAlignedHitWithinCapApplied) {
  auto req = MakeFetcherTestRequest(3500, InferStage::kContext, 48);
  req->swa_kv_cache_blocks = {1, 2, 3};
  req->block_token_num = 16;

  fetcher_->UpdateRequestWorkload(req, /*new_cached_len=*/32, /*cached_tokens=*/{}, /*has_cached_tokens=*/false,
                                  /*swa_aligned_hit_len=*/32);

  auto planning = req->GetPlanningWorkload();
  EXPECT_EQ(planning.prefill_start_offset, 32u);
  EXPECT_EQ(planning.prefill_token_num, 16u);
}

// ==================== SweepTimeouts / DispatchQueryToExecutors ====================

TEST(SweepTimeoutsTest, ForcesFinalizeWhenAgedOut) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr, "",
                                                      /*fetch_thread_num=*/1, /*fetch_timeout_ms=*/1);
  auto req = MakeFetcherTestRequest(4000, InferStage::kContext, 16);

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 2;
  pending.devices_completed = 0;
  pending.device_done_us.assign(2, -1);
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs() - 10'000;
  fetcher->pending_requests_[4000] = std::move(pending);

  fetcher->SweepTimeouts();

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_FALSE(fetcher->HasPendingRequests());
}

TEST(SweepTimeoutsTest, SkipsWhenStillWithinTimeout) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/1, /*ipc_func_wrapper=*/nullptr, "",
                                                      /*fetch_thread_num=*/1, /*fetch_timeout_ms=*/5000);
  auto req = MakeFetcherTestRequest(4100, InferStage::kContext, 16);

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 1;
  pending.devices_completed = 0;
  pending.device_done_us.assign(1, -1);
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs();
  fetcher->pending_requests_[4100] = std::move(pending);

  fetcher->SweepTimeouts();

  EXPECT_TRUE(fetcher->HasPendingRequests());
  EXPECT_TRUE(fetcher->TakeCompletedRequests().empty());
  fetcher->pending_requests_.clear();
}

TEST(SweepTimeoutsTest, PartialDeviceDoneThenTimeout) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr, "",
                                                      /*fetch_thread_num=*/1, /*fetch_timeout_ms=*/1);
  auto req = MakeFetcherTestRequest(4200, InferStage::kContext, 16);

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 2;
  pending.devices_completed = 1;
  pending.device_done_us = {100, -1};
  pending.per_device_ranges.push_back({0, 9});
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs() - 10'000;
  fetcher->pending_requests_[4200] = std::move(pending);

  fetcher->SweepTimeouts();

  // 超时强制失败收尾，不再扩展 global prefix。
  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 0u);
}

TEST(DispatchQueryToExecutorsTest, InvalidExecutorIdMarksDeviceFailed) {
  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/1);

  auto req = MakeFetcherTestRequest(4300, InferStage::kContext, 32);
  req->kv_cache_blocks = {10, 11};
  req->block_token_num = 16;
  req->swa_kv_cache_blocks = {20, 21};
  req->swa_kv_cache_block_idx_offsets = {0, 1};
  fetcher->SetSlidingWindowSize(16);

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 2;
  pending.devices_completed = 0;
  pending.device_done_us.assign(2, -1);
  pending.swa_enabled = true;
  pending.query_seq_len = 32;
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs() - 10'000;
  fetcher->pending_requests_[4300] = std::move(pending);

  fetcher->DispatchQueryToExecutors(fetcher->pending_requests_[4300]);
  fetcher->SweepTimeouts();

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_FALSE(fetcher->HasPendingRequests());

  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

// 插入 PP 展开后的 pending，供 Dispatch / Finalize 共用。
static GlobalCacheFetcher::PendingRequest MakePpPending(std::shared_ptr<InferRequest> req, int total_devices,
                                                        bool swa_enabled) {
  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = total_devices;
  pending.devices_completed = 0;
  pending.device_done_us.assign(static_cast<size_t>(total_devices), -1);
  pending.swa_enabled = swa_enabled;
  pending.query_seq_len = req->GetPrefillingTokens().size();
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs();
  return pending;
}

// 单机时即使设了远程回调，也不会发到 worker。
TEST(DispatchQueryToExecutorsTest, WorldSizeOneDoesNotCallRemoteQuery) {
  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/1);
  fetcher->SetPipelineShape(/*tp_size=*/2, /*world_size=*/1);
  std::atomic<int> remote_calls{0};
  fetcher->SetRemoteQueryFn([&](int64_t, const std::vector<int>&, size_t, int, const std::vector<int>&,
                                const std::vector<int>&, const std::vector<size_t>&, size_t, size_t,
                                std::vector<int>*) {
    remote_calls.fetch_add(1);
    return Status();
  });

  auto req = MakeFetcherTestRequest(4400, InferStage::kContext, 16);
  req->kv_cache_blocks = {1, 2};
  req->block_token_num = 16;
  fetcher->pending_requests_[4400] = MakePpPending(req, /*total_devices=*/2, /*swa_enabled=*/false);
  fetcher->DispatchQueryToExecutors(fetcher->pending_requests_[4400]);
  fetcher->SweepTimeouts();
  EXPECT_EQ(remote_calls.load(), 0);
  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

// PP=2×TP=2：本地只 IPC tp 张卡，随后 remote_fn 收到 master 已分配的 block id。
TEST(DispatchQueryToExecutorsTest, PpRemoteQuerySeesMasterBlockIds) {
  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/4, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/5000);
  fetcher->SetPipelineShape(/*tp_size=*/2, /*world_size=*/2);

  std::atomic<int> remote_calls{0};
  std::vector<int> seen_kv;
  std::vector<int> seen_swa;
  std::vector<int> seen_tokens;
  fetcher->SetRemoteQueryFn([&](int64_t req_id, const std::vector<int>& token_ids, size_t local_cached_len,
                                int block_size, const std::vector<int>& kv_cache_block_ids,
                                const std::vector<int>& swa_kv_cache_block_ids,
                                const std::vector<size_t>& swa_block_idx_offsets, size_t swa_window_block_num,
                                size_t max_cached_len, std::vector<int>* sent_node_ranks) {
    (void)local_cached_len;
    (void)swa_block_idx_offsets;
    (void)swa_window_block_num;
    (void)max_cached_len;
    (void)sent_node_ranks;
    EXPECT_EQ(req_id, 4500);
    EXPECT_EQ(block_size, 16);
    seen_tokens = token_ids;
    seen_kv = kv_cache_block_ids;
    seen_swa = swa_kv_cache_block_ids;
    remote_calls.fetch_add(1);
    return Status();
  });

  auto req = MakeFetcherTestRequest(4500, InferStage::kContext, 32);
  req->kv_cache_blocks = {10, 11};
  req->block_token_num = 16;
  req->swa_kv_cache_blocks = {20, 21};
  req->swa_kv_cache_block_idx_offsets = {0, 1};
  fetcher->SetSlidingWindowSize(16);
  fetcher->pending_requests_[4500] = MakePpPending(req, /*total_devices=*/4, /*swa_enabled=*/true);
  fetcher->DispatchQueryToExecutors(fetcher->pending_requests_[4500]);

  EXPECT_EQ(remote_calls.load(), 1);
  EXPECT_EQ(seen_kv, (std::vector<int>{10, 11}));
  EXPECT_EQ(seen_swa, (std::vector<int>{20, 21}));
  EXPECT_EQ(static_cast<int>(seen_tokens.size()), 32);
  EXPECT_EQ(fetcher->tp_size_, 2);
  EXPECT_EQ(fetcher->world_size_, 2);
  // 本地 0/1 IPC 失败已 complete；remote 成功不得给 worker 2/3 记失败。
  EXPECT_TRUE(fetcher->HasPendingRequests());
  EXPECT_LT(fetcher->pending_requests_[4500].device_done_us[2], 0);
  EXPECT_LT(fetcher->pending_requests_[4500].device_done_us[3], 0);
  fetcher->SweepTimeouts();
  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

// remote_fn 失败时给 worker 各卡补 success=false，避免 pending 挂死。
TEST(DispatchQueryToExecutorsTest, PpRemoteQueryFailureCompletesWorkerDevices) {
  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/4, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/1);
  fetcher->SetPipelineShape(/*tp_size=*/2, /*world_size=*/2);
  std::atomic<int> remote_calls{0};
  fetcher->SetRemoteQueryFn([&](int64_t, const std::vector<int>&, size_t, int, const std::vector<int>&,
                                const std::vector<int>&, const std::vector<size_t>&, size_t, size_t,
                                std::vector<int>*) {
    remote_calls.fetch_add(1);
    return Status(RetCode::RET_RUNTIME_FAILED, "broadcast failed");
  });

  auto req = MakeFetcherTestRequest(4600, InferStage::kContext, 16);
  req->kv_cache_blocks = {3, 4};
  req->block_token_num = 16;
  auto pending = MakePpPending(req, /*total_devices=*/4, /*swa_enabled=*/false);
  // 本机 IPC 不会立刻完成；过期后再扫超时，收掉还没回的卡。
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs() - 10'000;
  fetcher->pending_requests_[4600] = std::move(pending);
  fetcher->DispatchQueryToExecutors(fetcher->pending_requests_[4600]);
  EXPECT_EQ(remote_calls.load(), 1);
  EXPECT_GE(fetcher->pending_requests_[4600].device_done_us[2], 0);
  EXPECT_GE(fetcher->pending_requests_[4600].device_done_us[3], 0);
  fetcher->SweepTimeouts();

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_FALSE(fetcher->HasPendingRequests());
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 0u);
  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

TEST(DispatchQueryToExecutorsTest, SetPipelineShapeClampsNonPositiveToOne) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/1, /*ipc_func_wrapper=*/nullptr);
  fetcher->SetPipelineShape(/*tp_size=*/0, /*world_size=*/0);
  EXPECT_EQ(fetcher->tp_size_, 1);
  EXPECT_EQ(fetcher->world_size_, 1);
}

// world_size=3 时 remote 失败要给 pp=1、pp=2 共 4 张 worker 卡补 completion。
TEST(DispatchQueryToExecutorsTest, PpRemoteQueryFailureWorldSizeThreeCompletesAllWorkers) {
  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/6, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/1);
  fetcher->SetPipelineShape(/*tp_size=*/2, /*world_size=*/3);
  fetcher->SetRemoteQueryFn([](int64_t, const std::vector<int>&, size_t, int, const std::vector<int>&,
                               const std::vector<int>&, const std::vector<size_t>&, size_t, size_t,
                               std::vector<int>*) { return Status(RetCode::RET_RUNTIME_FAILED, "broadcast failed"); });

  auto req = MakeFetcherTestRequest(4700, InferStage::kContext, 16);
  req->kv_cache_blocks = {3, 4};
  req->block_token_num = 16;
  auto pending = MakePpPending(req, /*total_devices=*/6, /*swa_enabled=*/false);
  // 本机 IPC 不会立刻完成；过期后再扫超时，收掉还没回的卡。
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs() - 10'000;
  fetcher->pending_requests_[4700] = std::move(pending);
  fetcher->DispatchQueryToExecutors(fetcher->pending_requests_[4700]);
  for (int device_id = 2; device_id < 6; ++device_id) {
    EXPECT_GE(fetcher->pending_requests_[4700].device_done_us[device_id], 0) << "device_id=" << device_id;
  }
  fetcher->SweepTimeouts();
  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

// remote 失败但 sent_ranks={1}（world=3）时只补 pp=2，不补已发出的 pp=1。
TEST(DispatchQueryToExecutorsTest, PpRemotePartialSendOnlyCompletesUnsentRanks) {
  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/6, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/1);
  fetcher->SetPipelineShape(/*tp_size=*/2, /*world_size=*/3);
  fetcher->SetRemoteQueryFn([](int64_t, const std::vector<int>&, size_t, int, const std::vector<int>&,
                               const std::vector<int>&, const std::vector<size_t>&, size_t, size_t,
                               std::vector<int>* sent_node_ranks) {
    if (sent_node_ranks != nullptr) {
      sent_node_ranks->push_back(1);
    }
    return Status(RetCode::RET_RUNTIME_FAILED, "pp2 send failed");
  });

  auto req = MakeFetcherTestRequest(4800, InferStage::kContext, 16);
  req->kv_cache_blocks = {3, 4};
  req->block_token_num = 16;
  auto pending = MakePpPending(req, /*total_devices=*/6, /*swa_enabled=*/false);
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs() - 10'000;
  fetcher->pending_requests_[4800] = std::move(pending);
  fetcher->DispatchQueryToExecutors(fetcher->pending_requests_[4800]);
  EXPECT_LT(fetcher->pending_requests_[4800].device_done_us[2], 0);
  EXPECT_LT(fetcher->pending_requests_[4800].device_done_us[3], 0);
  EXPECT_GE(fetcher->pending_requests_[4800].device_done_us[4], 0);
  EXPECT_GE(fetcher->pending_requests_[4800].device_done_us[5], 0);
  fetcher->SweepTimeouts();
  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

TEST(GlobalCacheQueryCollectorTest, WaitReturnsWhenExpectedDevicesArrive) {
  GlobalCacheQueryCollector collector;
  collector.Begin(77, /*expected_devices=*/2);
  GlobalCacheQueryResult r0;
  r0.req_id = 77;
  r0.device_id = 0;
  r0.success = true;
  GlobalCacheQueryResult r1 = r0;
  r1.device_id = 1;
  collector.OnDeviceComplete(r0);
  collector.OnDeviceComplete(r1);
  auto results = collector.Wait(77, /*timeout_ms=*/1000);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].device_id, 0);
  EXPECT_EQ(results[1].device_id, 1);
}

TEST(GlobalCacheQueryCollectorTest, DuplicateLocalDeviceIdDoesNotCountTwice) {
  GlobalCacheQueryCollector collector;
  collector.Begin(101, /*expected_devices=*/2);
  GlobalCacheQueryResult r0;
  r0.req_id = 101;
  r0.device_id = 0;
  r0.success = true;
  collector.OnDeviceComplete(r0);
  collector.OnDeviceComplete(r0);
  auto results = collector.Wait(101, /*timeout_ms=*/30);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].device_id, 0);
}

TEST(GlobalCacheQueryCollectorTest, TimeoutReturnsPartialAndUnknownReqIsNoOp) {
  GlobalCacheQueryCollector collector;
  GlobalCacheQueryResult unknown;
  unknown.req_id = 1;
  collector.OnDeviceComplete(unknown);
  EXPECT_TRUE(collector.Wait(1, 10).empty());

  collector.Begin(88, /*expected_devices=*/2);
  GlobalCacheQueryResult r0;
  r0.req_id = 88;
  r0.device_id = 0;
  collector.OnDeviceComplete(r0);
  auto partial = collector.Wait(88, /*timeout_ms=*/20);
  ASSERT_EQ(partial.size(), 1u);
  EXPECT_EQ(partial[0].device_id, 0);
}

TEST(GlobalCacheQueryCollectorTest, StopUnblocksWait) {
  GlobalCacheQueryCollector collector;
  collector.Begin(99, 2);
  collector.Stop();
  EXPECT_TRUE(collector.Wait(99, 1000).empty());
}

// Worker engine：查询完成没有 Fetcher 时写入 collector，再把本机卡号换成全局编号。
TEST(GlobalCacheQueryDoneCallableTest, RoutesToCollectorThenRemapDeviceId) {
  auto collector = std::make_shared<GlobalCacheQueryCollector>();
  collector->Begin(12, /*expected_devices=*/2);
  GlobalCacheQueryDoneCallable callable;
  callable.SetGlobalCacheQueryCollector(collector);

  GlobalCacheQueryDoneRequest done;
  done.req_id = 12;
  done.device_id = 1;
  done.success = true;
  done.matched_ranges = {0, 15};
  done.swa_aligned_hit_len = 16;
  ASSERT_TRUE(callable.Call(&done, nullptr, nullptr).OK());

  done.device_id = 0;
  ASSERT_TRUE(callable.Call(&done, nullptr, nullptr).OK());

  auto results = collector->Wait(12, 1000);
  ASSERT_EQ(results.size(), 2u);
  constexpr int kPpRank = 1;
  constexpr int kTpSize = 2;
  for (auto& result : results) {
    if (result.device_id >= 0 && result.device_id < kTpSize) {
      result.device_id = kPpRank * kTpSize + result.device_id;
    }
  }
  EXPECT_EQ(results[0].device_id, 3);
  EXPECT_EQ(results[1].device_id, 2);
  EXPECT_EQ(results[0].swa_aligned_hit_len, 16u);
}

TEST(GlobalCacheQueryDoneCallableTest, NeitherFetcherNorCollectorStillOk) {
  GlobalCacheQueryDoneCallable callable;
  GlobalCacheQueryDoneRequest done;
  done.req_id = 14;
  done.device_id = 0;
  EXPECT_TRUE(callable.Call(&done, nullptr, nullptr).OK());
}

TEST(GlobalCacheQueryDoneCallableTest, PrefersFetcherOverCollector) {
  auto fetcher = std::make_shared<GlobalCacheFetcher>(/*device_count=*/1, /*ipc_func_wrapper=*/nullptr);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(13, InferStage::kContext, 16);
  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 1;
  pending.devices_completed = 0;
  pending.device_done_us.assign(1, -1);
  fetcher->pending_requests_[13] = std::move(pending);

  auto collector = std::make_shared<GlobalCacheQueryCollector>();
  collector->Begin(13, 1);
  GlobalCacheQueryDoneCallable callable;
  callable.SetGlobalCacheFetcher(fetcher);
  callable.SetGlobalCacheQueryCollector(collector);

  GlobalCacheQueryDoneRequest done;
  done.req_id = 13;
  done.device_id = 0;
  done.success = true;
  done.matched_ranges = {0, 15};
  ASSERT_TRUE(callable.Call(&done, nullptr, nullptr).OK());
  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_TRUE(collector->Wait(13, 20).empty());
  fetcher->Stop();
}

TEST(GlobalCachePpQuerySerializeTest, NullArgsFail) {
  EXPECT_FALSE(SerializeGlobalCachePpQuery(0, 1, GlobalCacheQueryRequest{}, nullptr).OK());
  int pp = 0;
  int tp = 0;
  GlobalCacheQueryRequest req;
  EXPECT_FALSE(DeserializeGlobalCachePpQuery(nullptr, &pp, &tp, &req).OK());
  std::vector<uint8_t> dummy(16, 0);
  EXPECT_FALSE(DeserializeGlobalCachePpQuery(dummy.data(), nullptr, &tp, &req).OK());
  EXPECT_FALSE(DeserializeGlobalCachePpQuery(dummy.data(), &pp, nullptr, &req).OK());
  EXPECT_FALSE(DeserializeGlobalCachePpQuery(dummy.data(), &pp, &tp, nullptr).OK());
  EXPECT_FALSE(SerializeGlobalCacheQueryResults({}, nullptr).OK());
  EXPECT_FALSE(DeserializeGlobalCacheQueryResults(nullptr, 0, nullptr).OK());
  std::vector<GlobalCacheQueryResult> decoded;
  EXPECT_FALSE(DeserializeGlobalCacheQueryResults(nullptr, 0, &decoded).OK());
}

TEST(GlobalCachePpQuerySerializeTest, TooManyResultsRejected) {
  std::vector<uint8_t> buf(sizeof(size_t));
  const size_t too_many = kMaxGlobalCacheQueryResults + 1;
  std::memcpy(buf.data(), &too_many, sizeof(too_many));
  std::vector<GlobalCacheQueryResult> decoded;
  EXPECT_FALSE(DeserializeGlobalCacheQueryResults(buf.data(), buf.size(), &decoded).OK());
}

TEST(GlobalCachePpQuerySerializeTest, TruncatedResultsRejected) {
  GlobalCacheQueryResult r0;
  r0.req_id = 1;
  r0.device_id = 0;
  r0.success = true;
  r0.matched_ranges = {0, 15};
  std::vector<uint8_t> rsp;
  ASSERT_TRUE(SerializeGlobalCacheQueryResults({r0}, &rsp).OK());
  ASSERT_GT(rsp.size(), sizeof(size_t));
  std::vector<GlobalCacheQueryResult> decoded;
  EXPECT_FALSE(DeserializeGlobalCacheQueryResults(rsp.data(), sizeof(size_t), &decoded).OK());
  EXPECT_TRUE(decoded.empty());
}

TEST(GlobalCachePpQuerySerializeTest, LargePayloadDoesNotOverflow) {
  GlobalCacheQueryRequest req;
  req.req_id = 9;
  req.token_ids.assign((1 << 18) + 1024, 7);
  req.block_size = 16;
  std::vector<uint8_t> body;
  ASSERT_TRUE(SerializeGlobalCachePpQuery(/*pp_rank=*/0, /*tp_size=*/1, req, &body).OK());
  int pp = -1;
  int tp = -1;
  GlobalCacheQueryRequest out;
  ASSERT_TRUE(DeserializeGlobalCachePpQuery(body.data(), &pp, &tp, &out).OK());
  EXPECT_EQ(out.token_ids.size(), req.token_ids.size());
  EXPECT_EQ(out.token_ids.front(), 7);
}

TEST(GlobalCachePacketUtilTest, QueryAndPutDonePacketTypes) {
  Packet* query = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, 16);
  ASSERT_NE(query, nullptr);
  EXPECT_EQ(query->type, PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY);
  EXPECT_EQ(query->size, 16u);
  free(query);

  Packet* rsp = GetPacketObject(PacketType::CONTROL_RSP_GLOBAL_CACHE_QUERY, 8);
  ASSERT_NE(rsp, nullptr);
  EXPECT_EQ(rsp->type, PacketType::CONTROL_RSP_GLOBAL_CACHE_QUERY);
  free(rsp);

  Packet* put = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_PUT_DONE, 0);
  ASSERT_NE(put, nullptr);
  EXPECT_EQ(put->type, PacketType::CONTROL_REQ_GLOBAL_CACHE_PUT_DONE);
  EXPECT_EQ(put->size, sizeof(GlobalCachePutDoneControl));
  free(put);

  Packet* put_rsp = GetPacketObject(PacketType::CONTROL_RSP_GLOBAL_CACHE_PUT_DONE, 0);
  ASSERT_NE(put_rsp, nullptr);
  EXPECT_EQ(put_rsp->type, PacketType::CONTROL_RSP_GLOBAL_CACHE_PUT_DONE);
  free(put_rsp);
}

// PP=2×TP=2：四张卡仅主 KV，两 PP 命中长度不同 → 全局取 min。
TEST(PpRanksTakeMinOnFaOnly, FourDevicesUseMinPrefix) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/4, /*ipc_func_wrapper=*/nullptr);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(5000, InferStage::kContext, 32);

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 4;
  pending.devices_completed = 0;
  pending.device_done_us.assign(4, -1);
  pending.swa_enabled = false;
  fetcher->pending_requests_[5000] = std::move(pending);

  auto complete = [&](int device_id, const std::vector<int>& ranges) {
    GlobalCacheQueryResult result;
    result.req_id = 5000;
    result.device_id = device_id;
    result.success = true;
    result.matched_ranges = ranges;
    fetcher->OnDeviceComplete(result);
  };
  // PP0（device 0,1）命中 [0,23]，PP1（device 2,3）命中 [0,15]
  complete(0, {0, 23});
  complete(1, {0, 23});
  complete(2, {0, 15});
  EXPECT_TRUE(fetcher->TakeCompletedRequests().empty());
  complete(3, {0, 15});

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 16u);
  fetcher->Stop();
}

// PP=2×TP=2 + SWA：两 PP 对齐长度不一致 → 整段全局命中放弃。
TEST(PpSwaMismatchDropsAllGlobalHit, FourDevicesSwaMismatchAbandons) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/4, /*ipc_func_wrapper=*/nullptr);
  fetcher->SetSlidingWindowSize(16);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(5100, InferStage::kContext, 48);
  req->swa_kv_cache_blocks = {1, 2, 3};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 4;
  pending.devices_completed = 0;
  pending.device_done_us.assign(4, -1);
  pending.swa_enabled = true;
  fetcher->pending_requests_[5100] = std::move(pending);

  auto complete = [&](int device_id, size_t swa_len) {
    GlobalCacheQueryResult result;
    result.req_id = 5100;
    result.device_id = device_id;
    result.success = true;
    result.matched_ranges = {0, 31};
    result.swa_aligned_hit_len = swa_len;
    fetcher->OnDeviceComplete(result);
  };
  complete(0, 32);
  complete(1, 32);
  complete(2, 16);
  complete(3, 16);

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 0u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 0u);
  fetcher->Stop();
}

// PP=2×TP=2 + SWA：四卡对齐长度一致 → 采纳全局命中。
TEST(PpSwaConsistentFourDevices, AdoptsAlignedHit) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/4, /*ipc_func_wrapper=*/nullptr);
  fetcher->SetSlidingWindowSize(16);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(5200, InferStage::kContext, 48);
  req->swa_kv_cache_blocks = {1, 2, 3};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 4;
  pending.devices_completed = 0;
  pending.device_done_us.assign(4, -1);
  pending.swa_enabled = true;
  fetcher->pending_requests_[5200] = std::move(pending);

  auto complete = [&](int device_id) {
    GlobalCacheQueryResult result;
    result.req_id = 5200;
    result.device_id = device_id;
    result.success = true;
    result.matched_ranges = {0, 31};
    result.swa_aligned_hit_len = 32;
    fetcher->OnDeviceComplete(result);
  };
  complete(0);
  complete(1);
  complete(2);
  complete(3);

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 32u);
  EXPECT_EQ(req->global_swa_aligned_hit_len, 32u);
  fetcher->Stop();
}

TEST(GlobalCachePpQuerySerializeTest, RoundTripRequestAndResults) {
  GlobalCacheQueryRequest req;
  req.req_id = 77;
  req.token_ids = {1, 2, 3};
  req.local_cached_len = 4;
  req.block_size = 16;
  req.kv_cache_block_ids = {9, 8};
  req.swa_kv_cache_block_ids = {7};
  req.swa_block_idx_offsets = {2};
  req.swa_window_block_num = 3;
  req.max_cached_len = 31;
  std::vector<uint8_t> body;
  ASSERT_TRUE(SerializeGlobalCachePpQuery(/*pp_rank=*/1, /*tp_size=*/2, req, &body).OK());
  int pp = -1;
  int tp = -1;
  GlobalCacheQueryRequest out;
  ASSERT_TRUE(DeserializeGlobalCachePpQuery(body.data(), &pp, &tp, &out).OK());
  EXPECT_EQ(pp, 1);
  EXPECT_EQ(tp, 2);
  EXPECT_EQ(out.req_id, 77);
  EXPECT_EQ(out.token_ids, req.token_ids);
  EXPECT_EQ(out.kv_cache_block_ids, req.kv_cache_block_ids);
  EXPECT_EQ(out.swa_window_block_num, 3u);

  GlobalCacheQueryResult r0;
  r0.req_id = 77;
  r0.device_id = 3;
  r0.success = true;
  r0.matched_ranges = {0, 15};
  r0.swa_aligned_hit_len = 16;
  std::vector<uint8_t> rsp;
  ASSERT_TRUE(SerializeGlobalCacheQueryResults({r0}, &rsp).OK());
  std::vector<GlobalCacheQueryResult> decoded;
  ASSERT_TRUE(DeserializeGlobalCacheQueryResults(rsp.data(), rsp.size(), &decoded).OK());
  ASSERT_EQ(decoded.size(), 1u);
  EXPECT_EQ(decoded[0].device_id, 3);
  EXPECT_EQ(decoded[0].swa_aligned_hit_len, 16u);
  EXPECT_EQ(decoded[0].matched_ranges, (std::vector<int>{0, 15}));
  EXPECT_EQ(out.local_cached_len, 4u);
  EXPECT_EQ(out.block_size, 16);
  EXPECT_EQ(out.swa_kv_cache_block_ids, req.swa_kv_cache_block_ids);
  EXPECT_EQ(out.swa_block_idx_offsets, req.swa_block_idx_offsets);
  EXPECT_EQ(out.max_cached_len, 31u);

  std::vector<uint8_t> empty_rsp;
  ASSERT_TRUE(SerializeGlobalCacheQueryResults({}, &empty_rsp).OK());
  std::vector<GlobalCacheQueryResult> empty_decoded;
  ASSERT_TRUE(DeserializeGlobalCacheQueryResults(empty_rsp.data(), empty_rsp.size(), &empty_decoded).OK());
  EXPECT_TRUE(empty_decoded.empty());
}

TEST(GlobalCacheQueryDoneRequestSerializeTest, RoundTripIncludesSwaFields) {
  GlobalCacheQueryDoneRequest req;
  req.req_id = 81;
  req.device_id = 3;
  req.matched_ranges = {0, 15};
  req.success = true;
  req.cached_tokens = {9, 8};
  req.has_cached_tokens = true;
  req.wait_us = 11;
  req.qf_us = 22;
  req.swa_aligned_hit_len = 16;
  req.swa_filled_block_idxs = {1, 2};
  std::vector<uint8_t> buf(4096);
  size_t bytes = 0;
  ASSERT_TRUE(req.Serialize(buf.data(), &bytes).OK());
  EXPECT_GT(bytes, 0u);
  GlobalCacheQueryDoneRequest out;
  ASSERT_TRUE(out.Deserialize(buf.data()).OK());
  EXPECT_EQ(out.req_id, 81);
  EXPECT_EQ(out.device_id, 3);
  EXPECT_EQ(out.matched_ranges, req.matched_ranges);
  EXPECT_TRUE(out.success);
  EXPECT_EQ(out.cached_tokens, req.cached_tokens);
  EXPECT_TRUE(out.has_cached_tokens);
  EXPECT_EQ(out.wait_us, 11);
  EXPECT_EQ(out.qf_us, 22);
  EXPECT_EQ(out.swa_aligned_hit_len, 16u);
  EXPECT_EQ(out.swa_filled_block_idxs, (std::vector<size_t>{1, 2}));
}

// Worker 收齐本机各卡 → 换成全局卡号 → 打成回包 → master 解包后进 OnDeviceComplete。
TEST(WorkerToMasterQueryResponseTest, RemappedResultsFeedFetcherMinPrefix) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/4, /*ipc_func_wrapper=*/nullptr);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(5300, InferStage::kContext, 32);
  fetcher->pending_requests_[5300] = MakePpPending(req, /*total_devices=*/4, /*swa_enabled=*/false);

  auto complete_local = [&](int device_id, const std::vector<int>& ranges) {
    GlobalCacheQueryResult result;
    result.req_id = 5300;
    result.device_id = device_id;
    result.success = true;
    result.matched_ranges = ranges;
    fetcher->OnDeviceComplete(result);
  };
  complete_local(0, {0, 23});
  complete_local(1, {0, 23});
  EXPECT_TRUE(fetcher->TakeCompletedRequests().empty());

  auto collector = std::make_shared<GlobalCacheQueryCollector>();
  collector->Begin(5300, /*expected_devices=*/2);
  GlobalCacheQueryDoneCallable callable;
  callable.SetGlobalCacheQueryCollector(collector);
  GlobalCacheQueryDoneRequest done;
  done.req_id = 5300;
  done.success = true;
  done.matched_ranges = {0, 15};
  done.device_id = 0;
  ASSERT_TRUE(callable.Call(&done, nullptr, nullptr).OK());
  done.device_id = 1;
  ASSERT_TRUE(callable.Call(&done, nullptr, nullptr).OK());

  auto worker_results = collector->Wait(5300, 1000);
  ASSERT_EQ(worker_results.size(), 2u);
  constexpr int kPpRank = 1;
  constexpr int kTpSize = 2;
  for (auto& result : worker_results) {
    if (result.device_id >= 0 && result.device_id < kTpSize) {
      result.device_id = kPpRank * kTpSize + result.device_id;
    }
  }

  std::vector<uint8_t> rsp;
  ASSERT_TRUE(SerializeGlobalCacheQueryResults(worker_results, &rsp).OK());
  std::vector<GlobalCacheQueryResult> decoded;
  ASSERT_TRUE(DeserializeGlobalCacheQueryResults(rsp.data(), rsp.size(), &decoded).OK());
  ASSERT_EQ(decoded.size(), 2u);
  for (const auto& result : decoded) {
    fetcher->OnDeviceComplete(result);
  }

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 16u);
  fetcher->Stop();
}

TEST(GlobalCachePutDoneControlPacketTest, BodyLayoutMatchesRemapFormula) {
  Packet* put = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_PUT_DONE, 0);
  ASSERT_NE(put, nullptr);
  auto* body = reinterpret_cast<GlobalCachePutDoneControl*>(put->body);
  body->node_rank = 1;
  body->local_device_id = 1;
  body->req_id = 99;
  body->fa_put_blocks = 4;
  body->swa_put_blocks = 2;
  constexpr int kTpSize = 2;
  EXPECT_EQ(body->node_rank * kTpSize + body->local_device_id, 3);
  EXPECT_EQ(body->req_id, 99);
  EXPECT_EQ(body->fa_put_blocks, 4);
  EXPECT_EQ(body->swa_put_blocks, 2);
  free(put);
}

TEST(EncoderReplayFetcherTest, FaOnlyHitAdoptedWhenSwaPhaseDisabled) {
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, /*ipc_func_wrapper=*/nullptr);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(6100, InferStage::kContext, 48);
  req->swa_kv_cache_blocks = {1, 2, 3};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = req;
  pending.total_devices = 2;
  pending.devices_completed = 0;
  pending.device_done_us.assign(2, -1);
  pending.swa_enabled = false;
  fetcher->pending_requests_[6100] = std::move(pending);

  auto complete = [&](int device_id) {
    GlobalCacheQueryResult result;
    result.req_id = 6100;
    result.device_id = device_id;
    result.success = true;
    result.matched_ranges = {0, 31};
    result.swa_aligned_hit_len = 0;
    fetcher->OnDeviceComplete(result);
  };
  complete(0);
  complete(1);

  ASSERT_EQ(fetcher->TakeCompletedRequests().size(), 1u);
  EXPECT_EQ(req->GetPlanningWorkload().prefill_start_offset, 32u);
  fetcher->Stop();
}

// 从 SubmitRequest 生产入口推导 swa_enabled，不手工置位。
TEST(EncoderReplayFetcherTest, SubmitDisablesSwaPhaseWhenSwitchOn) {
  auto env = Singleton<Environment>::GetInstance();
  CacheManagerConfig old_cfg;
  env->GetCacheManagerConfig(old_cfg);
  CacheManagerConfig cfg = old_cfg;
  cfg.enable_swa_encoder_replay = true;
  env->SetCacheManagerConfig(cfg);

  auto wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0);
  auto fetcher = std::make_unique<GlobalCacheFetcher>(/*device_count=*/2, wrapper, "", /*fetch_thread_num=*/1,
                                                      /*fetch_timeout_ms=*/5000);
  fetcher->Start();
  auto req = MakeFetcherTestRequest(6200, InferStage::kContext, 48);
  req->swa_kv_cache_blocks = {1, 2, 3};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};
  fetcher->SubmitRequest(req);
  {
    std::lock_guard<std::mutex> lock(fetcher->mutex_);
    ASSERT_EQ(fetcher->pending_requests_.count(6200), 1u);
    EXPECT_FALSE(fetcher->pending_requests_[6200].swa_enabled);
  }

  cfg.enable_swa_encoder_replay = false;
  env->SetCacheManagerConfig(cfg);
  auto req_off = MakeFetcherTestRequest(6201, InferStage::kContext, 48);
  req_off->swa_kv_cache_blocks = {1, 2, 3};
  req_off->swa_kv_cache_block_idx_offsets = {0, 1, 2};
  fetcher->SubmitRequest(req_off);
  {
    std::lock_guard<std::mutex> lock(fetcher->mutex_);
    ASSERT_EQ(fetcher->pending_requests_.count(6201), 1u);
    EXPECT_TRUE(fetcher->pending_requests_[6201].swa_enabled);
  }

  env->SetCacheManagerConfig(old_cfg);
  fetcher->Stop();
  wrapper->GetIpcFuncProxy()->UnlinkIpcResource();
}

}  // namespace
}  // namespace ksana_llm
