/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// End-to-end split-fuse trigger test for PdV2KvDispatcher, driven against the
// REAL MooncakeExecutorConnector over the FAKE in-process mooncake tent
// (fake_tent/). No RDMA, no metadata server, no GPU block allocator: a fake
// BlockAllocatorManager hands out host pointers into a local source buffer so
// the dispatcher's SubmitWriteBatchAsyncForRequest lands bytes in the "remote"
// KV pool in-process.
//
// What it locks in (the split-fuse invariant this feature adds):
//   * is_last_prefill_step == false  → dispatcher DEFERS: no RDMA write, no
//     in-flight batch tracked on the connector. (Non-final chunk: full prompt
//     KV not yet resident.)
//   * is_last_prefill_step == true   → dispatcher TRANSFERS: bytes land in the
//     remote KV pool and the connector tracks the in-flight batch.
//
#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "configure/environment.h"
#include "configure/schedule_config_parser.h"
#include "executor/executor_request_manager.h"
#include "executor/inflight_resource.h"
#include "ipc/ipc_func_wrapper.h"  // fake: records ReportPdV2BarrierDone
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/mooncake/mooncake_executor_connector.h"
#include "pd_v2/prefill/pd_v2_kv_barrier.h"
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"
#include "pd_v2/public/pd_v2_config.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"
#include "transfer_engine.h"  // fake: Reset()
#include "utils/singleton.h"

namespace ksana_llm {
namespace pd_v2 {
namespace {

using mooncake_backend::MooncakeExecutorConnector;

// ---- Fake block allocator stack: returns preset host pointers ---------------

class FakeBlockAllocator : public BlockAllocatorInterface {
 public:
  explicit FakeBlockAllocator(std::vector<void*> ptrs) : ptrs_(std::move(ptrs)) {}

  Status GetBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    addrs.resize(blocks.size(), nullptr);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const int b = blocks[i];
      if (b >= 0 && static_cast<size_t>(b) < ptrs_.size()) addrs[i] = ptrs_[b];
    }
    return Status();
  }

  Status AppendBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    addrs.resize(blocks.size(), nullptr);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const int b = blocks[i];
      if (b >= 0 && static_cast<size_t>(b) < ptrs_.size()) addrs[i] = ptrs_[b];
    }
    return Status();
  }

  // Unused stubs.
  void PreAllocateBlocks() override {}
  void Clear() override {}
  Status AllocateBlocks(size_t, std::vector<int>&) override { return Status(); }
  Status FreeBlocks(const std::vector<int>&) override { return Status(); }
  void* GetBlocksBasePtr() override { return nullptr; }
  int GetBlocksBaseId() override { return 0; }
  size_t GetFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }

 private:
  std::vector<void*> ptrs_;
};

class FakeBlockGroup : public BlockAllocatorGroupInterface {
 public:
  explicit FakeBlockGroup(std::shared_ptr<BlockAllocatorInterface> dev) : dev_(std::move(dev)) {}
  std::vector<int> GetBlockAllocatorDevices() const override { return {0}; }
  std::shared_ptr<BlockAllocatorInterface> GetHostBlockAllocator() const override { return nullptr; }
  std::shared_ptr<BlockAllocatorInterface> GetDeviceBlockAllocator(int) const override { return dev_; }
  const BlockAllocatorGroupConfig& GetBlockAllocatorGroupConfig() const override { return cfg_; }

 private:
  std::shared_ptr<BlockAllocatorInterface> dev_;
  BlockAllocatorGroupConfig cfg_{};
};

// Subclasses the concrete BlockAllocatorManager (the field type on
// ExecutorInferRequest). Base ctor only stores its args, so nullptr deps are
// safe; GetBlockAllocatorGroup is virtual and overridden to return the fake.
class FakeBlockManager : public BlockAllocatorManager {
 public:
  explicit FakeBlockManager(std::shared_ptr<BlockAllocatorGroupInterface> group)
      : BlockAllocatorManager(/*is_engine=*/false, /*memory_allocator=*/nullptr, /*context=*/nullptr),
        group_(std::move(group)) {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup(int) override { return group_; }

 private:
  std::shared_ptr<BlockAllocatorGroupInterface> group_;
};

PdV2ConnectorConfig ExecConfig(const std::string& inference_addr, int rank, uint64_t rpc_port) {
  PdV2ConnectorConfig c;
  c.deployment_role = DeploymentRole::kExecutor;
  c.backend_type = "mooncake";
  c.cluster_name = "dev_cluster";
  c.inference_addr = inference_addr;
  c.metadata_addr = "P2PHANDSHAKE";  // not redis:// -> epoch poll thread skipped
  c.executor.executor_rank = rank;
  c.executor.rpc_port = rpc_port;
  return c;
}

// Layout shared by both sides.
constexpr size_t kBlockSize = 64;
constexpr size_t kNumBlocks = 2;
constexpr size_t kNumLayers = 2;

// Build a context-stage pd_v2 ExecutorInferRequest routed to prefill rank 0 →
// decode rank 0, writing both blocks into `remote_base`. `src_ptrs` are the
// per-block source host pointers (from the fake allocator).
std::shared_ptr<ExecutorInferRequest> BuildReq(int64_t req_id, bool is_last_prefill_step, uint64_t remote_base,
                                               const std::vector<void*>& src_ptrs) {
  auto dev = std::make_shared<FakeBlockAllocator>(src_ptrs);
  auto group = std::make_shared<FakeBlockGroup>(dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = req_id;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = is_last_prefill_step;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0, 1};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(group);

  DecodeTopologyLite topo;
  topo.attn_tp_decode = 1;
  topo.attn_dp_group_id = 0;
  topo.cached_block_count = 0;
  topo.kv_block_ids = {0, 1};
  DecodeStagePlacementLite st;
  st.stage_idx = 0;
  st.inference_addr = "remote";
  st.kv_pool_base_va = {remote_base};
  st.block_size = kBlockSize;
  st.node_layer_num = kNumLayers;
  st.layer_hi = kNumLayers - 1;
  topo.stages.push_back(st);
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}

PdV2KvDispatcher::Deps MakeDeps(PdV2ConnectorInterface* conn, ExecutorRequestManager* rm,
                                uint32_t transfer_layer_chunk_size = 0) {
  PdV2KvDispatcher::Deps d;
  d.connector = conn;
  d.request_manager = rm;
  // 0 → whole model in one shot at the final layer (no intermediate chunk-end
  // layers). >0 → every N layers is a chunk-end (enables mid-forward abort).
  d.transfer_layer_chunk_size = transfer_layer_chunk_size;
  d.num_layers = kNumLayers;
  d.pf_lower_layer_idx = 0;
  d.pf_upper_layer_idx = kNumLayers - 1;
  d.prefill_tp = 1;
  d.prefill_attn_tp_per_dp = 1;
  d.use_mla = false;
  d.barrier = nullptr;  // barrier wiring not needed to observe the write trigger
  return d;
}

// Same as MakeDeps but with a real barrier wired in. The dispatcher's
// DeepSeek-V4 SWA/c128/c4/c4i emit path (EmitStateTransfers) only runs on the
// final layer when deps_.barrier is non-null, so SWA-transfer tests must use
// this. Also optionally injects an InflightResourceManager for the
// compressor-slot source resolution.
PdV2KvDispatcher::Deps MakeDepsWithBarrier(PdV2ConnectorInterface* conn, ExecutorRequestManager* rm,
                                           PdV2KvBarrier* barrier, InflightResourceManager* irm = nullptr) {
  PdV2KvDispatcher::Deps d = MakeDeps(conn, rm);
  d.barrier = barrier;
  d.inflight_resource_mgr = irm;
  return d;
}

// Assemble the Phase A single-stage / single-rank decode topology that the
// pre-topology SWA/c128 tests used to express as a flat DecodeTargetLite.
// `state` carries the per-rank SWA/compressor bases; the rest are topology-level.
DecodeTopologyLite MakeSwaTopo(uint64_t kv_pool_base_va, uint32_t cached_block_count,
                               const std::vector<int>& swa_kv_block_ids, uint32_t swa_cached_block_count,
                               const DecodeRankStateTargetLite& state) {
  DecodeTopologyLite topo;
  topo.attn_tp_decode = 1;
  topo.attn_dp_group_id = 0;
  topo.cached_block_count = cached_block_count;
  topo.kv_block_ids = {0, 1};
  topo.swa_kv_block_ids = swa_kv_block_ids;
  topo.swa_block_idx_offsets.reserve(swa_kv_block_ids.size());
  for (size_t i = 0; i < swa_kv_block_ids.size(); ++i) {
    topo.swa_block_idx_offsets.push_back(static_cast<uint32_t>(i));
  }
  topo.swa_cached_block_count = swa_cached_block_count;
  DecodeStagePlacementLite st;
  st.stage_idx = 0;
  st.inference_addr = "remote";
  st.kv_pool_base_va = {kv_pool_base_va};
  st.block_size = kBlockSize;
  st.node_layer_num = kNumLayers;
  st.layer_hi = kNumLayers - 1;
  st.state_targets = {state};
  topo.stages.push_back(st);
  return topo;
}

// Build a req that also carries DeepSeek-V4 SWA source blocks: the request's
// own swa_block_allocator_manager resolves swa_kv_cache_blocks → source host
// pointers (swa_src_ptrs), while swa_kv_cache_block_idx_offsets records each
// SWA block's FA global index. The caller-supplied topology already carries the
// SWA/c128 transfer targets in its stage state_targets + swa_kv_block_ids.
std::shared_ptr<ExecutorInferRequest> BuildSwaReq(int64_t req_id, const std::vector<void*>& fa_src_ptrs,
                                                  const std::vector<void*>& swa_src_ptrs, DecodeTopologyLite topo) {
  auto fa_dev = std::make_shared<FakeBlockAllocator>(fa_src_ptrs);
  auto fa_group = std::make_shared<FakeBlockGroup>(fa_dev);
  auto swa_dev = std::make_shared<FakeBlockAllocator>(swa_src_ptrs);
  auto swa_group = std::make_shared<FakeBlockGroup>(swa_dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = req_id;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0, 1};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(fa_group);
  req->swa_block_allocator_manager = std::make_shared<FakeBlockManager>(swa_group);
  req->swa_kv_cache_blocks = {0, 1};
  req->swa_kv_cache_block_idx_offsets = {0, 1};
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}

// Spin until the barrier has reported `total` outcomes (completed + failed) or
// the timeout elapses. Returns true if the count was reached.
bool WaitForBarrierOutcomes(const PdV2KvBarrier& barrier, size_t total, int max_ms = 3000) {
  for (int i = 0; i < max_ms; ++i) {
    if (barrier.CompletedCountForTest() + barrier.FailedCountForTest() >= total) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

}  // namespace

class SplitFuseTransferFakeTest : public ::testing::Test {
 protected:
  void SetUp() override { mooncake::TransferEngine::Reset(); }
  void TearDown() override { mooncake::TransferEngine::Reset(); }
};

// Non-final chunk: dispatcher must NOT write and must NOT track an in-flight
// batch. Remote pool stays untouched.
TEST_F(SplitFuseTransferFakeTest, NonFinalChunkDoesNotTransfer) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> src(kNumBlocks * kBlockSize);
  for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i + 1);
  std::vector<void*> src_ptrs = {src.data(), src.data() + kBlockSize};

  ExecutorRequestManager rm;
  auto req =
      BuildReq(/*req_id=*/101, /*is_last_prefill_step=*/false, reinterpret_cast<uint64_t>(remote_kv.data()), src_ptrs);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&sender, &rm));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // Deferred: nothing written, nothing tracked.
  std::vector<uint8_t> zero(remote_kv.size(), 0);
  EXPECT_EQ(std::memcmp(remote_kv.data(), zero.data(), remote_kv.size()), 0);
  EXPECT_TRUE(sender.GetInflightBatchIds(101).empty());
}

// Final chunk: dispatcher writes every block into the remote KV pool and tracks
// the in-flight batch (which the barrier would later poll).
TEST_F(SplitFuseTransferFakeTest, FinalChunkTransfersAllBlocks) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> src(kNumBlocks * kBlockSize);
  for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 7 + 3) & 0xff);
  std::vector<void*> src_ptrs = {src.data(), src.data() + kBlockSize};

  ExecutorRequestManager rm;
  auto req =
      BuildReq(/*req_id=*/202, /*is_last_prefill_step=*/true, reinterpret_cast<uint64_t>(remote_kv.data()), src_ptrs);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&sender, &rm));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // Transferred: both blocks landed byte-for-byte, in-flight batch tracked.
  EXPECT_EQ(std::memcmp(remote_kv.data(), src.data(), src.size()), 0);
  EXPECT_FALSE(sender.GetInflightBatchIds(202).empty());

  // Barrier surface: the tracked batch polls as completed (fake tent writes are
  // synchronous), which is what PdV2KvBarrier would report to the engine.
  auto ids = sender.GetInflightBatchIds(202);
  ASSERT_FALSE(ids.empty());
  bool completed = false, failed = false;
  ASSERT_TRUE(sender.PollBatchStatus(ids[0], &completed, &failed).OK());
  EXPECT_TRUE(completed);
  EXPECT_FALSE(failed);
}

// Cross-epoch split-fuse lifecycle on ONE request: a non-final chunk epoch
// defers (empty plans, no write), then the next forward step — same req, now
// the final chunk — rebuilds fresh plans and transfers every block. Guards
// against state leaking between the two epochs (stale dispatch_plans_by_epoch_
// entry, epoch-key collision, dangling req refs) that the two isolated
// single-epoch tests above cannot surface.
TEST_F(SplitFuseTransferFakeTest, NonFinalEpochFollowedByFinalEpochTransfers) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> src(kNumBlocks * kBlockSize);
  for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 11 + 1) & 0xff);
  std::vector<void*> src_ptrs = {src.data(), src.data() + kBlockSize};

  ExecutorRequestManager rm;
  // Same request object drives both forward steps; only is_last_prefill_step flips.
  auto req =
      BuildReq(/*req_id=*/505, /*is_last_prefill_step=*/false, reinterpret_cast<uint64_t>(remote_kv.data()), src_ptrs);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&sender, &rm));

  // Epoch 1 — non-final chunk: deferred. Nothing written or tracked, and the
  // final-layer callback seals the (empty) epoch entry so none linger.
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());
  EXPECT_TRUE(sender.GetInflightBatchIds(505).empty());
  std::vector<uint8_t> zero(remote_kv.size(), 0);
  EXPECT_EQ(std::memcmp(remote_kv.data(), zero.data(), remote_kv.size()), 0);
  EXPECT_EQ(dispatcher.PendingEpochCountForTest(), 0u);  // epoch 1 sealed

  // Epoch 2 — same req, now the final chunk: fresh plans, full transfer.
  req->is_last_prefill_step = true;
  dispatcher.CaptureEpochReqs(/*epoch_id=*/2, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/2, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());
  EXPECT_FALSE(sender.GetInflightBatchIds(505).empty());
  EXPECT_EQ(std::memcmp(remote_kv.data(), src.data(), src.size()), 0);
  EXPECT_EQ(dispatcher.PendingEpochCountForTest(), 0u);  // epoch 2 sealed too
}

// OnEpochEnd empty-plans reclaim (split-fuse mid-forward abort path). With
// transfer_layer_chunk_size=1 there are intermediate chunk-end layers, so a
// non-final chunk whose forward ABORTS before the final layer leaves an
// EMPTY-plans epoch entry in dispatch_plans_by_epoch_. OnEpochEnd (the
// tracker's guaranteed cleanup) must reclaim it as a benign no-op — no RDMA,
// no crash, no barrier needed — and leave nothing behind, without being
// mistaken for a genuine epoch leak.
TEST_F(SplitFuseTransferFakeTest, OnEpochEndReclaimsAbortedNonFinalEpoch) {
  MooncakeExecutorConnector sender;
  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> src(kNumBlocks * kBlockSize, 0);
  std::vector<void*> src_ptrs = {src.data(), src.data() + kBlockSize};

  ExecutorRequestManager rm;
  auto req = BuildReq(/*req_id=*/606, /*is_last_prefill_step=*/false, /*remote_base=*/0, src_ptrs);
  rm.AddInferRequest(req->req_id, req);

  // chunk_size=1 → layer 0 is an intermediate chunk-end (not the final layer).
  PdV2KvDispatcher dispatcher(MakeDeps(&sender, &rm, /*transfer_layer_chunk_size=*/1));

  // Forward reaches the first chunk-end (layer 0) then aborts: the epoch entry
  // is built (empty plans, non-final chunk) but the final-layer erase never runs.
  dispatcher.CaptureEpochReqs(/*epoch_id=*/7, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/7, /*layer_index=*/0);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());
  EXPECT_EQ(dispatcher.PendingEpochCountForTest(), 1u);  // residual empty-plans epoch
  EXPECT_TRUE(sender.GetInflightBatchIds(606).empty());  // non-final: no write

  // OnEpochEnd reclaims the empty-plans epoch (benign no-op, barrier==nullptr).
  dispatcher.OnEpochEnd(/*rank=*/0, /*epoch_id=*/7);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());
  EXPECT_EQ(dispatcher.PendingEpochCountForTest(), 0u);
  EXPECT_TRUE(sender.GetInflightBatchIds(606).empty());

  // Idempotent: a second OnEpochEnd for the already-reclaimed epoch is a no-op.
  dispatcher.OnEpochEnd(/*rank=*/0, /*epoch_id=*/7);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());
  EXPECT_EQ(dispatcher.PendingEpochCountForTest(), 0u);
}

// Barrier → IpcFuncWrapper::ReportPdV2BarrierDone coverage (kOk path). Drives a
// real PdV2KvBarrier over the same fake-tent connector: after the final chunk
// transfers, the tracked batch polls as completed, the barrier drains it and
// reports kOk (status=0) exactly once for the request. Locks in the fake sink's
// recording of req_id / status / count added for split-fuse barrier wiring.
TEST_F(SplitFuseTransferFakeTest, BarrierReportsOkAfterFinalChunkTransfer) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> src(kNumBlocks * kBlockSize);
  for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 13 + 5) & 0xff);
  std::vector<void*> src_ptrs = {src.data(), src.data() + kBlockSize};

  ExecutorRequestManager rm;
  auto req =
      BuildReq(/*req_id=*/303, /*is_last_prefill_step=*/true, reinterpret_cast<uint64_t>(remote_kv.data()), src_ptrs);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&sender, &rm));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());
  ASSERT_FALSE(sender.GetInflightBatchIds(303).empty());

  // Wire a real barrier at the fake IpcFuncWrapper sink and drain the request.
  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);
  barrier.WaitAndNotify(303);

  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
  // Fake sink recorded exactly one kOk report for this req.
  EXPECT_EQ(ipc.barrier_report_count_, 1);
  EXPECT_EQ(ipc.last_barrier_req_id_, 303);
  EXPECT_EQ(ipc.last_barrier_status_, 0);  // kBarrierStatusOk
}

// Barrier → ReportPdV2BarrierDone coverage (kFailed path). A non-final chunk
// defers (no in-flight batch), but dispatch_failed=true seeds a failed barrier
// status so the fake sink records status=1 for the request — the partial-submit
// failure surface split-fuse relies on.
TEST_F(SplitFuseTransferFakeTest, BarrierReportsFailedOnDispatchFailure) {
  MooncakeExecutorConnector sender;
  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  // No in-flight batch for this req (nothing transferred): the barrier drains
  // immediately and only the dispatch_failed seed decides the reported status.
  ASSERT_TRUE(sender.GetInflightBatchIds(404).empty());

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);
  barrier.WaitAndNotify(404, /*dispatch_failed=*/true);

  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(ipc.barrier_report_count_, 1);
  EXPECT_EQ(ipc.last_barrier_req_id_, 404);
  EXPECT_EQ(ipc.last_barrier_status_, 1);  // kBarrierStatusFailed
}

// ---- DeepSeek-V4 SWA / c128 / c4 / c4-indexer transfer (M1) ----------------

namespace {
// Shared layout: main KV pool 2 blocks, SWA pool 2 blocks, c128/c4/c4i pools 1
// slot each, all 64-byte block/slot size.
constexpr size_t kSwaBlockSize = 64;
constexpr size_t kSwaNumBlocks = 2;
constexpr size_t kSlotStride = 64;
}  // namespace

// Final chunk with SWA blocks: dispatcher writes the request's own SWA source
// blocks into the Decode-side SWA pool (whole-block, aligned by FA global
// offset), alongside the FA KV write. Barrier fires after the SWA batch lands.
TEST_F(SplitFuseTransferFakeTest, FinalChunkTransfersSwaBlocks) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_swa(kSwaNumBlocks * kSwaBlockSize, 0);
  ASSERT_TRUE(remote.RegisterSwaPool(remote_swa.data(), remote_swa.size(), kSwaBlockSize, kSwaNumBlocks).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_swa(kSwaNumBlocks * kSwaBlockSize, 0);
  ASSERT_TRUE(sender.RegisterSwaPool(sender_swa.data(), sender_swa.size(), kSwaBlockSize, kSwaNumBlocks).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize);
  for (size_t i = 0; i < fa_src.size(); ++i) fa_src[i] = static_cast<uint8_t>(i + 1);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src(kSwaNumBlocks * kSwaBlockSize);
  for (size_t i = 0; i < swa_src.size(); ++i) swa_src[i] = static_cast<uint8_t>(0x80 + i);
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize};

  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = reinterpret_cast<uint64_t>(remote_swa.data());
  state.decode_compressor_slot_id = -1;  // no compressor state transfer
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1}, /*swa_cached_block_count=*/0, state);

  ExecutorRequestManager rm;
  auto req = BuildSwaReq(/*req_id=*/701, fa_ptrs, swa_ptrs, topo);
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  PdV2KvDispatcher dispatcher(MakeDepsWithBarrier(&sender, &rm, &barrier));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // FA KV + SWA blocks both landed, byte-for-byte.
  EXPECT_EQ(std::memcmp(remote_kv.data(), fa_src.data(), fa_src.size()), 0);
  EXPECT_EQ(std::memcmp(remote_swa.data(), swa_src.data(), swa_src.size()), 0);
  // Barrier drained the FA + SWA batches and reported kOk.
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
  EXPECT_EQ(ipc.last_barrier_status_, 0);  // kOk
}

// SWA alignment invariant: the P-side FA-offset array indexes the D-side SWA
// block id list (not the array index). With a gap in the P-side offsets, block
// k must land at D's swa_kv_block_ids[offset_k], not [k]. Offsets {0,2} with
// D ids {0,1,2} → P block 0 → D block 0, P block 1 → D block 2.
TEST_F(SplitFuseTransferFakeTest, SwaPairsByFaOffsetAndFailsOnMissing) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_swa(3 * kSwaBlockSize, 0);  // D holds offsets 0..2
  ASSERT_TRUE(remote.RegisterSwaPool(remote_swa.data(), remote_swa.size(), kSwaBlockSize, 3).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_swa(2 * kSwaBlockSize, 0);
  ASSERT_TRUE(sender.RegisterSwaPool(sender_swa.data(), sender_swa.size(), kSwaBlockSize, 2).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x11);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src(2 * kSwaBlockSize, 0);
  for (size_t i = 0; i < kSwaBlockSize; ++i) swa_src[i] = 0xA1;              // offset 0
  for (size_t i = 0; i < kSwaBlockSize; ++i) swa_src[kSwaBlockSize + i] = 0xA2;  // offset 2
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize};

  // P holds offsets {0, 2} (skipped offset 1), D holds {0,1,2}.
  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = reinterpret_cast<uint64_t>(remote_swa.data());
  state.decode_compressor_slot_id = -1;
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1, 2}, /*swa_cached_block_count=*/0, state);

  auto fa_dev = std::make_shared<FakeBlockAllocator>(fa_ptrs);
  auto fa_group = std::make_shared<FakeBlockGroup>(fa_dev);
  auto swa_dev = std::make_shared<FakeBlockAllocator>(swa_ptrs);
  auto swa_group = std::make_shared<FakeBlockGroup>(swa_dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 702;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0, 1};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(fa_group);
  req->swa_block_allocator_manager = std::make_shared<FakeBlockManager>(swa_group);
  req->swa_kv_cache_blocks = {0, 1};
  req->swa_kv_cache_block_idx_offsets = {0, 2};  // gap at offset 1
  req->pd_v2_decode_topology = std::move(topo);

  ExecutorRequestManager rm;
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  PdV2KvDispatcher dispatcher(MakeDepsWithBarrier(&sender, &rm, &barrier));
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // D block 0 (offset 0) gets 0xA1; D block 2 (offset 2) gets 0xA2; D block 1
  // (offset 1, not held by P) untouched.
  EXPECT_EQ(std::memcmp(remote_swa.data(), swa_src.data(), kSwaBlockSize), 0);
  std::vector<uint8_t> untouched(kSwaBlockSize, 0);
  EXPECT_EQ(std::memcmp(remote_swa.data() + kSwaBlockSize, untouched.data(), kSwaBlockSize), 0);
  EXPECT_EQ(std::memcmp(remote_swa.data() + 2 * kSwaBlockSize, swa_src.data() + kSwaBlockSize, kSwaBlockSize), 0);
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
}

// ---- A9-2 consumer side: swa_cached_block_count / W truncation (T19 / T20) ----
//
// Both cases below exercise pd_v2_kv_dispatcher.cpp's `d_begin` / `d_want` arithmetic,
// which every other SWA case in the dispatcher tests leaves dormant by passing
// swa_cached_block_count = 0 with d_n <= W.

namespace {
// RAII: inject an SWA window config (sliding_window_size / block_token_num) and restore
// the previous one on scope exit. Environment is a process-wide singleton shared with
// every other case in this TU, and SwaWindowBlockNum() reads it live on each call — with
// the default config it returns 0, i.e. "no window truncation", which would make the
// truncation case below pass for the wrong reason. Mirrors ScopedSwaWindowConfig in
// pd_v2_decode_hook_test.cpp (kept local: the two test targets share no TU).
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

constexpr size_t kThreeSwaBlocks = 3;

// One distinct fill byte per SWA block, so a write landing on the wrong D block is
// visible byte-wise instead of looking like a correct write.
std::vector<uint8_t> MakeDistinctSwaSource() {
  std::vector<uint8_t> src(kThreeSwaBlocks * kSwaBlockSize, 0);
  for (size_t b = 0; b < kThreeSwaBlocks; ++b) {
    std::memset(src.data() + b * kSwaBlockSize, static_cast<int>(0xB0 + b), kSwaBlockSize);
  }
  return src;
}

// A request that holds all three SWA blocks locally (FA global offsets {0,1,2}) against
// a D side that also lists three SWA block ids {0,1,2}. `swa_cached_block_count` in the
// caller-supplied topology is the knob under test.
std::shared_ptr<ExecutorInferRequest> BuildThreeBlockSwaReq(int64_t req_id, const std::vector<void*>& fa_ptrs,
                                                            const std::vector<void*>& swa_ptrs,
                                                            DecodeTopologyLite topo) {
  auto fa_dev = std::make_shared<FakeBlockAllocator>(fa_ptrs);
  auto fa_group = std::make_shared<FakeBlockGroup>(fa_dev);
  auto swa_dev = std::make_shared<FakeBlockAllocator>(swa_ptrs);
  auto swa_group = std::make_shared<FakeBlockGroup>(swa_dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = req_id;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0, 1};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(fa_group);
  req->swa_block_allocator_manager = std::make_shared<FakeBlockManager>(swa_group);
  req->swa_kv_cache_blocks = {0, 1, 2};
  req->swa_kv_cache_block_idx_offsets = {0, 1, 2};
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}
}  // namespace

// T19: D reports a real prefix hit (swa_cached_block_count = 1) — the A9-2 semantics that
// replaced "DSv4 always reports cached = 0". The dispatcher must SKIP the shared head
// block instead of overwriting it, i.e. never touch [0, d_begin). W is set large enough
// that window truncation cannot be the reason a block is skipped, so this case isolates
// the prefix-hit path.
TEST_F(SplitFuseTransferFakeTest, SwaCachedBlockCountSkipsSharedPrefixHead) {
  // W = ceil(1024/256) + 1 = 5 > d_writable = 2 → d_want = d_writable, no truncation.
  ScopedSwaWindowConfig swa_window(/*sliding_window_size=*/1024, /*block_token_num=*/256);

  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_swa(kThreeSwaBlocks * kSwaBlockSize, 0);
  ASSERT_TRUE(remote.RegisterSwaPool(remote_swa.data(), remote_swa.size(), kSwaBlockSize, kThreeSwaBlocks).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_swa(kThreeSwaBlocks * kSwaBlockSize, 0);
  ASSERT_TRUE(sender.RegisterSwaPool(sender_swa.data(), sender_swa.size(), kSwaBlockSize, kThreeSwaBlocks).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x11);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src = MakeDistinctSwaSource();
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize, swa_src.data() + 2 * kSwaBlockSize};

  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = reinterpret_cast<uint64_t>(remote_swa.data());
  state.decode_compressor_slot_id = -1;
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1, 2}, /*swa_cached_block_count=*/1, state);

  auto req = BuildThreeBlockSwaReq(/*req_id=*/703, fa_ptrs, swa_ptrs, std::move(topo));
  ExecutorRequestManager rm;
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  PdV2KvDispatcher dispatcher(MakeDepsWithBarrier(&sender, &rm, &barrier));
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // d_n=3, swa_cached=1 → d_begin=1, d_writable=2, d_want=2: D blocks 1 and 2 get this
  // Prefill's blocks 1 and 2; D block 0 (the shared prefix head) is never written.
  const std::vector<uint8_t> zero(kSwaBlockSize, 0);
  EXPECT_EQ(std::memcmp(remote_swa.data(), zero.data(), kSwaBlockSize), 0)
      << "the shared-prefix SWA block D already holds was written anyway";
  EXPECT_EQ(std::memcmp(remote_swa.data() + kSwaBlockSize, swa_src.data() + kSwaBlockSize, kSwaBlockSize), 0);
  EXPECT_EQ(std::memcmp(remote_swa.data() + 2 * kSwaBlockSize, swa_src.data() + 2 * kSwaBlockSize, kSwaBlockSize), 0);
  // Skipping the head is NOT a `missing` — the request must complete, not fail.
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
  EXPECT_EQ(ipc.last_barrier_status_, 0);  // kOk
}

// T20: same three blocks, but nothing is prefix-cached (swa_cached_block_count = 0) and
// the SWA window only spans W = 2 blocks. Decode cannot read further back than the
// window, so the dispatcher sends only the NEWEST two blocks. Same "block 0 untouched"
// shape as T19 for a different reason — window truncation, not a prefix hit — which is
// the other half of `d_want = min(d_writable, W)`.
TEST_F(SplitFuseTransferFakeTest, SwaWindowTruncationSendsOnlyNewestBlocks) {
  // W = ceil(128/256) + 1 = 2 < d_writable = 3 → d_want = 2.
  ScopedSwaWindowConfig swa_window(/*sliding_window_size=*/128, /*block_token_num=*/256);

  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_swa(kThreeSwaBlocks * kSwaBlockSize, 0);
  ASSERT_TRUE(remote.RegisterSwaPool(remote_swa.data(), remote_swa.size(), kSwaBlockSize, kThreeSwaBlocks).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_swa(kThreeSwaBlocks * kSwaBlockSize, 0);
  ASSERT_TRUE(sender.RegisterSwaPool(sender_swa.data(), sender_swa.size(), kSwaBlockSize, kThreeSwaBlocks).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x22);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src = MakeDistinctSwaSource();
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize, swa_src.data() + 2 * kSwaBlockSize};

  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = reinterpret_cast<uint64_t>(remote_swa.data());
  state.decode_compressor_slot_id = -1;
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1, 2}, /*swa_cached_block_count=*/0, state);

  auto req = BuildThreeBlockSwaReq(/*req_id=*/704, fa_ptrs, swa_ptrs, std::move(topo));
  ExecutorRequestManager rm;
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  PdV2KvDispatcher dispatcher(MakeDepsWithBarrier(&sender, &rm, &barrier));
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // Newest two blocks (D ids 1, 2) written; the block that fell out of the window
  // (D id 0) is left alone.
  const std::vector<uint8_t> zero(kSwaBlockSize, 0);
  EXPECT_EQ(std::memcmp(remote_swa.data(), zero.data(), kSwaBlockSize), 0)
      << "a block outside the SWA window was transferred anyway";
  EXPECT_EQ(std::memcmp(remote_swa.data() + kSwaBlockSize, swa_src.data() + kSwaBlockSize, kSwaBlockSize), 0);
  EXPECT_EQ(std::memcmp(remote_swa.data() + 2 * kSwaBlockSize, swa_src.data() + 2 * kSwaBlockSize, kSwaBlockSize), 0);
  // Window truncation is by design, not a `missing`: the request completes.
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
  EXPECT_EQ(ipc.last_barrier_status_, 0);  // kOk
}

// SWA block ptr / offset-array mismatch: BuildDispatchPlans clears swa_block_ptrs
// (fail-safe, it cannot know which of the two arrays is right) and marks
// plan.swa_broken. FA is still attempted — the FA path is unaffected and the D side
// needs those blocks either way — but the request MUST be reported failed, because
// silently shipping a request with no SWA KV yields garbled output on D with nothing
// in the log tying it to this rank. Exercises the `swa_block_ptrs.size() !=
// offsets.size()` guard plus the post-layer-range-gate swa_broken check in
// EmitStateTransfers.
TEST_F(SplitFuseTransferFakeTest, SwaPtrMismatchFailsRequestKeepsFaAttempt) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_swa(2 * kSwaBlockSize, 0);
  ASSERT_TRUE(remote.RegisterSwaPool(remote_swa.data(), remote_swa.size(), kSwaBlockSize, 2).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_swa(2 * kSwaBlockSize, 0);
  ASSERT_TRUE(sender.RegisterSwaPool(sender_swa.data(), sender_swa.size(), kSwaBlockSize, 2).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x33);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src(2 * kSwaBlockSize, 0x44);
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize};

  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = reinterpret_cast<uint64_t>(remote_swa.data());
  state.decode_compressor_slot_id = -1;
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1}, /*swa_cached_block_count=*/0, state);

  auto fa_dev = std::make_shared<FakeBlockAllocator>(fa_ptrs);
  auto fa_group = std::make_shared<FakeBlockGroup>(fa_dev);
  auto swa_dev = std::make_shared<FakeBlockAllocator>(swa_ptrs);
  auto swa_group = std::make_shared<FakeBlockGroup>(swa_dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 703;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0, 1};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(fa_group);
  req->swa_block_allocator_manager = std::make_shared<FakeBlockManager>(swa_group);
  req->swa_kv_cache_blocks = {0, 1};
  // Deliberately mismatch: only 1 offset for 2 SWA blocks.
  req->swa_kv_cache_block_idx_offsets = {0};
  req->pd_v2_decode_topology = std::move(topo);

  ExecutorRequestManager rm;
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  PdV2KvDispatcher dispatcher(MakeDepsWithBarrier(&sender, &rm, &barrier));
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // FA KV still landed; SWA dropped (remote SWA pool untouched).
  EXPECT_EQ(std::memcmp(remote_kv.data(), fa_src.data(), fa_src.size()), 0);
  std::vector<uint8_t> zero(remote_swa.size(), 0);
  EXPECT_EQ(std::memcmp(remote_swa.data(), zero.data(), remote_swa.size()), 0);
  // The decode stage's layer range matches this rank's and it advertises a SWA pool
  // with non-empty block ids, so the cleared source array is a real defect → request
  // is failed rather than silently shipped without SWA KV.
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
}

// SWA pool shape unavailable on the sender: the SWA write is skipped and the
// request is marked dispatch_failed (barrier reports kFailed). FA still lands.
TEST_F(SplitFuseTransferFakeTest, SwaPoolUnavailableFailsDispatch) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_swa(2 * kSwaBlockSize, 0);
  ASSERT_TRUE(remote.RegisterSwaPool(remote_swa.data(), remote_swa.size(), kSwaBlockSize, 2).OK());

  // Sender registers only the main KV pool — NO SWA pool → GetLocalSwaPoolShape
  // returns false.
  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x55);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src(2 * kSwaBlockSize, 0x66);
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize};

  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = reinterpret_cast<uint64_t>(remote_swa.data());
  state.decode_compressor_slot_id = -1;
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1}, /*swa_cached_block_count=*/0, state);

  ExecutorRequestManager rm;
  auto req = BuildSwaReq(/*req_id=*/704, fa_ptrs, swa_ptrs, topo);
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&sender, &rm);
  deps.barrier = &barrier;
  PdV2KvDispatcher dispatcher(deps);
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // FA KV landed; SWA skipped; barrier fired with kFailed (dispatch_failed).
  EXPECT_EQ(std::memcmp(remote_kv.data(), fa_src.data(), fa_src.size()), 0);
  std::vector<uint8_t> zero(remote_swa.size(), 0);
  EXPECT_EQ(std::memcmp(remote_swa.data(), zero.data(), remote_swa.size()), 0);
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
  EXPECT_EQ(ipc.last_barrier_status_, 1);  // kBarrierStatusFailed
}

// Layer-range-matching decode stage expects SWA blocks but advertises a zero SWA
// pool base: SWA cannot be addressed, so the request must fail instead of
// finishing green with Decode reading never-written SWA blocks. FA still lands.
TEST_F(SplitFuseTransferFakeTest, SwaZeroPeerBaseFailsDispatch) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_swa(2 * kSwaBlockSize, 0);
  ASSERT_TRUE(sender.RegisterSwaPool(sender_swa.data(), sender_swa.size(), kSwaBlockSize, 2).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x77);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};
  std::vector<uint8_t> swa_src(2 * kSwaBlockSize, 0x88);
  std::vector<void*> swa_ptrs = {swa_src.data(), swa_src.data() + kSwaBlockSize};

  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = 0;
  state.decode_compressor_slot_id = -1;
  DecodeTopologyLite topo = MakeSwaTopo(reinterpret_cast<uint64_t>(remote_kv.data()), /*cached_block_count=*/0,
                                        /*swa_kv_block_ids=*/{0, 1}, /*swa_cached_block_count=*/0, state);

  ExecutorRequestManager rm;
  auto req = BuildSwaReq(/*req_id=*/705, fa_ptrs, swa_ptrs, topo);
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&sender, &rm);
  deps.barrier = &barrier;
  PdV2KvDispatcher dispatcher(deps);
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  EXPECT_EQ(std::memcmp(remote_kv.data(), fa_src.data(), fa_src.size()), 0);
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
  EXPECT_EQ(ipc.last_barrier_status_, 1);  // kBarrierStatusFailed
}

// c128 / c4 / c4-indexer compressor-state whole-slot transfer at the final
// layer. Requires an inflight CompressorSlotResource with a slot for the req
// (resolved on the Prefill executor) and registered c128/c4/c4i pools on both
// sides. Exercises BuildDispatchPlans' slot-source resolution + EmitStateTransfers's
// three slot writes + the barrier notify.
TEST_F(SplitFuseTransferFakeTest, FinalChunkTransfersCompressorState) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_c128(kSlotStride, 0), remote_c4(kSlotStride, 0), remote_c4i(kSlotStride, 0);
  ASSERT_TRUE(remote.RegisterC128StatePool(remote_c128.data(), remote_c128.size(), kSlotStride, 1).OK());
  ASSERT_TRUE(remote.RegisterC4StatePool(remote_c4.data(), remote_c4.size(), kSlotStride, 1).OK());
  ASSERT_TRUE(remote.RegisterC4IndexerStatePool(remote_c4i.data(), remote_c4i.size(), kSlotStride, 1).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  // The sender's local c128/c4/c4i pools hold the compressor-state bytes that
  // the dispatcher RDMA-writes to the Decode side. Fill them with test data.
  std::vector<uint8_t> sender_c128(kSlotStride, 0), sender_c4(kSlotStride, 0), sender_c4i(kSlotStride, 0);
  for (size_t i = 0; i < kSlotStride; ++i) {
    sender_c128[i] = static_cast<uint8_t>(0x12 + i);
    sender_c4[i] = static_cast<uint8_t>(0x34 + i);
    sender_c4i[i] = static_cast<uint8_t>(0x56 + i);
  }
  ASSERT_TRUE(sender.RegisterC128StatePool(sender_c128.data(), sender_c128.size(), kSlotStride, 1).OK());
  ASSERT_TRUE(sender.RegisterC4StatePool(sender_c4.data(), sender_c4.size(), kSlotStride, 1).OK());
  ASSERT_TRUE(sender.RegisterC4IndexerStatePool(sender_c4i.data(), sender_c4i.size(), kSlotStride, 1).OK());

  // Compressor slot resource: capacity 1 → the single alloc returns slot 0.
  RuntimeConfig rc;
  rc.max_batch_size = 1;
  rc.max_pp_batch_num = 1;
  auto slot_res = std::make_shared<CompressorSlotResource>();
  slot_res->Init(rc);
  slot_res->Alloc(705);
  ASSERT_EQ(slot_res->Get(705), 0);
  InflightResourceManager irm;
  irm.RegisterResource("compressor_slot", slot_res);

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x77);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};

  DecodeRankStateTargetLite state;
  state.decode_compressor_slot_id = 0;
  state.c128_state_base_va = reinterpret_cast<uint64_t>(remote_c128.data());
  state.c128_slot_stride_bytes = kSlotStride;
  state.c4_state_base_va = reinterpret_cast<uint64_t>(remote_c4.data());
  state.c4_slot_stride_bytes = kSlotStride;
  state.c4_indexer_state_base_va = reinterpret_cast<uint64_t>(remote_c4i.data());
  state.c4_indexer_slot_stride_bytes = kSlotStride;

  // Plain req (no SWA blocks) carrying the compressor-state transfer targets.
  ExecutorRequestManager rm;
  auto req =
      BuildReq(/*req_id=*/705, /*is_last_prefill_step=*/true, reinterpret_cast<uint64_t>(remote_kv.data()), fa_ptrs);
  req->pd_v2_decode_topology.stages[0].state_targets = {state};
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&sender, &rm);
  deps.barrier = &barrier;
  deps.inflight_resource_mgr = &irm;
  PdV2KvDispatcher dispatcher(deps);
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // FA KV landed.
  EXPECT_EQ(std::memcmp(remote_kv.data(), fa_src.data(), fa_src.size()), 0);
  // The three compressor-state slots landed byte-for-byte from the sender pools
  // (source = sender pool base + slot*stride, slot id 0 → base).
  EXPECT_EQ(std::memcmp(remote_c128.data(), sender_c128.data(), kSlotStride), 0) << "c128 slot content mismatch";
  EXPECT_EQ(std::memcmp(remote_c4.data(), sender_c4.data(), kSlotStride), 0) << "c4 slot content mismatch";
  EXPECT_EQ(std::memcmp(remote_c4i.data(), sender_c4i.data(), kSlotStride), 0) << "c4i slot content mismatch";
  // Barrier completes cleanly (no dispatch failure).
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
  EXPECT_EQ(ipc.last_barrier_status_, 0);  // kOk
}

// Prefill and Decode disagree on the c4 slot stride: the dispatcher must refuse the
// partial write (peer slot left untouched) and fail the request via the barrier,
// instead of writing min(src, dst) bytes and reporting success.
TEST_F(SplitFuseTransferFakeTest, CompressorStateStrideMismatchFailsRequest) {
  constexpr size_t kPeerC4Stride = kSlotStride * 2;
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> remote_c4(kPeerC4Stride, 0xEE);
  ASSERT_TRUE(remote.RegisterC4StatePool(remote_c4.data(), remote_c4.size(), kPeerC4Stride, 1).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());
  std::vector<uint8_t> sender_c4(kSlotStride, 0x34);
  ASSERT_TRUE(sender.RegisterC4StatePool(sender_c4.data(), sender_c4.size(), kSlotStride, 1).OK());

  RuntimeConfig rc;
  rc.max_batch_size = 1;
  rc.max_pp_batch_num = 1;
  auto slot_res = std::make_shared<CompressorSlotResource>();
  slot_res->Init(rc);
  slot_res->Alloc(707);
  InflightResourceManager irm;
  irm.RegisterResource("compressor_slot", slot_res);

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x77);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};

  DecodeRankStateTargetLite state;
  state.decode_compressor_slot_id = 0;
  state.c4_state_base_va = reinterpret_cast<uint64_t>(remote_c4.data());
  state.c4_slot_stride_bytes = kPeerC4Stride;

  ExecutorRequestManager rm;
  auto req =
      BuildReq(/*req_id=*/707, /*is_last_prefill_step=*/true, reinterpret_cast<uint64_t>(remote_kv.data()), fa_ptrs);
  req->pd_v2_decode_topology.stages[0].state_targets = {state};
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&sender, &rm);
  deps.barrier = &barrier;
  deps.inflight_resource_mgr = &irm;
  PdV2KvDispatcher dispatcher(deps);
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  EXPECT_EQ(std::vector<uint8_t>(kPeerC4Stride, 0xEE), remote_c4) << "partial c4 state must not be written";
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
  EXPECT_EQ(ipc.last_barrier_status_, 1);  // kBarrierStatusFailed
}

// No SWA / no compressor-slot targets on the req: EmitStateTransfers is a no-op,
// FA transfer + barrier behave exactly as pre-v4. Locks in the "non-v4 /
// SWA-disabled request is unaffected" backwards-compat invariant.
TEST_F(SplitFuseTransferFakeTest, NoSwaNoCompressorStateTransfer) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0x99);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};

  // Plain req (no SWA blocks, no compressor slot): BuildReq's topology carries
  // empty swa_kv_block_ids and no compressor slot targets.
  ExecutorRequestManager rm;
  auto req = BuildReq(/*req_id=*/706, /*is_last_prefill_step=*/true, reinterpret_cast<uint64_t>(remote_kv.data()),
                      fa_ptrs);
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&sender, &rm);
  deps.barrier = &barrier;
  PdV2KvDispatcher dispatcher(deps);
  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(0, 1, kNumLayers - 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  EXPECT_EQ(std::memcmp(remote_kv.data(), fa_src.data(), fa_src.size()), 0);
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
  EXPECT_EQ(ipc.last_barrier_status_, 0);  // kOk
}

// Abandoned-epoch path: the epoch ends BEFORE its final layer fires (forward
// abort / executor short-circuit). SealEpoch reclaims the leftover dispatch
// plans and — the regression this test pins — notifies the Decode-side
// barrier with dispatch_failed=true so Decode un-blocks instead of waiting
// forever for a final-layer WaitAndNotify that will never arrive.
TEST_F(SplitFuseTransferFakeTest, AbandonedEpochNotifiesDecodeBarrierFailed) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 24000)).OK());
  std::vector<uint8_t> remote_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 24001)).OK());
  std::vector<uint8_t> sender_kv(kNumBlocks * kBlockSize, 0);
  ASSERT_TRUE(sender.RegisterKvPool(sender_kv.data(), sender_kv.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  std::vector<uint8_t> fa_src(kNumBlocks * kBlockSize, 0xAA);
  std::vector<void*> fa_ptrs = {fa_src.data(), fa_src.data() + kBlockSize};

  ExecutorRequestManager rm;
  auto req =
      BuildReq(/*req_id=*/707, /*is_last_prefill_step=*/true, reinterpret_cast<uint64_t>(remote_kv.data()), fa_ptrs);
  rm.AddInferRequest(req->req_id, req);

  IpcFuncWrapper ipc;
  PdV2KvBarrier::Deps bd;
  bd.connector = &sender;
  bd.ipc_func_wrapper = &ipc;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  // transfer_layer_chunk_size=1: layer 0 is a (non-final) chunk-end layer, so
  // the first OnLayerComplete creates the dispatch plan + submits the first
  // chunk — while the final layer (and its WaitAndNotify) never fires.
  auto deps = MakeDeps(&sender, &rm, /*transfer_layer_chunk_size=*/1);
  deps.barrier = &barrier;
  PdV2KvDispatcher dispatcher(deps);

  dispatcher.CaptureEpochReqs(1, {req});
  dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/0);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // Epoch torn down mid-forward: OnEpochEnd must reclaim the plan AND fail-
  // notify the barrier for the request.
  dispatcher.OnEpochEnd(0, 1);
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // The barrier drained the request with a FAILED outcome (dispatch_failed
  // seeded by the abandoned-epoch path), reported to the Decode engine.
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(ipc.last_barrier_req_id_, 707);
  EXPECT_EQ(ipc.last_barrier_status_, 1);  // kBarrierStatusFailed
}

}  // namespace pd_v2
}  // namespace ksana_llm
