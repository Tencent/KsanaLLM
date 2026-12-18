/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Dispatcher 2D split against a synthetic M=3 decode topology (T02),
// element_size mismatch fail-closed (T09), and the SWA/compressor layer-range
// gate behaviour (T15). Records SubmitWriteBatch entries so offsets can be
// checked against the unique addressing formula.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "executor/executor_request_manager.h"
#include "pd_v2/prefill/pd_v2_kv_barrier.h"
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"

namespace ksana_llm {
namespace pd_v2 {
namespace {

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
  // Pure virtual since upstream 4445868f (incremental forward-request build); this fake
  // predates it, so the override is required for the TU to compile at all.
  Status AppendBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    return GetBlockPtrs(blocks, addrs);
  }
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

class FakeBlockManager : public BlockAllocatorManager {
 public:
  explicit FakeBlockManager(std::shared_ptr<BlockAllocatorGroupInterface> group)
      : BlockAllocatorManager(/*is_engine=*/false, /*memory_allocator=*/nullptr, /*context=*/nullptr),
        group_(std::move(group)) {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup(int) override { return group_; }

 private:
  std::shared_ptr<BlockAllocatorGroupInterface> group_;
};

class RecordingConnector : public PdV2ConnectorInterface {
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
  Status Release(uint64_t) override { return Status(); }
  void RegisterIncomingHook(PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string&, uint64_t, PdCompleteStatus, const std::vector<int>&, const PeerHealth&,
                             const PdPrefillMetrics&) override {
    return Status();
  }

  bool GetLocalKvPoolShape(uint64_t* base, uint64_t* total, size_t* block_size, size_t* num_blocks,
                           size_t* num_layers) const override {
    if (base) *base = 0;
    if (total) *total = local_block_size * 1;
    if (block_size) *block_size = local_block_size;
    if (num_blocks) *num_blocks = 1;
    if (num_layers) *num_layers = local_num_layers;
    return true;
  }

  bool GetLocalSwaPoolShape(uint64_t* base, uint64_t* total, size_t* block_size, size_t* num_blocks) const override {
    if (base) *base = 0;
    if (total) *total = local_swa_block_size * 1;
    if (block_size) *block_size = local_swa_block_size;
    if (num_blocks) *num_blocks = 1;
    return true;
  }

  Status SubmitWriteBatchAsyncForRequest(const std::string& target_server_name,
                                         const std::vector<KvWriteEntry>& entries, uint64_t /*req_id*/,
                                         uint64_t* out_batch_id) override {
    for (const auto& e : entries) {
      writes.push_back({target_server_name, e.target_va, e.source, e.length});
    }
    if (out_batch_id) *out_batch_id = ++next_batch;
    return Status();
  }

  struct Write {
    std::string server;
    uint64_t target_va = 0;
    void* source = nullptr;
    size_t length = 0;
  };
  mutable size_t local_block_size = 144;
  mutable size_t local_num_layers = 9;
  mutable size_t local_swa_block_size = 64;
  std::vector<Write> writes;
  uint64_t next_batch = 0;
};

constexpr uint64_t kElem = 16;
constexpr uint32_t kNumLayers = 9;

DecodeStagePlacementLite MakeStage(uint32_t idx, uint32_t lo, uint32_t hi, uint64_t base_va, const char* addr) {
  DecodeStagePlacementLite st;
  st.stage_idx = idx;
  st.layer_lo = lo;
  st.layer_hi = hi;
  st.nextn_lo = 1;
  st.nextn_hi = 0;
  st.node_layer_num = hi - lo + 1;
  st.inference_addr = addr;
  st.block_size = kElem * st.node_layer_num;
  st.kv_pool_base_va = {base_va};
  return st;
}

std::shared_ptr<ExecutorInferRequest> MakeReq(uint8_t* src, uint64_t topo_elem) {
  auto dev = std::make_shared<FakeBlockAllocator>(std::vector<void*>{src});
  auto group = std::make_shared<FakeBlockGroup>(dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 7;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(group);

  DecodeTopologyLite topo;
  topo.attn_tp_decode = 1;
  topo.attn_dp_group_id = 0;
  topo.element_size = topo_elem;
  topo.kv_block_ids = {0};
  topo.stages.push_back(MakeStage(0, 0, 2, 0x1000, "d0"));
  topo.stages.push_back(MakeStage(1, 3, 5, 0x2000, "d1"));
  topo.stages.push_back(MakeStage(2, 6, 8, 0x3000, "d2"));
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}

PdV2KvDispatcher::Deps MakeDeps(RecordingConnector* conn, ExecutorRequestManager* rm) {
  PdV2KvDispatcher::Deps d;
  d.connector = conn;
  d.request_manager = rm;
  d.transfer_layer_chunk_size = 4;
  d.num_layers = kNumLayers;
  d.pf_lower_layer_idx = 0;
  d.pf_upper_layer_idx = kNumLayers - 1;
  d.prefill_tp = 1;
  d.prefill_attn_tp_per_dp = 1;
  return d;
}

// ---- SWA / compressor layer-range gate (T15) ----
// EmitStateTransfers only runs on this node's LAST local layer and only when a barrier
// is wired, so these cases need a real barrier. RecordingConnector reports no
// inflight batches, so PdV2KvBarrier::ProcessOne immediately reports the outcome
// seeded from dispatch_failed — which is exactly the signal under test.

// SWA target base of stage `idx`. Kept clear of every FA base so a leaked SWA write is
// easy to read in a failure message; the assertions themselves compare against these
// intervals explicitly rather than relying on the ordering.
constexpr uint64_t kSwaBaseVa = 0x9000;
constexpr size_t kSwaBlockSize = 64;

DecodeStagePlacementLite MakeStageWithSwa(uint32_t idx, uint32_t lo, uint32_t hi, uint64_t base_va, const char* addr) {
  DecodeStagePlacementLite st = MakeStage(idx, lo, hi, base_va, addr);
  DecodeRankStateTargetLite state;
  state.swa_kv_pool_base_va = kSwaBaseVa + static_cast<uint64_t>(idx) * 0x1000;
  state.decode_compressor_slot_id = -1;  // SWA only; compressor pools are self-gated by base_va
  st.state_targets.push_back(state);
  return st;
}

// A request whose local (Prefill-side) SWA source data is present and self-consistent.
// `stages` decides whether any decode stage covers [pf_lower, pf_upper].
std::shared_ptr<ExecutorInferRequest> MakeSwaReq(uint8_t* src, uint8_t* swa_src,
                                                 std::vector<DecodeStagePlacementLite> stages) {
  auto dev = std::make_shared<FakeBlockAllocator>(std::vector<void*>{src});
  auto group = std::make_shared<FakeBlockGroup>(dev);
  auto swa_dev = std::make_shared<FakeBlockAllocator>(std::vector<void*>{swa_src});
  auto swa_group = std::make_shared<FakeBlockGroup>(swa_dev);

  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = 8;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  req->kv_cache_blocks = {0};
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(group);
  req->swa_block_allocator_manager = std::make_shared<FakeBlockManager>(swa_group);
  req->swa_kv_cache_blocks = {0};
  req->swa_kv_cache_block_idx_offsets = {0};

  DecodeTopologyLite topo;
  topo.attn_tp_decode = 1;
  topo.attn_dp_group_id = 0;
  topo.element_size = kElem;
  topo.kv_block_ids = {0};
  topo.swa_kv_block_ids = {0};
  topo.swa_block_idx_offsets = {0};
  topo.swa_cached_block_count = 0;
  topo.stages = std::move(stages);
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}

bool WaitForBarrierOutcomes(const PdV2KvBarrier& barrier, size_t expected, int timeout_ms = 2000) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (barrier.CompletedCountForTest() + barrier.FailedCountForTest() >= expected) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

}  // namespace

TEST(PdV2KvDispatcherTopology, ChunkCrossingThreeStagesSplitsWithoutOverlap) {
  RecordingConnector conn;
  ExecutorRequestManager rm;
  std::vector<uint8_t> src(kNumLayers * kElem, 0xAB);
  auto req = MakeReq(src.data(), /*topo_elem=*/kElem);

  PdV2KvDispatcher disp(MakeDeps(&conn, &rm));
  disp.CaptureEpochReqs(/*epoch_id=*/1, {req});
  // layer 3 is a chunk-end for chunk_size=4 → local [0,3] = global [0,3]
  disp.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, /*layer_index=*/3);
  ASSERT_TRUE(disp.WaitUntilIdleForTest());

  ASSERT_EQ(conn.writes.size(), 2u);
  const uint64_t src0 = reinterpret_cast<uint64_t>(src.data());
  EXPECT_EQ(conn.writes[0].server, "d0.exec.r0");
  EXPECT_EQ(conn.writes[0].target_va, 0x1000u);
  EXPECT_EQ(reinterpret_cast<uint64_t>(conn.writes[0].source), src0 + 0);
  EXPECT_EQ(conn.writes[0].length, 3u * kElem);
  EXPECT_EQ(conn.writes[1].server, "d1.exec.r0");
  EXPECT_EQ(conn.writes[1].target_va, 0x2000u);
  EXPECT_EQ(reinterpret_cast<uint64_t>(conn.writes[1].source), src0 + 3u * kElem);
  EXPECT_EQ(conn.writes[1].length, 1u * kElem);
}

TEST(PdV2KvDispatcherTopology, ElementSizeMismatchFailsClosed) {
  RecordingConnector conn;
  ExecutorRequestManager rm;
  std::vector<uint8_t> src(kNumLayers * kElem, 0xCD);
  auto req = MakeReq(src.data(), /*topo_elem=*/32);  // != local 16

  PdV2KvDispatcher disp(MakeDeps(&conn, &rm));
  disp.CaptureEpochReqs(/*epoch_id=*/2, {req});
  disp.OnLayerComplete(/*rank=*/0, /*epoch_id=*/2, /*layer_index=*/3);
  ASSERT_TRUE(disp.WaitUntilIdleForTest());
  EXPECT_TRUE(conn.writes.empty());
}

// T15(a): this Prefill node holds SWA source data, but NO decode stage covers its
// layer range ([0,8] here vs decode stages [0,2]/[3,5]/[6,8]) — an asymmetric P/D PP
// split. SWA blocks are laid out for exactly [pf_lower, pf_upper], so there is no
// stage they can legally be written to; the gate drops all of them. The request must
// be FAILED, not shipped green: decode would otherwise read uninitialised SWA blocks
// and emit garbage with a clean log. Main KV is unaffected (global addressing).
TEST(PdV2KvDispatcherTopology, SwaWithoutLayerRangeMatchDropsStateAndFailsRequest) {
  RecordingConnector conn;
  ExecutorRequestManager rm;
  std::vector<uint8_t> src(kNumLayers * kElem, 0xAB);
  std::vector<uint8_t> swa_src(kSwaBlockSize, 0xEE);

  std::vector<DecodeStagePlacementLite> stages;
  stages.push_back(MakeStageWithSwa(0, 0, 2, 0x1000, "d0"));
  stages.push_back(MakeStageWithSwa(1, 3, 5, 0x2000, "d1"));
  stages.push_back(MakeStageWithSwa(2, 6, 8, 0x3000, "d2"));
  auto req = MakeSwaReq(src.data(), swa_src.data(), std::move(stages));

  PdV2KvBarrier::Deps bd;
  bd.connector = &conn;
  bd.ipc_func_wrapper = nullptr;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&conn, &rm);
  deps.barrier = &barrier;
  PdV2KvDispatcher disp(deps);
  disp.CaptureEpochReqs(/*epoch_id=*/3, {req});
  // Node's last local layer → is_node_last, which is where EmitStateTransfers runs.
  disp.OnLayerComplete(/*rank=*/0, /*epoch_id=*/3, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(disp.WaitUntilIdleForTest());

  // Main KV for layer 8 still went out (stage d2 covers it).
  EXPECT_FALSE(conn.writes.empty());
  // Not one byte landed in any stage's SWA pool. Checked against each stage's own
  // [swa_kv_pool_base_va, +kSwaBlockSize) window rather than "target_va < kSwaBaseVa":
  // the latter only holds while every FA target happens to sit below 0x9000, so raising
  // a FA base or block_size would silently turn this assertion into a tautology.
  for (const auto& w : conn.writes) {
    for (uint32_t idx = 0; idx < 3; ++idx) {
      const uint64_t swa_lo = kSwaBaseVa + static_cast<uint64_t>(idx) * 0x1000;
      const bool overlaps = w.target_va < swa_lo + kSwaBlockSize && swa_lo < w.target_va + w.length;
      EXPECT_FALSE(overlaps) << "SWA write leaked into stage " << idx << "'s SWA pool (target_va=" << w.target_va
                             << " length=" << w.length << ")";
    }
  }
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
}

// T15(b): control for the case above — one decode stage covers exactly this node's
// layer range, so the SWA block is written to that stage's pool and the request is
// NOT failed. Guards against the gate over-firing and failing every SWA request.
TEST(PdV2KvDispatcherTopology, SwaWithMatchingLayerRangeWritesAndSucceeds) {
  RecordingConnector conn;
  ExecutorRequestManager rm;
  std::vector<uint8_t> src(kNumLayers * kElem, 0xAB);
  std::vector<uint8_t> swa_src(kSwaBlockSize, 0xEE);

  std::vector<DecodeStagePlacementLite> stages;
  stages.push_back(MakeStageWithSwa(0, 0, kNumLayers - 1, 0x1000, "d0"));
  auto req = MakeSwaReq(src.data(), swa_src.data(), std::move(stages));

  PdV2KvBarrier::Deps bd;
  bd.connector = &conn;
  bd.ipc_func_wrapper = nullptr;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&conn, &rm);
  deps.barrier = &barrier;
  PdV2KvDispatcher disp(deps);
  disp.CaptureEpochReqs(/*epoch_id=*/4, {req});
  disp.OnLayerComplete(/*rank=*/0, /*epoch_id=*/4, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(disp.WaitUntilIdleForTest());

  // swa_kv_block_ids = {0} → target_va = swa_kv_pool_base_va + 0 * swa_block_size.
  size_t swa_writes = 0;
  for (const auto& w : conn.writes) {
    if (w.target_va == kSwaBaseVa) {
      ++swa_writes;
      EXPECT_EQ(w.length, kSwaBlockSize);
      EXPECT_EQ(w.source, static_cast<void*>(swa_src.data()));
    }
  }
  EXPECT_EQ(swa_writes, 1u);
  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 1u);
  EXPECT_EQ(barrier.FailedCountForTest(), 0u);
}

// T15(c): Decode sent SWA block ids, but no decode stage advertises a per-rank state
// target at all (state_targets empty, e.g. the PP all-gather missed it). The SWA source
// has nowhere to go; the request must be failed rather than reported kOk.
TEST(PdV2KvDispatcherTopology, SwaWithoutAnyStateTargetFailsRequest) {
  RecordingConnector conn;
  ExecutorRequestManager rm;
  std::vector<uint8_t> src(kNumLayers * kElem, 0xAB);
  std::vector<uint8_t> swa_src(kSwaBlockSize, 0xEE);

  std::vector<DecodeStagePlacementLite> stages;
  stages.push_back(MakeStage(0, 0, kNumLayers - 1, 0x1000, "d0"));  // no state_targets
  auto req = MakeSwaReq(src.data(), swa_src.data(), std::move(stages));

  PdV2KvBarrier::Deps bd;
  bd.connector = &conn;
  bd.ipc_func_wrapper = nullptr;
  bd.poll_interval = std::chrono::microseconds(50);
  bd.per_req_timeout = std::chrono::milliseconds(2000);
  PdV2KvBarrier barrier(bd);

  auto deps = MakeDeps(&conn, &rm);
  deps.barrier = &barrier;
  PdV2KvDispatcher disp(deps);
  disp.CaptureEpochReqs(/*epoch_id=*/5, {req});
  disp.OnLayerComplete(/*rank=*/0, /*epoch_id=*/5, /*layer_index=*/kNumLayers - 1);
  ASSERT_TRUE(disp.WaitUntilIdleForTest());

  ASSERT_TRUE(WaitForBarrierOutcomes(barrier, 1));
  EXPECT_EQ(barrier.CompletedCountForTest(), 0u);
  EXPECT_EQ(barrier.FailedCountForTest(), 1u);
}

}  // namespace pd_v2
}  // namespace ksana_llm
