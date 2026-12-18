/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// Phase B: end-to-end Decode→Prefill KV pipeline over the fake in-process
// mooncake tent, driving the REAL topology production chain on both sides and
// asserting the result at BYTE level in the Decode node's KV pool.
//
// Everything between the Decode node's boot-time KV-pool query and the bytes
// landing in its pool is production code:
//
//   ipc PdV2GetKvPoolBaseVa (fake executor)                 [fake: the pool]
//     → MooncakeEngineConnector::GetKvBufferVa / GetLocalKvPoolShape
//     → DecodeTopologySyncInput                    (built exactly as
//       inference_engine.cpp SyncPdV2DecodeTopology builds it)
//     → SynchronizeDecodeTopology  (world_size==1 → single local stage)
//     → SetCachedDecodeTopology
//     → BuildPrefillRequest        (merge cached topology + per-request hook
//                                   fields, resolve per-rank KV base VAs)
//     → msgpack Serialize/DeserializePrefillRequest   (the real wire hop)
//     → DecodeTopology::ToLite + kv_block_ids graft   (as the Prefill endpoint
//                                                      does on receipt)
//     → ExecutorInferRequest::pd_v2_decode_topology
//     → PdV2KvDispatcher::OnLayerComplete
//     → MooncakeExecutorConnector::SubmitWriteBatchAsyncForRequest
//     → fake TransferEngine::submitTransfer (real in-process memcpy)
//     → bytes in the Decode KV pool
//
// Why this exists: the addressing formula itself is covered byte-exactly by
// pd_v2_kv_dispatcher_pp_layout_test, but that test HAND-BUILDS the
// DecodeTopologyLite it feeds the dispatcher. The wiring above — which values
// actually reach the dispatcher in production — was untested, and it is where
// the per-block stride (DecodeStagePlacementLite::block_size) went missing:
// MooncakeEngineConnector did not override GetLocalKvPoolShape, so the Decode
// chief advertised stride 0 and every block of every request was written onto
// block 0. No crash, no transport error, just wrong generated tokens.
//
// What it locks in:
//   * The topology the Decode node ships is ADDRESSABLE: non-zero per-rank
//     base VA, non-zero per-block stride, stride == node_layer_num *
//     element_size, and it survives the msgpack round trip.
//   * Every (block, layer) cell of the Decode pool holds exactly the payload
//     its global layer produced (not just "something was written").
//   * Prefix-cache blocks are skipped, not overwritten.
//   * A Decode node that cannot report its pool shape is dropped by the
//     dispatcher (fail closed) instead of corrupting block 0.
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
#include "executor/executor_request_manager.h"
#include "ipc/ipc_func_wrapper.h"  // fake
#include "pd_v2/decode/pd_v2_decode_topology_sync.h"
#include "pd_v2/mooncake/mooncake_engine_connector.h"
#include "pd_v2/mooncake/mooncake_executor_connector.h"
#include "pd_v2/prefill/pd_v2_kv_dispatcher.h"
#include "pd_v2/public/pd_v2_config.h"
#include "pd_v2/public/pd_v2_types.h"
#include "pd_v2/wire/prefill_request_wire.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_stage.h"
#include "transfer_engine.h"  // fake: Reset()

namespace ksana_llm {
namespace pd_v2 {
namespace {

using mooncake_backend::MooncakeEngineConnector;
using mooncake_backend::MooncakeExecutorConnector;

// ---- Model / pool layout shared by both nodes -------------------------------
//
// One node owns all layers (the single-node, non-PP shape — the configuration
// the stride regression was found in). Deliberately small so a mismatch is
// readable in a hex dump.
constexpr size_t kNumLayers = 4;
constexpr size_t kElem = 8;                        // per-(block, layer) bytes
constexpr size_t kBlockSize = kNumLayers * kElem;  // 32
constexpr size_t kNumBlocks = 4;
constexpr uint8_t kCanary = 0xEE;

// Decode-side block ids, deliberately NOT identity: a stride bug that happens
// to be masked by ordered ids stays visible here.
const std::vector<int> kDecodeBlockIds = {3, 1, 2, 0};

constexpr const char* kDecodeAddr = "dec:1";
constexpr const char* kPrefillAddr = "pre:1";

// Payload byte for logical block slot `i`, global layer `l`, byte `j`. Distinct
// per cell so a wrong offset can never coincide with the right value.
uint8_t Tag(size_t i, size_t l, size_t j) { return static_cast<uint8_t>((i * 37 + l * 11 + j * 3) % 251); }

// ---- Fake block allocator stack: hands the dispatcher host pointers ---------

class FakeBlockAllocator : public BlockAllocatorInterface {
 public:
  explicit FakeBlockAllocator(std::vector<void*> ptrs) : ptrs_(std::move(ptrs)) {}

  Status GetBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    return Fill(blocks, addrs);
  }
  Status AppendBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    return Fill(blocks, addrs);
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
  Status Fill(const std::vector<int>& blocks, std::vector<void*>& addrs) {
    addrs.assign(blocks.size(), nullptr);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const int b = blocks[i];
      if (b >= 0 && static_cast<size_t>(b) < ptrs_.size()) addrs[i] = ptrs_[b];
    }
    return Status();
  }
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

// ---- Configs ---------------------------------------------------------------

PdV2ConnectorConfig EngineConfig(NodeRole role, const std::string& inference_addr) {
  PdV2ConnectorConfig c;
  c.deployment_role = DeploymentRole::kEngine;
  c.backend_type = "mooncake";
  c.cluster_name = "dev_cluster";
  c.node_role = role;
  c.inference_addr = inference_addr;
  c.metadata_addr = "P2PHANDSHAKE";  // not redis:// -> no epoch poll thread
  c.engine.attn_tp_decode = 1;
  return c;
}

PdV2ConnectorConfig ExecConfig(const std::string& inference_addr, int rank, uint64_t rpc_port) {
  PdV2ConnectorConfig c;
  c.deployment_role = DeploymentRole::kExecutor;
  c.backend_type = "mooncake";
  c.cluster_name = "dev_cluster";
  c.inference_addr = inference_addr;
  c.metadata_addr = "P2PHANDSHAKE";
  c.executor.executor_rank = rank;
  c.executor.rpc_port = rpc_port;
  return c;
}

// ---- The Decode node -------------------------------------------------------
//
// Owns the real byte pool its executor would have registered, the fake IPC that
// answers the engine connector's pool query, and the engine connector itself.
// `shape_visible` == false simulates an executor whose RegisterKvPool has not
// landed (or an engine connector that cannot read the shape) — the exact
// condition that produced stride 0.
struct DecodeNode {
  std::vector<uint8_t> pool;
  IpcFuncWrapper ipc;
  MooncakeEngineConnector conn;
  DecodeTopologyLite cached;

  explicit DecodeNode(bool shape_visible = true) : pool(kNumBlocks * kBlockSize, kCanary) {
    ipc.kv_query_fn_ = [this, shape_visible](uint32_t pool_type, uint64_t* base, uint64_t* total, uint64_t* bs,
                                             uint64_t* nb, uint64_t* nl, std::vector<uint64_t>*) -> bool {
      if (pool_type != 0) return false;  // no SWA / compressor pools on this node
      if (base) *base = reinterpret_cast<uint64_t>(pool.data());
      if (total) *total = pool.size();
      if (bs) *bs = shape_visible ? kBlockSize : 0;
      if (nb) *nb = shape_visible ? kNumBlocks : 0;
      if (nl) *nl = shape_visible ? kNumLayers : 0;
      return true;
    };
  }

  uint64_t base_va() const { return reinterpret_cast<uint64_t>(pool.data()); }
};

// Reproduce InferenceEngine::SyncPdV2DecodeTopology's construction of the sync
// input. Kept field-for-field parallel to that function on purpose: this is the
// seam under test, so any drift there should show up as a diff here.
DecodeTopologySyncInput BuildSyncInputLikeEngine(DecodeNode* node, uint32_t attn_tp_decode, uint32_t world_size,
                                                 uint32_t node_rank, int16_t layer_lo, int16_t layer_hi,
                                                 int16_t nextn_lo, int16_t nextn_hi, size_t model_num_layer) {
  DecodeTopologySyncInput sync_in;
  sync_in.attn_tp_decode = attn_tp_decode == 0 ? 1 : attn_tp_decode;
  sync_in.world_size = world_size;
  sync_in.node_rank = node_rank;
  sync_in.local.stage_idx = node_rank;
  sync_in.local.inference_addr = kDecodeAddr;
  if (layer_lo >= 0 && layer_hi >= layer_lo) {
    sync_in.local.layer_lo = static_cast<uint32_t>(layer_lo);
    sync_in.local.layer_hi = static_cast<uint32_t>(layer_hi);
  } else if (model_num_layer > 0) {
    sync_in.local.layer_hi = static_cast<uint32_t>(model_num_layer - 1);
  }
  if (nextn_lo >= 0 && nextn_hi >= nextn_lo) {
    sync_in.local.nextn_lo = static_cast<uint32_t>(nextn_lo);
    sync_in.local.nextn_hi = static_cast<uint32_t>(nextn_hi);
  }
  sync_in.local.node_layer_num = ComputeNodeLayerNum(layer_lo, layer_hi, nextn_lo, nextn_hi);

  sync_in.local.kv_pool_base_va.resize(sync_in.attn_tp_decode);
  for (uint32_t r = 0; r < sync_in.attn_tp_decode; ++r) {
    uint64_t base_va = 0, total = 0;
    if (node->conn.GetKvBufferVa(static_cast<int>(r), &base_va, &total).OK()) {
      sync_in.local.kv_pool_base_va[r] = base_va;
    }
  }
  uint64_t shape_base = 0, shape_total = 0;
  size_t block_size = 0, num_blocks = 0, num_layers = 0;
  if (node->conn.GetLocalKvPoolShape(&shape_base, &shape_total, &block_size, &num_blocks, &num_layers) &&
      num_layers > 0 && block_size > 0) {
    sync_in.local.block_size = block_size;
    if (sync_in.local.node_layer_num == 0) {
      sync_in.local.node_layer_num = static_cast<uint32_t>(num_layers);
    }
    sync_in.element_size = block_size / num_layers;
  }
  sync_in.local.state_targets.resize(sync_in.attn_tp_decode);
  return sync_in;
}

// Boot the Decode node: query pool → sync topology → cache it on the connector.
// Mirrors the tail of SyncPdV2DecodeTopology (world_size==1 passes a null
// coordinator, which is what a standalone Decode engine does).
Status BootDecodeTopology(DecodeNode* node, int16_t layer_lo = -1, int16_t layer_hi = -1, int16_t nextn_lo = -1,
                          int16_t nextn_hi = -1) {
  Status s = node->conn.Initialize(EngineConfig(NodeRole::kDecode, kDecodeAddr));
  if (!s.OK()) return s;
  node->conn.SetIpcFuncWrapper(&node->ipc);
  DecodeTopologySyncInput sync_in =
      BuildSyncInputLikeEngine(node, /*attn_tp_decode=*/1, /*world_size=*/1,
                               /*node_rank=*/0, layer_lo, layer_hi, nextn_lo, nextn_hi, kNumLayers);
  s = SynchronizeDecodeTopology(sync_in, /*coordinator=*/nullptr, &node->cached);
  if (!s.OK()) return s;
  node->conn.SetCachedDecodeTopology(node->cached);
  return Status();
}

// The per-request partial topology PdV2DecodeHook builds: logical fields only,
// no stage placement (the connector merges the cached topology underneath).
DecodeTopologyLite HookTopology(uint32_t cached_block_count, uint32_t block_token_num) {
  DecodeTopologyLite topo;
  topo.attn_dp_group_id = 0;
  topo.cached_block_count = cached_block_count;
  topo.decode_prefix_cache_offset = cached_block_count * block_token_num;
  return topo;
}

// The Prefill endpoint's receive side: decode the wire frame's topology back to
// lite form and graft on the block ids that rode the stage payload.
DecodeTopologyLite ReceiveOnPrefill(const PrefillRequest& wire, const std::vector<int>& kv_block_ids) {
  DecodeTopologyLite lite = wire.decode_topology.ToLite();
  lite.kv_block_ids = kv_block_ids;
  return lite;
}

// Ship the wire frame through msgpack, as the real notify hop does.
Status RoundTrip(const PrefillRequest& in, PrefillRequest* out) {
  std::vector<uint8_t> bytes;
  SerializePrefillRequest(in, &bytes);
  if (DeserializePrefillRequest(bytes.data(), bytes.size(), out) == 0) {
    return Status(RET_RUNTIME_FAILED, "PrefillRequest msgpack round trip failed");
  }
  return Status();
}

PdV2KvDispatcher::Deps MakeDeps(PdV2ConnectorInterface* conn, ExecutorRequestManager* rm) {
  PdV2KvDispatcher::Deps d;
  d.connector = conn;
  d.request_manager = rm;
  d.transfer_layer_chunk_size = 0;  // single transfer at the final layer
  d.num_layers = kNumLayers;
  d.pf_lower_layer_idx = 0;
  d.pf_upper_layer_idx = kNumLayers - 1;
  d.prefill_tp = 1;
  d.prefill_attn_tp_per_dp = 1;
  d.use_mla = false;
  d.barrier = nullptr;
  return d;
}

// ---- The Prefill node ------------------------------------------------------
//
// Owns the source KV bytes (one Tag-filled block per logical slot), the
// executor connector that performs the write, and the dispatcher.
struct PrefillNode {
  std::vector<uint8_t> src;       // kNumBlocks * kBlockSize, Tag-filled
  std::vector<uint8_t> own_pool;  // this node's own registered KV pool
  MooncakeExecutorConnector conn;

  PrefillNode() : src(kNumBlocks * kBlockSize, 0), own_pool(kNumBlocks * kBlockSize, 0) {
    for (size_t i = 0; i < kNumBlocks; ++i) {
      for (size_t l = 0; l < kNumLayers; ++l) {
        for (size_t j = 0; j < kElem; ++j) {
          src[i * kBlockSize + l * kElem + j] = Tag(i, l, j);
        }
      }
    }
  }

  std::vector<void*> src_ptrs() {
    std::vector<void*> p;
    for (size_t i = 0; i < kNumBlocks; ++i) p.push_back(src.data() + i * kBlockSize);
    return p;
  }
};

std::shared_ptr<ExecutorInferRequest> BuildReq(int64_t req_id, const std::vector<void*>& src_ptrs,
                                               DecodeTopologyLite topo) {
  auto dev = std::make_shared<FakeBlockAllocator>(src_ptrs);
  auto group = std::make_shared<FakeBlockGroup>(dev);
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = req_id;
  req->infer_stage = InferStage::kContext;
  req->step = 0;
  req->is_last_prefill_step = true;
  req->attn_dp_group_id = 0;
  // Prefill-local block ids are identity here; the Decode-side ids differ
  // (kDecodeBlockIds), so source and target indexing cannot be confused.
  req->kv_cache_blocks.clear();
  for (size_t i = 0; i < kNumBlocks; ++i) req->kv_cache_blocks.push_back(static_cast<int>(i));
  req->block_allocator_manager = std::make_shared<FakeBlockManager>(group);
  req->pd_v2_decode_topology = std::move(topo);
  return req;
}

// Byte oracle over the Decode pool. `cached` logical slots must be untouched
// (still canary); the rest must hold exactly Tag(i, l, j) at
// decode_pool[kDecodeBlockIds[i] * kBlockSize + l * kElem + j].
// Returns "" on success, otherwise a human-readable first mismatch.
std::string VerifyDecodePool(const std::vector<uint8_t>& pool, const std::vector<int>& block_ids, size_t cached) {
  for (size_t i = 0; i < block_ids.size(); ++i) {
    const size_t blk = static_cast<size_t>(block_ids[i]);
    for (size_t l = 0; l < kNumLayers; ++l) {
      for (size_t j = 0; j < kElem; ++j) {
        const size_t off = blk * kBlockSize + l * kElem + j;
        const uint8_t got = pool[off];
        const uint8_t want = i < cached ? kCanary : Tag(i, l, j);
        if (got != want) {
          char buf[256];
          snprintf(buf, sizeof(buf),
                   "slot i=%zu (decode block %zu) layer %zu byte %zu: pool[%zu]=0x%02X want 0x%02X (%s)", i, blk, l, j,
                   off, got, want, i < cached ? "prefix-cached, must stay untouched" : "payload");
          return buf;
        }
      }
    }
  }
  // Blocks the topology never mentioned must stay canary.
  for (size_t blk = 0; blk < kNumBlocks; ++blk) {
    bool mentioned = false;
    for (int b : block_ids) {
      if (static_cast<size_t>(b) == blk) mentioned = true;
    }
    if (mentioned) continue;
    for (size_t o = 0; o < kBlockSize; ++o) {
      if (pool[blk * kBlockSize + o] != kCanary) {
        char buf[160];
        snprintf(buf, sizeof(buf), "unreferenced decode block %zu byte %zu was written (0x%02X)", blk, o,
                 pool[blk * kBlockSize + o]);
        return buf;
      }
    }
  }
  return "";
}

}  // namespace

class PdKvPipelineFakeTest : public ::testing::Test {
 protected:
  void SetUp() override { mooncake::TransferEngine::Reset(); }
  void TearDown() override { mooncake::TransferEngine::Reset(); }
};

// ---------------------------------------------------------------------------
// The topology a Decode node ships must be ADDRESSABLE.
//
// This is the direct regression lock for the missing per-block stride: with
// MooncakeEngineConnector::GetLocalKvPoolShape unimplemented, block_size came
// out 0 here and every later assertion in this file still "passed" structurally
// while the bytes went to block 0.
// ---------------------------------------------------------------------------
TEST_F(PdKvPipelineFakeTest, ShippedTopologyIsAddressable) {
  DecodeNode d;
  ASSERT_TRUE(BootDecodeTopology(&d).OK());

  // The engine connector must be able to report its executor's pool shape.
  uint64_t base = 0, total = 0;
  size_t bs = 0, nb = 0, nl = 0;
  ASSERT_TRUE(d.conn.GetLocalKvPoolShape(&base, &total, &bs, &nb, &nl))
      << "engine connector cannot read its executor's KV pool shape; Decode would advertise stride 0";
  EXPECT_EQ(bs, kBlockSize);
  EXPECT_EQ(nb, kNumBlocks);
  EXPECT_EQ(nl, kNumLayers);

  ASSERT_EQ(d.cached.stages.size(), 1u);
  EXPECT_EQ(d.cached.element_size, kElem);
  EXPECT_EQ(d.cached.stages[0].block_size, kBlockSize);

  PrefillRequest built;
  ASSERT_TRUE(d.conn
                  .BuildPrefillRequestForTest(/*req_id=*/1, SamplingConfigWire{},
                                              HookTopology(/*cached_block_count=*/0, /*block_token_num=*/4), &built)
                  .OK());
  PrefillRequest wire;
  ASSERT_TRUE(RoundTrip(built, &wire).OK());
  DecodeTopologyLite p_topo = ReceiveOnPrefill(wire, kDecodeBlockIds);

  ASSERT_EQ(p_topo.stages.size(), 1u);
  const auto& st = p_topo.stages[0];
  EXPECT_EQ(st.inference_addr, kDecodeAddr);
  ASSERT_EQ(st.kv_pool_base_va.size(), 1u);
  EXPECT_NE(st.kv_pool_base_va[0], 0u) << "Prefill would RDMA this request's KV to remote VA 0";
  EXPECT_NE(st.block_size, 0u) << "zero per-block stride stacks every block onto block 0";
  EXPECT_EQ(st.block_size, kBlockSize);
  EXPECT_NE(p_topo.element_size, 0u);
  // The stride/layer/element relation the dispatcher's offset formula assumes.
  EXPECT_EQ(st.block_size, st.node_layer_num * p_topo.element_size);
  EXPECT_EQ(st.node_layer_num, kNumLayers);
  EXPECT_EQ(st.layer_lo, 0u);
  EXPECT_EQ(st.layer_hi, kNumLayers - 1);

  ASSERT_TRUE(d.conn.Shutdown().OK());
}

// ---------------------------------------------------------------------------
// Full pipeline, no prefix cache: every (block, layer) cell of the Decode pool
// holds exactly the payload its global layer produced.
// ---------------------------------------------------------------------------
TEST_F(PdKvPipelineFakeTest, EveryLayerCellLandsAtItsOwnOffset) {
  DecodeNode d;
  ASSERT_TRUE(BootDecodeTopology(&d).OK());

  PrefillRequest built;
  ASSERT_TRUE(d.conn.BuildPrefillRequestForTest(/*req_id=*/7, SamplingConfigWire{}, HookTopology(0, 4), &built).OK());
  PrefillRequest wire;
  ASSERT_TRUE(RoundTrip(built, &wire).OK());
  DecodeTopologyLite p_topo = ReceiveOnPrefill(wire, kDecodeBlockIds);

  // Decode node's executor registers the same pool with the transport so the
  // fake tent can resolve "dec:1.exec.r0" and memcpy into it.
  MooncakeExecutorConnector decode_exec;
  ASSERT_TRUE(decode_exec.Initialize(ExecConfig(kDecodeAddr, 0, 24100)).OK());
  ASSERT_TRUE(decode_exec.RegisterKvPool(d.pool.data(), d.pool.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  PrefillNode p;
  ASSERT_TRUE(p.conn.Initialize(ExecConfig(kPrefillAddr, 0, 24101)).OK());
  ASSERT_TRUE(p.conn.RegisterKvPool(p.own_pool.data(), p.own_pool.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ExecutorRequestManager rm;
  auto req = BuildReq(/*req_id=*/7, p.src_ptrs(), p_topo);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&p.conn, &rm));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  for (size_t l = 0; l < kNumLayers; ++l) {
    dispatcher.OnLayerComplete(/*rank=*/0, /*epoch_id=*/1, static_cast<int>(l));
  }
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  EXPECT_EQ(VerifyDecodePool(d.pool, kDecodeBlockIds, /*cached=*/0), "");

  ASSERT_TRUE(p.conn.Shutdown().OK());
  ASSERT_TRUE(decode_exec.Shutdown().OK());
  ASSERT_TRUE(d.conn.Shutdown().OK());
}

// ---------------------------------------------------------------------------
// Prefix cache: the first `cached_block_count` logical slots are physically
// shared with other in-flight requests on the Decode node. They must not be
// touched; the remaining slots must still land at their own offsets.
// ---------------------------------------------------------------------------
TEST_F(PdKvPipelineFakeTest, PrefixCachedBlocksAreSkipped) {
  constexpr uint32_t kBlockTokenNum = 4;
  constexpr uint32_t kCachedBlocks = 2;

  DecodeNode d;
  ASSERT_TRUE(BootDecodeTopology(&d).OK());

  PrefillRequest built;
  ASSERT_TRUE(d.conn
                  .BuildPrefillRequestForTest(/*req_id=*/11, SamplingConfigWire{},
                                              HookTopology(kCachedBlocks, kBlockTokenNum), &built)
                  .OK());
  PrefillRequest wire;
  ASSERT_TRUE(RoundTrip(built, &wire).OK());
  DecodeTopologyLite p_topo = ReceiveOnPrefill(wire, kDecodeBlockIds);
  // The hook's per-request prefix fields must survive the merge + the wire.
  EXPECT_EQ(p_topo.cached_block_count, kCachedBlocks);
  EXPECT_EQ(p_topo.decode_prefix_cache_offset, kCachedBlocks * kBlockTokenNum);

  MooncakeExecutorConnector decode_exec;
  ASSERT_TRUE(decode_exec.Initialize(ExecConfig(kDecodeAddr, 0, 24102)).OK());
  ASSERT_TRUE(decode_exec.RegisterKvPool(d.pool.data(), d.pool.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  PrefillNode p;
  ASSERT_TRUE(p.conn.Initialize(ExecConfig(kPrefillAddr, 0, 24103)).OK());
  ASSERT_TRUE(p.conn.RegisterKvPool(p.own_pool.data(), p.own_pool.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ExecutorRequestManager rm;
  auto req = BuildReq(/*req_id=*/11, p.src_ptrs(), p_topo);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&p.conn, &rm));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  for (size_t l = 0; l < kNumLayers; ++l) {
    dispatcher.OnLayerComplete(0, 1, static_cast<int>(l));
  }
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  EXPECT_EQ(VerifyDecodePool(d.pool, kDecodeBlockIds, kCachedBlocks), "");

  ASSERT_TRUE(p.conn.Shutdown().OK());
  ASSERT_TRUE(decode_exec.Shutdown().OK());
  ASSERT_TRUE(d.conn.Shutdown().OK());
}

// ---------------------------------------------------------------------------
// Fail closed: a Decode node that cannot report its pool shape advertises a
// zero per-block stride. The dispatcher must DROP that stage rather than write
// every block onto block 0. This is the shape of the original bug — the test
// asserts the damage is contained, not that the transfer succeeds.
// ---------------------------------------------------------------------------
TEST_F(PdKvPipelineFakeTest, UnaddressableStageIsDroppedNotStackedOnBlockZero) {
  DecodeNode d(/*shape_visible=*/false);
  ASSERT_TRUE(BootDecodeTopology(&d).OK());
  ASSERT_EQ(d.cached.stages.size(), 1u);
  ASSERT_EQ(d.cached.stages[0].block_size, 0u) << "precondition: this case models a stride-less stage";

  PrefillRequest built;
  ASSERT_TRUE(d.conn.BuildPrefillRequestForTest(/*req_id=*/13, SamplingConfigWire{}, HookTopology(0, 4), &built).OK());
  PrefillRequest wire;
  ASSERT_TRUE(RoundTrip(built, &wire).OK());
  DecodeTopologyLite p_topo = ReceiveOnPrefill(wire, kDecodeBlockIds);

  MooncakeExecutorConnector decode_exec;
  ASSERT_TRUE(decode_exec.Initialize(ExecConfig(kDecodeAddr, 0, 24104)).OK());
  ASSERT_TRUE(decode_exec.RegisterKvPool(d.pool.data(), d.pool.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  PrefillNode p;
  ASSERT_TRUE(p.conn.Initialize(ExecConfig(kPrefillAddr, 0, 24105)).OK());
  ASSERT_TRUE(p.conn.RegisterKvPool(p.own_pool.data(), p.own_pool.size(), kBlockSize, kNumBlocks, kNumLayers).OK());

  ExecutorRequestManager rm;
  auto req = BuildReq(/*req_id=*/13, p.src_ptrs(), p_topo);
  rm.AddInferRequest(req->req_id, req);

  PdV2KvDispatcher dispatcher(MakeDeps(&p.conn, &rm));
  dispatcher.CaptureEpochReqs(/*epoch_id=*/1, {req});
  for (size_t l = 0; l < kNumLayers; ++l) {
    dispatcher.OnLayerComplete(0, 1, static_cast<int>(l));
  }
  ASSERT_TRUE(dispatcher.WaitUntilIdleForTest());

  // Nothing written anywhere: the whole pool is still canary, and no in-flight
  // batch was tracked (the request fails at the KV-done barrier instead).
  const std::vector<uint8_t> untouched(d.pool.size(), kCanary);
  EXPECT_EQ(std::memcmp(d.pool.data(), untouched.data(), d.pool.size()), 0)
      << "a stride-less stage wrote into the Decode KV pool";
  EXPECT_TRUE(p.conn.GetInflightBatchIds(13).empty());

  ASSERT_TRUE(p.conn.Shutdown().OK());
  ASSERT_TRUE(decode_exec.Shutdown().OK());
  ASSERT_TRUE(d.conn.Shutdown().OK());
}

// ---------------------------------------------------------------------------
// PP shape through the same wiring: a node that owns only layers [2,3] must
// advertise node_layer_num=2 and a stride matching ITS pool, and only its own
// layers' cells may be written. Locks in that the non-PP fix did not hardcode
// the whole-model case.
// ---------------------------------------------------------------------------
TEST_F(PdKvPipelineFakeTest, PartialLayerRangeStageAdvertisesItsOwnStride) {
  constexpr size_t kStageLayers = 2;  // layers 2..3
  DecodeNode d;
  // This node's pool holds only its own 2 layers per block.
  d.pool.assign(kNumBlocks * kStageLayers * kElem, kCanary);
  d.ipc.kv_query_fn_ = [&d](uint32_t pool_type, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb,
                            uint64_t* nl, std::vector<uint64_t>*) -> bool {
    if (pool_type != 0) return false;
    if (base) *base = reinterpret_cast<uint64_t>(d.pool.data());
    if (total) *total = d.pool.size();
    if (bs) *bs = kStageLayers * kElem;
    if (nb) *nb = kNumBlocks;
    if (nl) *nl = kStageLayers;
    return true;
  };
  ASSERT_TRUE(BootDecodeTopology(&d, /*layer_lo=*/2, /*layer_hi=*/3).OK());

  PrefillRequest built;
  ASSERT_TRUE(d.conn.BuildPrefillRequestForTest(/*req_id=*/17, SamplingConfigWire{}, HookTopology(0, 4), &built).OK());
  PrefillRequest wire;
  ASSERT_TRUE(RoundTrip(built, &wire).OK());
  DecodeTopologyLite p_topo = ReceiveOnPrefill(wire, kDecodeBlockIds);

  ASSERT_EQ(p_topo.stages.size(), 1u);
  EXPECT_EQ(p_topo.stages[0].layer_lo, 2u);
  EXPECT_EQ(p_topo.stages[0].layer_hi, 3u);
  EXPECT_EQ(p_topo.stages[0].node_layer_num, kStageLayers);
  EXPECT_EQ(p_topo.stages[0].block_size, kStageLayers * kElem);
  EXPECT_EQ(p_topo.element_size, kElem);

  ASSERT_TRUE(d.conn.Shutdown().OK());
}

}  // namespace pd_v2
}  // namespace ksana_llm
