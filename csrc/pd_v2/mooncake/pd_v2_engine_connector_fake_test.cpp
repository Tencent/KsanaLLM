/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ipc/ipc_func_wrapper.h"  // fake
#include "pd_v2/mooncake/engine_tent_wrapper.h"
#include "pd_v2/mooncake/mooncake_engine_connector.h"
#include "pd_v2/mooncake/mooncake_engine_connector_internal.h"  // kChPrefillSnapshot
#include "pd_v2/public/pd_v2_config.h"
#include "pd_v2/public/pd_v2_types.h"
#include "pd_v2/wire/prefill_request_wire.h"  // PrefillSnapshot + serialize
#include "transfer_engine.h"  // fake: Reset()

namespace ksana_llm {
namespace pd_v2 {
namespace mooncake_backend {

namespace {

PdV2ConnectorConfig EngineConfig(NodeRole role, const std::string& inference_addr, const std::string& metadata_addr) {
  PdV2ConnectorConfig c;
  c.deployment_role = DeploymentRole::kEngine;
  c.backend_type = "mooncake";
  c.cluster_name = "dev_cluster";
  c.node_role = role;
  c.inference_addr = inference_addr;
  c.metadata_addr = metadata_addr;
  return c;
}

}  // namespace

class EngineConnectorFakeTest : public ::testing::Test {
 protected:
  void SetUp() override { mooncake::TransferEngine::Reset(); }
  void TearDown() override { mooncake::TransferEngine::Reset(); }
};

TEST_F(EngineConnectorFakeTest, InitializeRejectsExecutorRole) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "node:1", "P2PHANDSHAKE");
  c.deployment_role = DeploymentRole::kExecutor;
  EXPECT_FALSE(conn.Initialize(c).OK());
}

TEST_F(EngineConnectorFakeTest, DecodeRoleInitializeAndShutdown) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  // RegisterKvPool is executor-only on the engine connector.
  EXPECT_FALSE(conn.RegisterKvPool(nullptr, 0, 0, 0, 0).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, PrefillRoleInitializeAndShutdown) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kPrefill, "pre:1", "P2PHANDSHAKE")).OK());
  // Prefill side: registering an incoming hook + snapshot provider must not crash.
  conn.RegisterIncomingHook([](const IncomingPrefillRequest&, void*) {}, nullptr);
  conn.SetSnapshotProvider([]() { return PeerHealth{}; });
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, GetKvBufferVaThroughIpcAndCaches) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());

  IpcFuncWrapper ipc;
  std::atomic<int> query_calls{0};
  ipc.kv_query_fn_ = [&](uint32_t, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb, uint64_t* nl,
                         std::vector<uint64_t>*) -> bool {
    query_calls.fetch_add(1);
    if (base) *base = 0xCAFE0000;
    if (total) *total = 4096;
    if (bs) *bs = 256;
    if (nb) *nb = 16;
    if (nl) *nl = 4;
    return true;
  };
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, total = 0;
  ASSERT_TRUE(conn.GetKvBufferVa(/*rank=*/0, &base, &total).OK());
  EXPECT_EQ(base, 0xCAFE0000u);
  EXPECT_EQ(total, 4096u);
  EXPECT_EQ(query_calls.load(), 1);

  // Second call for the same rank is served from cache (no extra RPC).
  uint64_t base2 = 0, total2 = 0;
  ASSERT_TRUE(conn.GetKvBufferVa(0, &base2, &total2).OK());
  EXPECT_EQ(base2, 0xCAFE0000u);
  EXPECT_EQ(query_calls.load(), 1);  // still cached

  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, GetKvBufferVaFailsWhenKvNotReady) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  ipc.kv_query_fn_ = [](uint32_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*,
                        std::vector<uint64_t>*) -> bool { return false; };
  conn.SetIpcFuncWrapper(&ipc);
  uint64_t base = 0, total = 0;
  EXPECT_FALSE(conn.GetKvBufferVa(0, &base, &total).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, NoPeerCanAcceptAndRouteRequest) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  // No PrefillSnapshot ever arrived -> PeerSelector has no peer.
  EXPECT_FALSE(conn.CanAccept(/*req_id=*/1, /*input_token_count=*/128));
  // Default (non-LinUCB) RouteRequest forwards to CanAccept -> nullopt.
  LocalArmContext ctx;
  ctx.remaining_prefill_tokens = 128;
  EXPECT_FALSE(conn.RouteRequest(1, ctx).has_value());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, HasHealthyPrefillPeerFalseForPrefillRole) {
  // Prefill-role connectors never build a PeerSelector, so the Decode-only
  // /health gate must report no healthy Prefill peer.
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kPrefill, "pre:1", "P2PHANDSHAKE")).OK());
  EXPECT_FALSE(conn.HasHealthyPrefillPeer());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, HasHealthyPrefillPeerFalseWithNoSnapshot) {
  // Decode role owns a PeerSelector, but until a PrefillSnapshot arrives no
  // peer is healthy -> the gate stays closed.
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  EXPECT_FALSE(conn.HasHealthyPrefillPeer());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, MiscDecodeAccessors) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  // Release of an unknown req is idempotent.
  EXPECT_TRUE(conn.Release(999).OK());
  // No latency sample yet for any peer.
  EXPECT_FALSE(conn.GetPeerLatencyUs("ghost").has_value());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, SendPrefillCompleteUnknownRoute) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kPrefill, "pre:1", "P2PHANDSHAKE")).OK());
  PeerHealth h;
  PdPrefillMetrics m;
  // No incoming route recorded for this addr/req — connector handles it
  // gracefully (best-effort send to an unknown peer).
  conn.SendPrefillComplete("unknown_decode:1", /*req_id=*/7, PdCompleteStatus::kOk, {1, 2, 3}, h, m);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// ---- DeepSeek-V4 SWA / c128 / c4 / c4-indexer VA queries + slot ops --------

namespace {
// Binds a kv_query_fn_ that answers every pool_type with the same values.
void BindPoolQuery(IpcFuncWrapper& ipc, uint64_t base_va, uint64_t total, uint64_t block_size, uint64_t num_blocks) {
  ipc.kv_query_fn_ = [=](uint32_t, uint64_t* base, uint64_t* total_out, uint64_t* bs, uint64_t* nb, uint64_t* nl,
                         std::vector<uint64_t>*) -> bool {
    if (base) *base = base_va;
    if (total_out) *total_out = total;
    if (bs) *bs = block_size;
    if (nb) *nb = num_blocks;
    if (nl) *nl = 0;
    return true;
  };
}
}  // namespace

TEST_F(EngineConnectorFakeTest, GetSwaBufferVaThroughIpcAndCaches) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());

  IpcFuncWrapper ipc;
  std::atomic<int> query_calls{0};
  ipc.kv_query_fn_ = [&](uint32_t, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb, uint64_t* nl,
                         std::vector<uint64_t>*) -> bool {
    query_calls.fetch_add(1);
    if (base) *base = 0xBEEF0000;
    if (total) *total = 8192;
    if (bs) *bs = 512;
    if (nb) *nb = 16;
    if (nl) *nl = 0;
    return true;
  };
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, total = 0;
  ASSERT_TRUE(conn.GetSwaBufferVa(/*rank=*/0, &base, &total).OK());
  EXPECT_EQ(base, 0xBEEF0000u);
  EXPECT_EQ(total, 8192u);
  EXPECT_EQ(query_calls.load(), 1);

  // Second call served from cache.
  uint64_t base2 = 0, total2 = 0;
  ASSERT_TRUE(conn.GetSwaBufferVa(0, &base2, &total2).OK());
  EXPECT_EQ(base2, 0xBEEF0000u);
  EXPECT_EQ(query_calls.load(), 1);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// A cached main-KV entry with an unusable shape must not pin GetLocalKvPoolShape
// to false: it has to drop the entry and re-query the executor over IPC.
TEST_F(EngineConnectorFakeTest, GetLocalKvPoolShapeRefreshesBadCachedShape) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());

  IpcFuncWrapper ipc;
  std::atomic<int> query_calls{0};
  ipc.kv_query_fn_ = [&](uint32_t, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb, uint64_t* nl,
                         std::vector<uint64_t>*) -> bool {
    const bool first = query_calls.fetch_add(1) == 0;
    if (base) *base = 0xABCD0000;
    if (total) *total = 4096;
    if (bs) *bs = first ? 0 : 256;
    if (nb) *nb = 16;
    if (nl) *nl = first ? 0 : 4;
    return true;
  };
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, total = 0;
  ASSERT_TRUE(conn.GetKvBufferVa(/*rank=*/0, &base, &total).OK());
  EXPECT_EQ(query_calls.load(), 1);

  size_t bs = 0, nb = 0, nl = 0;
  ASSERT_TRUE(conn.GetLocalKvPoolShape(&base, &total, &bs, &nb, &nl));
  EXPECT_EQ(query_calls.load(), 2);
  EXPECT_EQ(base, 0xABCD0000u);
  EXPECT_EQ(bs, 256u);
  EXPECT_EQ(nb, 16u);
  EXPECT_EQ(nl, 4u);

  // Now good and cached: no further IPC.
  ASSERT_TRUE(conn.GetLocalKvPoolShape(&base, &total, &bs, &nb, &nl));
  EXPECT_EQ(query_calls.load(), 2);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, GetC128StateBufferVaThroughIpcAndCaches) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  BindPoolQuery(ipc, 0xC1280000, 65536, 256, 256);
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, stride = 0;
  ASSERT_TRUE(conn.GetC128StateBufferVa(/*rank=*/0, &base, &stride).OK());
  EXPECT_EQ(base, 0xC1280000u);
  EXPECT_EQ(stride, 256u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, GetC4StateBufferVaThroughIpc) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  BindPoolQuery(ipc, 0xC4000000, 32768, 128, 256);
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, stride = 0;
  ASSERT_TRUE(conn.GetC4StateBufferVa(/*rank=*/0, &base, &stride).OK());
  EXPECT_EQ(base, 0xC4000000u);
  EXPECT_EQ(stride, 128u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, GetC4IndexerStateBufferVaThroughIpc) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  BindPoolQuery(ipc, 0xC4A00000u, 16384, 64, 256);
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, stride = 0;
  ASSERT_TRUE(conn.GetC4IndexerStateBufferVa(/*rank=*/0, &base, &stride).OK());
  EXPECT_EQ(base, 0xC4A00000u);
  EXPECT_EQ(stride, 64u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, AuxPoolVaQueriesFailWhenNotReady) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  ipc.kv_query_fn_ = [](uint32_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*,
                        std::vector<uint64_t>*) -> bool { return false; };
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, total = 0;
  EXPECT_FALSE(conn.GetSwaBufferVa(0, &base, &total).OK());
  EXPECT_FALSE(conn.GetC128StateBufferVa(0, &base, &total).OK());
  EXPECT_FALSE(conn.GetC4StateBufferVa(0, &base, &total).OK());
  EXPECT_FALSE(conn.GetC4IndexerStateBufferVa(0, &base, &total).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, StatePoolProbeFailureIsNotCached) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  std::atomic<int> query_calls{0};
  ipc.kv_query_fn_ = [&](uint32_t pool_type, uint64_t* base, uint64_t* total, uint64_t* size,
                         uint64_t* count, uint64_t* layers, std::vector<uint64_t>*) -> bool {
    const int call = query_calls.fetch_add(1);
    if (call < 2) return false;  // first GetC128StateBufferVa exhausts its retry
    if (pool_type != static_cast<uint32_t>(PdV2PoolType::kC128State)) return false;
    *base = 0xC1280000;
    *total = 4096;
    *size = 128;
    *count = 32;
    *layers = 0;
    return true;
  };
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, stride = 0;
  EXPECT_FALSE(conn.GetC128StateBufferVa(0, &base, &stride).OK());
  ASSERT_TRUE(conn.GetC128StateBufferVa(0, &base, &stride).OK());
  EXPECT_EQ(base, 0xC1280000u);
  EXPECT_EQ(stride, 128u);
  EXPECT_EQ(query_calls.load(), 3);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, AuxPoolVaQueriesRejectNullOutParams) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  conn.SetIpcFuncWrapper(&ipc);
  EXPECT_FALSE(conn.GetSwaBufferVa(0, nullptr, nullptr).OK());
  EXPECT_FALSE(conn.GetC128StateBufferVa(0, nullptr, nullptr).OK());
  EXPECT_FALSE(conn.GetC4StateBufferVa(0, nullptr, nullptr).OK());
  EXPECT_FALSE(conn.GetC4IndexerStateBufferVa(0, nullptr, nullptr).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, ReserveReleaseCompressorSlotThroughIpc) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  IpcFuncWrapper ipc;
  // Executor-side answerer: reserve op=0 returns slot 3, release op=1 is a no-op.
  std::atomic<int> ops{0};
  ipc.SetPdV2CompressorSlotFn([&ops](uint32_t op, uint64_t /*req_id*/, int64_t* slot) -> bool {
    ops.fetch_add(1);
    if (op == 0 && slot) *slot = 3;
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  int slot = -1;
  ASSERT_TRUE(conn.ReserveCompressorSlot(/*rank=*/0, /*req_id=*/99, &slot).OK());
  EXPECT_EQ(slot, 3);
  ASSERT_TRUE(conn.ReleaseCompressorSlot(0, 99).OK());
  EXPECT_EQ(ops.load(), 2);  // one reserve + one release
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(EngineConnectorFakeTest, ReserveCompressorSlotWithoutIpcFails) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  // No IpcFuncWrapper bound -> reserve fails, out param stays -1.
  int slot = -1;
  EXPECT_FALSE(conn.ReserveCompressorSlot(0, 1, &slot).OK());
  EXPECT_EQ(slot, -1);
  // Release without IPC is a benign no-op.
  EXPECT_TRUE(conn.ReleaseCompressorSlot(0, 1).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}


TEST_F(EngineConnectorFakeTest, BuildPrefillRequestWithoutSwaSkipsStateQueries) {
  class TestConnector : public MooncakeEngineConnector {
   public:
    using MooncakeEngineConnector::BuildPrefillRequest;
  };
  TestConnector conn;
  PdV2ConnectorConfig cfg = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  cfg.engine.attn_tp_decode = 1;
  ASSERT_TRUE(conn.Initialize(cfg).OK());
  IpcFuncWrapper ipc;
  std::atomic<int> state_query_calls{0};
  ipc.kv_query_fn_ = [&state_query_calls](uint32_t pool_type, uint64_t* base, uint64_t* total, uint64_t* size,
                                          uint64_t* count, uint64_t* layers,
                                          std::vector<uint64_t>* layer_offsets) -> bool {
    if (pool_type == static_cast<uint32_t>(PdV2PoolType::kMainKv)) {
      *base = 0x100000;
      *total = 4096;
      *size = 256;
      *count = 16;
      *layers = 4;
      if (layer_offsets) *layer_offsets = {0, 64, 128, 192, 256};
      return true;
    }
    state_query_calls.fetch_add(1);
    return false;
  };
  conn.SetIpcFuncWrapper(&ipc);

  PrefillRequest req;
  ASSERT_TRUE(conn.BuildPrefillRequest(102, SamplingConfigWire{}, DecodeTopologyLite{}, &req).OK());
  ASSERT_EQ(req.decode_topology.stages.size(), 1u);
  EXPECT_TRUE(req.decode_topology.stages[0].state_targets.empty());
  EXPECT_EQ(state_query_calls.load(), 0);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// ---- Decode-side admission after a PrefillSnapshot registers a peer ---------

namespace {
// A tiny helper: stand up a Prefill-side EngineTentWrapper (registers itself in
// the fake registry as "pre:1"), then unicast a healthy PrefillSnapshot with a
// non-zero stage assignment to the Decode connector at "dec:1". The Decode
// connector's notify poller thread receives it and runs OnPrefillSnapshot,
// which registers the peer + stage partition. Tests then observe admission
// succeeding.
Status PushPrefillSnapshot(EngineTentWrapper* prefill_tent) {
  if (prefill_tent == nullptr) return Status(RET_INVALID_ARGUMENT, "null tent");
  Status s = prefill_tent->Initialize("P2PHANDSHAKE", "pre:1");
  if (!s.OK()) return s;

  PrefillSnapshot snap;
  snap.snapshot.server_name = "pre:1";
  snap.snapshot.healthy = true;
  snap.snapshot.last_snapshot_ms = 1;
  snap.stage.pool_base_va = 0x1000;  // fake HostStagePool base
  snap.stage.slot_size = 4096;
  snap.stage.base_slot = 0;
  snap.stage.n_slots = 16;

  std::vector<uint8_t> body;
  SerializePrefillSnapshot(snap, &body);
  Notification notify{kChPrefillSnapshot, std::string(body.begin(), body.end())};
  return prefill_tent->SendNotification("dec:1", notify);
}
}  // namespace

TEST_F(EngineConnectorFakeTest, PrefillSnapshotRegistersPeerAndAdmits) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());
  EXPECT_FALSE(conn.HasHealthyPrefillPeer());  // no snapshot yet

  EngineTentWrapper prefill_tent;
  ASSERT_TRUE(PushPrefillSnapshot(&prefill_tent).OK());

  // Notify delivery is async (poller thread); poll for the peer to appear.
  bool admitted = false;
  for (int i = 0; i < 200 && !admitted; ++i) {
    admitted = conn.CanAccept(/*req_id=*/1, /*input_token_count=*/128);
    if (!admitted) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(admitted) << "Decode never admitted after PrefillSnapshot";
  EXPECT_TRUE(conn.HasHealthyPrefillPeer());

  // A second distinct req is admitted too; a duplicate req_id is refused.
  EXPECT_TRUE(conn.CanAccept(2, 64));
  EXPECT_FALSE(conn.CanAccept(1, 8));

  EXPECT_TRUE(conn.Release(1).OK());
  EXPECT_TRUE(conn.Release(2).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

// RouteRequest default (non-LinUCB) forwards to CanAccept, so after the peer
// is registered the decision is kRemotePeer — the same peer selection the
// admission path uses.
TEST_F(EngineConnectorFakeTest, RouteRequestForwardsToPeerAfterSnapshot) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());

  EngineTentWrapper prefill_tent;
  ASSERT_TRUE(PushPrefillSnapshot(&prefill_tent).OK());

  LocalArmContext ctx;
  ctx.remaining_prefill_tokens = 128;
  std::optional<RouteArm> arm;
  for (int i = 0; i < 200 && !arm.has_value(); ++i) {
    arm = conn.RouteRequest(5, ctx);
    if (!arm.has_value()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(arm.has_value()) << "RouteRequest never succeeded after snapshot";
  EXPECT_EQ(*arm, RouteArm::kRemotePeer);
  EXPECT_TRUE(conn.Release(5).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

// A PrefillSnapshot with zero stage slots registers the peer's health but does
// NOT publish a stage partition; admission is refused (the peer isn't ready for
// stage writes yet) and HasHealthyPrefillPeer stays false because the snapshot
// is healthy=false — the gate stays closed.
TEST_F(EngineConnectorFakeTest, SnapshotWithoutStageAssignmentStaysClosed) {
  MooncakeEngineConnector conn;
  ASSERT_TRUE(conn.Initialize(EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE")).OK());

  EngineTentWrapper prefill_tent;
  ASSERT_TRUE(prefill_tent.Initialize("P2PHANDSHAKE", "pre:1").OK());
  PrefillSnapshot snap;
  snap.snapshot.server_name = "pre:1";
  snap.snapshot.healthy = false;  // not healthy -> not selectable
  std::vector<uint8_t> body;
  SerializePrefillSnapshot(snap, &body);
  ASSERT_TRUE(prefill_tent.SendNotification("dec:1", {kChPrefillSnapshot, std::string(body.begin(), body.end())}).OK());

  // Give the poller a moment to consume; admission must still be refused.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_FALSE(conn.CanAccept(9, 32));
  EXPECT_FALSE(conn.HasHealthyPrefillPeer());
  ASSERT_TRUE(conn.Shutdown().OK());
}

// ---- Prefill-side stage reception (OnPrefillReq) ----------------------------
//
// The handler is driven directly (the notify-poller → DispatchOne wiring is
// covered elsewhere): the test stages a payload in the connector's own
// HostStagePool and hands OnPrefillReq the PrefillRequest notify that would
// normally carry the slot reference. In the real path the payload arrives via
// RDMA WRITE; the fake TransferEngine::submitTransfer is an in-process memcpy,
// so writing the slot directly is equivalent to that WRITE.

namespace {

// Serialize `payload` into slot `start_slot` of `conn`'s stage pool, then build
// the PrefillRequest notify that references it.
Notification MakePrefillReqNotify(MooncakeEngineConnector& conn, const PrefillStagePayload& payload, uint64_t req_id,
                                  const std::string& decode_addr, DecodeTopology topology = {}, uint32_t start_slot = 0,
                                  uint32_t n_slots = 1) {
  std::vector<uint8_t> stage_buf;
  SerializePrefillStagePayload(payload, &stage_buf);
  std::memcpy(conn.stage_pool_->SlotPtr(start_slot), stage_buf.data(), stage_buf.size());

  PrefillRequest req;
  req.decode_engine_inference_addr = decode_addr;
  req.req_id = req_id;
  req.stage_start_slot = start_slot;
  req.stage_n_slots = n_slots;
  req.stage_payload_bytes = static_cast<uint32_t>(stage_buf.size());
  req.decode_topology = std::move(topology);

  std::vector<uint8_t> body;
  SerializePrefillRequest(req, &body);
  return Notification{kChPrefillReq, std::string(body.begin(), body.end())};
}

// Decode-side replies drained from the originating tent, split by channel.
struct DrainedReplies {
  std::vector<StageAck> stage_acks;
  std::vector<PrefillRequestComplete> completes;
};

DrainedReplies DrainReplies(EngineTentWrapper& tent) {
  std::vector<Notification> got;
  EXPECT_TRUE(tent.ReceiveNotifications(&got).OK());
  DrainedReplies out;
  for (const auto& n : got) {
    const auto* p = reinterpret_cast<const uint8_t*>(n.msg.data());
    if (n.name == kChStageAck) {
      StageAck ack;
      EXPECT_GT(DeserializeStageAck(p, n.msg.size(), &ack), 0u);
      out.stage_acks.push_back(ack);
    } else if (n.name == kChPrefillComplete) {
      PrefillRequestComplete c;
      EXPECT_GT(DeserializePrefillRequestComplete(p, n.msg.size(), &c), 0u);
      out.completes.push_back(c);
    }
  }
  return out;
}

}  // namespace

// SWA ids 非空但 FA 索引列表长度不一致（对端版本过旧未携带 offsets，或 payload 损坏）：
// 必须拒绝该 stage —— 不派发给 incoming hook（Prefill dispatcher 无法按索引安全配对，
// 带病下发会让 Decode 滑窗读空 → 乱码），回 StageAck{err_code=1} 让 Decode 释放 stage
// credits，并回 PrefillRequestComplete{kFailed} 让请求显式失败可重试。
TEST_F(EngineConnectorFakeTest, OnPrefillReqRejectsSwaIdsOffsetsMismatch) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kPrefill, "pre:1", "P2PHANDSHAKE");
  // 小池子：只服务这段控制面用例，不用默认 2 GB。
  c.engine.control_stage_pool_bytes = 4 * HostStagePool::kSlotSize;
  c.engine.control_stage_max_peers = 2;
  ASSERT_TRUE(conn.Initialize(c).OK());
  ASSERT_NE(conn.stage_pool_, nullptr);

  // Decode-side tent that receives the replies Prefill sends back.
  EngineTentWrapper decode_tent;
  ASSERT_TRUE(decode_tent.Initialize("P2PHANDSHAKE", "dec:1").OK());

  std::atomic<int> hook_calls{0};
  conn.RegisterIncomingHook(
      [](const IncomingPrefillRequest&, void* ctx) { static_cast<std::atomic<int>*>(ctx)->fetch_add(1); }, &hook_calls);

  PrefillStagePayload payload;
  payload.input_tokens = {1, 2, 3};
  payload.swa_kv_block_ids = {20, 21};
  payload.swa_block_idx_offsets = {10};  // 长度不匹配（应为 2）
  conn.OnPrefillReq(MakePrefillReqNotify(conn, payload, /*req_id=*/4242, "dec:1"));

  EXPECT_EQ(hook_calls.load(), 0) << "mismatched SWA lists must not reach the Prefill hook";

  const DrainedReplies replies = DrainReplies(decode_tent);
  ASSERT_EQ(replies.stage_acks.size(), 1u) << "Decode must get the StageAck or its credit ring leaks";
  EXPECT_EQ(replies.stage_acks[0].req_id, 4242u);
  EXPECT_EQ(replies.stage_acks[0].err_code, 1u);  // 1 = stage payload unusable
  ASSERT_EQ(replies.completes.size(), 1u) << "Decode must be told the request failed";
  EXPECT_EQ(replies.completes[0].req_id, 4242u);
  EXPECT_EQ(replies.completes[0].status, PdCompleteStatus::kFailed);
  EXPECT_TRUE(replies.completes[0].generated_tokens.empty());

  ASSERT_TRUE(conn.Shutdown().OK());
}

// 对照：ids/offsets 一一对应时正常派发 —— hook 拿到 input_tokens，且每个
// decode_target 被填入 stage payload 的 KV/SWA 列表（Prefill dispatcher 的写入目标），
// StageAck err_code=0，且成功路径【不】回 PrefillRequestComplete。
TEST_F(EngineConnectorFakeTest, OnPrefillReqDispatchesMatchingSwaLists) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kPrefill, "pre:1", "P2PHANDSHAKE");
  c.engine.control_stage_pool_bytes = 4 * HostStagePool::kSlotSize;
  c.engine.control_stage_max_peers = 2;
  ASSERT_TRUE(conn.Initialize(c).OK());

  EngineTentWrapper decode_tent;
  ASSERT_TRUE(decode_tent.Initialize("P2PHANDSHAKE", "dec:1").OK());

  // Captures what the hook receives (single-threaded: OnPrefillReq calls it inline).
  struct HookSink {
    int calls = 0;
    uint64_t req_id = 0;
    std::string decode_addr;
    std::vector<int> input_tokens;
    uint32_t attn_tp_decode = 0;
    std::vector<int> target_kv_ids;
    std::vector<int> target_swa_ids;
    std::vector<uint32_t> target_swa_offsets;
  } sink;
  conn.RegisterIncomingHook(
      [](const IncomingPrefillRequest& in, void* ctx) {
        auto* s = static_cast<HookSink*>(ctx);
        ++s->calls;
        s->req_id = in.req_id;
        s->decode_addr = in.decode_engine_inference_addr;
        s->input_tokens = in.input_tokens;
        const auto* topology = static_cast<const DecodeTopology*>(in.decode_topology_wire);
        if (topology != nullptr) {
          s->attn_tp_decode = topology->attn_tp_decode;
        }
        s->target_kv_ids = in.kv_block_ids;
        s->target_swa_ids = in.swa_kv_block_ids;
        s->target_swa_offsets = in.swa_block_idx_offsets;
      },
      &sink);

  PrefillStagePayload payload;
  payload.input_tokens = {11, 12, 13, 14};
  payload.kv_block_ids = {5, 6};
  payload.swa_kv_block_ids = {20, 21};
  payload.swa_block_idx_offsets = {10, 11};
  DecodeTopology topology;
  topology.attn_tp_decode = 2;
  conn.OnPrefillReq(MakePrefillReqNotify(conn, payload, /*req_id=*/77, "dec:1", topology));

  EXPECT_EQ(sink.calls, 1);
  EXPECT_EQ(sink.req_id, 77u);
  EXPECT_EQ(sink.decode_addr, "dec:1");
  EXPECT_EQ(sink.input_tokens, (std::vector<int>{11, 12, 13, 14}));
  EXPECT_EQ(sink.attn_tp_decode, 2u);
  EXPECT_EQ(sink.target_kv_ids, (std::vector<int>{5, 6}));
  EXPECT_EQ(sink.target_swa_ids, (std::vector<int>{20, 21}));
  EXPECT_EQ(sink.target_swa_offsets, (std::vector<uint32_t>{10, 11}));

  const DrainedReplies replies = DrainReplies(decode_tent);
  ASSERT_EQ(replies.stage_acks.size(), 1u);
  EXPECT_EQ(replies.stage_acks[0].err_code, 0u);
  EXPECT_TRUE(replies.completes.empty());

  ASSERT_TRUE(conn.Shutdown().OK());
}

// ---- BuildPrefillRequest: DeepSeek-V4 SWA + compressor-state folding --------
//
// The Decode entry node folds SWA + compressor (c128 / c4 / c4-indexer) targets
// into the topology it ships to Prefill, and reserves ONE chief-authority
// compressor slot K that every stage/rank then ADOPTS. These cases pin that
// folding: which pools land in state_targets, whether a slot is reserved at all,
// that K is stamped on every compressor-carrying rank and only those, that a
// gathered remote stage is never overwritten with local bases, and that a failed
// reserve aborts the request instead of shipping slot -1.

namespace {

constexpr uint64_t kMainKvBase = 0x0A000000ULL;
constexpr uint64_t kSwaBase = 0x5A000000ULL;
constexpr uint64_t kC128Base = 0xC1280000ULL;
constexpr uint64_t kC4Base = 0xC4000000ULL;
constexpr uint64_t kC4IndexerBase = 0xC4A00000ULL;
constexpr uint64_t kC128Stride = 256;
constexpr uint64_t kC4Stride = 128;
constexpr uint64_t kC4IndexerStride = 64;

// Per-pool answerer: every pool type reports its own base VA + stride so the
// assertions can tell the four aux pools apart. A pool NOT in `enabled` reports
// "not registered", exactly like an executor that hosts no such layer — the fill
// must then leave that field 0 rather than abort the request.
void BindTypedPoolQuery(IpcFuncWrapper& ipc, std::vector<PdV2PoolType> enabled) {
  ipc.kv_query_fn_ = [enabled](uint32_t pool_type, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb,
                               uint64_t* nl, std::vector<uint64_t>*) -> bool {
    const PdV2PoolType type = static_cast<PdV2PoolType>(pool_type);
    if (std::find(enabled.begin(), enabled.end(), type) == enabled.end()) {
      return false;
    }
    uint64_t base_va = 0;
    uint64_t stride = 0;
    uint64_t layers = 0;
    switch (type) {
      case PdV2PoolType::kMainKv:
        base_va = kMainKvBase;
        stride = 1024;  // block_size; /num_layers -> element_size 256
        layers = 4;
        break;
      case PdV2PoolType::kSwa:
        base_va = kSwaBase;
        stride = 512;
        break;
      case PdV2PoolType::kC128State:
        base_va = kC128Base;
        stride = kC128Stride;
        break;
      case PdV2PoolType::kC4State:
        base_va = kC4Base;
        stride = kC4Stride;
        break;
      case PdV2PoolType::kC4IndexerState:
        base_va = kC4IndexerBase;
        stride = kC4IndexerStride;
        break;
    }
    if (base) *base = base_va;
    if (total) *total = 1u << 20;
    if (bs) *bs = stride;
    if (nb) *nb = 16;
    if (nl) *nl = layers;
    return true;
  };
}

// Admit req_id so BuildPrefillRequest finds an in_flight_ entry to stash the
// reserved slot on (the completion path hands it back to the Decode hook from
// there). Snapshot delivery is async, so poll.
bool AdmitAfterSnapshot(MooncakeEngineConnector& conn, uint64_t req_id) {
  for (int i = 0; i < 200; ++i) {
    if (conn.CanAccept(req_id, /*input_token_count=*/64)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// A non-empty swa_kv_block_ids is the SOLE trigger for the SWA/compressor fold;
// stages stay empty so BuildPrefillRequest synthesizes the local stage.
DecodeTopologyLite SwaRequestTopology() {
  DecodeTopologyLite topo;
  topo.attn_dp_group_id = 0;
  topo.cached_block_count = 1;
  topo.decode_prefix_cache_offset = 2;
  topo.kv_block_ids = {7, 8};
  topo.swa_kv_block_ids = {20, 21};
  topo.swa_block_idx_offsets = {0, 1};
  topo.swa_cached_block_count = 1;
  return topo;
}

}  // namespace

TEST_F(EngineConnectorFakeTest, BuildPrefillRequestFoldsSwaAndStampsChiefCompressorSlot) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 2;  // two ranks per stage -> two state_targets
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa, PdV2PoolType::kC128State, PdV2PoolType::kC4State,
                           PdV2PoolType::kC4IndexerState});
  std::atomic<int> reserves{0};
  std::atomic<int> releases{0};
  ipc.SetPdV2CompressorSlotFn([&](uint32_t op, uint64_t /*req_id*/, int64_t* slot) -> bool {
    if (op == 0) {
      reserves.fetch_add(1);
      if (slot) *slot = 5;
    } else {
      releases.fetch_add(1);
    }
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  EngineTentWrapper prefill_tent;
  ASSERT_TRUE(PushPrefillSnapshot(&prefill_tent).OK());
  ASSERT_TRUE(AdmitAfterSnapshot(conn, /*req_id=*/11));

  PrefillRequest req;
  ASSERT_TRUE(conn.BuildPrefillRequestForTest(11, SamplingConfigWire{}, SwaRequestTopology(), &req).OK());
  EXPECT_EQ(reserves.load(), 1) << "exactly one chief-authority reserve per request";

  const DecodeTopologyLite shipped = req.decode_topology.ToLite();
  EXPECT_EQ(req.decode_engine_inference_addr, "dec:1");
  EXPECT_EQ(shipped.attn_tp_decode, 2u);
  EXPECT_EQ(shipped.swa_cached_block_count, 1u);
  EXPECT_EQ(shipped.cached_block_count, 1u);
  EXPECT_EQ(shipped.decode_prefix_cache_offset, 2u);
  ASSERT_EQ(shipped.stages.size(), 1u);
  const DecodeStagePlacementLite& stage = shipped.stages[0];
  EXPECT_EQ(stage.inference_addr, "dec:1");
  // Both ranks resolve through the same fake executor answerer.
  EXPECT_EQ(stage.kv_pool_base_va, (std::vector<uint64_t>{kMainKvBase, kMainKvBase}));
  EXPECT_EQ(stage.block_size, 1024u);
  EXPECT_EQ(stage.node_layer_num, 4u);
  ASSERT_EQ(stage.state_targets.size(), 2u) << "one state target per attn-TP rank";
  for (const DecodeRankStateTargetLite& t : stage.state_targets) {
    EXPECT_EQ(t.swa_kv_pool_base_va, kSwaBase);
    EXPECT_EQ(t.c128_state_base_va, kC128Base);
    EXPECT_EQ(t.c128_slot_stride_bytes, kC128Stride);
    EXPECT_EQ(t.c4_state_base_va, kC4Base);
    EXPECT_EQ(t.c4_slot_stride_bytes, kC4Stride);
    EXPECT_EQ(t.c4_indexer_state_base_va, kC4IndexerBase);
    EXPECT_EQ(t.c4_indexer_slot_stride_bytes, kC4IndexerStride);
    EXPECT_EQ(t.decode_compressor_slot_id, 5) << "every compressor rank adopts the SAME chief slot K";
  }

  // A request released before it ever decodes must return the authority slot,
  // or the executor's slot pool leaks it until process exit.
  EXPECT_TRUE(conn.Release(11).OK());
  EXPECT_EQ(releases.load(), 1);
  // Idempotent: the bookkeeping is gone, so no second release goes out.
  EXPECT_TRUE(conn.Release(11).OK());
  EXPECT_EQ(releases.load(), 1);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// Release racing into the window after the executor reserved the authority slot but
// before BuildPrefillRequest recorded it: Release finds nothing to free, so
// BuildPrefillRequest must notice the req is gone and roll the reservation back itself.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestRollsBackSlotWhenReleasedDuringReserve) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 2;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa, PdV2PoolType::kC128State, PdV2PoolType::kC4State,
                           PdV2PoolType::kC4IndexerState});
  std::atomic<int> reserves{0};
  std::atomic<int> releases{0};
  ipc.SetPdV2CompressorSlotFn([&](uint32_t op, uint64_t req_id, int64_t* slot) -> bool {
    if (op == 0) {
      reserves.fetch_add(1);
      if (slot) *slot = 5;
      // The executor has reserved the slot; the request is released right now.
      EXPECT_TRUE(conn.Release(req_id).OK());
    } else {
      releases.fetch_add(1);
    }
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  EngineTentWrapper prefill_tent;
  ASSERT_TRUE(PushPrefillSnapshot(&prefill_tent).OK());
  ASSERT_TRUE(AdmitAfterSnapshot(conn, /*req_id=*/12));

  PrefillRequest req;
  EXPECT_FALSE(conn.BuildPrefillRequestForTest(12, SamplingConfigWire{}, SwaRequestTopology(), &req).OK());
  EXPECT_EQ(reserves.load(), 1);
  EXPECT_EQ(releases.load(), 1) << "the reserved slot must be returned exactly once";
  // Nothing left behind for a later Release to free.
  EXPECT_TRUE(conn.Release(12).OK());
  EXPECT_EQ(releases.load(), 1);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// SWA-only model (no compressor pool anywhere): no slot is reserved at all and
// every rank keeps slot -1, so the Prefill dispatcher skips compressor writes.
// The SWA base still has to be filled — that transfer does happen.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestSwaOnlyReservesNoCompressorSlot) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 1;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa});
  std::atomic<int> slot_ops{0};
  ipc.SetPdV2CompressorSlotFn([&](uint32_t, uint64_t, int64_t*) -> bool {
    slot_ops.fetch_add(1);
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  PrefillRequest req;
  ASSERT_TRUE(conn.BuildPrefillRequestForTest(21, SamplingConfigWire{}, SwaRequestTopology(), &req).OK());
  EXPECT_EQ(slot_ops.load(), 0) << "no compressor pool -> reservation must be skipped entirely";

  const DecodeTopologyLite shipped = req.decode_topology.ToLite();
  ASSERT_EQ(shipped.stages.size(), 1u);
  ASSERT_EQ(shipped.stages[0].state_targets.size(), 1u);
  const DecodeRankStateTargetLite& t = shipped.stages[0].state_targets[0];
  EXPECT_EQ(t.swa_kv_pool_base_va, kSwaBase);
  EXPECT_EQ(t.c128_state_base_va, 0u);
  EXPECT_EQ(t.c4_state_base_va, 0u);
  EXPECT_EQ(t.c4_indexer_state_base_va, 0u);
  EXPECT_EQ(t.decode_compressor_slot_id, -1);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// A request with no SWA ids (every non-v4 request) skips the whole fold: no
// state_targets, no slot traffic. This is the wire-compatible legacy shape.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestWithoutSwaSkipsStateTargets) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 1;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa, PdV2PoolType::kC128State});
  std::atomic<int> slot_ops{0};
  ipc.SetPdV2CompressorSlotFn([&](uint32_t, uint64_t, int64_t*) -> bool {
    slot_ops.fetch_add(1);
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  DecodeTopologyLite topo;  // no swa_kv_block_ids
  topo.kv_block_ids = {3};
  PrefillRequest req;
  ASSERT_TRUE(conn.BuildPrefillRequestForTest(22, SamplingConfigWire{}, topo, &req).OK());
  EXPECT_EQ(slot_ops.load(), 0);
  const DecodeTopologyLite shipped = req.decode_topology.ToLite();
  ASSERT_EQ(shipped.stages.size(), 1u);
  EXPECT_TRUE(shipped.stages[0].state_targets.empty());
  ASSERT_TRUE(conn.Shutdown().OK());
}

namespace {

// Boot-time cached topology for attn_dp=2 x attn_tp=2: one local stage whose
// per-rank arrays cover all four decode devices, indexed by device_id.
DecodeTopologyLite CachedTopologyForTwoDpGroups() {
  DecodeTopologyLite topo;
  topo.attn_tp_decode = 2;
  topo.element_size = 256;
  DecodeStagePlacementLite st;
  st.stage_idx = 0;
  st.inference_addr = "dec:1";
  st.layer_lo = 0;
  st.layer_hi = 3;
  st.node_layer_num = 4;
  st.block_size = 1024;
  for (uint64_t dev = 0; dev < 4; ++dev) {
    st.kv_pool_base_va.push_back(0xA0000000ULL + dev * 0x1000000ULL);
    DecodeRankStateTargetLite t;
    t.swa_kv_pool_base_va = 0xD0000000ULL + dev * 0x1000000ULL;
    st.state_targets.push_back(t);
  }
  topo.stages.push_back(st);
  return topo;
}

}  // namespace

// attn_DP > 1: a request placed on DP group 1 must be addressed at devices 2 and 3,
// not at DP group 0's pools, for main KV and SWA alike.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestSlicesCachedTopologyToRequestDpGroup) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 2;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa});
  conn.SetIpcFuncWrapper(&ipc);
  conn.SetCachedDecodeTopology(CachedTopologyForTwoDpGroups());

  DecodeTopologyLite hook_topo = SwaRequestTopology();
  hook_topo.attn_dp_group_id = 1;
  PrefillRequest req;
  ASSERT_TRUE(conn.BuildPrefillRequestForTest(41, SamplingConfigWire{}, hook_topo, &req).OK());

  const DecodeTopologyLite shipped = req.decode_topology.ToLite();
  EXPECT_EQ(shipped.attn_dp_group_id, 1u);
  ASSERT_EQ(shipped.stages.size(), 1u);
  const DecodeStagePlacementLite& stage = shipped.stages[0];
  EXPECT_EQ(stage.kv_pool_base_va, (std::vector<uint64_t>{0xA2000000ULL, 0xA3000000ULL}));
  ASSERT_EQ(stage.state_targets.size(), 2u);
  EXPECT_EQ(stage.state_targets[0].swa_kv_pool_base_va, 0xD2000000ULL);
  EXPECT_EQ(stage.state_targets[1].swa_kv_pool_base_va, 0xD3000000ULL);
  ASSERT_TRUE(conn.Shutdown().OK());
}

// A cached topology that does not cover the request's DP group (e.g. a stage
// gathered with attn_tp entries only) must abort the request instead of
// silently reusing another group's addresses.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestFailsWhenCachedTopologyLacksDpGroup) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 2;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv});
  conn.SetIpcFuncWrapper(&ipc);
  DecodeTopologyLite cached = CachedTopologyForTwoDpGroups();
  cached.stages[0].kv_pool_base_va.resize(2);
  cached.stages[0].state_targets.resize(2);
  conn.SetCachedDecodeTopology(cached);

  DecodeTopologyLite hook_topo;
  hook_topo.attn_dp_group_id = 1;
  hook_topo.kv_block_ids = {3};
  PrefillRequest req;
  EXPECT_FALSE(conn.BuildPrefillRequestForTest(42, SamplingConfigWire{}, hook_topo, &req).OK());

  hook_topo.attn_dp_group_id = 0;
  ASSERT_TRUE(conn.BuildPrefillRequestForTest(43, SamplingConfigWire{}, hook_topo, &req).OK());
  EXPECT_EQ(req.decode_topology.ToLite().stages[0].kv_pool_base_va,
            (std::vector<uint64_t>{0xA0000000ULL, 0xA1000000ULL}));
  ASSERT_TRUE(conn.Shutdown().OK());
}

// A gathered multi-stage topology: the LOCAL stage gets its zero fields filled
// from this node's executors, the REMOTE stage's gathered bases are left exactly
// as the boot-time all-gather produced them (filling them from local executors
// would point Prefill at this node's VAs), and the chief slot is stamped only on
// ranks that actually carry a compressor pool.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestKeepsRemoteStageAndStampsOnlyCompressorRanks) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 1;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa, PdV2PoolType::kC128State});
  ipc.SetPdV2CompressorSlotFn([](uint32_t op, uint64_t, int64_t* slot) -> bool {
    if (op == 0 && slot) *slot = 9;
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  // The reserved slot is only kept for an admitted (in-flight) request.
  EngineTentWrapper prefill_tent;
  ASSERT_TRUE(PushPrefillSnapshot(&prefill_tent).OK());
  ASSERT_TRUE(AdmitAfterSnapshot(conn, /*req_id=*/31));

  DecodeTopologyLite topo = SwaRequestTopology();
  topo.attn_tp_decode = 1;
  topo.element_size = 256;

  // Stage 0: this node. state_targets left empty -> filled from local executors.
  DecodeStagePlacementLite local_stage;
  local_stage.stage_idx = 0;
  local_stage.inference_addr = "dec:1";
  local_stage.layer_lo = 0;
  local_stage.layer_hi = 1;
  local_stage.node_layer_num = 2;
  local_stage.block_size = 512;
  local_stage.kv_pool_base_va = {kMainKvBase};
  topo.stages.push_back(local_stage);

  // Stage 1: a remote PP worker. Its bases came off the all-gather and carry a
  // c4 pool only (no c128) -> must survive untouched, and still gets stamped.
  DecodeStagePlacementLite remote_stage;
  remote_stage.stage_idx = 1;
  remote_stage.inference_addr = "dec:2";
  remote_stage.layer_lo = 2;
  remote_stage.layer_hi = 3;
  remote_stage.node_layer_num = 2;
  remote_stage.block_size = 512;
  remote_stage.kv_pool_base_va = {0xB0000000ULL};
  DecodeRankStateTargetLite remote_target;
  remote_target.swa_kv_pool_base_va = 0xB1000000ULL;
  remote_target.c4_state_base_va = 0xB2000000ULL;
  remote_target.c4_slot_stride_bytes = 77;
  remote_stage.state_targets.push_back(remote_target);
  topo.stages.push_back(remote_stage);

  // Stage 2: a remote stage holding no compressor pool at all (SWA base only).
  DecodeStagePlacementLite swa_only_stage;
  swa_only_stage.stage_idx = 2;
  swa_only_stage.inference_addr = "dec:3";
  swa_only_stage.layer_lo = 4;
  swa_only_stage.layer_hi = 5;
  swa_only_stage.node_layer_num = 2;
  swa_only_stage.block_size = 512;
  swa_only_stage.kv_pool_base_va = {0xC0000000ULL};
  DecodeRankStateTargetLite swa_only_target;
  swa_only_target.swa_kv_pool_base_va = 0xC1000000ULL;
  swa_only_stage.state_targets.push_back(swa_only_target);
  topo.stages.push_back(swa_only_stage);

  PrefillRequest req;
  ASSERT_TRUE(conn.BuildPrefillRequestForTest(31, SamplingConfigWire{}, topo, &req).OK());

  const DecodeTopologyLite shipped = req.decode_topology.ToLite();
  ASSERT_EQ(shipped.stages.size(), 3u);

  // Local stage: filled from this node's executors and stamped.
  ASSERT_EQ(shipped.stages[0].state_targets.size(), 1u);
  const DecodeRankStateTargetLite& local_t = shipped.stages[0].state_targets[0];
  EXPECT_EQ(local_t.swa_kv_pool_base_va, kSwaBase);
  EXPECT_EQ(local_t.c128_state_base_va, kC128Base);
  EXPECT_EQ(local_t.decode_compressor_slot_id, 9);

  // Remote stage: gathered values preserved byte for byte, slot stamped.
  ASSERT_EQ(shipped.stages[1].state_targets.size(), 1u);
  const DecodeRankStateTargetLite& remote_t = shipped.stages[1].state_targets[0];
  EXPECT_EQ(remote_t.swa_kv_pool_base_va, 0xB1000000ULL);
  EXPECT_EQ(remote_t.c4_state_base_va, 0xB2000000ULL);
  EXPECT_EQ(remote_t.c4_slot_stride_bytes, 77u);
  EXPECT_EQ(remote_t.c128_state_base_va, 0u) << "remote stage must not inherit this node's c128 base";
  EXPECT_EQ(remote_t.decode_compressor_slot_id, 9);

  // Compressor-less stage: no slot, so the dispatcher skips its compressor writes.
  ASSERT_EQ(shipped.stages[2].state_targets.size(), 1u);
  EXPECT_EQ(shipped.stages[2].state_targets[0].decode_compressor_slot_id, -1);
  EXPECT_EQ(shipped.stages[2].state_targets[0].swa_kv_pool_base_va, 0xC1000000ULL);

  EXPECT_TRUE(conn.Release(31).OK());
  ASSERT_TRUE(conn.Shutdown().OK());
}

// A failed chief reserve must ABORT the request (a shipped slot -1 would make
// the remote worker self-allocate and read stale compressor state), and must
// still issue the compensating release so a half-succeeded reserve cannot leak.
TEST_F(EngineConnectorFakeTest, BuildPrefillRequestFailsWhenChiefReserveFails) {
  MooncakeEngineConnector conn;
  PdV2ConnectorConfig c = EngineConfig(NodeRole::kDecode, "dec:1", "P2PHANDSHAKE");
  c.engine.attn_tp_decode = 1;
  ASSERT_TRUE(conn.Initialize(c).OK());

  IpcFuncWrapper ipc;
  BindTypedPoolQuery(ipc, {PdV2PoolType::kMainKv, PdV2PoolType::kSwa, PdV2PoolType::kC128State});
  std::atomic<int> reserve_calls{0};
  std::atomic<int> release_calls{0};
  ipc.SetPdV2CompressorSlotFn([&](uint32_t op, uint64_t, int64_t* slot) -> bool {
    if (op == 0) {
      reserve_calls.fetch_add(1);
      if (slot) *slot = -1;
      return false;  // slot pool exhausted / no authority resource
    }
    release_calls.fetch_add(1);
    return true;
  });
  conn.SetIpcFuncWrapper(&ipc);

  PrefillRequest req;
  EXPECT_FALSE(conn.BuildPrefillRequestForTest(41, SamplingConfigWire{}, SwaRequestTopology(), &req).OK());
  EXPECT_GE(reserve_calls.load(), 1);
  EXPECT_EQ(release_calls.load(), 1) << "a failed reserve must be compensated, not left dangling";
  ASSERT_TRUE(conn.Shutdown().OK());
}

}  // namespace mooncake_backend
}  // namespace pd_v2
}  // namespace ksana_llm
