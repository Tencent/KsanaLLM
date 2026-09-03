/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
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
  ipc.kv_query_fn_ = [&](uint32_t, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb, uint64_t* nl) -> bool {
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
  ipc.kv_query_fn_ = [](uint32_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*) -> bool { return false; };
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
  ipc.kv_query_fn_ = [=](uint32_t, uint64_t* base, uint64_t* total_out, uint64_t* bs, uint64_t* nb,
                         uint64_t* nl) -> bool {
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
  ipc.kv_query_fn_ = [&](uint32_t, uint64_t* base, uint64_t* total, uint64_t* bs, uint64_t* nb, uint64_t* nl) -> bool {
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
  ipc.kv_query_fn_ = [](uint32_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*) -> bool { return false; };
  conn.SetIpcFuncWrapper(&ipc);

  uint64_t base = 0, total = 0;
  EXPECT_FALSE(conn.GetSwaBufferVa(0, &base, &total).OK());
  EXPECT_FALSE(conn.GetC128StateBufferVa(0, &base, &total).OK());
  EXPECT_FALSE(conn.GetC4StateBufferVa(0, &base, &total).OK());
  EXPECT_FALSE(conn.GetC4IndexerStateBufferVa(0, &base, &total).OK());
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

}  // namespace mooncake_backend
}  // namespace pd_v2
}  // namespace ksana_llm
