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
                                 const std::string& decode_addr, std::vector<DecodeTarget> targets = {},
                                 uint32_t start_slot = 0, uint32_t n_slots = 1) {
  std::vector<uint8_t> stage_buf;
  SerializePrefillStagePayload(payload, &stage_buf);
  std::memcpy(conn.stage_pool_->SlotPtr(start_slot), stage_buf.data(), stage_buf.size());

  PrefillRequest req;
  req.decode_engine_inference_addr = decode_addr;
  req.req_id = req_id;
  req.stage_start_slot = start_slot;
  req.stage_n_slots = n_slots;
  req.stage_payload_bytes = static_cast<uint32_t>(stage_buf.size());
  req.decode_targets = std::move(targets);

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
    uint32_t num_targets = 0;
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
        s->num_targets = in.num_decode_targets;
        // decode_targets_wire is a pointer to DecodeTarget[num_decode_targets].
        const auto* targets = static_cast<const DecodeTarget*>(in.decode_targets_wire);
        if (targets != nullptr && in.num_decode_targets > 0) {
          s->target_kv_ids = targets[0].kv_block_ids;
          s->target_swa_ids = targets[0].swa_kv_block_ids;
          s->target_swa_offsets = targets[0].swa_block_idx_offsets;
        }
      },
      &sink);

  PrefillStagePayload payload;
  payload.input_tokens = {11, 12, 13, 14};
  payload.kv_block_ids = {5, 6};
  payload.swa_kv_block_ids = {20, 21};
  payload.swa_block_idx_offsets = {10, 11};
  DecodeTarget t0;
  t0.decode_attn_tp_rank_in_group = 0;
  DecodeTarget t1;
  t1.decode_attn_tp_rank_in_group = 1;
  conn.OnPrefillReq(MakePrefillReqNotify(conn, payload, /*req_id=*/77, "dec:1", {t0, t1}));

  EXPECT_EQ(sink.calls, 1);
  EXPECT_EQ(sink.req_id, 77u);
  EXPECT_EQ(sink.decode_addr, "dec:1");
  EXPECT_EQ(sink.input_tokens, (std::vector<int>{11, 12, 13, 14}));
  EXPECT_EQ(sink.num_targets, 2u);
  // The stage payload's lists are copied into every decode_target.
  EXPECT_EQ(sink.target_kv_ids, (std::vector<int>{5, 6}));
  EXPECT_EQ(sink.target_swa_ids, (std::vector<int>{20, 21}));
  EXPECT_EQ(sink.target_swa_offsets, (std::vector<uint32_t>{10, 11}));

  const DrainedReplies replies = DrainReplies(decode_tent);
  ASSERT_EQ(replies.stage_acks.size(), 1u);
  EXPECT_EQ(replies.stage_acks[0].err_code, 0u);
  EXPECT_TRUE(replies.completes.empty());

  ASSERT_TRUE(conn.Shutdown().OK());
}

}  // namespace mooncake_backend
}  // namespace pd_v2
}  // namespace ksana_llm
