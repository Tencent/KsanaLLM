/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Coverage test for MooncakeExecutorConnector, driven against the FAKE
// in-process mooncake::TransferEngine + a FAKE IpcFuncWrapper. Exercises the
// executor-side PdV2ConnectorInterface surface (RegisterKvPool, the
// KV-write/batch-tracking/poll path consumed by PdV2KvDispatcher +
// PdV2KvBarrier, and the engine-only methods that must return errors)
// without RDMA, a metadata server, or a second process.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ipc/ipc_func_wrapper.h"  // fake
#include "pd_v2/mooncake/mooncake_executor_connector.h"
#include "pd_v2/public/pd_v2_config.h"
#include "transfer_engine.h"  // fake: Reset()

namespace ksana_llm {
namespace pd_v2 {
namespace mooncake_backend {

namespace {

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

}  // namespace

class ExecutorConnectorFakeTest : public ::testing::Test {
 protected:
  void SetUp() override { mooncake::TransferEngine::Reset(); }
  void TearDown() override { mooncake::TransferEngine::Reset(); }
};

TEST_F(ExecutorConnectorFakeTest, InitializeRejectsEngineRole) {
  MooncakeExecutorConnector conn;
  PdV2ConnectorConfig c = ExecConfig("node", 0, 21000);
  c.deployment_role = DeploymentRole::kEngine;
  EXPECT_FALSE(conn.Initialize(c).OK());
}

// The connector exposes one c4-state pool. A different second registration used to overwrite
// the first silently -- the C2 double-registration bug: the draft ModelInput's never-written
// ring replaced the main ring and Prefill shipped zeros to Decode while logs looked healthy.
TEST_F(ExecutorConnectorFakeTest, RegisterC4StatePoolRefusesConflictingBase) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", /*rank=*/0, 21000)).OK());
  std::vector<uint8_t> main_ring(256, 0x11);
  std::vector<uint8_t> draft_ring(256, 0x00);

  ASSERT_TRUE(conn.RegisterC4StatePool(main_ring.data(), main_ring.size(), 32, 8).OK());
  // Identical re-registration is idempotent (callers may wire twice).
  EXPECT_TRUE(conn.RegisterC4StatePool(main_ring.data(), main_ring.size(), 32, 8).OK());
  // A different base must be refused, not silently stored.
  EXPECT_FALSE(conn.RegisterC4StatePool(draft_ring.data(), draft_ring.size(), 32, 8).OK());

  uint64_t base = 0, total = 0, stride = 0, slots = 0;
  ASSERT_TRUE(conn.GetLocalC4StateShape(&base, &total, &stride, &slots));
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(main_ring.data())) << "main ring must stay published";
  EXPECT_EQ(total, 256u);
  EXPECT_EQ(stride, 32u);
  EXPECT_EQ(slots, 8u);
}

TEST_F(ExecutorConnectorFakeTest, RegisterBeforeInitializeRejected) {
  MooncakeExecutorConnector conn;
  std::vector<uint8_t> buf(64, 0);
  EXPECT_FALSE(conn.RegisterKvPool(buf.data(), buf.size(), 32, 2, 4).OK());
}

TEST_F(ExecutorConnectorFakeTest, RegisterKvPoolRejectsZeroShape) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", /*rank=*/0, 21000)).OK());
  std::vector<uint8_t> kv(1024, 0);
  EXPECT_EQ(conn.RegisterKvPool(kv.data(), kv.size(), /*block_size=*/0, 4, 8).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_EQ(conn.RegisterKvPool(kv.data(), kv.size(), 256, 4, /*num_layers=*/0).GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_FALSE(conn.GetLocalKvPool(nullptr, nullptr, nullptr, nullptr, nullptr));
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(ExecutorConnectorFakeTest, RegisterKvPoolAndQuery) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", /*rank=*/0, 21000)).OK());

  std::vector<uint8_t> kv(1024, 0);
  ASSERT_TRUE(conn.RegisterKvPool(kv.data(), kv.size(), /*block_size=*/256, /*num_blocks=*/4, /*num_layers=*/8).OK());

  uint64_t base = 0, total = 0;
  size_t bs = 0, nb = 0, nl = 0;
  ASSERT_TRUE(conn.GetLocalKvPool(&base, &total, &bs, &nb, &nl));
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(kv.data()));
  EXPECT_EQ(total, kv.size());
  EXPECT_EQ(bs, 256u);
  EXPECT_EQ(nb, 4u);
  EXPECT_EQ(nl, 8u);

  // Shape override delegates to the same state.
  uint64_t b2 = 0, t2 = 0;
  size_t s2 = 0, n2 = 0, l2 = 0;
  EXPECT_TRUE(conn.GetLocalKvPoolShape(&b2, &t2, &s2, &n2, &l2));
  EXPECT_EQ(b2, base);

  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(ExecutorConnectorFakeTest, GetLocalKvPoolFalseBeforeRegister) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  uint64_t base = 0, total = 0;
  size_t bs = 0, nb = 0, nl = 0;
  EXPECT_FALSE(conn.GetLocalKvPool(&base, &total, &bs, &nb, &nl));
}

TEST_F(ExecutorConnectorFakeTest, SetIpcFuncWrapperWiresQueryFn) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  std::vector<uint8_t> kv(512, 0);
  ASSERT_TRUE(conn.RegisterKvPool(kv.data(), kv.size(), 128, 4, 2).OK());

  IpcFuncWrapper ipc;
  conn.SetIpcFuncWrapper(&ipc);
  ASSERT_TRUE(static_cast<bool>(ipc.kv_query_fn_));

  // Engine-side RPC resolves through the registered query fn.
  uint64_t base = 0, total = 0, bs = 0, nb = 0, nl = 0;
  ASSERT_TRUE(ipc.PdV2GetKvPoolBaseVa(/*rank=*/0, /*pool_type=*/0, &base, &total, &bs, &nb, &nl).OK());
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(kv.data()));
  EXPECT_EQ(bs, 128u);
  EXPECT_EQ(nl, 2u);

  // Null wrapper is a no-op (no crash).
  conn.SetIpcFuncWrapper(nullptr);
}

TEST_F(ExecutorConnectorFakeTest, EngineOnlyMethodsReturnInvalid) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  EXPECT_FALSE(conn.CanAccept(1, 10));
  uint64_t a = 0, b = 0;
  EXPECT_FALSE(conn.GetKvBufferVa(0, &a, &b).OK());
  EXPECT_FALSE(conn.Release(1).OK());
  SamplingConfigWire sc;
  EXPECT_FALSE(conn.SubmitPrefillRequest(1, {}, {}, sc, DecodeTopologyLite{}, nullptr, nullptr).OK());
  PeerHealth h;
  PdPrefillMetrics m;
  EXPECT_FALSE(conn.SendPrefillComplete("addr", 1, PdCompleteStatus::kOk, {}, h, m).OK());
}

TEST_F(ExecutorConnectorFakeTest, SubmitWriteBatchAsyncForRequest) {
  MooncakeExecutorConnector remote, sender;
  ASSERT_TRUE(remote.Initialize(ExecConfig("remote", 0, 22000)).OK());
  std::vector<uint8_t> remote_kv(256, 0);
  ASSERT_TRUE(remote.RegisterKvPool(remote_kv.data(), remote_kv.size(), 64, 4, 4).OK());
  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 22001)).OK());

  std::vector<uint8_t> b0(32, 0xAB), b1(32, 0xCD);
  std::vector<PdV2ConnectorInterface::KvWriteEntry> entries = {
      {reinterpret_cast<uint64_t>(remote_kv.data()), b0.data(), b0.size()},
      {reinterpret_cast<uint64_t>(remote_kv.data() + 32), b1.data(), b1.size()},
  };
  uint64_t batch = 0;
  ASSERT_TRUE(sender.SubmitWriteBatchAsyncForRequest("remote.exec.r0", entries, /*req_id=*/7, &batch).OK());
  EXPECT_NE(batch, 0u);
  EXPECT_EQ(std::memcmp(remote_kv.data(), b0.data(), 32), 0);
  EXPECT_EQ(std::memcmp(remote_kv.data() + 32, b1.data(), 32), 0);

  auto ids = sender.GetInflightBatchIds(7);
  ASSERT_EQ(ids.size(), 1u);
  EXPECT_EQ(ids[0], batch);
  bool completed = false, failed = false;
  ASSERT_TRUE(sender.PollBatchStatus(batch, &completed, &failed).OK());
  EXPECT_TRUE(completed);
  EXPECT_FALSE(failed);
  sender.EraseInflightBatch(7, batch);
  EXPECT_TRUE(sender.GetInflightBatchIds(7).empty());

  uint64_t empty_batch = 5;
  EXPECT_TRUE(sender.SubmitWriteBatchAsyncForRequest("remote.exec.r0", {}, /*req_id=*/8, &empty_batch).OK());
  EXPECT_EQ(empty_batch, 0u);
  EXPECT_TRUE(sender.GetInflightBatchIds(8).empty());
}

TEST_F(ExecutorConnectorFakeTest, SubmitToUnknownPeerFailsAndTracksNothing) {
  MooncakeExecutorConnector sender;
  ASSERT_TRUE(sender.Initialize(ExecConfig("sender", 0, 22001)).OK());
  std::vector<uint8_t> src(16, 1);
  uint64_t batch = 9;
  std::vector<PdV2ConnectorInterface::KvWriteEntry> entries = {{0x1000, src.data(), src.size()}};
  EXPECT_FALSE(sender.SubmitWriteBatchAsyncForRequest("ghost.exec.r0", entries, 1, &batch).OK());
  EXPECT_EQ(batch, 0u);
  EXPECT_TRUE(sender.GetInflightBatchIds(1).empty());
}

TEST_F(ExecutorConnectorFakeTest, BarrierSurfaceBeforeInitialize) {
  MooncakeExecutorConnector conn;  // never initialized
  EXPECT_TRUE(conn.GetInflightBatchIds(1).empty());
  bool c = false, f = false;
  EXPECT_FALSE(conn.PollBatchStatus(1, &c, &f).OK());
  uint64_t batch = 3;
  std::vector<uint8_t> src(8, 0);
  std::vector<PdV2ConnectorInterface::KvWriteEntry> entries = {{0, src.data(), src.size()}};
  EXPECT_FALSE(conn.SubmitWriteBatchAsyncForRequest("x", entries, 1, &batch).OK());
}

// ---- DeepSeek-V4 SWA / c128 / c4 / c4-indexer pool registration -----------

TEST_F(ExecutorConnectorFakeTest, RegisterSwaPoolAndQuery) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", /*rank=*/0, 21000)).OK());
  std::vector<uint8_t> swa(2048, 0);
  ASSERT_TRUE(conn.RegisterSwaPool(swa.data(), swa.size(), /*swa_block_size=*/512, /*num_blocks=*/4).OK());

  uint64_t base = 0, total = 0;
  size_t bs = 0, nb = 0;
  ASSERT_TRUE(conn.GetLocalSwaPoolShape(&base, &total, &bs, &nb));
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(swa.data()));
  EXPECT_EQ(total, swa.size());
  EXPECT_EQ(bs, 512u);
  EXPECT_EQ(nb, 4u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(ExecutorConnectorFakeTest, RegisterC128StatePoolAndQuery) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  std::vector<uint8_t> c128(4096, 0);
  ASSERT_TRUE(conn.RegisterC128StatePool(c128.data(), c128.size(), /*slot_stride=*/256, /*slot_num=*/16).OK());

  uint64_t base = 0, total = 0;
  size_t stride = 0, slots = 0;
  ASSERT_TRUE(conn.GetLocalC128StateShape(&base, &total, &stride, &slots));
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(c128.data()));
  EXPECT_EQ(total, c128.size());
  EXPECT_EQ(stride, 256u);
  EXPECT_EQ(slots, 16u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(ExecutorConnectorFakeTest, RegisterC4StatePoolAndQuery) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  std::vector<uint8_t> c4(1024, 0);
  ASSERT_TRUE(conn.RegisterC4StatePool(c4.data(), c4.size(), /*slot_stride=*/128, /*slot_num=*/8).OK());

  uint64_t base = 0, total = 0;
  size_t stride = 0, slots = 0;
  ASSERT_TRUE(conn.GetLocalC4StateShape(&base, &total, &stride, &slots));
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(c4.data()));
  EXPECT_EQ(total, c4.size());
  EXPECT_EQ(stride, 128u);
  EXPECT_EQ(slots, 8u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(ExecutorConnectorFakeTest, RegisterC4IndexerStatePoolAndQuery) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  std::vector<uint8_t> c4i(512, 0);
  ASSERT_TRUE(conn.RegisterC4IndexerStatePool(c4i.data(), c4i.size(), /*slot_stride=*/64, /*slot_num=*/8).OK());

  uint64_t base = 0, total = 0;
  size_t stride = 0, slots = 0;
  ASSERT_TRUE(conn.GetLocalC4IndexerStateShape(&base, &total, &stride, &slots));
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(c4i.data()));
  EXPECT_EQ(total, c4i.size());
  EXPECT_EQ(stride, 64u);
  EXPECT_EQ(slots, 8u);
  ASSERT_TRUE(conn.Shutdown().OK());
}

TEST_F(ExecutorConnectorFakeTest, SwaPoolShapeFalseBeforeRegister) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  uint64_t base = 0, total = 0;
  size_t bs = 0, nb = 0;
  EXPECT_FALSE(conn.GetLocalSwaPoolShape(&base, &total, &bs, &nb));
  EXPECT_FALSE(conn.GetLocalC128StateShape(&base, &total, &bs, &nb));
  EXPECT_FALSE(conn.GetLocalC4StateShape(&base, &total, &bs, &nb));
  EXPECT_FALSE(conn.GetLocalC4IndexerStateShape(&base, &total, &bs, &nb));
}

TEST_F(ExecutorConnectorFakeTest, RegisterAuxPoolsRejectedBeforeInitialize) {
  MooncakeExecutorConnector conn;  // never initialized
  std::vector<uint8_t> buf(256, 0);
  EXPECT_FALSE(conn.RegisterSwaPool(buf.data(), buf.size(), 64, 4).OK());
  EXPECT_FALSE(conn.RegisterC128StatePool(buf.data(), buf.size(), 64, 4).OK());
  EXPECT_FALSE(conn.RegisterC4StatePool(buf.data(), buf.size(), 64, 4).OK());
  EXPECT_FALSE(conn.RegisterC4IndexerStatePool(buf.data(), buf.size(), 64, 4).OK());
}

TEST_F(ExecutorConnectorFakeTest, RegisterAuxPoolsRejectsInvalidArgs) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  EXPECT_FALSE(conn.RegisterSwaPool(nullptr, 0, 64, 4).OK());
  EXPECT_FALSE(conn.RegisterC128StatePool(nullptr, 0, 64, 4).OK());
  EXPECT_FALSE(conn.RegisterC4StatePool(nullptr, 0, 64, 4).OK());
  EXPECT_FALSE(conn.RegisterC4IndexerStatePool(nullptr, 0, 64, 4).OK());
  // Null with nonzero size is also rejected.
  std::vector<uint8_t> buf(256, 0);
  EXPECT_FALSE(conn.RegisterSwaPool(nullptr, buf.size(), 64, 4).OK());
}

TEST_F(ExecutorConnectorFakeTest, SetIpcFuncWrapperWiresAuxPoolQueryFns) {
  MooncakeExecutorConnector conn;
  ASSERT_TRUE(conn.Initialize(ExecConfig("decode0", 0, 21000)).OK());
  std::vector<uint8_t> swa(512, 0), c128(1024, 0);
  ASSERT_TRUE(conn.RegisterSwaPool(swa.data(), swa.size(), 128, 4).OK());
  ASSERT_TRUE(conn.RegisterC128StatePool(c128.data(), c128.size(), 256, 4).OK());

  IpcFuncWrapper ipc;
  conn.SetIpcFuncWrapper(&ipc);
  ASSERT_TRUE(static_cast<bool>(ipc.kv_query_fn_));

  // pool_type 1 = SWA, 2 = c128 state.
  uint64_t base = 0, total = 0, bs = 0, nb = 0, nl = 0;
  ASSERT_TRUE(ipc.PdV2GetKvPoolBaseVa(/*rank=*/0, /*pool_type=*/1, &base, &total, &bs, &nb, &nl).OK());
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(swa.data()));
  EXPECT_EQ(bs, 128u);

  ASSERT_TRUE(ipc.PdV2GetKvPoolBaseVa(0, /*pool_type=*/2, &base, &total, &bs, &nb, &nl).OK());
  EXPECT_EQ(base, reinterpret_cast<uint64_t>(c128.data()));
  EXPECT_EQ(bs, 256u);

  // Unregistered pool type -> not registered.
  EXPECT_FALSE(ipc.PdV2GetKvPoolBaseVa(0, /*pool_type=*/3, &base, &total, &bs, &nb, &nl).OK());
}

}  // namespace mooncake_backend
}  // namespace pd_v2
}  // namespace ksana_llm
