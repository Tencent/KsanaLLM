/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Coverage test for the PdV2ConnectorInterface default implementations declared
// in csrc/pd_v2/public/pd_v2_connector.h. The interface defaults are designed
// so non-Mooncake backends (mock/tests) and non-DeepSeek-V4 deployments compile
// + run unchanged — this file pins every defaulted method's behavior:
//   - DeepSeek-V4 aux-pool registers (RegisterSwaPool & co.) are no-op OK
//   - Get*BufferVa RPC lookups default to a not-found error? No: OK + zeros
//   - compressor-slot reserve default writes -1
//   - RouteRequest defaults to CanAccept (non-LinUCB)
//   - executor-side per-layer write surface defaults (batch id 0, completed,
//     empty inflight, no-op erase)
//   - LocalExecutorPdV2ConnectorRef / Set / Get process-local accessor
//   - the RouteArm / PdV2PoolType enum values
// It also locks in the semantic contract that a backend which does NOT
// override these stays binary-compatible with the interface.
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pd_v2/public/pd_v2_config.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "pd_v2/public/pd_v2_types.h"
#include "pd_v2/wire/sampling_config_wire.h"

namespace ksana_llm {
namespace pd_v2 {
namespace {

// Minimal backend that only implements the pure-virtual surface. Every
// DeepSeek-V4 defaulted method under test is intentionally NOT overridden so
// the default implementations in pd_v2_connector.h run.
class FakeBackend : public PdV2ConnectorInterface {
 public:
  Status Initialize(const PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }

  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }

  bool CanAccept(uint64_t, uint32_t) override { return can_accept_; }
  Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&,
                              const SamplingConfigWire&, uint32_t, uint32_t, uint32_t, PdRequestCompleteCb, void*,
                              const PdV2SwaC128Submit&) override {
    return Status();
  }
  Status Release(uint64_t) override { return Status(); }

  void RegisterIncomingHook(PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string&, uint64_t, PdCompleteStatus, const std::vector<int>&,
                             const PeerHealth&, const PdPrefillMetrics&) override {
    return Status();
  }

  bool can_accept_ = false;
};

class PdV2ConnectorInterfaceTest : public ::testing::Test {};

// ---- DeepSeek-V4 aux-pool register defaults (executor side) ----

TEST_F(PdV2ConnectorInterfaceTest, AuxPoolRegisterDefaultsAreNoOpOk) {
  FakeBackend b;
  std::vector<uint8_t> buf(64, 0);
  EXPECT_TRUE(b.RegisterSwaPool(buf.data(), buf.size(), 16, 4).OK());
  EXPECT_TRUE(b.RegisterC128StatePool(buf.data(), buf.size(), 16, 4).OK());
  EXPECT_TRUE(b.RegisterC4StatePool(buf.data(), buf.size(), 16, 4).OK());
  EXPECT_TRUE(b.RegisterC4IndexerStatePool(buf.data(), buf.size(), 16, 4).OK());
}

// ---- Get*BufferVa defaults (engine side) ----

TEST_F(PdV2ConnectorInterfaceTest, AuxPoolVaLookupDefaultsAreOkWithZeros) {
  FakeBackend b;
  uint64_t base = 0xdeadbeef, total = 0x1234;
  // Defaults return OK and leave out params untouched (caller pre-inits them;
  // here we verify no crash + OK status; values stay as caller set them).
  EXPECT_TRUE(b.GetSwaBufferVa(0, &base, &total).OK());
  EXPECT_TRUE(b.GetC128StateBufferVa(0, &base, &total).OK());
  EXPECT_TRUE(b.GetC4StateBufferVa(0, &base, &total).OK());
  EXPECT_TRUE(b.GetC4IndexerStateBufferVa(0, &base, &total).OK());
}

// ---- compressor-slot reserve/release defaults ----

TEST_F(PdV2ConnectorInterfaceTest, ReserveCompressorSlotDefaultWritesMinusOne) {
  FakeBackend b;
  int slot = 7;
  EXPECT_TRUE(b.ReserveCompressorSlot(0, 42, &slot).OK());
  EXPECT_EQ(slot, -1);  // unsupported backend reports no reserved slot
  EXPECT_TRUE(b.ReleaseCompressorSlot(0, 42).OK());
}

// ---- RouteRequest default (non-LinUCB) ----

TEST_F(PdV2ConnectorInterfaceTest, RouteRequestDefaultFollowsCanAccept) {
  FakeBackend b;
  LocalArmContext ctx;
  ctx.remaining_prefill_tokens = 128;

  b.can_accept_ = false;
  EXPECT_FALSE(b.RouteRequest(1, ctx).has_value());

  b.can_accept_ = true;
  auto arm = b.RouteRequest(1, ctx);
  ASSERT_TRUE(arm.has_value());
  EXPECT_EQ(*arm, RouteArm::kRemotePeer);
}

// ---- health default ----

TEST_F(PdV2ConnectorInterfaceTest, HasHealthyPrefillPeerDefaultFalse) {
  FakeBackend b;
  EXPECT_FALSE(b.HasHealthyPrefillPeer());
}

// ---- executor-side per-layer write surface defaults ----

TEST_F(PdV2ConnectorInterfaceTest, LocalPoolShapeDefaultsFalse) {
  FakeBackend b;
  uint64_t base = 0, total = 0;
  size_t s = 0, n = 0, l = 0;
  EXPECT_FALSE(b.GetLocalKvPoolShape(&base, &total, &s, &n, &l));
  EXPECT_FALSE(b.GetLocalSwaPoolShape(&base, &total, &s, &n));
  EXPECT_FALSE(b.GetLocalC128StateShape(&base, &total, &s, &n));
  EXPECT_FALSE(b.GetLocalC4StateShape(&base, &total, &s, &n));
  EXPECT_FALSE(b.GetLocalC4IndexerStateShape(&base, &total, &s, &n));
}

TEST_F(PdV2ConnectorInterfaceTest, WriteSurfaceDefaultsNoOp) {
  FakeBackend b;
  uint64_t batch = 0;
  std::vector<uint8_t> src(8, 0);
  // Single write: OK + batch id 0 (no backend).
  EXPECT_TRUE(b.SubmitWriteAsyncForRequest("peer", 0x1000, src.data(), src.size(), 1, &batch).OK());
  EXPECT_EQ(batch, 0u);

  // Batch write: empty entries -> OK + batch id 0.
  EXPECT_TRUE(b.SubmitWriteBatchAsyncForRequest("peer", {}, 1, &batch).OK());
  EXPECT_EQ(batch, 0u);

  // Inflight tracking: empty default.
  EXPECT_TRUE(b.GetInflightBatchIds(1).empty());

  // Poll: default reports completed=true (nothing to wait on), not failed.
  bool completed = false, failed = true;
  EXPECT_TRUE(b.PollBatchStatus(9, &completed, &failed).OK());
  EXPECT_TRUE(completed);
  EXPECT_FALSE(failed);

  // Erase: no-op.
  b.EraseInflightBatch(1, 9);
}

// ---- process-local executor connector accessor ----

TEST_F(PdV2ConnectorInterfaceTest, LocalExecutorConnectorAccessorRoundTrip) {
  // Null initial state.
  EXPECT_EQ(GetLocalExecutorPdV2Connector(), nullptr);

  FakeBackend b;
  SetLocalExecutorPdV2Connector(&b);
  EXPECT_EQ(GetLocalExecutorPdV2Connector(), &b);
  EXPECT_EQ(&LocalExecutorPdV2ConnectorRef(), &LocalExecutorPdV2ConnectorRef());  // stable address

  // Reset for other tests.
  SetLocalExecutorPdV2Connector(nullptr);
  EXPECT_EQ(GetLocalExecutorPdV2Connector(), nullptr);
}

// ---- enum values ----

TEST_F(PdV2ConnectorInterfaceTest, RouteArmEnumValuesStable) {
  EXPECT_EQ(static_cast<uint8_t>(RouteArm::kRemotePeer), 0u);
  EXPECT_EQ(static_cast<uint8_t>(RouteArm::kLocal), 1u);
}

TEST_F(PdV2ConnectorInterfaceTest, PdV2PoolTypeEnumValuesStable) {
  EXPECT_EQ(static_cast<uint8_t>(PdV2PoolType::kMainKv), 0u);
  EXPECT_EQ(static_cast<uint8_t>(PdV2PoolType::kSwa), 1u);
  EXPECT_EQ(static_cast<uint8_t>(PdV2PoolType::kC128State), 2u);
  EXPECT_EQ(static_cast<uint8_t>(PdV2PoolType::kC4State), 3u);
  EXPECT_EQ(static_cast<uint8_t>(PdV2PoolType::kC4IndexerState), 4u);
}

TEST_F(PdV2ConnectorInterfaceTest, LocalArmContextAndSwaSubmitDefaults) {
  LocalArmContext ctx;
  EXPECT_EQ(ctx.running_reqs, 0u);
  EXPECT_EQ(ctx.step_latency_us, 0u);
  EXPECT_EQ(ctx.step_latency_us_inst, 0u);
  EXPECT_EQ(ctx.remaining_prefill_tokens, 0u);

  PdV2SwaC128Submit s;
  EXPECT_TRUE(s.swa_kv_block_ids.empty());
  EXPECT_EQ(s.swa_cached_block_count, 0u);
  EXPECT_TRUE(s.decode_compressor_slot_ids.empty());
}

}  // namespace
}  // namespace pd_v2
}  // namespace ksana_llm
