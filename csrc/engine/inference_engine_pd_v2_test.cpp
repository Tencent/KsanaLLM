/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "batch_scheduler/event_driven_scheduler/schedule_hook_manager.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "configure/model_structures.h"
#include "engine/inference_engine.h"
#include "ipc/ipc_func_wrapper.h"
#include "pd_v2/configure/pd_v2_runtime_config.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "utils/channel.h"
#include "utils/request.h"
#include "utils/status.h"

namespace ksana_llm {
namespace {

// Programmable connector stub. Every knob mirrors one boot-time query
// RegisterPdV2DecodeHook makes while it builds this node's DecodeStagePlacement,
// so a test can reproduce a specific executor state (pool not registered yet,
// non-uniform layer table, SWA/compressor pools present, ...) without a backend .so.
class StubPdV2Connector : public pd_v2::PdV2ConnectorInterface {
 public:
  Status Initialize(const pd_v2::PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }
  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  bool CanAccept(uint64_t, uint32_t) override { return true; }
  Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&,
                              const pd_v2::SamplingConfigWire&, const pd_v2::DecodeTopologyLite&,
                              pd_v2::PdRequestCompleteCb, void*) override {
    return Status();
  }
  Status Release(uint64_t) override { return Status(); }
  void RegisterIncomingHook(pd_v2::PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string&, uint64_t, pd_v2::PdCompleteStatus, const std::vector<int>&,
                             const pd_v2::PeerHealth&, const pd_v2::PdPrefillMetrics&) override {
    return Status();
  }

  Status GetKvBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_total_bytes) override {
    ++kv_va_calls_;
    // Emulate the boot-order race: the executor's RegisterKvPool has not run
    // yet for the first `kv_va_zero_until_call_` queries.
    const uint64_t va = (kv_va_calls_ <= kv_va_zero_until_call_) ? 0 : (kKvVaBase + 0x1000ULL * rank);
    if (out_base_va) *out_base_va = va;
    if (out_total_bytes) *out_total_bytes = va == 0 ? 0 : 4096;
    return kv_va_status_;
  }

  bool GetLocalKvPoolShape(uint64_t* out_base_va, uint64_t* out_total_bytes, size_t* out_block_size,
                           size_t* out_num_blocks, size_t* out_num_layers) const override {
    if (!pool_shape_ok_) return false;
    if (out_base_va) *out_base_va = kKvVaBase;
    if (out_total_bytes) *out_total_bytes = block_size_ * 8;
    if (out_block_size) *out_block_size = block_size_;
    if (out_num_blocks) *out_num_blocks = 8;
    if (out_num_layers) *out_num_layers = num_layers_;
    return true;
  }

  bool GetLocalKvLayerOffsets(std::vector<uint64_t>* out) const override {
    if (layer_offsets_.empty()) return false;
    if (out) *out = layer_offsets_;
    return true;
  }

  Status GetSwaBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_total_bytes) override {
    if (swa_base_ == 0) return Status(RET_RUNTIME_FAILED, "no swa pool");
    if (out_base_va) *out_base_va = swa_base_ + 0x100ULL * rank;
    if (out_total_bytes) *out_total_bytes = 2048;
    return Status();
  }

  Status GetC128StateBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_stride) override {
    if (c128_base_ == 0) return Status(RET_RUNTIME_FAILED, "no c128 pool");
    if (out_base_va) *out_base_va = c128_base_ + 0x100ULL * rank;
    if (out_stride) *out_stride = 512;
    return Status();
  }

  Status GetC4StateBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_stride) override {
    if (c4_base_ == 0) return Status(RET_RUNTIME_FAILED, "no c4 pool");
    if (out_base_va) *out_base_va = c4_base_ + 0x100ULL * rank;
    if (out_stride) *out_stride = 256;
    return Status();
  }

  Status GetC4IndexerStateBufferVa(int rank, uint64_t* out_base_va, uint64_t* out_stride) override {
    if (c4_indexer_base_ == 0) return Status(RET_RUNTIME_FAILED, "no c4 indexer pool");
    if (out_base_va) *out_base_va = c4_indexer_base_ + 0x100ULL * rank;
    if (out_stride) *out_stride = 128;
    return Status();
  }

  void SetCachedDecodeTopology(pd_v2::DecodeTopologyLite topology) override {
    cached_topology_ = std::move(topology);
    cached_topology_set_ = true;
  }

  static constexpr uint64_t kKvVaBase = 0x7f0000000000ULL;

  // Knobs.
  Status kv_va_status_;
  int kv_va_zero_until_call_ = 0;
  bool pool_shape_ok_ = true;
  size_t block_size_ = 8192;
  size_t num_layers_ = 4;
  std::vector<uint64_t> layer_offsets_;
  uint64_t swa_base_ = 0;
  uint64_t c128_base_ = 0;
  uint64_t c4_base_ = 0;
  uint64_t c4_indexer_base_ = 0;

  // Observations.
  int kv_va_calls_ = 0;
  bool cached_topology_set_ = false;
  pd_v2::DecodeTopologyLite cached_topology_;
};

// `-fno-access-control` (cmake/base.cmake) lets the tests drive the private
// pd_v2 bootstrap members directly, so no production seam is needed.
class InferenceEnginePdV2Test : public ::testing::Test {
 protected:
  void SetUp() override {
    env_ = std::make_shared<Environment>();
    base_cfg_ = std::make_shared<BaseModelConfig>();
    base_cfg_->num_layer = 8;
    env_->SetBaseModelConfig(base_cfg_);
    SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  }

  void SetPipeline(int world_size, int node_rank, int16_t lower, int16_t upper, int16_t nextn_lo = -1,
                   int16_t nextn_hi = -1) {
    PipelineConfig pipeline;
    pipeline.world_size = world_size;
    pipeline.node_rank = node_rank;
    pipeline.lower_layer_idx = lower;
    pipeline.upper_layer_idx = upper;
    pipeline.lower_nextn_layer_idx = nextn_lo;
    pipeline.upper_nextn_layer_idx = nextn_hi;
    env_->SetPipelineConfig(pipeline);
  }

  // Builds the engine against the current pipeline config. tp/attn_dp drive
  // GlobalContext, which RegisterPdV2DecodeHook reads for world_size/node_rank.
  void MakeEngine(size_t tensor_parallel_size = 2, size_t attn_data_parallel_size = 1) {
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(tensor_parallel_size, attn_data_parallel_size,
                                                       /*max_multi_batch_size=*/1, env_);
    context_->global->InitDistributedConfig();
    engine_ = std::make_unique<InferenceEngine>(request_queue_, env_, context_);
  }

  void SetPdV2RuntimeRole(GroupRole role, bool is_pd_v2 = true) {
    PdV2RuntimeConfig cfg;
    cfg.is_pd_v2 = is_pd_v2;
    cfg.group_role = role;
    cfg.cluster_name = "test_cluster";
    cfg.inference_addr = "127.0.0.1:7001";
    cfg.metadata_addr = "P2PHANDSHAKE";
    env_->SetPdV2RuntimeConfig(cfg);
  }

  pd_v2::PdV2ConnectorConfig MakeConnectorConfig(uint32_t attn_tp_decode) {
    pd_v2::PdV2ConnectorConfig pd_cfg;
    pd_cfg.cluster_name = "test_cluster";
    pd_cfg.inference_addr = "127.0.0.1:7001";
    pd_cfg.engine.attn_tp_decode = attn_tp_decode;
    pd_cfg.engine.local_complete_threshold = 16;
    return pd_cfg;
  }

  // Runs the Decode chief bootstrap. world_size==1 makes
  // SynchronizeDecodeTopology short-circuit to a single local stage, so the
  // whole placement-building body runs with no ControlChannel.
  Status RunDecodeHook(uint32_t attn_tp_decode = 2) {
    stub_ = std::make_shared<StubPdV2Connector>();
    engine_->pd_v2_connector_ = stub_;
    hook_manager_ = std::make_shared<ScheduleHookManager>();
    return engine_->RegisterPdV2DecodeHook(/*schedule_processor=*/nullptr, hook_manager_,
                                           MakeConnectorConfig(attn_tp_decode));
  }

  const pd_v2::DecodeStagePlacementLite& LocalStage() const {
    EXPECT_TRUE(stub_->cached_topology_set_);
    EXPECT_EQ(stub_->cached_topology_.stages.size(), 1u);
    return stub_->cached_topology_.stages.front();
  }

  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue_;
  std::shared_ptr<Environment> env_;
  std::shared_ptr<BaseModelConfig> base_cfg_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<InferenceEngine> engine_;
  std::shared_ptr<StubPdV2Connector> stub_;
  std::shared_ptr<ScheduleHookManager> hook_manager_;
};

// ---------------------------------------------------------------------------
// RegisterPdV2DecodeHook — Decode chief stage placement
// ---------------------------------------------------------------------------

TEST_F(InferenceEnginePdV2Test, DecodeHookPublishesLayerRangeAndPerRankKvVa) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  ASSERT_TRUE(RunDecodeHook(/*attn_tp_decode=*/2).OK());

  const auto& stage = LocalStage();
  EXPECT_EQ(stage.stage_idx, 0u);
  EXPECT_EQ(stage.layer_lo, 0u);
  EXPECT_EQ(stage.layer_hi, 3u);
  EXPECT_EQ(stage.node_layer_num, 4u);
  EXPECT_EQ(stage.inference_addr, "127.0.0.1:7001");
  ASSERT_EQ(stage.kv_pool_base_va.size(), 2u);
  EXPECT_EQ(stage.kv_pool_base_va[0], StubPdV2Connector::kKvVaBase);
  EXPECT_EQ(stage.kv_pool_base_va[1], StubPdV2Connector::kKvVaBase + 0x1000ULL);
  EXPECT_EQ(stub_->cached_topology_.attn_tp_decode, 2u);
  // The hook must be wired into the EDS chain, not just built.
  EXPECT_EQ(hook_manager_->hooks_.size(), 1u);
}

TEST_F(InferenceEnginePdV2Test, DecodeHookCountsNextnLayersInNodeLayerNum) {
  // PP stage holding main layers 4..6 plus one local nextn layer.
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/4, /*upper=*/6, /*nextn_lo=*/7, /*nextn_hi=*/7);
  MakeEngine();
  ASSERT_TRUE(RunDecodeHook(/*attn_tp_decode=*/1).OK());

  const auto& stage = LocalStage();
  EXPECT_EQ(stage.layer_lo, 4u);
  EXPECT_EQ(stage.layer_hi, 6u);
  EXPECT_EQ(stage.nextn_lo, 7u);
  EXPECT_EQ(stage.nextn_hi, 7u);
  EXPECT_EQ(stage.node_layer_num, 4u);  // 3 main + 1 nextn
}

TEST_F(InferenceEnginePdV2Test, DecodeHookFallsBackToWholeModelWhenPipelineUnsynced) {
  // lower/upper still -1 (layer sync has not run) → advertise the whole model.
  // The whole-model pool must own every layer, so num_layer matches the stub's
  // pool num_layers; otherwise the single-stage span check rejects it.
  base_cfg_->num_layer = 4;
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/-1, /*upper=*/-1);
  MakeEngine();
  ASSERT_TRUE(RunDecodeHook(/*attn_tp_decode=*/1).OK());

  const auto& stage = LocalStage();
  EXPECT_EQ(stage.layer_lo, 0u);
  EXPECT_EQ(stage.layer_hi, base_cfg_->num_layer - 1);
  // ComputeNodeLayerNum returns 0 for an unsynced range; the pool shape's
  // num_layers must fill it in, otherwise Prefill cannot address this stage.
  EXPECT_EQ(stage.node_layer_num, 4u);
}

TEST_F(InferenceEnginePdV2Test, DecodeHookPrefersPerLayerOffsetTableOverUniformStride) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  stub_ = nullptr;
  auto stub = std::make_shared<StubPdV2Connector>();
  // DSv4-shaped non-uniform layout: per-layer sizes 0 / 1024 / 41216 do not
  // share any single stride, so block_size / num_layers would misaddress.
  stub->block_size_ = 42240;
  stub->num_layers_ = 4;
  stub->layer_offsets_ = {0, 0, 1024, 42240, 42240};
  engine_->pd_v2_connector_ = stub;
  stub_ = stub;
  hook_manager_ = std::make_shared<ScheduleHookManager>();
  ASSERT_TRUE(engine_->RegisterPdV2DecodeHook(nullptr, hook_manager_, MakeConnectorConfig(1)).OK());

  const auto& stage = LocalStage();
  EXPECT_EQ(stage.block_size, 42240u);
  EXPECT_EQ(stage.layer_offsets, std::vector<uint64_t>({0, 0, 1024, 42240, 42240}));
  // element_size must be zeroed so every `!= 0`-guarded uniform-stride path
  // (validators + dispatcher) stays disabled.
  EXPECT_EQ(stub_->cached_topology_.element_size, 0u);
}

TEST_F(InferenceEnginePdV2Test, DecodeHookUsesUniformStrideWhenNoOffsetTable) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  ASSERT_TRUE(RunDecodeHook(/*attn_tp_decode=*/1).OK());  // stub publishes no table

  const auto& stage = LocalStage();
  EXPECT_EQ(stage.block_size, 8192u);
  EXPECT_TRUE(stage.layer_offsets.empty());
  EXPECT_EQ(stub_->cached_topology_.element_size, 8192u / 4u);
}

TEST_F(InferenceEnginePdV2Test, DecodeHookLeavesBlockSizeZeroWhenPoolShapeUnavailable) {
  // Regression guard: a missing GetLocalKvPoolShape override once shipped
  // block_size=0, which silently stacked every block of every request on
  // block 0 (wrong tokens, no error). The stage must NOT claim a made-up
  // stride — Prefill's dispatcher drops an unaddressable stage instead.
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  stub_ = std::make_shared<StubPdV2Connector>();
  stub_->pool_shape_ok_ = false;
  engine_->pd_v2_connector_ = stub_;
  hook_manager_ = std::make_shared<ScheduleHookManager>();
  ASSERT_TRUE(engine_->RegisterPdV2DecodeHook(nullptr, hook_manager_, MakeConnectorConfig(1)).OK());

  const auto& stage = LocalStage();
  EXPECT_EQ(stage.block_size, 0u);
  EXPECT_EQ(stub_->cached_topology_.element_size, 0u);
  EXPECT_EQ(stage.node_layer_num, 4u);  // still from the pipeline range
}

TEST_F(InferenceEnginePdV2Test, DecodeHookRetriesUntilKvPoolIsRegistered) {
  // GetKvBufferVa answers 0 twice (executor RegisterKvPool has not run yet),
  // then succeeds. The bounded outer retry must pick up the real VA rather
  // than baking a zero base VA into the cached topology for process lifetime.
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  stub_ = std::make_shared<StubPdV2Connector>();
  stub_->kv_va_zero_until_call_ = 2;
  engine_->pd_v2_connector_ = stub_;
  hook_manager_ = std::make_shared<ScheduleHookManager>();
  ASSERT_TRUE(engine_->RegisterPdV2DecodeHook(nullptr, hook_manager_, MakeConnectorConfig(1)).OK());

  EXPECT_EQ(stub_->kv_va_calls_, 3);
  ASSERT_EQ(LocalStage().kv_pool_base_va.size(), 1u);
  EXPECT_EQ(LocalStage().kv_pool_base_va[0], StubPdV2Connector::kKvVaBase);
}

TEST_F(InferenceEnginePdV2Test, DecodeHookGathersSwaAndCompressorTargetsPerRank) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  stub_ = std::make_shared<StubPdV2Connector>();
  stub_->swa_base_ = 0x100000000ULL;
  stub_->c128_base_ = 0x200000000ULL;
  stub_->c4_base_ = 0x300000000ULL;
  stub_->c4_indexer_base_ = 0x400000000ULL;
  engine_->pd_v2_connector_ = stub_;
  hook_manager_ = std::make_shared<ScheduleHookManager>();
  ASSERT_TRUE(engine_->RegisterPdV2DecodeHook(nullptr, hook_manager_, MakeConnectorConfig(2)).OK());

  const auto& stage = LocalStage();
  ASSERT_EQ(stage.state_targets.size(), 2u);
  for (uint32_t r = 0; r < 2; ++r) {
    const auto& st = stage.state_targets[r];
    EXPECT_EQ(st.swa_kv_pool_base_va, 0x100000000ULL + 0x100ULL * r);
    EXPECT_EQ(st.c128_state_base_va, 0x200000000ULL + 0x100ULL * r);
    EXPECT_EQ(st.c128_slot_stride_bytes, 512u);
    EXPECT_EQ(st.c4_state_base_va, 0x300000000ULL + 0x100ULL * r);
    EXPECT_EQ(st.c4_slot_stride_bytes, 256u);
    EXPECT_EQ(st.c4_indexer_state_base_va, 0x400000000ULL + 0x100ULL * r);
    EXPECT_EQ(st.c4_indexer_slot_stride_bytes, 128u);
    // The per-request slot is chosen at submit time, never at boot.
    EXPECT_EQ(st.decode_compressor_slot_id, -1);
  }
}

// attn_DP > 1: the cached topology must carry every decode device's pools (indexed
// by device_id) so BuildPrefillRequest can slice out the request's DP group.
// Gathering only attn_tp ranks would address every group at DP group 0's pools.
TEST_F(InferenceEnginePdV2Test, DecodeHookGathersEveryDpGroupsRanks) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine(/*tensor_parallel_size=*/4, /*attn_data_parallel_size=*/2);
  stub_ = std::make_shared<StubPdV2Connector>();
  stub_->swa_base_ = 0x100000000ULL;
  engine_->pd_v2_connector_ = stub_;
  hook_manager_ = std::make_shared<ScheduleHookManager>();
  ASSERT_TRUE(engine_->RegisterPdV2DecodeHook(nullptr, hook_manager_, MakeConnectorConfig(2)).OK());

  const auto& stage = LocalStage();
  EXPECT_EQ(stub_->cached_topology_.attn_tp_decode, 2u);
  ASSERT_EQ(stage.kv_pool_base_va.size(), 4u);
  ASSERT_EQ(stage.state_targets.size(), 4u);
  for (uint32_t dev = 0; dev < 4; ++dev) {
    EXPECT_EQ(stage.kv_pool_base_va[dev], StubPdV2Connector::kKvVaBase + 0x1000ULL * dev);
    EXPECT_EQ(stage.state_targets[dev].swa_kv_pool_base_va, 0x100000000ULL + 0x100ULL * dev);
  }
}

TEST_F(InferenceEnginePdV2Test, DecodeHookLeavesStateTargetsDefaultForNonV4Models) {
  // No SWA / compressor pools registered → every Get*BufferVa fails →
  // state_targets stay zeroed and the dispatcher skips them.
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  ASSERT_TRUE(RunDecodeHook(/*attn_tp_decode=*/1).OK());

  const auto& stage = LocalStage();
  ASSERT_EQ(stage.state_targets.size(), 1u);
  EXPECT_EQ(stage.state_targets[0].swa_kv_pool_base_va, 0u);
  EXPECT_EQ(stage.state_targets[0].c128_state_base_va, 0u);
  EXPECT_EQ(stage.state_targets[0].c4_state_base_va, 0u);
  EXPECT_EQ(stage.state_targets[0].c4_indexer_state_base_va, 0u);
}

TEST_F(InferenceEnginePdV2Test, DecodeHookTreatsZeroAttnTpAsOne) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  ASSERT_TRUE(RunDecodeHook(/*attn_tp_decode=*/0).OK());

  EXPECT_EQ(stub_->cached_topology_.attn_tp_decode, 1u);
  EXPECT_EQ(LocalStage().kv_pool_base_va.size(), 1u);
}

// ---------------------------------------------------------------------------
// SyncPdV2DecodeTopologyWorker / SyncPdV2PrefillWorker — PP worker guards
// ---------------------------------------------------------------------------

TEST_F(InferenceEnginePdV2Test, DecodeTopologyWorkerNoopsOnStandaloneNode) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::DECODE);
  // No ipc_func_wrapper_/coordinator wired: the standalone guard must return
  // before the missing-dependency error.
  EXPECT_TRUE(engine_->SyncPdV2DecodeTopologyWorker().OK());
}

TEST_F(InferenceEnginePdV2Test, DecodeTopologyWorkerNoopsOnChief) {
  SetPipeline(/*world_size=*/2, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::DECODE);
  // node_rank 0 reports its stage from RegisterPdV2DecodeHook instead.
  EXPECT_TRUE(engine_->SyncPdV2DecodeTopologyWorker().OK());
}

TEST_F(InferenceEnginePdV2Test, DecodeTopologyWorkerNoopsForPrefillRole) {
  SetPipeline(/*world_size=*/2, /*node_rank=*/1, /*lower=*/4, /*upper=*/7);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::PREFILL);
  EXPECT_TRUE(engine_->SyncPdV2DecodeTopologyWorker().OK());
}

TEST_F(InferenceEnginePdV2Test, DecodeTopologyWorkerFailsLoudWithoutIpcOrCoordinator) {
  SetPipeline(/*world_size=*/2, /*node_rank=*/1, /*lower=*/4, /*upper=*/7);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::DECODE);
  // A Decode PP worker that cannot report its stage would hang the chief's
  // all-gather for 300s; it must surface an error at boot instead.
  Status s = engine_->SyncPdV2DecodeTopologyWorker();
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("cannot report topology"), std::string::npos);
}

TEST_F(InferenceEnginePdV2Test, PrefillWorkerRelayNoopsOnStandaloneNode) {
  SetPipeline(/*world_size=*/1, /*node_rank=*/0, /*lower=*/0, /*upper=*/3);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::PREFILL);
  engine_->SyncPdV2PrefillWorker();
  EXPECT_EQ(engine_->pd_v2_prefill_worker_completion_, nullptr);
}

TEST_F(InferenceEnginePdV2Test, PrefillWorkerRelayNoopsForDecodeRole) {
  SetPipeline(/*world_size=*/2, /*node_rank=*/1, /*lower=*/4, /*upper=*/7);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::DECODE);
  engine_->SyncPdV2PrefillWorker();
  EXPECT_EQ(engine_->pd_v2_prefill_worker_completion_, nullptr);
}

TEST_F(InferenceEnginePdV2Test, PrefillWorkerRelayNoopsWhenPdV2Disabled) {
  SetPipeline(/*world_size=*/2, /*node_rank=*/1, /*lower=*/4, /*upper=*/7);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::PREFILL, /*is_pd_v2=*/false);
  engine_->SyncPdV2PrefillWorker();
  EXPECT_EQ(engine_->pd_v2_prefill_worker_completion_, nullptr);
}

TEST_F(InferenceEnginePdV2Test, PrefillWorkerRelaySkippedWithoutIpcOrCoordinator) {
  SetPipeline(/*world_size=*/2, /*node_rank=*/1, /*lower=*/4, /*upper=*/7);
  MakeEngine();
  SetPdV2RuntimeRole(GroupRole::PREFILL);
  engine_->SyncPdV2PrefillWorker();
  // Cannot relay without both deps; must not build a half-wired completion.
  EXPECT_EQ(engine_->pd_v2_prefill_worker_completion_, nullptr);
}

}  // namespace
}  // namespace ksana_llm
