/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/inference_executor.h"

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <memory>
#include <string>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "configure/model_structures.h"
#include "device/device_utils.h"
#include "executor/executor_runtime.h"
#include "ipc/functions/create_block_manager.h"
#include "ipc/functions/pd_v2_compressor_slot.h"
#include "ipc/ipc_func_wrapper.h"
#include "models/base/base_model_config.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/configure/pd_v2_runtime_config.h"
#include "pd_v2/prefill/pd_v2_layer_event_tracker.h"
#include "pd_v2/public/pd_v2_connector.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

class FakePdV2Connector : public pd_v2::PdV2ConnectorInterface {
 public:
  Status Initialize(const pd_v2::PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }
  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  Status GetKvBufferVa(int, uint64_t* out_base_va, uint64_t* out_total_bytes) override {
    if (out_base_va != nullptr) {
      *out_base_va = 0;
    }
    if (out_total_bytes != nullptr) {
      *out_total_bytes = 0;
    }
    return Status();
  }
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
};

class InferenceExecutorPdV2BootstrapTest : public ::testing::Test {
 protected:
  void SetUp() override {
    saved_world_size_ = SaveEnv("WORLD_SIZE");
    saved_node_rank_ = SaveEnv("NODE_RANK");
    saved_ipc_name_ = SaveEnv("KSANA_IPC_NAME");
    setenv("WORLD_SIZE", "1", /*overwrite=*/1);
    setenv("NODE_RANK", "0", /*overwrite=*/1);

    static std::atomic<int> shm_counter{0};
    shm_name_ = "exec_pdv2_" + std::to_string(getpid()) + "_" + std::to_string(shm_counter.fetch_add(1));
    setenv("KSANA_IPC_NAME", shm_name_.c_str(), /*overwrite=*/1);
    shm_unlink(("/" + shm_name_).c_str());

    SetDevice(0);
    pd_v2::SetLocalExecutorPdV2Connector(nullptr);

    env_ = std::make_shared<Environment>();
    PipelineConfig pipeline;
    pipeline.world_size = 1;
    pipeline.node_rank = 0;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 3;
    env_->SetPipelineConfig(pipeline);

    base_cfg_ = std::make_shared<BaseModelConfig>();
    base_cfg_->num_layer = 4;
    env_->SetBaseModelConfig(base_cfg_);

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(/*tensor_parallel_size=*/1, /*attn_data_parallel_size=*/1,
                                                       /*max_multi_batch_size=*/1, env_);
    context_->global->InitDistributedConfig();

    ipc_ = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/-1,
                                            /*initialize_device=*/false, /*long_task_thread_num=*/4,
                                            /*initialize_ipc=*/false);
  }

  void TearDown() override {
    if (executor_ && executor_->pd_v2_layer_tracker_) {
      executor_->pd_v2_layer_tracker_->Cleanup();
    }
    executor_.reset();
    if (ipc_) {
      ipc_->Shutdown();
    }
    pd_v2::SetLocalExecutorPdV2Connector(nullptr);
    shm_unlink(("/" + shm_name_).c_str());
    RestoreEnv("WORLD_SIZE", saved_world_size_);
    RestoreEnv("NODE_RANK", saved_node_rank_);
    RestoreEnv("KSANA_IPC_NAME", saved_ipc_name_);
  }

  void MakeExecutor(int executor_id = 0) {
    executor_ = std::make_unique<InferenceExecutor>(executor_id, env_, context_);
    executor_->SetIpcFuncWrapper(ipc_);
    executor_->executor_runtime_ = std::make_shared<ExecutorRuntime>(env_, context_);
  }

  void EnablePdV2(GroupRole role) {
    PdV2RuntimeConfig cfg;
    cfg.is_pd_v2 = true;
    cfg.group_role = role;
    cfg.cluster_name = "test_cluster";
    cfg.inference_addr = "127.0.0.1:1";
    cfg.metadata_addr = "P2PHANDSHAKE";
    cfg.transfer_layer_chunk_size = transfer_layer_chunk_size_;
    env_->SetPdV2RuntimeConfig(cfg);
  }

  std::shared_ptr<FakePdV2Connector> InjectFakeConnector() {
    auto fake = std::make_shared<FakePdV2Connector>();
    executor_->pd_v2_connector_ = fake;
    return fake;
  }

  std::shared_ptr<CreateBlockManagerCallable> CbmCallable() {
    return ipc_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<CreateBlockManagerCallable>(
        IPC_FUNC_CREATE_BLOCK_ALLOCATOR);
  }

  std::shared_ptr<PdV2CompressorSlotCallable> SlotCallable() {
    return ipc_->GetIpcFuncProxy()->GetSharedIpcFuncCallable<PdV2CompressorSlotCallable>(
        IPC_FUNC_PD_V2_COMPRESSOR_SLOT);
  }

  static std::string SaveEnv(const char* key) {
    const char* v = std::getenv(key);
    return v ? std::string(v) : std::string();
  }

  static void RestoreEnv(const char* key, const std::string& value) {
    if (value.empty()) {
      unsetenv(key);
    } else {
      setenv(key, value.c_str(), /*overwrite=*/1);
    }
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<IpcFuncWrapper> ipc_;
  std::shared_ptr<BaseModelConfig> base_cfg_;
  std::unique_ptr<InferenceExecutor> executor_;
  Dsv4AttnConfig dsv4_cfg_;
  uint32_t transfer_layer_chunk_size_ = 1;
  std::string shm_name_;
  std::string saved_world_size_;
  std::string saved_node_rank_;
  std::string saved_ipc_name_;
};

TEST_F(InferenceExecutorPdV2BootstrapTest, NoOpWhenNotPdV2) {
  MakeExecutor();
  executor_->BootstrapPdV2Connector();

  EXPECT_EQ(executor_->pd_v2_connector_, nullptr);
  EXPECT_EQ(pd_v2::GetLocalExecutorPdV2Connector(), nullptr);
  EXPECT_EQ(executor_->pd_v2_layer_tracker_, nullptr);
  EXPECT_EQ(executor_->pd_v2_kv_dispatcher_, nullptr);
  EXPECT_EQ(executor_->pd_v2_kv_barrier_, nullptr);
  EXPECT_EQ(CbmCallable()->pd_v2_connector_, nullptr);
}

TEST_F(InferenceExecutorPdV2BootstrapTest, DecodeRoleWiresConnectorWithoutPrefillKvWrite) {
  MakeExecutor();
  EnablePdV2(GroupRole::DECODE);
  auto fake = InjectFakeConnector();

  executor_->BootstrapPdV2Connector();

  EXPECT_EQ(executor_->pd_v2_connector_.get(), fake.get());
  EXPECT_EQ(pd_v2::GetLocalExecutorPdV2Connector(), fake.get());
  EXPECT_EQ(executor_->pd_v2_layer_tracker_, nullptr);
  EXPECT_EQ(executor_->pd_v2_kv_dispatcher_, nullptr);
  EXPECT_EQ(executor_->pd_v2_kv_barrier_, nullptr);
  EXPECT_EQ(executor_->model_runner_->epoch_req_capture_, nullptr);

  auto cbm = CbmCallable();
  ASSERT_NE(cbm, nullptr);
  EXPECT_EQ(cbm->pd_v2_connector_.get(), fake.get());
  EXPECT_EQ(cbm->env_for_pd_v2_.get(), env_.get());
  EXPECT_EQ(cbm->dp_group_id_, 0);
  EXPECT_EQ(cbm->device_idx_in_dp_group_, 0);
}

TEST_F(InferenceExecutorPdV2BootstrapTest, AttnDpCoordinatesForwardedToCreateBlockManager) {
  // Build the executor under the default tp=1 topology so the ctor creates a
  // DeviceContext(1) — a tp=4 DeviceContext would run CheckGpuP2PAccess over
  // ordinals 0..3 and abort on machines exposing fewer than 4 GPUs. The dp
  // coordinate math in BootstrapPdV2Connector only reads context_->global at
  // call time, so swapping in the tp=4/attn_dp=2 topology afterwards is enough.
  MakeExecutor(/*executor_id=*/0);
  context_->global = std::make_shared<GlobalContext>(/*tensor_parallel_size=*/4, /*attn_data_parallel_size=*/2,
                                                     /*max_multi_batch_size=*/1, env_);
  context_->global->InitDistributedConfig();
  executor_->executor_id_ = 3;
  EnablePdV2(GroupRole::DECODE);
  InjectFakeConnector();

  executor_->BootstrapPdV2Connector();

  auto cbm = CbmCallable();
  ASSERT_NE(cbm, nullptr);
  EXPECT_EQ(cbm->dp_group_id_, 1);
  EXPECT_EQ(cbm->device_idx_in_dp_group_, 1);
}

TEST_F(InferenceExecutorPdV2BootstrapTest, PrefillRoleWiresKvWriteInfraAndForcesDsv4WholeBlock) {
  base_cfg_->dsv4_attn = &dsv4_cfg_;
  transfer_layer_chunk_size_ = 4;
  MakeExecutor();
  EnablePdV2(GroupRole::PREFILL);
  auto fake = InjectFakeConnector();

  executor_->BootstrapPdV2Connector();

  EXPECT_EQ(pd_v2::GetLocalExecutorPdV2Connector(), fake.get());
  ASSERT_NE(executor_->pd_v2_layer_tracker_, nullptr);
  EXPECT_TRUE(executor_->pd_v2_layer_tracker_->IsActive());
  EXPECT_EQ(executor_->pd_v2_layer_tracker_.get(), Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance().get());
  ASSERT_NE(executor_->pd_v2_kv_dispatcher_, nullptr);
  EXPECT_EQ(executor_->pd_v2_kv_dispatcher_->deps_.transfer_layer_chunk_size, 0u);
  EXPECT_EQ(executor_->pd_v2_kv_dispatcher_->deps_.num_layers, 4u);
  EXPECT_EQ(executor_->pd_v2_kv_dispatcher_->deps_.connector, fake.get());
  ASSERT_NE(executor_->pd_v2_kv_barrier_, nullptr);
  EXPECT_TRUE(static_cast<bool>(executor_->model_runner_->epoch_req_capture_));
}

// The dispatcher's layer bounds must come from the pipeline config as it looks
// at real inference time, not at bootstrap time: under PP, BootstrapPdV2Connector
// runs before the layer all-gather, so the eager Deps values hold the whole-model
// fallback rather than this node's slice. These cases drive the provider lambda
// directly, the same way PdV2KvDispatcher::OnLayerComplete does on first fire.
TEST_F(InferenceExecutorPdV2BootstrapTest, LayerConfigProviderReadsPostSyncPipelineSlice) {
  MakeExecutor();
  EnablePdV2(GroupRole::PREFILL);
  InjectFakeConnector();
  executor_->BootstrapPdV2Connector();
  ASSERT_NE(executor_->pd_v2_kv_dispatcher_, nullptr);
  auto provider = executor_->pd_v2_kv_dispatcher_->deps_.layer_config_provider;
  ASSERT_TRUE(static_cast<bool>(provider));

  // Layer sync has landed since bootstrap: this node now owns layers 4..6.
  PipelineConfig synced;
  env_->GetPipelineConfig(synced);
  synced.lower_layer_idx = 4;
  synced.upper_layer_idx = 6;
  env_->SetPipelineConfig(synced);

  auto cfg = provider();
  EXPECT_TRUE(cfg.valid);
  EXPECT_EQ(cfg.num_layers, 3u);
  EXPECT_EQ(cfg.pf_lower_layer_idx, 4u);
  EXPECT_EQ(cfg.pf_upper_layer_idx, 6u);
  // lo > hi means "no nextn on this node".
  EXPECT_GT(cfg.pf_nextn_lo, cfg.pf_nextn_hi);
}

TEST_F(InferenceExecutorPdV2BootstrapTest, LayerConfigProviderCountsLocalNextnLayers) {
  MakeExecutor();
  EnablePdV2(GroupRole::PREFILL);
  InjectFakeConnector();
  executor_->BootstrapPdV2Connector();
  auto provider = executor_->pd_v2_kv_dispatcher_->deps_.layer_config_provider;
  ASSERT_TRUE(static_cast<bool>(provider));

  PipelineConfig synced;
  env_->GetPipelineConfig(synced);
  synced.lower_layer_idx = 0;
  synced.upper_layer_idx = 2;
  synced.lower_nextn_layer_idx = 3;
  synced.upper_nextn_layer_idx = 4;
  env_->SetPipelineConfig(synced);

  auto cfg = provider();
  EXPECT_TRUE(cfg.valid);
  EXPECT_EQ(cfg.num_layers, 5u);  // 3 main + 2 nextn
  EXPECT_EQ(cfg.pf_nextn_lo, 3u);
  EXPECT_EQ(cfg.pf_nextn_hi, 4u);
}

TEST_F(InferenceExecutorPdV2BootstrapTest, LayerConfigProviderStaysInvalidBeforeLayerSync) {
  MakeExecutor();
  EnablePdV2(GroupRole::PREFILL);
  InjectFakeConnector();
  executor_->BootstrapPdV2Connector();
  auto provider = executor_->pd_v2_kv_dispatcher_->deps_.layer_config_provider;
  ASSERT_TRUE(static_cast<bool>(provider));

  // Layer sync has not run: the dispatcher must keep its eager Deps values
  // instead of latching a bogus slice for the whole process lifetime.
  PipelineConfig unsynced;
  env_->GetPipelineConfig(unsynced);
  unsynced.lower_layer_idx = -1;
  unsynced.upper_layer_idx = -1;
  env_->SetPipelineConfig(unsynced);

  EXPECT_FALSE(provider().valid);
}

TEST_F(InferenceExecutorPdV2BootstrapTest, CompressorSlotFnReservesAndReleasesLazily) {
  MakeExecutor();
  EnablePdV2(GroupRole::DECODE);
  InjectFakeConnector();
  executor_->BootstrapPdV2Connector();

  auto callable = SlotCallable();
  ASSERT_NE(callable, nullptr);

  PdV2CompressorSlotRequest req;
  req.op = 0;
  req.req_id = 42;
  PdV2CompressorSlotResponse rsp;
  ASSERT_TRUE(callable->Call(&req, &rsp, nullptr).OK());
  EXPECT_FALSE(rsp.finished);
  EXPECT_EQ(rsp.slot_id, -1);

  auto slot = std::make_shared<CompressorSlotResource>();
  RuntimeConfig rc;
  rc.max_batch_size = 4;
  rc.max_pp_batch_num = 1;
  slot->Init(rc);
  executor_->executor_runtime_->GetInflightResourceManager()->RegisterResource("compressor_slot", slot);

  rsp = PdV2CompressorSlotResponse{};
  ASSERT_TRUE(callable->Call(&req, &rsp, nullptr).OK());
  EXPECT_TRUE(rsp.finished);
  EXPECT_GE(rsp.slot_id, 0);
  EXPECT_LT(rsp.slot_id, 4);
  EXPECT_TRUE(slot->Has(42));
  EXPECT_EQ(slot->Get(42), static_cast<int>(rsp.slot_id));

  req.op = 1;
  rsp = PdV2CompressorSlotResponse{};
  ASSERT_TRUE(callable->Call(&req, &rsp, nullptr).OK());
  EXPECT_TRUE(rsp.finished);
  EXPECT_EQ(rsp.slot_id, -1);
  EXPECT_FALSE(slot->Has(42));
}

}  // namespace
}  // namespace ksana_llm
