/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_module.h"

#include <array>
#include <functional>
#include <limits>
#include <type_traits>

#include "layers/engram_layer.h"
#include "modules/engram/engram_kv_workspace.h"

#include "tests/test.h"

namespace ksana_llm {
namespace {

// These interface and address-only workspace checks do not launch device work.

static_assert(std::is_default_constructible_v<EngramModule>,
              "EngramModule must be default constructible so Init can take the creation context");
static_assert(!std::is_copy_constructible_v<EngramModule>,
              "copying would duplicate worker threads and device buffers");
static_assert(!std::is_copy_assignable_v<EngramModule>, "copying would duplicate worker threads and device buffers");
static_assert(!std::is_move_constructible_v<EngramModule>,
              "moving would leave the source holding a dangling implementation pointer");

TEST(EngramModuleInterfaceTest, StepRequestDefaultsDescribeAnEmptyRequest) {
  EngramStepRequest request;
  EXPECT_EQ(request.token_ids, nullptr);
  EXPECT_EQ(request.token_num, 0u);
  EXPECT_EQ(request.history, nullptr);
  EXPECT_EQ(request.history_size, 0u);
}

TEST(EngramModuleInterfaceTest, ReportsDefaultsBeforeInit) {
  EngramModule module;
  EXPECT_FALSE(module.IsInitialized());
  EXPECT_FALSE(module.HasLayer(1));
  EXPECT_EQ(module.num_layers(), 0u);
  EXPECT_EQ(module.n_hash_cols(), 0u) << "these are logged while diagnosing a failed startup";
  EXPECT_FALSE(module.embed_on_device());
}

TEST(EngramModuleInterfaceTest, RejectsAddLayerBeforeInit) {
  EngramModule module;
  EngramLayerWeights weights;
  EXPECT_FALSE(module.AddLayer(1, weights).OK());
}

TEST(EngramModuleInterfaceTest, EndStepIsIdempotent) {
  EngramModule module;
  EXPECT_TRUE(module.EndStep().OK());
  EXPECT_TRUE(module.EndStep().OK()) << "a failed ApplyLayer must not wedge the step loop";
}

TEST(EngramModuleInterfaceTest, ConfigDefaultsToHostResidentTables) {
  EngramModuleConfig config;
  EXPECT_FALSE(config.embed_on_device) << "host is the safe default: the tables are ~98GB each";
  EXPECT_FALSE(config.allow_kv_workspace_reuse);
  EXPECT_GT(config.gather_thread_num, 0);
  EXPECT_TRUE(config.meta_spec.layer_ids.empty()) << "layer ids come from config.json";
}

TEST(EngramModuleInterfaceTest, PrivateCallersDoNotNeedWorkspaceFinalization) {
  EngramModule module;
  EXPECT_TRUE(module.FinalizeKvWorkspace().OK());
}

class EngramWorkspacePolicyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    base_.hidden_units = 5120;
    base_.weight_data_type = TYPE_BF16;
    mhc_.hc_mult = 4;
    quant_.expert_dtype = "fp4";
    base_.mhc = &mhc_;
    base_.quant = &quant_;
    creation_.base_cfg = &base_;
    creation_.pipeline_config.world_size = 1;
    auto& runtime = creation_.runtime_config;
    runtime.inter_data_type = TYPE_BF16;
    runtime.max_step_token_num = 9216;
    runtime.parallel_basic_config.tensor_parallel_size = 4;
    runtime.parallel_basic_config.expert_parallel_size = 4;
    config_.max_token_num = 9216;
    config_.allow_rank_major_kv = true;
    config_.allow_kv_workspace_reuse = true;
  }

  bool Eligible(bool backend = true) const {
    return EngramModule::CanReuseKvWorkspace(config_, creation_, backend);
  }

  BaseModelConfig base_;
  MhcConfig mhc_{};
  QuantConfig quant_{};
  LayerCreationContext creation_{};
  EngramModuleConfig config_;
};

TEST_F(EngramWorkspacePolicyTest, RequiresExplicitStorageAndBackendPermission) {
  ASSERT_TRUE(Eligible());
  EXPECT_FALSE(Eligible(false));
  config_.allow_kv_workspace_reuse = false;
  EXPECT_FALSE(Eligible());
  config_.allow_kv_workspace_reuse = true;
  config_.allow_rank_major_kv = false;
  EXPECT_FALSE(Eligible());
  config_.allow_rank_major_kv = true;
  config_.max_token_num = 0;
  EXPECT_FALSE(Eligible());
  config_.max_token_num = 9215;
  EXPECT_FALSE(Eligible());
}

TEST_F(EngramWorkspacePolicyTest, UnreviewedExecutionProfilesRetainPrivateBuffers) {
  const std::vector<std::function<void(LayerCreationContext&)>> unsupported = {
      [](auto& c) { c.runtime_config.parallel_basic_config.tensor_parallel_size = 1; },
      [](auto& c) { c.runtime_config.parallel_basic_config.tensor_parallel_size = 2; },
      [](auto& c) { c.runtime_config.parallel_basic_config.tensor_parallel_size = 8; },
      [](auto& c) { c.runtime_config.parallel_basic_config.expert_parallel_size = 2; },
      [](auto& c) { c.runtime_config.parallel_basic_config.expert_parallel_size = 8; },
      [](auto& c) { c.runtime_config.parallel_basic_config.expert_world_size = 2; },
      [](auto& c) { c.runtime_config.parallel_basic_config.attn_data_parallel_size = 2; },
      [](auto& c) { c.pipeline_config.world_size = 2; },
      [](auto& c) { c.runtime_config.max_pp_batch_num = 2; },
      [](auto& c) { c.runtime_config.enable_cuda_graph = true; },
      [](auto& c) { c.runtime_config.enable_executor_build_ahead = true; },
      [](auto& c) { c.runtime_config.enable_shared_expert_moe_dispatch_overlap = true; },
      [](auto& c) { c.runtime_config.enable_shared_expert_moe_overlap = true; },
      [](auto& c) { c.runtime_config.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_NORMAL; },
      [](auto& c) { c.runtime_config.moe_all_to_all_mode = MoeAllToAllMode::DEEPEP_LOW_LATENCY; },
      [](auto& c) { c.runtime_config.separate_prefill_decode = true; },
      [](auto& c) { c.runtime_config.is_decode_only = true; },
      [](auto& c) { c.runtime_config.enable_batch_shared = true; },
      [](auto& c) { c.runtime_config.inter_data_type = TYPE_FP16; },
      [](auto& c) { c.runtime_config.max_step_token_num = 0; },
      [](auto& c) { c.runtime_config.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4Marlin; },
      [](auto& c) { c.runtime_config.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A16; },
      [](auto& c) { c.runtime_config.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A4; },
      [](auto& c) { c.runtime_config.fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingFusedW4A4; },
      [](auto& c) { c.base_cfg = nullptr; }};
  for (size_t i = 0; i < unsupported.size(); ++i) {
    SCOPED_TRACE(i);
    LayerCreationContext changed(creation_);
    unsupported[i](changed);
    EXPECT_FALSE(EngramModule::CanReuseKvWorkspace(config_, changed, true));
  }
}

TEST_F(EngramWorkspacePolicyTest, ExpertParallelSizeDoesNotOwnTheKvWorkspace) {
  for (const size_t ep_size : {size_t{1}, size_t{4}}) {
    SCOPED_TRACE(ep_size);
    LayerCreationContext changed(creation_);
    changed.runtime_config.parallel_basic_config.expert_parallel_size = ep_size;
    // EP shards MoE experts only; the Engram KV gather is a TP collective, so both the PCP squeeze
    // (EP1) and the full-EP deployment (EP4) can borrow the shared workspace.
    EXPECT_TRUE(EngramModule::CanReuseKvWorkspace(config_, changed, true));
  }
}

TEST_F(EngramWorkspacePolicyTest, ContextParallelSizeKeepsWorkspaceReuseEligible) {
  for (const size_t cp_size : {size_t{1}, size_t{2}, size_t{4}, size_t{8}}) {
    SCOPED_TRACE(cp_size);
    LayerCreationContext changed(creation_);
    changed.runtime_config.parallel_basic_config.attn_cp_size = cp_size;
    // Engram sits on the residual trunk, so CP re-shapes the following attention only, not the
    // borrowed KV workspace.
    EXPECT_TRUE(EngramModule::CanReuseKvWorkspace(config_, changed, true));
  }
}

TEST_F(EngramWorkspacePolicyTest, RejectsUnreviewedModelGeometryAndStorage) {
  base_.hidden_units = 4096;
  EXPECT_FALSE(Eligible());
  base_.hidden_units = 5120;
  base_.weight_data_type = TYPE_FP16;
  EXPECT_FALSE(Eligible());
  base_.weight_data_type = TYPE_BF16;
  mhc_.hc_mult = 2;
  EXPECT_FALSE(Eligible());
  mhc_.hc_mult = 4;
  base_.mhc = nullptr;
  EXPECT_FALSE(Eligible());
  base_.mhc = &mhc_;
  base_.quant = nullptr;
  EXPECT_FALSE(Eligible());
  base_.quant = &quant_;
  quant_.expert_dtype = "fp8";
  EXPECT_FALSE(Eligible());
  quant_.expert_dtype = "fp4";
  config_.embed_on_device = true;
  EXPECT_FALSE(Eligible());
}

TEST_F(EngramWorkspacePolicyTest, IndependentRequestOptionsDoNotSelectTheStorageLayout) {
  auto& runtime = creation_.runtime_config;
  for (size_t tokens : {1u, 513u, 9216u}) {
    config_.max_token_num = runtime.max_step_token_num = tokens;
    for (bool enabled : {false, true}) {
      runtime.enable_async = enabled;
      runtime.enable_prefix_caching = enabled;
      runtime.enable_flexible_caching = enabled;
      runtime.enable_decoder_swa_bounded_replay = enabled;
      runtime.enable_swa_encoder_replay = enabled;
      runtime.mtp_step_num = enabled ? 5 : 0;
      EXPECT_TRUE(Eligible());
    }
  }
}

TEST_F(EngramWorkspacePolicyTest, BackendCapabilityHasAConservativeFallback) {
  EngramLayer layer;
#if defined(ENABLE_CUDA) && !defined(HAS_SM120) && !defined(HAS_SM120A)
  EXPECT_TRUE(layer.SupportsKvWorkspaceReuse());
#else
  EXPECT_FALSE(layer.SupportsKvWorkspaceReuse());
#endif
}

class EngramKvWorkspaceTest : public ::testing::Test {
 protected:
  std::shared_ptr<Tensor> Owner(size_t bytes = 2048) {
    // Only address arithmetic is exercised; these external buffers are never submitted to a device.
    return std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{bytes},
                                    initial_.data());
  }

  alignas(8) std::array<uint8_t, 2048> initial_{};
  alignas(8) std::array<uint8_t, 4096> grown_{};
};

TEST_F(EngramKvWorkspaceTest, BindsTheFinalBackingWithoutChangingTheOwnerMetadata) {
  auto owner = Owner(1024);
  EngramKvWorkspace workspace;
  ASSERT_TRUE(workspace.Init(512, owner).OK());
  EXPECT_FALSE(workspace.Validate().OK());
  *owner = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {grown_.size()}, grown_.data());
  ASSERT_TRUE(workspace.Finalize().OK());
  EXPECT_EQ(workspace.GetTensor().GetPtr<void>(), grown_.data());
  EXPECT_EQ(workspace.GetTensor().dtype, TYPE_BF16);
  EXPECT_EQ(workspace.CapacityBytes(), 1024u);
  Tensor received = workspace.GetTensor();
  received.shape = {4, 128};
  EXPECT_EQ(owner->dtype, TYPE_UINT8);
  EXPECT_EQ(owner->GetTotalBytes(), grown_.size());
  EXPECT_TRUE(workspace.Validate().OK());
  EXPECT_TRUE(workspace.Finalize().OK());
  std::weak_ptr<Tensor> held = owner;
  owner.reset();
  EXPECT_FALSE(held.expired());
  EXPECT_TRUE(workspace.Validate().OK());
}

TEST_F(EngramKvWorkspaceTest, RefusesAddressOrCapacityChangesAfterBinding) {
  auto owner = Owner();
  EngramKvWorkspace workspace;
  ASSERT_TRUE(workspace.Init(512, owner).OK());
  ASSERT_TRUE(workspace.Finalize().OK());
  owner->shape[0] = 4096;
  EXPECT_FALSE(workspace.Validate().OK());
  owner->shape[0] = 2048;
  *owner = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {2048}, grown_.data());
  EXPECT_FALSE(workspace.Validate().OK());
  EXPECT_FALSE(workspace.Finalize().OK());
  EXPECT_EQ(workspace.GetTensor().GetPtr<void>(), initial_.data());
}

TEST_F(EngramKvWorkspaceTest, UsesTheReceiveCapacityRatherThanTheEntireSharedPool) {
  EngramKvWorkspace workspace;
  ASSERT_TRUE(workspace.Init(512, Owner()).OK());
  ASSERT_TRUE(workspace.Finalize().OK());
  Tensor overlap(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {4}, initial_.data() + 1022);
  Tensor boundary(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {4}, initial_.data() + 1024);
  EXPECT_FALSE(workspace.CheckDisjoint(overlap).OK());
  EXPECT_TRUE(workspace.CheckDisjoint(boundary).OK());
}

TEST_F(EngramKvWorkspaceTest, RejectsInvalidCapacityBackingAndAlignment) {
  EngramKvWorkspace empty, overflow, small, unaligned;
  EXPECT_FALSE(empty.Init(0, Owner()).OK());
  EXPECT_FALSE(overflow.Init(std::numeric_limits<size_t>::max(), Owner()).OK());
  EXPECT_FALSE(small.Init(512, Owner(1023)).OK());
  auto odd = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{1024},
                                     initial_.data() + 1);
  ASSERT_TRUE(unaligned.Init(512, odd).OK());
  EXPECT_FALSE(unaligned.Finalize().OK());
}

TEST_F(EngramKvWorkspaceTest, RejectsNullAndNonDeviceOwners) {
  EngramKvWorkspace missing, host;
  EXPECT_FALSE(missing.Init(512, nullptr).OK());
  auto owner = std::make_shared<Tensor>(MemoryLocation::LOCATION_HOST, TYPE_UINT8, std::vector<size_t>{2048},
                                       initial_.data());
  EXPECT_FALSE(host.Init(512, owner).OK());
}

}  // namespace
}  // namespace ksana_llm
