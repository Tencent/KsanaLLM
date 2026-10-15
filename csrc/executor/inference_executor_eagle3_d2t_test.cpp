/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Unit tests for InferenceExecutor::InjectEagle3D2TMapIntoSampler (EAGLE3 pruned draft d2t
// hot-token map injection). Like inference_executor_pd_v2_test.cpp, this suite touches private
// members (executor_runtime_, model_sampler_, post_init_cbs_, Sampler::draft_token_map_) and
// relies on the -fno-access-control flag added by cpp_test().
//
// Covered behaviors (see the ordering comment at the implementation site):
//   1. Weight table without 'eagle3.d2t.hot_token_id' -> no-op, nothing registered/injected.
//   2. Map present + sampler already constructed -> injected immediately via
//      Sampler::SetDraftTokenMap, no post-init callback registered.
//   3. Map present + sampler missing -> deferred via ExecutorRuntime::RegisterPostInitCallback;
//      the callback holds dev_weight by value so the map stays alive, and injects once the
//      sampler exists.
//   4. The deferred callback throws when the sampler is still unavailable at post-init time
//      (refusing to run the pruned draft unmapped).
//   5. Map present + executor_runtime_ null -> immediate throw.

#include "executor/inference_executor.h"

#include <gtest/gtest.h>

#include <memory>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "configure/model_structures.h"
#include "device/common_device.h"
#include "device/device_context.h"
#include "executor/executor_runtime.h"
#include "executor/model_sampler.h"
#include "models/base/base_model_config.h"
#include "models/base/model_weight.h"
#include "samplers/sampler.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/bkcl_utils.h"
#endif

namespace ksana_llm {
namespace {

class InferenceExecutorEagle3D2TTest : public ::testing::Test {
 protected:
  void SetUp() override {
    SetDevice(0);

    env_ = std::make_shared<Environment>();
    PipelineConfig pipeline_config;
    pipeline_config.world_size = 1;
    pipeline_config.node_rank = 0;
    env_->SetPipelineConfig(pipeline_config);

    base_config_ = std::make_shared<BaseModelConfig>();
    base_config_->vocab_size = kVocabSize;
    env_->SetBaseModelConfig(base_config_);

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(/*tensor_parallel_size=*/1,
                                                       /*attn_data_parallel_size=*/1,
                                                       /*max_multi_batch_size=*/1, env_);
    context_->global->InitDistributedConfig();

    executor_ = std::make_unique<InferenceExecutor>(/*executor_id=*/0, env_, context_);
    // The InferenceExecutor ctor replaced context_->device with its own DeviceContext(1);
    // initialize the (world_size==1, no-op) comm so device-side helpers used by the Sampler
    // ctor are in the same state as the other device-touching suites.
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#elif defined(ENABLE_KUNLUN)
    context_->device->ext->InitBkcl(context_->device->GetDeviceId(), /*world_size=*/1);
#endif

    executor_->executor_runtime_ = std::make_shared<ExecutorRuntime>(env_, context_);
  }

  void TearDown() override {
    executor_.reset();
    context_.reset();
    env_.reset();
    base_config_.reset();
  }

  // Builds a ModelWeight whose only entry is the resident d2t hot-token map, as published by
  // Eagle3DraftWeightLoader for a pruned draft.
  std::shared_ptr<ModelWeight> MakeWeightWithD2tMap(size_t map_len) {
    auto dev_weight = std::make_shared<ModelWeight>();
    Tensor hot_token_id(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {map_len});
    dev_weight->weights_map_["eagle3.d2t.hot_token_id"] = hot_token_id;
    return dev_weight;
  }

  // A full-vocab draft / non-EAGLE3 weight table: no d2t entry at all.
  std::shared_ptr<ModelWeight> MakeWeightWithoutD2tMap() {
    auto dev_weight = std::make_shared<ModelWeight>();
    dev_weight->weights_map_["model.layers.0.self_attn.o_proj.weight"] =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 1});
    return dev_weight;
  }

  // Simulates "the sampler has been constructed" (end of ExecutorRuntime::Initialize()).
  void AttachSampler() {
    executor_->executor_runtime_->model_sampler_ = std::make_shared<ModelSampler>(env_, context_);
  }

  Sampler* GetSampler() const {
    return executor_->executor_runtime_->GetModelSampler()->GetSampler().get();
  }

  size_t PostInitCallbackCount() const { return executor_->executor_runtime_->post_init_cbs_.size(); }

  // Invokes the registered callbacks the way ExecutorRuntime::Initialize() does at its end.
  void RunPostInitCallbacks() {
    for (auto& cb : executor_->executor_runtime_->post_init_cbs_) {
      cb();
    }
  }

  static constexpr size_t kVocabSize = 16;
  static constexpr size_t kMapLen = 6;

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<BaseModelConfig> base_config_;
  std::unique_ptr<InferenceExecutor> executor_;
};

// Absence of the map means a full-vocab draft or a non-EAGLE3 model: pure no-op, whatever the
// sampler / runtime state is.
TEST_F(InferenceExecutorEagle3D2TTest, NoOpWithoutD2tWeight) {
  AttachSampler();
  auto dev_weight = MakeWeightWithoutD2tMap();
  executor_->InjectEagle3D2TMapIntoSampler(dev_weight);
  EXPECT_EQ(GetSampler()->draft_token_map_, nullptr);
  EXPECT_EQ(GetSampler()->draft_token_map_len_, 0);
  EXPECT_EQ(PostInitCallbackCount(), 0u);
}

TEST_F(InferenceExecutorEagle3D2TTest, NoOpWithoutD2tWeightEvenWhenRuntimeMissing) {
  executor_->executor_runtime_ = nullptr;
  auto dev_weight = MakeWeightWithoutD2tMap();
  // Early return happens before any sampler/runtime dereference: must not throw.
  executor_->InjectEagle3D2TMapIntoSampler(dev_weight);
}

// Sampler already constructed (e.g. weight reload after init): inject immediately, no deferral.
TEST_F(InferenceExecutorEagle3D2TTest, InjectsImmediatelyWhenSamplerExists) {
  AttachSampler();
  auto dev_weight = MakeWeightWithD2tMap(kMapLen);
  const int32_t* expected_ptr =
      dev_weight->GetWeightTensor("eagle3.d2t.hot_token_id").GetPtr<int32_t>();

  executor_->InjectEagle3D2TMapIntoSampler(dev_weight);

  EXPECT_EQ(GetSampler()->draft_token_map_, expected_ptr);
  EXPECT_EQ(GetSampler()->draft_token_map_len_, static_cast<int64_t>(kMapLen));
  EXPECT_EQ(PostInitCallbackCount(), 0u);
}

// The production ordering: LoadWeights() runs before ExecutorRuntime::Initialize() constructs
// the ModelSampler, so the injection must be deferred via the post-init callback.
TEST_F(InferenceExecutorEagle3D2TTest, DefersToPostInitCallbackWhenSamplerMissing) {
  auto dev_weight = MakeWeightWithD2tMap(kMapLen);
  const int32_t* expected_ptr =
      dev_weight->GetWeightTensor("eagle3.d2t.hot_token_id").GetPtr<int32_t>();

  executor_->InjectEagle3D2TMapIntoSampler(dev_weight);
  EXPECT_EQ(PostInitCallbackCount(), 1u);

  // The callback captured dev_weight BY VALUE: dropping our reference must not free the map.
  dev_weight.reset();

  AttachSampler();
  RunPostInitCallbacks();

  EXPECT_EQ(GetSampler()->draft_token_map_, expected_ptr);
  EXPECT_EQ(GetSampler()->draft_token_map_len_, static_cast<int64_t>(kMapLen));
}

// A pruned draft running without its d2t map would emit draft-vocab ids as target ids: the
// deferred callback must refuse to run unmapped instead of silently dropping the injection.
TEST_F(InferenceExecutorEagle3D2TTest, PostInitCallbackThrowsWhenSamplerStillMissing) {
  auto dev_weight = MakeWeightWithD2tMap(kMapLen);
  executor_->InjectEagle3D2TMapIntoSampler(dev_weight);
  ASSERT_EQ(PostInitCallbackCount(), 1u);

  EXPECT_THROW(RunPostInitCallbacks(), std::runtime_error);
}

// executor_runtime_ null at weight-load time (runtime not yet created): neither immediate
// injection nor deferral is possible -> throw instead of silently losing the map.
TEST_F(InferenceExecutorEagle3D2TTest, ThrowsWhenExecutorRuntimeMissing) {
  auto dev_weight = MakeWeightWithD2tMap(kMapLen);
  executor_->executor_runtime_ = nullptr;
  EXPECT_THROW(executor_->InjectEagle3D2TMapIntoSampler(dev_weight), std::runtime_error);
}

}  // namespace
}  // namespace ksana_llm
