/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "layers/hyper_connection_layer.h"
#include "layers/layer_test_base.h"
#include "layers/layer_workspace_manager.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

// Qwen4-Exp language-layer hyper_connection geometry — the fused fast path.
// (hc*hs = 4*2560 = 10240, which is % 2048 == 0 → sglang _jit_mix_ok / _jit_combine_ok both hit.)
constexpr uint32_t kHc = 4;
constexpr uint32_t kHs = 2560;
constexpr uint32_t kLowrank = 320;
constexpr float kRmsEps = 1e-6f;

// Job-subdirectory stem of the fused HC=4 cube, resolved via TritonWrapper::ResolveKernelArtifact
// (which scans `{kernels_dir}/{job}/` — see triton_wrapper.h).
constexpr char kHcMixStem[] = "_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320";

// Upper bound the layer sizes its unfused scratch from. Any value >= the row counts used below
// works; 4096 matches the schedule-config default.
constexpr size_t kMaxStepTokens = 4096;

template <typename T>
Tensor UploadTensor(DataType dtype, const std::vector<size_t>& shape, const std::vector<T>& host) {
  Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  CUDA_CHECK(cudaMemcpy(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return tensor;
}

Tensor ZeroTensor(DataType dtype, const std::vector<size_t>& shape) {
  Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  CUDA_CHECK(cudaMemset(tensor.GetPtr<void>(), 0, tensor.GetTotalBytes()));
  return tensor;
}

}  // namespace

class HyperConnectionLayerTest : public LayerTest {
 protected:
  void SetUp() override {
    LayerTest::SetUp();

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "hc_mix AOT cubin targets SM90 family";
    }

    // Skip if the AOT cubin for the fused HC=4 variant is not present. Generation is guarded
    // by cmake and can be skipped via DISABLE_GENERATE_TRITON_KERNEL; the smoke tests need it.
    // Resolve through the production resolver rather than joining paths by hand: artifacts live
    // under a job subdirectory (`kernels_dir/qwen4_exp_hc_mix/`), not the kernels_dir root, so a
    // hand-built canary would miss even when the cubin is present.
    const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
    try {
      Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kHcMixStem, ".cubin");
      Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kHcMixStem, ".json");
    } catch (const std::exception&) {
      GTEST_SKIP() << "hc_mix AOT cubin not found under " << kernels_dir
                   << "; re-run cmake without DISABLE_GENERATE_TRITON_KERNEL";
    }

    runtime_config.inter_data_type = DataType::TYPE_BF16;
    // `layer_.Init` sizes its unfused scratch from this field; the in-process default here is a
    // bare `RuntimeConfig`, whose `max_step_token_num` has no initializer (schedule_config_parser.h).
    runtime_config.max_step_token_num = kMaxStepTokens;
    ASSERT_TRUE(layer_.Init({static_cast<uint32_t>(kHc), static_cast<uint32_t>(kHs),
                             static_cast<uint32_t>(kLowrank), static_cast<float>(kRmsEps)},
                            runtime_config, context_, 0)
                    .OK());
    workspace_manager_ = std::make_shared<LayerWorkspaceManager>(0);
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace_manager_->GetWorkspace(layer_.GetWorkspaceSize())).OK());
  }

  HyperConnectionLayer layer_;
  std::shared_ptr<LayerWorkspaceManager> workspace_manager_;
};

// Sanity: the fused path predicate matches sglang's `_jit_mix_ok` / `_jit_combine_ok`.
TEST_F(HyperConnectionLayerTest, FusedPathEligible) { EXPECT_TRUE(layer_.IsFusedPathEligible()); }

// Smoke: Mix launches, output has the right shape/dtype for the fused path.
// Numerical parity vs sglang golden requires a Python-generated golden dump; the model-level
// equivalent is the per-layer chain comparison in the verify report (VR §C.2/C.3/C.4).
TEST_F(HyperConnectionLayerTest, ForwardMixSmoke) {
  constexpr size_t kRows = 4;  // fused path caps at rows <= 16
  Tensor hyper_input = ZeroTensor(DataType::TYPE_BF16, {kRows, kHc * kHs});
  Tensor hc_norm_w = ZeroTensor(DataType::TYPE_BF16, {kHs});
  Tensor w_down = ZeroTensor(DataType::TYPE_BF16, {kLowrank, kHc * kHs});
  Tensor w_up = ZeroTensor(DataType::TYPE_BF16, {kHc * kHs, kLowrank});
  Tensor normed = ZeroTensor(DataType::TYPE_BF16, {kRows, kHc * kHs});
  Tensor mixed = ZeroTensor(DataType::TYPE_BF16, {kRows, kHs});

  ASSERT_TRUE(layer_.ForwardMix(&hyper_input, &hc_norm_w, &w_down, &w_up, &normed, &mixed).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);
  EXPECT_EQ(normed.shape, (std::vector<size_t>{kRows, kHc * kHs}));
  EXPECT_EQ(mixed.shape, (std::vector<size_t>{kRows, kHs}));
  EXPECT_EQ(normed.dtype, DataType::TYPE_BF16);
  EXPECT_EQ(mixed.dtype, DataType::TYPE_BF16);
}

// Smoke: Combine launches, output has the right shape/dtype.
TEST_F(HyperConnectionLayerTest, ForwardCombineSmoke) {
  constexpr size_t kRows = 4;
  Tensor block_output = ZeroTensor(DataType::TYPE_BF16, {kRows, kHs});
  Tensor residual = ZeroTensor(DataType::TYPE_BF16, {kRows, kHc * kHs});
  Tensor normed = ZeroTensor(DataType::TYPE_BF16, {kRows, kHc * kHs});
  Tensor inject_w = ZeroTensor(DataType::TYPE_BF16, {kHc, kHc * kHs});
  Tensor updated = ZeroTensor(DataType::TYPE_BF16, {kRows, kHc * kHs});

  ASSERT_TRUE(layer_.ForwardCombine(&block_output, &residual, &normed, &inject_w, &updated).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);
  EXPECT_EQ(updated.shape, (std::vector<size_t>{kRows, kHc * kHs}));
  EXPECT_EQ(updated.dtype, DataType::TYPE_BF16);
}

// The MTP-shape configuration (hc=5, hs=2560) does NOT satisfy the fused-path alignment
// (5*2560=12800 % 2048 ≠ 0), so `IsFusedPathEligible` must return false and the unfused
// fallback path must be taken at runtime. This test locks in the predicate so a future
// accidental fused instantiation for hc=5 fails loudly.
TEST(HyperConnectionLayerMtpPredicate, MtpShapeIsNotFusedEligible) {
  HyperConnectionLayer layer;
  RuntimeConfig cfg;
  cfg.parallel_basic_config.tensor_parallel_size = 1;
  cfg.inter_data_type = DataType::TYPE_BF16;
  // `Init` sizes its unfused scratch from this field. A bare `RuntimeConfig` leaves it
  // uninitialized, and the resulting garbage row count makes the scratch allocation fail with
  // cudaMalloc OOM — the layer would look like it had a memory bug rather than an unset knob.
  cfg.max_step_token_num = kMaxStepTokens;
  auto ctx = std::make_shared<Context>();
  ctx->global.reset(new GlobalContext(1, 1, 1, std::make_shared<Environment>()));
  ctx->device = std::make_shared<DeviceContext>(1);
  // Same NCCL handshake every other layer test performs (see LayerTest::SetUp). Without it
  // `DeviceContext`'s destructor calls NvidiaDeviceContextExtension::Destroy(), which waits on
  // the asynchronous NCCL init via GetNCCLParam() — a `yield()` spin that never terminates, so
  // the test hangs at teardown (the body itself has already passed).
  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
  ctx->device->ext->InitNcclParam(nccl_uid);
  ASSERT_TRUE(layer.Init({static_cast<uint32_t>(5), static_cast<uint32_t>(kHs),
                          static_cast<uint32_t>(kLowrank), static_cast<float>(kRmsEps)},
                         cfg, ctx, 0)
                  .OK());
  EXPECT_FALSE(layer.IsFusedPathEligible());
}

}  // namespace ksana_llm
