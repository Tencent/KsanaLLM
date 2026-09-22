/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "layers/kda_attention_layer.h"
#include "layers/layer_test_base.h"
#include "layers/layer_workspace_manager.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr size_t kHeadDim = 128;
constexpr size_t kNumHeads = 12;
constexpr size_t kTokenHeadDim = kNumHeads * kHeadDim;
constexpr size_t kQkvDim = 3 * kTokenHeadDim;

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

Tensor MakeCurrentTokenConvWeight() {
  std::vector<float> weight(kQkvDim * 4, 0.0f);
  for (size_t channel = 0; channel < kQkvDim; ++channel) {
    weight[channel * 4 + 3] = 1.0f;
  }
  return UploadTensor(DataType::TYPE_FP32, {kQkvDim, 4}, weight);
}

KdaAttentionInputs MakeCommonInputs(Tensor& qkv, Tensor& forget_gate, Tensor& beta, Tensor& output_gate,
                                    Tensor& conv_weight, Tensor& a_log, Tensor& dt_bias, Tensor& norm_weight,
                                    Tensor& conv_state, Tensor& ssm_state, Tensor& state_indices) {
  KdaAttentionInputs inputs;
  inputs.qkv = &qkv;
  inputs.forget_gate = &forget_gate;
  inputs.beta = &beta;
  inputs.output_gate = &output_gate;
  inputs.conv_weight = &conv_weight;
  inputs.a_log = &a_log;
  inputs.dt_bias = &dt_bias;
  inputs.norm_weight = &norm_weight;
  inputs.conv_state = conv_state.GetPtr<void>();
  inputs.ssm_state = ssm_state.GetPtr<void>();
  inputs.num_cache_lines = static_cast<int>(conv_state.shape[0]);
  inputs.ssm_dtype = ssm_state.dtype;
  inputs.state_indices = &state_indices;
  return inputs;
}

}  // namespace

class KdaAttentionLayerTest : public LayerTest {
 protected:
  void SetUp() override {
    LayerTest::SetUp();

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int major = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "KDA AOT cubins target SM90";
    }

    const std::string kernels_dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
    const std::string canary =
        kernels_dir + "/kda/fused_recurrent_kda_packed_decode_kernel_H_12_BK_128_BV_32_LB_0_SSM_fp32";
    if (!std::filesystem::exists(canary + ".json") || !std::filesystem::exists(canary + ".cubin")) {
      GTEST_SKIP() << "KDA AOT artifacts not found under " << kernels_dir;
    }

    runtime_config.inter_data_type = DataType::TYPE_BF16;
    runtime_config.max_step_token_num = 64;
    runtime_config.max_batch_size = 2;
    ASSERT_TRUE(layer_
                    .Init({KdaAttentionLayerParameters{.num_heads = static_cast<uint32_t>(kNumHeads),
                                                       .head_dim = static_cast<uint32_t>(kHeadDim)}},
                          runtime_config, context_, 0)
                    .OK());
    workspace_manager_ = std::make_shared<LayerWorkspaceManager>(0);
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace_manager_->GetWorkspace(layer_.GetWorkspaceSize())).OK());
  }

  KdaAttentionLayer layer_;
  std::shared_ptr<LayerWorkspaceManager> workspace_manager_;
};

TEST_F(KdaAttentionLayerTest, PrefillLaunches) {
  constexpr size_t kTokens = 1;
  Tensor qkv = ZeroTensor(DataType::TYPE_BF16, {kTokens, kQkvDim});
  Tensor forget_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor beta = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads});
  Tensor output_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor conv_weight = MakeCurrentTokenConvWeight();
  Tensor a_log = ZeroTensor(DataType::TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(DataType::TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight = ZeroTensor(DataType::TYPE_BF16, {kHeadDim});
  Tensor conv_state = ZeroTensor(DataType::TYPE_BF16, {1, 3, kQkvDim});
  Tensor ssm_state = ZeroTensor(DataType::TYPE_FP32, {1, kNumHeads, kHeadDim, kHeadDim});
  Tensor state_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {1}, {0});
  Tensor cu_seqlens = UploadTensor<uint64_t>(DataType::TYPE_UINT64, {2}, {0, 1});
  Tensor chunk_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {1, 2}, {0, 0});
  Tensor chunk_offsets = UploadTensor<int32_t>(DataType::TYPE_INT32, {2}, {0, 1});
  Tensor has_initial_state = UploadTensor<uint8_t>(DataType::TYPE_BOOL, {1}, {0});
  Tensor output = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});

  KdaPrefillInputs inputs;
  inputs.common = MakeCommonInputs(qkv, forget_gate, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight,
                                   conv_state, ssm_state, state_indices);
  inputs.max_seq_len = 1;
  inputs.cu_seqlens = &cu_seqlens;
  inputs.chunk_indices = &chunk_indices;
  inputs.chunk_offsets = &chunk_offsets;
  inputs.has_initial_state = &has_initial_state;

  ASSERT_TRUE(layer_.ForwardPrefill(inputs, &output).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);
  EXPECT_EQ(output.shape, (std::vector<size_t>{kTokens, kNumHeads, kHeadDim}));
}

TEST_F(KdaAttentionLayerTest, DecodeLaunches) {
  constexpr size_t kBatch = 2;
  Tensor qkv = ZeroTensor(DataType::TYPE_BF16, {kBatch, kQkvDim});
  Tensor forget_gate = ZeroTensor(DataType::TYPE_BF16, {kBatch, kNumHeads, kHeadDim});
  Tensor beta = ZeroTensor(DataType::TYPE_BF16, {kBatch, kNumHeads});
  Tensor output_gate = ZeroTensor(DataType::TYPE_BF16, {kBatch, kNumHeads, kHeadDim});
  Tensor conv_weight = MakeCurrentTokenConvWeight();
  Tensor a_log = ZeroTensor(DataType::TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(DataType::TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight = ZeroTensor(DataType::TYPE_BF16, {kHeadDim});
  Tensor conv_state = ZeroTensor(DataType::TYPE_BF16, {kBatch, 3, kQkvDim});
  Tensor ssm_state = ZeroTensor(DataType::TYPE_FP32, {kBatch, kNumHeads, kHeadDim, kHeadDim});
  Tensor state_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {0, 1});
  Tensor output = ZeroTensor(DataType::TYPE_BF16, {kBatch, kNumHeads, kHeadDim});

  KdaDecodeInputs inputs;
  inputs.common = MakeCommonInputs(qkv, forget_gate, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight,
                                   conv_state, ssm_state, state_indices);

  ASSERT_TRUE(layer_.ForwardDecode(inputs, &output).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);
  EXPECT_EQ(output.shape, (std::vector<size_t>{kBatch, kNumHeads, kHeadDim}));
}

TEST_F(KdaAttentionLayerTest, VerifyLaunchesWithPhysicalGroupPitch) {
  constexpr size_t kBatch = 2;
  constexpr size_t kVerifyTokens = 3;
  constexpr size_t kPhysicalGroupSize = 5;
  constexpr size_t kGroups = 3;
  constexpr size_t kTokens = kBatch * kVerifyTokens;
  constexpr size_t kStateLines = kGroups * kPhysicalGroupSize;
  constexpr size_t kSsmMatrixSize = kNumHeads * kHeadDim * kHeadDim;
  constexpr size_t kSsmStateSlotStride = kSsmMatrixSize + 64;
  constexpr size_t kConvStateSlotStride = 3 * kQkvDim + 64;
  Tensor qkv = ZeroTensor(DataType::TYPE_BF16, {kTokens, kQkvDim});
  Tensor forget_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor beta = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads});
  Tensor output_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor conv_weight = MakeCurrentTokenConvWeight();
  Tensor a_log = ZeroTensor(DataType::TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(DataType::TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight = ZeroTensor(DataType::TYPE_BF16, {kHeadDim});
  Tensor conv_state = ZeroTensor(DataType::TYPE_BF16, {kStateLines, kConvStateSlotStride});
  Tensor ssm_state = UploadTensor<float>(DataType::TYPE_FP32, {kStateLines, kSsmStateSlotStride},
                                         std::vector<float>(kStateLines * kSsmStateSlotStride, 1.0f));
  Tensor state_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {1, 12});
  Tensor state_group_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {0, 2});
  Tensor cu_seqlens = UploadTensor<uint64_t>(DataType::TYPE_UINT64, {kBatch + 1}, {0, 3, 6});
  Tensor output = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});

  KdaVerifyInputs inputs;
  inputs.common = MakeCommonInputs(qkv, forget_gate, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight,
                                   conv_state, ssm_state, state_indices);
  inputs.common.conv_state_slot_stride = static_cast<int>(kConvStateSlotStride);
  inputs.common.ssm_state_slot_stride = static_cast<int>(kSsmStateSlotStride);
  inputs.state_group_indices = &state_group_indices;
  inputs.cu_seqlens = &cu_seqlens;
  inputs.tokens_per_sequence = kVerifyTokens;
  inputs.state_group_size = kPhysicalGroupSize;

  ASSERT_TRUE(layer_.ForwardVerify(inputs, &output).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);
  EXPECT_EQ(output.shape, (std::vector<size_t>{kTokens, kNumHeads, kHeadDim}));

  auto read_state = [&](size_t line, size_t offset) {
    float value = 0.0f;
    CUDA_CHECK(cudaMemcpy(&value, ssm_state.GetPtr<float>() + line * kSsmStateSlotStride + offset, sizeof(float),
                          cudaMemcpyDeviceToHost));
    return value;
  };
  for (size_t group : {0, 2}) {
    EXPECT_NEAR(read_state(group * kPhysicalGroupSize, kSsmMatrixSize - 1), 0.5f, 1e-5f);
    EXPECT_NEAR(read_state(group * kPhysicalGroupSize + 1, kSsmMatrixSize - 1), 0.25f, 1e-5f);
    EXPECT_NEAR(read_state(group * kPhysicalGroupSize + 2, kSsmMatrixSize - 1), 0.125f, 1e-5f);
  }
  EXPECT_FLOAT_EQ(read_state(0, kSsmMatrixSize), 1.0f);
  EXPECT_FLOAT_EQ(read_state(3, kSsmMatrixSize - 1), 1.0f);
  EXPECT_FLOAT_EQ(read_state(14, kSsmMatrixSize - 1), 1.0f);
}

TEST_F(KdaAttentionLayerTest, VerifyWritesConvWindowsWithPhysicalGroupPitch) {
  constexpr size_t kBatch = 2;
  constexpr size_t kVerifyTokens = 3;
  constexpr size_t kPhysicalGroupSize = 5;
  constexpr size_t kGroups = 3;
  constexpr size_t kTokens = kBatch * kVerifyTokens;
  constexpr size_t kStateLines = kGroups * kPhysicalGroupSize;
  constexpr size_t kSsmMatrixSize = kNumHeads * kHeadDim * kHeadDim;
  constexpr size_t kSsmStateSlotStride = kSsmMatrixSize + 64;
  constexpr size_t kConvWindow = 3;
  constexpr size_t kConvStateSlotStride = kConvWindow * kQkvDim + 64;
  constexpr float kConvSentinel = 7.0f;
  std::vector<__nv_bfloat16> qkv_host(kTokens * kQkvDim);
  for (size_t token = 0; token < kTokens; ++token) {
    const __nv_bfloat16 value = __float2bfloat16(static_cast<float>(token + 1));
    for (size_t dim = 0; dim < kQkvDim; ++dim) {
      qkv_host[token * kQkvDim + dim] = value;
    }
  }
  Tensor qkv = UploadTensor(DataType::TYPE_BF16, {kTokens, kQkvDim}, qkv_host);
  Tensor forget_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor beta = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads});
  Tensor output_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor conv_weight = MakeCurrentTokenConvWeight();
  Tensor a_log = ZeroTensor(DataType::TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(DataType::TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight = ZeroTensor(DataType::TYPE_BF16, {kHeadDim});
  std::vector<__nv_bfloat16> conv_host(kStateLines * kConvStateSlotStride, __float2bfloat16(kConvSentinel));
  Tensor conv_state = UploadTensor(DataType::TYPE_BF16, {kStateLines, kConvStateSlotStride}, conv_host);
  Tensor ssm_state = ZeroTensor(DataType::TYPE_FP32, {kStateLines, kSsmStateSlotStride});
  Tensor state_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {1, 12});
  Tensor state_group_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {0, 2});
  Tensor cu_seqlens = UploadTensor<uint64_t>(DataType::TYPE_UINT64, {kBatch + 1}, {0, 3, 6});
  Tensor output = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});

  KdaVerifyInputs inputs;
  inputs.common = MakeCommonInputs(qkv, forget_gate, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight,
                                   conv_state, ssm_state, state_indices);
  inputs.common.conv_state_slot_stride = static_cast<int>(kConvStateSlotStride);
  inputs.common.ssm_state_slot_stride = static_cast<int>(kSsmStateSlotStride);
  inputs.state_group_indices = &state_group_indices;
  inputs.cu_seqlens = &cu_seqlens;
  inputs.tokens_per_sequence = kVerifyTokens;
  inputs.state_group_size = kPhysicalGroupSize;

  ASSERT_TRUE(layer_.ForwardVerify(inputs, &output).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);

  auto read_conv = [&](size_t line, size_t window) {
    __nv_bfloat16 value;
    CUDA_CHECK(cudaMemcpy(&value, conv_state.GetPtr<__nv_bfloat16>() + line * kConvStateSlotStride + window * kQkvDim,
                          sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    return __bfloat162float(value);
  };
  for (size_t batch = 0; batch < kBatch; ++batch) {
    const size_t group = batch == 0 ? 0 : 2;
    for (size_t step = 0; step < kVerifyTokens; ++step) {
      const float expected = static_cast<float>(batch * kVerifyTokens + step + 1);
      EXPECT_NEAR(read_conv(group * kPhysicalGroupSize + step, kConvWindow - 1), expected, 1e-3f);
    }
    for (size_t pad = kVerifyTokens; pad < kPhysicalGroupSize; ++pad) {
      EXPECT_NEAR(read_conv(group * kPhysicalGroupSize + pad, 0), kConvSentinel, 1e-3f);
    }
  }
  for (size_t line = kPhysicalGroupSize; line < 2 * kPhysicalGroupSize; ++line) {
    EXPECT_NEAR(read_conv(line, 0), kConvSentinel, 1e-3f);
  }
}

// A context row in a chain bucket has no draft to reject, so the layer promotes its last checkpoint
// onto the group's canonical line as soon as the chain is done. The promotion must move only this
// layer's slice of a line: one pool line carries every local KDA layer, and the guard region past
// each payload stands in for a layer that has not run yet.
TEST_F(KdaAttentionLayerTest, VerifyCommitsContextRowWithoutTouchingNeighbours) {
  constexpr size_t kBatch = 2;
  constexpr size_t kChainTokens = 3;
  constexpr size_t kPhysicalGroupSize = 5;
  constexpr size_t kGroups = 3;
  constexpr size_t kTokens = kBatch * kChainTokens;
  constexpr size_t kSsmMatrixSize = kNumHeads * kHeadDim * kHeadDim;
  constexpr size_t kGuardElems = 64;
  constexpr size_t kSsmStateSlotStride = kSsmMatrixSize + kGuardElems;
  constexpr size_t kConvWindow = 3;
  constexpr size_t kConvPayload = kConvWindow * kQkvDim;
  constexpr size_t kConvStateSlotStride = kConvPayload + kGuardElems;
  constexpr size_t kStateLines = kGroups * kPhysicalGroupSize;
  constexpr float kConvSentinel = 7.0f;
  constexpr float kSsmGuardSentinel = -3.5f;
  constexpr size_t kContextGroup = 2;
  std::vector<__nv_bfloat16> qkv_host(kTokens * kQkvDim);
  for (size_t token = 0; token < kTokens; ++token) {
    const __nv_bfloat16 value = __float2bfloat16(static_cast<float>(token + 1));
    for (size_t dim = 0; dim < kQkvDim; ++dim) {
      qkv_host[token * kQkvDim + dim] = value;
    }
  }
  Tensor qkv = UploadTensor(DataType::TYPE_BF16, {kTokens, kQkvDim}, qkv_host);
  Tensor forget_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor beta = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads});
  Tensor output_gate = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor conv_weight = MakeCurrentTokenConvWeight();
  Tensor a_log = ZeroTensor(DataType::TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(DataType::TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight = ZeroTensor(DataType::TYPE_BF16, {kHeadDim});
  std::vector<__nv_bfloat16> conv_host(kStateLines * kConvStateSlotStride, __float2bfloat16(kConvSentinel));
  Tensor conv_state = UploadTensor(DataType::TYPE_BF16, {kStateLines, kConvStateSlotStride}, conv_host);
  std::vector<float> ssm_host(kStateLines * kSsmStateSlotStride, 0.0f);
  for (size_t line = 0; line < kStateLines; ++line) {
    for (size_t i = kSsmMatrixSize; i < kSsmStateSlotStride; ++i) {
      ssm_host[line * kSsmStateSlotStride + i] = kSsmGuardSentinel;
    }
  }
  Tensor ssm_state = UploadTensor(DataType::TYPE_FP32, {kStateLines, kSsmStateSlotStride}, ssm_host);
  // Row 0 is a real verification in group 0; row 1 is a context tail on group 2. Both read line 0 of
  // their group here, and both checkpoint, but only the context row commits.
  const int32_t context_base = static_cast<int32_t>(kContextGroup * kPhysicalGroupSize);
  Tensor state_indices = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {0, context_base});
  Tensor state_group_indices =
      UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {0, static_cast<int32_t>(kContextGroup)});
  Tensor cu_seqlens = UploadTensor<uint64_t>(DataType::TYPE_UINT64, {kBatch + 1}, {0, 3, 6});
  Tensor output = ZeroTensor(DataType::TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor commits = UploadTensor<int32_t>(DataType::TYPE_INT32, {kBatch}, {-1, context_base});

  KdaVerifyInputs inputs;
  inputs.common = MakeCommonInputs(qkv, forget_gate, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight,
                                   conv_state, ssm_state, state_indices);
  inputs.common.conv_state_slot_stride = static_cast<int>(kConvStateSlotStride);
  inputs.common.ssm_state_slot_stride = static_cast<int>(kSsmStateSlotStride);
  inputs.state_group_indices = &state_group_indices;
  inputs.cu_seqlens = &cu_seqlens;
  inputs.tokens_per_sequence = kChainTokens;
  inputs.state_group_size = kPhysicalGroupSize;
  inputs.commit_dst_indices = &commits;

  ASSERT_TRUE(layer_.ForwardVerify(inputs, &output).OK());
  EXPECT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);

  auto read_conv_line = [&](size_t line) {
    std::vector<__nv_bfloat16> host(kConvStateSlotStride);
    CUDA_CHECK(cudaMemcpy(host.data(), conv_state.GetPtr<__nv_bfloat16>() + line * kConvStateSlotStride,
                          host.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    return host;
  };
  auto read_ssm_line = [&](size_t line) {
    std::vector<float> host(kSsmStateSlotStride);
    CUDA_CHECK(cudaMemcpy(host.data(), ssm_state.GetPtr<float>() + line * kSsmStateSlotStride,
                          host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
  };
  auto window_value = [](const std::vector<__nv_bfloat16>& line, size_t window) {
    return __bfloat162float(line[window * kQkvDim]);
  };

  // The verifying row keeps every candidate checkpoint: its commit is still deferred.
  for (size_t step = 0; step < kChainTokens; ++step) {
    EXPECT_NEAR(window_value(read_conv_line(step), kConvWindow - 1), static_cast<float>(step + 1), 1e-3f);
  }

  // The context row's line 0 now holds the window rolled past its last token (6) rather than the
  // first-token checkpoint (4) the chain left there.
  const std::vector<__nv_bfloat16> committed_conv = read_conv_line(context_base);
  const std::vector<__nv_bfloat16> source_conv = read_conv_line(context_base + kChainTokens - 1);
  EXPECT_NEAR(window_value(committed_conv, kConvWindow - 1), static_cast<float>(kTokens), 1e-3f);
  for (size_t i = 0; i < kConvPayload; ++i) {
    ASSERT_EQ(__bfloat162float(committed_conv[i]), __bfloat162float(source_conv[i])) << "conv payload differs at " << i;
  }
  const std::vector<float> committed_ssm = read_ssm_line(context_base);
  const std::vector<float> source_ssm = read_ssm_line(context_base + kChainTokens - 1);
  for (size_t i = 0; i < kSsmMatrixSize; ++i) {
    ASSERT_EQ(committed_ssm[i], source_ssm[i]) << "ssm payload differs at " << i;
  }

  // Neither copy may run past this layer's payload into the next layer's slice of the same line.
  for (size_t i = kConvPayload; i < kConvStateSlotStride; ++i) {
    ASSERT_NEAR(__bfloat162float(committed_conv[i]), kConvSentinel, 1e-3f) << "conv guard clobbered at " << i;
  }
  for (size_t i = kSsmMatrixSize; i < kSsmStateSlotStride; ++i) {
    ASSERT_EQ(committed_ssm[i], kSsmGuardSentinel) << "ssm guard clobbered at " << i;
  }

  // The untouched lines of the context group, and the group in between, stay as they were.
  for (size_t pad = kChainTokens; pad < kPhysicalGroupSize; ++pad) {
    EXPECT_NEAR(window_value(read_conv_line(context_base + pad), 0), kConvSentinel, 1e-3f);
  }
  for (size_t line = kPhysicalGroupSize; line < 2 * kPhysicalGroupSize; ++line) {
    EXPECT_NEAR(window_value(read_conv_line(line), 0), kConvSentinel, 1e-3f);
  }
}

TEST_F(KdaAttentionLayerTest, ContextCommitsUseDenseStrideFallback) {
  constexpr size_t kSteps = 3;
  constexpr size_t kGroupSize = 5;
  constexpr size_t kLines = 3 * kGroupSize;
  constexpr int32_t kBase = 2 * kGroupSize;
  constexpr size_t kConvElems = 3 * kQkvDim;
  constexpr size_t kSsmElems = kNumHeads * kHeadDim * kHeadDim;
  Tensor qkv =
      UploadTensor(TYPE_BF16, {kSteps, kQkvDim}, std::vector<__nv_bfloat16>(kSteps * kQkvDim, __float2bfloat16(1.0f)));
  Tensor forget = ZeroTensor(TYPE_BF16, {kSteps, kNumHeads, kHeadDim});
  Tensor beta = ZeroTensor(TYPE_BF16, {kSteps, kNumHeads});
  Tensor gate = ZeroTensor(TYPE_BF16, {kSteps, kNumHeads, kHeadDim});
  Tensor weight = MakeCurrentTokenConvWeight();
  Tensor a_log = ZeroTensor(TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight = ZeroTensor(TYPE_BF16, {kHeadDim});
  Tensor conv = ZeroTensor(TYPE_BF16, {kLines, kConvElems});
  Tensor ssm = UploadTensor<float>(TYPE_FP32, {kLines, kSsmElems}, std::vector<float>(kLines * kSsmElems, 0.2f));
  Tensor indices = UploadTensor<int32_t>(TYPE_INT32, {1}, {kBase});
  Tensor groups = UploadTensor<int32_t>(TYPE_INT32, {1}, {2});
  Tensor seqlens = UploadTensor<uint64_t>(TYPE_UINT64, {2}, {0, kSteps});
  Tensor output = ZeroTensor(TYPE_BF16, {kSteps, kNumHeads, kHeadDim});
  KdaVerifyInputs inputs;
  inputs.common = MakeCommonInputs(qkv, forget, beta, gate, weight, a_log, dt_bias, norm_weight, conv, ssm, indices);
  inputs.state_group_indices = &groups;
  inputs.cu_seqlens = &seqlens;
  inputs.tokens_per_sequence = kSteps;
  inputs.state_group_size = kGroupSize;
  inputs.commit_dst_indices = &indices;
  ASSERT_TRUE(layer_.ForwardVerify(inputs, &output).OK());
  CUDA_CHECK(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()));
  for (const auto* state : {&conv, &ssm}) {
    const size_t payload = state->GetTotalBytes() / kLines;
    std::vector<uint8_t> committed(payload), checkpoint(payload);
    CUDA_CHECK(
        cudaMemcpy(committed.data(), state->GetPtr<uint8_t>() + kBase * payload, payload, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(checkpoint.data(), state->GetPtr<uint8_t>() + (kBase + kSteps - 1) * payload, payload,
                          cudaMemcpyDeviceToHost));
    ASSERT_EQ(std::memcmp(committed.data(), checkpoint.data(), payload), 0);
  }
}

// Compare against the old chain-plus-copy behavior with two real layer slices
// in each physical line, including all checkpoints and the not-yet-run layer.
TEST_F(KdaAttentionLayerTest, ContextCommitsMatchCopiesAcrossLayersAndStateDtypes) {
  constexpr size_t kBatch = 2;
  constexpr size_t kSteps = 6;
  constexpr size_t kLines = 3 * kSteps;
  constexpr size_t kTokens = kBatch * kSteps;
  constexpr size_t kConvElems = 3 * kQkvDim;
  constexpr size_t kConvBytes = kConvElems * sizeof(__nv_bfloat16);
  constexpr size_t kSsmElems = kNumHeads * kHeadDim * kHeadDim;
  auto values = [](size_t count, int salt) {
    std::vector<__nv_bfloat16> result(count);
    for (size_t i = 0; i < count; ++i) {
      result[i] = __float2bfloat16((static_cast<int>(i % 31) - 15 + salt) * 0.03f);
    }
    return result;
  };
  Tensor qkv = UploadTensor(TYPE_BF16, {kTokens, kQkvDim}, values(kTokens * kQkvDim, 1));
  Tensor forget = UploadTensor(TYPE_BF16, {kTokens, kNumHeads, kHeadDim}, values(kTokens * kTokenHeadDim, 2));
  Tensor beta = UploadTensor(TYPE_BF16, {kTokens, kNumHeads}, values(kTokens * kNumHeads, 3));
  Tensor output_gate = UploadTensor(TYPE_BF16, {kTokens, kNumHeads, kHeadDim}, values(kTokens * kTokenHeadDim, 4));
  Tensor conv_weight = UploadTensor<float>(TYPE_FP32, {kQkvDim, 4}, std::vector<float>(kQkvDim * 4, 0.25f));
  Tensor a_log = ZeroTensor(TYPE_FP32, {kNumHeads});
  Tensor dt_bias = ZeroTensor(TYPE_FP32, {kNumHeads, kHeadDim});
  Tensor norm_weight =
      UploadTensor(TYPE_BF16, {kHeadDim}, std::vector<__nv_bfloat16>(kHeadDim, __float2bfloat16(1.0f)));
  Tensor indices = UploadTensor<int32_t>(TYPE_INT32, {kBatch}, {2, 2 * kSteps});
  Tensor groups = UploadTensor<int32_t>(TYPE_INT32, {kBatch}, {0, 2});
  Tensor seqlens = UploadTensor<uint64_t>(TYPE_UINT64, {kBatch + 1}, {0, kSteps, kTokens});
  Tensor commits = UploadTensor<int32_t>(TYPE_INT32, {kBatch}, {-1, 2 * kSteps});
  Tensor expected_output = ZeroTensor(TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  Tensor actual_output = ZeroTensor(TYPE_BF16, {kTokens, kNumHeads, kHeadDim});
  auto download = [](const Tensor& tensor) {
    std::vector<uint8_t> bytes(tensor.GetTotalBytes());
    CUDA_CHECK(cudaMemcpy(bytes.data(), tensor.GetPtr<void>(), bytes.size(), cudaMemcpyDeviceToHost));
    return bytes;
  };

  for (DataType dtype : {TYPE_FP32, TYPE_BF16}) {
    const size_t ssm_bytes = kSsmElems * GetTypeSize(dtype);
    const size_t layer_bytes = kConvBytes + ssm_bytes;
    const size_t line_bytes = 2 * layer_bytes + 64;
    std::vector<uint8_t> initial(kLines * line_bytes, 0x5a);
    for (size_t line = 0; line < kLines; ++line) {
      for (size_t layer = 0; layer < 2; ++layer) {
        uint8_t* base = initial.data() + line * line_bytes + layer * layer_bytes;
        auto conv = values(kConvElems, static_cast<int>(line + layer));
        std::memcpy(base, conv.data(), kConvBytes);
        for (size_t i = 0; i < kSsmElems; ++i) {
          const float value = (static_cast<int>((i + line + layer) % 31) - 15) * 0.005f;
          if (dtype == TYPE_FP32) {
            std::memcpy(base + kConvBytes + i * sizeof(float), &value, sizeof(value));
          } else {
            const __nv_bfloat16 bf16 = __float2bfloat16(value);
            std::memcpy(base + kConvBytes + i * sizeof(bf16), &bf16, sizeof(bf16));
          }
        }
      }
    }
    for (const std::optional<float>& lower_bound : {std::optional<float>{}, std::optional<float>{-5.0f}}) {
      SCOPED_TRACE("dtype=" + std::to_string(dtype) + " bounded=" + std::to_string(lower_bound.has_value()));
      ASSERT_TRUE(layer_
                      .Init({KdaAttentionLayerParameters{
                                .num_heads = kNumHeads, .head_dim = kHeadDim, .gate_lower_bound = lower_bound}},
                            runtime_config, context_, 0)
                      .OK());
      Tensor expected = UploadTensor(TYPE_UINT8, {kLines, line_bytes}, initial);
      Tensor actual = UploadTensor(TYPE_UINT8, {kLines, line_bytes}, initial);
      for (size_t layer = 0; layer < 2; ++layer) {
        SCOPED_TRACE("layer=" + std::to_string(layer));
        KdaVerifyInputs inputs;
        inputs.common = MakeCommonInputs(qkv, forget, beta, output_gate, conv_weight, a_log, dt_bias, norm_weight,
                                         expected, expected, indices);
        inputs.common.ssm_dtype = dtype;
        inputs.common.conv_state_slot_stride = static_cast<int>(line_bytes / sizeof(__nv_bfloat16));
        inputs.common.ssm_state_slot_stride = static_cast<int>(line_bytes / GetTypeSize(dtype));
        inputs.state_group_indices = &groups;
        inputs.cu_seqlens = &seqlens;
        inputs.tokens_per_sequence = kSteps;
        inputs.state_group_size = kSteps;
        auto* expected_base = expected.GetPtr<uint8_t>() + layer * layer_bytes;
        inputs.common.conv_state = expected_base;
        inputs.common.ssm_state = expected_base + kConvBytes;
        ASSERT_TRUE(layer_.ForwardVerify(inputs, &expected_output).OK());
        auto stream = context_->device->GetPrimaryComputeStream().Get();
        const size_t dst = 2 * kSteps * line_bytes;
        const size_t src = (3 * kSteps - 1) * line_bytes;
        CUDA_CHECK(
            cudaMemcpyAsync(expected_base + dst, expected_base + src, kConvBytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(expected_base + dst + kConvBytes, expected_base + src + kConvBytes, ssm_bytes,
                                   cudaMemcpyDeviceToDevice, stream));

        auto* actual_base = actual.GetPtr<uint8_t>() + layer * layer_bytes;
        inputs.common.conv_state = actual_base;
        inputs.common.ssm_state = actual_base + kConvBytes;
        inputs.commit_dst_indices = &commits;
        ASSERT_TRUE(layer_.ForwardVerify(inputs, &actual_output).OK());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto expected_bytes = download(expected);
        const auto actual_bytes = download(actual);
        ASSERT_EQ(std::memcmp(expected_bytes.data(), actual_bytes.data(), expected_bytes.size()), 0);
        const auto expected_values = download(expected_output);
        const auto actual_values = download(actual_output);
        ASSERT_EQ(std::memcmp(expected_values.data(), actual_values.data(), expected_values.size()), 0);
        if (layer == 0) {
          for (size_t line = 0; line < kLines; ++line) {
            const size_t offset = line * line_bytes + layer_bytes;
            ASSERT_EQ(std::memcmp(actual_bytes.data() + offset, initial.data() + offset, layer_bytes + 64), 0);
          }
        }
      }
    }
  }
}

}  // namespace ksana_llm
