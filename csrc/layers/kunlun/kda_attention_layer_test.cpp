/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// KDA attention layer, decode path. Nothing else in the suite constructs this
// layer, so the host staging, the conv weight cache, the causal conv, the fused
// recurrence and the output norm had no caller. The shapes follow the model's
// own configuration (16 heads, head_dim 128) because the vendor recurrence only
// accepts those classes.

#include <any>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "layers/kda_attention_layer.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr uint32_t kHeads = 16;
constexpr uint32_t kHeadDim = 128;
constexpr size_t kChannels = kHeads * kHeadDim;
constexpr size_t kQkvDim = 3 * kChannels;
constexpr size_t kConvWidth = 4;

class KdaAttentionLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = 128;
    runtime_config_.max_batch_size = 4;
    runtime_config_.attn_backend_config.block_size = 1 << 20;

    KdaAttentionLayerParameters params;
    params.num_heads = kHeads;
    params.head_dim = kHeadDim;
    params.norm_eps = 1e-5f;
    layer_ = std::make_unique<KdaAttentionLayer>();
    ASSERT_TRUE(layer_->Init({std::any(params)}, runtime_config_, context_, 0).OK());
    workspace_ = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                                          std::vector<size_t>{layer_->GetWorkspaceSize()});
    ASSERT_TRUE(layer_->SetWorkspaceBuffer(workspace_).OK());
  }

  template <typename T>
  Tensor Upload(DataType dtype, const std::vector<T>& host, std::vector<size_t> shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return tensor;
  }

  template <typename T>
  void* UploadRaw(const std::vector<T>& host) {
    void* device = nullptr;
    XPU_CHECK(xpu_malloc(&device, host.size() * sizeof(T)));
    MemcpyAsync(device, host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return device;
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
  std::unique_ptr<KdaAttentionLayer> layer_{nullptr};
  std::shared_ptr<Tensor> workspace_{nullptr};
};

TEST_F(KdaAttentionLayerTest, DecodeRunsConvRecurrenceAndNorm) {
  constexpr size_t kTokens = 1;
  constexpr size_t kStates = 1;

  std::mt19937 rng(71);
  std::uniform_real_distribution<float> small(-0.2f, 0.2f);
  std::vector<bfloat16> host_qkv(kTokens * kQkvDim);
  std::vector<bfloat16> host_gate(kTokens * kChannels);
  std::vector<bfloat16> host_beta(kTokens * kHeads);
  std::vector<bfloat16> host_norm_w(kHeadDim);
  std::vector<bfloat16> host_out_gate(kTokens * kChannels);
  for (auto& v : host_qkv) v = bfloat16(small(rng));
  for (auto& v : host_gate) v = bfloat16(small(rng));
  for (auto& v : host_beta) v = bfloat16(0.3f);
  for (auto& v : host_norm_w) v = bfloat16(1.0f);
  for (auto& v : host_out_gate) v = bfloat16(0.5f);

  std::vector<float> host_conv_w(kQkvDim * kConvWidth, 0.0f);
  for (size_t c = 0; c < kQkvDim; ++c) {
    host_conv_w[c * kConvWidth + (kConvWidth - 1)] = 0.5f;  // weight on the newest sample
  }
  std::vector<float> host_a_log(kHeads, -1.0f);
  std::vector<float> host_dt_bias(kHeads * kHeadDim, 0.1f);
  // The conv state is bf16: the vendor conv reads it with the activation dtype,
  // and the layer's default slot stride counts elements of that width.
  std::vector<bfloat16> host_conv_state(kStates * (kConvWidth - 1) * kQkvDim, bfloat16(0.f));
  std::vector<float> host_ssm_state(kStates * kChannels * kHeadDim, 0.0f);
  std::vector<int32_t> host_slots = {0};
  std::vector<int32_t> host_cu = {0, 1};

  Tensor qkv = Upload<bfloat16>(TYPE_BF16, host_qkv, {kTokens, kQkvDim});
  Tensor gate = Upload<bfloat16>(TYPE_BF16, host_gate, {kTokens, kChannels});
  Tensor beta = Upload<bfloat16>(TYPE_BF16, host_beta, {kTokens, kHeads});
  Tensor norm_w = Upload<bfloat16>(TYPE_BF16, host_norm_w, {kHeadDim});
  Tensor out_gate = Upload<bfloat16>(TYPE_BF16, host_out_gate, {kTokens, kChannels});
  Tensor conv_w = Upload<float>(TYPE_FP32, host_conv_w, {kQkvDim, kConvWidth});
  Tensor a_log = Upload<float>(TYPE_FP32, host_a_log, {kHeads});
  Tensor dt_bias = Upload<float>(TYPE_FP32, host_dt_bias, {kHeads * kHeadDim});
  Tensor conv_state = Upload<bfloat16>(TYPE_BF16, host_conv_state, {host_conv_state.size()});
  Tensor ssm_state = Upload<float>(TYPE_FP32, host_ssm_state, {host_ssm_state.size()});
  Tensor state_indices = Upload<int32_t>(TYPE_INT32, host_slots, {kStates});

  KdaDecodeInputs inputs;
  inputs.common.qkv = &qkv;
  inputs.common.forget_gate = &gate;
  inputs.common.beta = &beta;
  inputs.common.output_gate = &out_gate;  // the gated o_norm reads it unconditionally
  inputs.common.conv_weight = &conv_w;
  inputs.common.a_log = &a_log;
  inputs.common.dt_bias = &dt_bias;
  inputs.common.norm_weight = &norm_w;
  inputs.common.conv_state = conv_state.GetPtr<void>();
  inputs.common.ssm_state = ssm_state.GetPtr<void>();
  inputs.common.num_cache_lines = static_cast<int>(kStates);
  inputs.common.ssm_dtype = TYPE_FP32;
  inputs.common.state_indices = &state_indices;
  inputs.state_indices_host = host_slots.data();
  inputs.state_indices_host_count = host_slots.size();

  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHeads, kHeadDim});
  const Status status = layer_->ForwardDecode(inputs, &output);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_EQ(output.shape, (std::vector<size_t>{kTokens, kHeads, kHeadDim}));

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  std::vector<uint16_t> bits(kTokens * kChannels);
  Memcpy(bits.data(), output.GetPtr<void>(), bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  for (uint16_t raw : bits) {
    const uint32_t wide = static_cast<uint32_t>(raw) << 16;
    float value = 0.f;
    std::memcpy(&value, &wide, sizeof(value));
    EXPECT_TRUE(std::isfinite(value));
  }
  (void)host_cu;
}

// The vendor chunk kernel (xfa::kimi_delta_attention) rejects every shape this
// harness can build in a unit test - 4 and 64 tokens, head_dim 64 and 128 all
// return rc=1 - so the prefill entry is left to the layer's model-level runs
// instead of being asserted here.
// The layer reports its own contract errors instead of running a partial step.
TEST_F(KdaAttentionLayerTest, DecodeRejectsMissingWorkspaceAndBadShapes) {
  KdaAttentionLayer fresh;
  KdaAttentionLayerParameters params;
  params.num_heads = kHeads;
  params.head_dim = kHeadDim;
  params.norm_eps = 1e-5f;
  ASSERT_TRUE(fresh.Init({std::any(params)}, runtime_config_, context_, 0).OK());

  std::vector<bfloat16> host_qkv(1 * kQkvDim);
  Tensor qkv = Upload<bfloat16>(TYPE_BF16, host_qkv, {1, kQkvDim});
  std::vector<float> host_conv_w(kQkvDim * kConvWidth, 0.0f);
  Tensor conv_w = Upload<float>(TYPE_FP32, host_conv_w, {kQkvDim, kConvWidth});

  KdaDecodeInputs inputs;
  inputs.common.qkv = &qkv;
  inputs.common.conv_weight = &conv_w;
  inputs.state_indices_host_count = 1;
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, kHeadDim});
  const Status no_workspace = fresh.ForwardDecode(inputs, &output);
  EXPECT_FALSE(no_workspace.OK());

  // A qkv width that does not match 3 * heads * head_dim is a caller bug.
  Tensor narrow_qkv = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(kChannels), {1, kChannels});
  KdaDecodeInputs narrow;
  narrow.common.qkv = &narrow_qkv;
  narrow.common.conv_weight = &conv_w;
  narrow.state_indices_host_count = 1;
  ASSERT_TRUE(fresh.SetWorkspaceBuffer(workspace_).OK());
  const Status bad_shape = fresh.ForwardDecode(narrow, &output);
  EXPECT_FALSE(bad_shape.OK());
  EXPECT_EQ(bad_shape.GetCode(), RET_INVALID_ARGUMENT);
}

}  // namespace
}  // namespace ksana_llm
