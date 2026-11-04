/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// KDA attention layer, decode path. Nothing else in the suite constructs this
// layer, so the host staging, the conv weight cache, the causal conv, the fused
// recurrence and the output norm had no caller. The shapes follow the model's
// own configuration (16 heads, head_dim 128) because the vendor recurrence only
// accepts those classes.

#include <xpu/xdnn.h>
#include <xpudnn.h>
#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/kda_kernel_wrapper.h"
#include "layers/kda_attention_layer.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"
#include "utils/utils.h"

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
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/32, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = 128;
    runtime_config_.max_batch_size = 32;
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
  // Kunlun bfloat16 is uint16_t storage: encode bits, do not numerically cast.
  for (auto& v : host_qkv) v = kunlun_host::Fp32ToBf16Rounded(small(rng));
  for (auto& v : host_gate) v = kunlun_host::Fp32ToBf16Rounded(small(rng));
  for (auto& v : host_beta) v = kunlun_host::Fp32ToBf16Rounded(0.3f);
  for (auto& v : host_norm_w) v = kunlun_host::Fp32ToBf16Rounded(1.0f);
  for (auto& v : host_out_gate) v = kunlun_host::Fp32ToBf16Rounded(0.5f);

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
  // Model prefill uses the same workspace with a different LoD and zero
  // initial-state flags. Poison all scratch between decode calls: immutable
  // decode constants must be independent of this buffer.
  const auto expected = bits;
  // This SDK does not support cudaMemsetAsync. Upload poison through the same
  // supported copy path as prefill, retaining the scratch-independence check.
  std::vector<uint8_t> poison(workspace_->GetTotalBytes(), 0xa5);
  MemcpyAsync(workspace_->GetPtr<void>(), poison.data(), poison.size(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetPrimaryComputeStream());
  MemcpyAsync(qkv.GetPtr<void>(), host_qkv.data(), host_qkv.size() * sizeof(bfloat16), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetPrimaryComputeStream());
  MemcpyAsync(conv_state.GetPtr<void>(), host_conv_state.data(), host_conv_state.size() * sizeof(bfloat16),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetPrimaryComputeStream());
  MemcpyAsync(ssm_state.GetPtr<void>(), host_ssm_state.data(), host_ssm_state.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(layer_->ForwardDecode(inputs, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  Memcpy(bits.data(), output.GetPtr<void>(), bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(bits, expected);
  (void)host_cu;
}

// Exercise the real FP32 -> cached BF16 -> [width, channels] production path.
// Comparing the two cached layouts catches byte reinterpretation before any
// numerical tolerance or generated-text comparison can hide it.
TEST_F(KdaAttentionLayerTest, TransposedConvCacheUsesCastBf16Weights) {
  const bfloat16 one = kunlun_host::Fp32ToBf16Rounded(1.f);
  const bfloat16 small = kunlun_host::Fp32ToBf16Rounded(0.1f);
  const bfloat16 zero = 0;
  Tensor qkv = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(kQkvDim, small), {1, kQkvDim});
  Tensor gate = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(kChannels, zero), {1, kChannels});
  Tensor beta = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(kHeads, zero), {1, kHeads});
  Tensor norm = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(kHeadDim, one), {kHeadDim});
  Tensor a_log = Upload<float>(TYPE_FP32, std::vector<float>(kHeads, -1.f), {kHeads});
  Tensor dt_bias = Upload<float>(TYPE_FP32, std::vector<float>(kChannels, 0.1f), {kChannels});
  Tensor conv_state = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(3 * kQkvDim, zero), {3 * kQkvDim});
  Tensor ssm_state = Upload<float>(TYPE_FP32, std::vector<float>(kChannels * kHeadDim, 0.f),
                                  {kChannels * kHeadDim});
  std::vector<int32_t> slots{0};
  Tensor indices = Upload<int32_t>(TYPE_INT32, slots, {1});
  std::vector<float> weights(kQkvDim * kConvWidth);
  const float pattern[] = {0.f, 1.f, -2.f, 0.5f, 4.f, -0.25f, 0.125f, 1.5f};
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = pattern[i % 8];
  Tensor weight = Upload<float>(TYPE_FP32, weights, {kQkvDim, kConvWidth});
  KdaDecodeInputs inputs;
  inputs.common.qkv = &qkv;
  inputs.common.forget_gate = &gate;
  inputs.common.beta = &beta;
  inputs.common.output_gate = &gate;
  inputs.common.conv_weight = &weight;
  inputs.common.a_log = &a_log;
  inputs.common.dt_bias = &dt_bias;
  inputs.common.norm_weight = &norm;
  inputs.common.conv_state = conv_state.GetPtr<void>();
  inputs.common.ssm_state = ssm_state.GetPtr<void>();
  inputs.common.num_cache_lines = 1;
  inputs.common.state_indices = &indices;
  inputs.state_indices_host = slots.data();
  inputs.state_indices_host_count = slots.size();
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, kHeadDim});
  ASSERT_TRUE(layer_->ForwardDecode(inputs, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  std::vector<uint16_t> cast(weights.size()), transposed(weights.size()), expected(weights.size());
  Memcpy(cast.data(), layer_->conv_weight_bf16_, cast.size() * 2, MEMCPY_DEVICE_TO_HOST);
  Memcpy(transposed.data(), layer_->conv_weight_wd_bf16_, transposed.size() * 2, MEMCPY_DEVICE_TO_HOST);
  for (size_t c = 0; c < kQkvDim; ++c) {
    for (size_t t = 0; t < kConvWidth; ++t) {
      EXPECT_EQ(cast[c * kConvWidth + t], kunlun_host::Fp32ToBf16Rounded(weights[c * kConvWidth + t]));
      expected[t * kQkvDim + c] = cast[c * kConvWidth + t];
    }
  }
  EXPECT_EQ(transposed, expected);

  // Keep the old Tensor alive so reload has a distinct source address. The
  // transposed allocation may be reused, but its contents must be refreshed.
  for (auto& v : weights) v *= -0.5f;
  Tensor reloaded = Upload<float>(TYPE_FP32, weights, {kQkvDim, kConvWidth});
  inputs.common.conv_weight = &reloaded;
  ASSERT_TRUE(layer_->ForwardDecode(inputs, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  Memcpy(cast.data(), layer_->conv_weight_bf16_, cast.size() * 2, MEMCPY_DEVICE_TO_HOST);
  Memcpy(transposed.data(), layer_->conv_weight_wd_bf16_, transposed.size() * 2, MEMCPY_DEVICE_TO_HOST);
  for (size_t c = 0; c < kQkvDim; ++c) {
    for (size_t t = 0; t < kConvWidth; ++t) {
      EXPECT_EQ(cast[c * kConvWidth + t], kunlun_host::Fp32ToBf16Rounded(weights[c * kConvWidth + t]));
      expected[t * kQkvDim + c] = cast[c * kConvWidth + t];
    }
  }
  EXPECT_EQ(transposed, expected);
}

// Reference uses the same vendor arithmetic as the candidate, but constructs
// weights independently from FP32. This is an exact integration/ABI test, not
// a tolerance comparison between two different vendor convolution algorithms.
TEST_F(KdaAttentionLayerTest, DecodeUpdateMatchesExplicitVendorPath) {
  constexpr size_t kStates = 37;
  auto bf = [](float v) { return kunlun_host::Fp32ToBf16Rounded(v); };
  auto* stream = context_->device->GetPrimaryComputeStream().Get();
  auto* xdnn_ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));
  auto* xpu_ctx = static_cast<xpytorch::xpu::api::Context*>(context_->device->ext->GetXpuKernelContext(stream));
  for (size_t batch : {1u, 4u, 32u}) {
    for (bool strided : {false, true}) {
      for (bool padding : {false, true}) {
        SCOPED_TRACE(testing::Message() << "batch=" << batch << " strided=" << strided << " padding=" << padding);
        const size_t conv_stride = 3 * kQkvDim + (strided ? 256 : 0);
        const size_t ssm_stride = kChannels * kHeadDim + (strided ? 128 : 0);
        std::vector<bfloat16> host_qkv(batch * kQkvDim), host_g(batch * kChannels);
        for (size_t i = 0; i < host_qkv.size(); ++i) host_qkv[i] = bf((static_cast<int>(i % 31) - 15) / 64.f);
        for (size_t i = 0; i < host_g.size(); ++i) host_g[i] = bf((static_cast<int>(i % 9) - 4) / 16.f);
        std::vector<float> host_w(kQkvDim * kConvWidth);
        std::vector<bfloat16> host_wt(host_w.size());
        const float taps[] = {0.25f, -0.125f, 0.0625f, 0.375f};
        for (size_t c = 0; c < kQkvDim; ++c) {
          for (size_t t = 0; t < kConvWidth; ++t) {
            host_w[c * kConvWidth + t] = taps[(c + t) % kConvWidth];
            host_wt[t * kQkvDim + c] = bf(host_w[c * kConvWidth + t]);
          }
        }
        std::vector<bfloat16> host_conv(kStates * conv_stride, bf(0.03125f));
        std::vector<float> host_ssm(kStates * ssm_stride, 0.00390625f);
        std::vector<int32_t> slots(batch), cu(batch + 1);
        for (size_t i = 0; i < batch; ++i) slots[i] = static_cast<int32_t>((i * 7) % kStates);
        if (padding) slots.back() = -1;
        for (size_t i = 0; i <= batch; ++i) cu[i] = static_cast<int32_t>(i);
        Tensor qkv = Upload<bfloat16>(TYPE_BF16, host_qkv, {batch, kQkvDim});
        Tensor ref_qkv = Upload<bfloat16>(TYPE_BF16, host_qkv, {batch, kQkvDim});
        Tensor g = Upload<bfloat16>(TYPE_BF16, host_g, {batch, kChannels});
        Tensor beta = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(batch * kHeads, bf(0.3f)), {batch, kHeads});
        Tensor out_gate =
            Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(batch * kChannels, bf(0.5f)), {batch, kChannels});
        Tensor norm = Upload<bfloat16>(TYPE_BF16, std::vector<bfloat16>(kHeadDim, bf(1.f)), {kHeadDim});
        Tensor weight = Upload<float>(TYPE_FP32, host_w, {kQkvDim, kConvWidth});
        Tensor wt = Upload<bfloat16>(TYPE_BF16, host_wt, {kConvWidth, kQkvDim});
        Tensor a_log = Upload<float>(TYPE_FP32, std::vector<float>(kHeads, -1.f), {kHeads});
        Tensor dt_bias = Upload<float>(TYPE_FP32, std::vector<float>(kChannels, 0.1f), {kChannels});
        Tensor conv = Upload<bfloat16>(TYPE_BF16, host_conv, {host_conv.size()});
        Tensor ref_conv = Upload<bfloat16>(TYPE_BF16, host_conv, {host_conv.size()});
        Tensor ssm = Upload<float>(TYPE_FP32, host_ssm, {host_ssm.size()});
        Tensor ref_ssm = Upload<float>(TYPE_FP32, host_ssm, {host_ssm.size()});
        Tensor indices = Upload<int32_t>(TYPE_INT32, slots, {batch});
        Tensor cu_dev = Upload<int32_t>(TYPE_INT32, cu, {batch + 1});
        Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {batch, kChannels});
        Tensor k(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {batch, kChannels});
        Tensor v(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {batch, kChannels});
        Tensor beta_fp(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {batch, kHeads});
        Tensor core(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {batch, kHeads, kHeadDim});
        Tensor expected(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {batch, kHeads, kHeadDim});
        Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {batch, kHeads, kHeadDim});
        KdaDecodeInputs inputs;
        inputs.common.qkv = &qkv;
        inputs.common.forget_gate = &g;
        inputs.common.beta = &beta;
        inputs.common.output_gate = &out_gate;
        inputs.common.conv_weight = &weight;
        inputs.common.a_log = &a_log;
        inputs.common.dt_bias = &dt_bias;
        inputs.common.norm_weight = &norm;
        inputs.common.conv_state = conv.GetPtr<void>();
        inputs.common.ssm_state = ssm.GetPtr<void>();
        inputs.common.num_cache_lines = kStates;
        inputs.common.conv_state_slot_stride = static_cast<int>(conv_stride);
        inputs.common.ssm_state_slot_stride = static_cast<int>(ssm_stride);
        inputs.common.state_indices = &indices;
        inputs.state_indices_host = slots.data();
        inputs.state_indices_host_count = batch;
        for (int step = 0; step < 3; ++step) {
          SCOPED_TRACE(testing::Message() << "step=" << step);
          MemcpyAsync(qkv.GetPtr<void>(), host_qkv.data(), host_qkv.size() * 2, MEMCPY_HOST_TO_DEVICE,
                      context_->device->GetPrimaryComputeStream());
          MemcpyAsync(ref_qkv.GetPtr<void>(), host_qkv.data(), host_qkv.size() * 2, MEMCPY_HOST_TO_DEVICE,
                      context_->device->GetPrimaryComputeStream());
          MemcpyAsync(indices.GetPtr<void>(), slots.data(), slots.size() * 4, MEMCPY_HOST_TO_DEVICE,
                      context_->device->GetPrimaryComputeStream());
          ASSERT_TRUE(layer_->ForwardDecode(inputs, &output).OK());
          auto* ref_qkv_ptr = reinterpret_cast<::bfloat16*>(ref_qkv.GetPtr<void>());
          auto* ref_wt_ptr = reinterpret_cast<::bfloat16*>(wt.GetPtr<void>());
          auto* ref_conv_ptr = reinterpret_cast<::bfloat16*>(ref_conv.GetPtr<void>());
          ASSERT_EQ((baidu::xpu::xpudnn::causal_conv1d_update<::bfloat16, ::bfloat16, ::bfloat16, tfloat32>(
                        xdnn_ctx, ref_qkv_ptr, ref_wt_ptr, ref_qkv_ptr, ref_conv_ptr, nullptr, kQkvDim, kConvWidth, 1,
                        kStates, 3, batch, nullptr, nullptr, nullptr, nullptr,
                        {nullptr, static_cast<int64_t>(batch), indices.GetPtr<int32_t>()}, {}, {},
                        baidu::xpu::api::Activation_t::SWISH, -1, conv_stride, false, {}, true, false)),
                    0);
          auto* rq = q.GetPtr<bfloat16>();
          auto* rk = k.GetPtr<bfloat16>();
          auto* rv = v.GetPtr<bfloat16>();
          if (batch == 1) {
            rq = ref_qkv.GetPtr<bfloat16>();
            rk = rq + kChannels;
            rv = rk + kChannels;
          } else {
            auto* ref_base = ref_qkv.GetPtr<bfloat16>();
            ASSERT_EQ(XpuCopy2d<bfloat16>(xpu_ctx, ref_base, rq, batch, kQkvDim, kChannels, kChannels), 0);
            ASSERT_EQ(XpuCopy2d<bfloat16>(xpu_ctx, ref_base + kChannels, rk, batch, kQkvDim, kChannels, kChannels), 0);
            ASSERT_EQ(
                XpuCopy2d<bfloat16>(xpu_ctx, ref_base + 2 * kChannels, rv, batch, kQkvDim, kChannels, kChannels), 0);
          }
          ASSERT_EQ(
              (XpuCast<bfloat16, float>(xpu_ctx, beta.GetPtr<bfloat16>(), beta_fp.GetPtr<float>(), batch * kHeads)),
              0);
          XpuKdaRecurrentParams recurrent;
          recurrent.ctx = xdnn_ctx;
          recurrent.stream = stream;
          recurrent.q = rq;
          recurrent.k = rk;
          recurrent.v = rv;
          recurrent.raw_g = g.GetPtr<bfloat16>();
          recurrent.raw_beta = beta_fp.GetPtr<float>();
          recurrent.a_log = a_log.GetPtr<float>();
          recurrent.dt_bias = dt_bias.GetPtr<float>();
          recurrent.state = ref_ssm.GetPtr<void>();
          recurrent.state_indices = indices.GetPtr<int32_t>();
          recurrent.output = core.GetPtr<bfloat16>();
          recurrent.cu_seqlens = cu_dev.GetPtr<int32_t>();
          recurrent.cu_host = cu.data();
          recurrent.slots_host = slots.data();
          recurrent.scale = 1.f / std::sqrt(static_cast<float>(kHeadDim));
          recurrent.has_dt_bias = true;
          recurrent.num_sequences = batch;
          recurrent.num_tokens = batch;
          recurrent.num_chunks = batch;
          recurrent.num_heads = kHeads;
          recurrent.head_dim = kHeadDim;
          recurrent.num_states = kStates;
          recurrent.state_stride = ssm_stride;
          ASSERT_EQ(XpuFusedRecurrentKda(recurrent), 0);
          ASSERT_EQ(XpuRmsNormGatedSigmoid<bfloat16>(xdnn_ctx, core.GetPtr<bfloat16>(), expected.GetPtr<bfloat16>(),
                      out_gate.GetPtr<bfloat16>(), batch * kHeads, kHeadDim, 1e-5f, norm.GetPtr<bfloat16>()), 0);
          StreamSynchronize(context_->device->GetPrimaryComputeStream());
          auto compare = [&](Tensor& actual, Tensor& reference) {
            std::vector<uint8_t> a(actual.GetTotalBytes()), b(reference.GetTotalBytes());
            Memcpy(a.data(), actual.GetPtr<void>(), a.size(), MEMCPY_DEVICE_TO_HOST);
            Memcpy(b.data(), reference.GetPtr<void>(), b.size(), MEMCPY_DEVICE_TO_HOST);
            EXPECT_EQ(a, b);
          };
          compare(qkv, ref_qkv);
          compare(conv, ref_conv);
          compare(ssm, ref_ssm);
          compare(output, expected);
          std::rotate(slots.begin(), slots.begin() + 1, slots.end());
        }
      }
    }
  }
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
