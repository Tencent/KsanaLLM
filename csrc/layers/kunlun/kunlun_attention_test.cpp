/* Copyright 2026 Tencent Inc.  All rights reserved.

   FlashAttentionLayer::Forward() functional test on Kunlun XPU.
   Uses TYPE_FP16 (the only supported path) with random float16 QKV data.
   Verifies the full pipeline: QKV-split → RoPE-skip → XpuFlashAttentionContext → KV-scatter.

   Build:
     cmake .. -DWITH_KUNLUN=ON -DWITH_TESTING=ON
     make kunlun_layer_test

   Run:
     ./bin/kunlun_layer_test --gtest_filter=*FlashAttention*
==============================================================================*/

#include <infer_ops.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#include "device/common_device.h"
#include "device/device_types.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/compressor_layer.h"
#include "layers/flash_attention_layer.h"
#include "layers/layer_workspace_manager.h"
#include "layers/paged_attention_layer.h"
#include "test.h"
#include "utils/logger.h"

namespace ksana_llm {

using kunlun_host::Fp32ToHalf;
using kunlun_host::HalfToFp32;

// ── Qwen3-0.6B config ────────────────────────────────────────────────────────
static constexpr int kNumHeads = 16;
static constexpr int kNumKvHeads = 8;
static constexpr int kHeadDim = 128;
static constexpr int kLayerNum = 28;
static constexpr int kLayerIndex = 0;
static constexpr int kBlockTokenNum = 16;

static constexpr int kBatchSize = 2;
static constexpr int kSeqLen0 = 3;
static constexpr int kSeqLen1 = 5;
static constexpr int kTotalTokenNum = kSeqLen0 + kSeqLen1;  // 8
static constexpr int kMaxBlockNum = 64;
static constexpr int kSlotMappingDim = kTotalTokenNum;

// ── Testable subclass ─────────────────────────────────────────────────────────
template <typename Layer>
class TestableAttentionRopeLayer : public Layer {
 public:
  Status SetNeoxCacheForTest(Tensor& cache) {
    kunlun::RotaryEmbeddingParam params;
    params.rotary_dim = this->head_size_;
    params.max_position_embeddings = this->max_position_embeddings_ = cache.shape[1];
    params.base = this->base_;
    params.cache_layout = kunlun::CosSinCacheLayout::kNeox;
    this->rotary_embedding_klx_.emplace();
    this->rotary_embedding_klx_->SetConfig(cache.GetPtr<void>(), params);
    return this->rotary_embedding_klx_->InitCosSinCache(this->inter_data_type_,
                                                        this->context_->device->GetMemoryManageStream());
  }

  std::vector<uint16_t> ReadSplitKeysForTest(size_t tokens) {
    std::vector<uint16_t> keys(tokens * this->num_kv_heads_ * this->head_size_);
    const auto* src =
        this->workspace_buffer_->template GetPtr<float16>() + tokens * this->num_heads_ * this->head_size_;
    Memcpy(keys.data(), src, keys.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    return keys;
  }
};

class TestableFlashAttentionLayer : public TestableAttentionRopeLayer<FlashAttentionLayer> {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, bool use_qk_norm = false) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    kv_cache_dtype_ = dtype;
    tp_size_ = 1;
    dp_size_ = 1;
    attn_dp_atp_size_ = 1;
    attn_dp_group_id_ = 0;
    attn_dp_rank_id_ = 0;

    layer_num_ = kLayerNum;
    layer_index_ = kLayerIndex;
    block_token_num_ = kBlockTokenNum;
    block_size_ = kBlockTokenNum * kNumKvHeads * kHeadDim * sizeof(uint16_t);
    num_heads_ = kNumHeads;
    num_kv_heads_ = kNumKvHeads;
    head_size_ = kHeadDim;
    stride_size_ = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;
    tensor_para_size_ = 1;
    max_position_embeddings_ = 32768;
    base_ = 1000000.0f;
    use_qk_norm_ = use_qk_norm;
    layernorm_eps_ = 1e-6f;
    enable_qk_pre_norm_before_rotary_pos_ = false;
    k_scale_ = 1.0f;
    v_scale_ = 1.0f;
    is_causal_ = true;
    rotary_embedding_klx_.reset();  // RoPE skipped without a configured cache.

    mm_quant_mode_ = QUANT_NONE;
    q_lora_rank_ = 0;
    kv_lora_rank_ = 0;
    qk_nope_head_dim_ = 0;
    qk_rope_head_dim_ = 0;
    v_head_dim_ = 0;
    attn_scale_ = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    attn_temperature_tuning_ = 0;
    floor_scale_ = 0;

    // workspace: q_cont + k_cont + v_cont for all tokens.
    // When QK-norm is enabled, the layer casts norm weights (fp16) to fp32 into
    // the region immediately after the QKV split buffers, so we need extra space.
    int q_dim = kNumHeads * kHeadDim;
    int kv_dim = kNumKvHeads * kHeadDim;
    size_t ws_bytes = static_cast<size_t>(kTotalTokenNum) * (q_dim + 2 * kv_dim) * sizeof(uint16_t);
    if (use_qk_norm) ws_bytes += 2 * static_cast<size_t>(kHeadDim) * sizeof(float);
    workspace_buffer_ =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  }
};

// ── Test fixture ──────────────────────────────────────────────────────────────
class KunlunFlashAttentionTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
  }
  void TearDown() override {}

  std::shared_ptr<Context> context_{nullptr};
};

// ── Helper: build float16 host vector from float data ────────────────────────
static std::vector<uint16_t> ToFloat16(const std::vector<float>& f) {
  std::vector<uint16_t> h(f.size());
  for (size_t i = 0; i < f.size(); ++i) h[i] = Fp32ToHalf<float16>(f[i]);
  return h;
}

// Compare the fused QK-norm + RoPE output with the separately normalized keys
// rotated on the CPU. Nonzero positions catch reading the wrong cache layout.
static void ExpectNeoxRotatedKeys(const std::vector<uint16_t>& normalized, const std::vector<uint16_t>& rotated,
                                  const std::vector<int64_t>& positions) {
  for (size_t token = 0; token < positions.size(); ++token) {
    for (int head = 0; head < kNumKvHeads; ++head) {
      for (int dim = 0; dim < kHeadDim / 2; ++dim) {
        const size_t index = (token * kNumKvHeads + head) * kHeadDim + dim;
        const float angle = positions[token] / std::pow(1000000.0f, 2.0f * dim / kHeadDim);
        const float first = HalfToFp32<float16>(normalized[index]);
        const float second = HalfToFp32<float16>(normalized[index + kHeadDim / 2]);
        EXPECT_NEAR(HalfToFp32<float16>(rotated[index]), first * std::cos(angle) - second * std::sin(angle), 0.005f);
        EXPECT_NEAR(HalfToFp32<float16>(rotated[index + kHeadDim / 2]),
                    second * std::cos(angle) + first * std::sin(angle), 0.005f);
      }
    }
  }
}

// The caller has already run Forward without RoPE. Re-run it with a NeoX cache
// and compare the keys against a CPU rotation of that normalized baseline.
template <typename Layer, typename Forward>
static void ExpectForwardNeoxRope(Layer& layer, Tensor& cache, Stream& stream, const std::vector<int64_t>& positions,
                                  Forward forward) {
  const auto normalized = layer.ReadSplitKeysForTest(positions.size());
  ASSERT_TRUE(layer.SetNeoxCacheForTest(cache).OK());
  ASSERT_TRUE(forward().OK());
  StreamSynchronize(stream);
  ExpectNeoxRotatedKeys(normalized, layer.ReadSplitKeysForTest(positions.size()), positions);
}

// ── Test ──────────────────────────────────────────────────────────────────────
TEST_F(KunlunFlashAttentionTest, ForwardFloat16) {
  constexpr int kQkvDim = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;  // 4096
  constexpr int kOutDim = kNumHeads * kHeadDim;                      // 2048

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  // ── input[0]: qkv_tensor [total_token_num, qkv_dim], FP16 ────────────────
  Tensor qkv_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                    {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kQkvDim)});
  {
    std::vector<float> f(kTotalTokenNum * kQkvDim);
    for (auto& v : f) v = dist(rng);
    auto h = ToFloat16(f);
    MemcpyAsync(qkv_tensor.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── input[1]: rotary_embedding_pos [total_token_num], int64 ──────────────
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokenNum)});
  {
    std::vector<int64_t> positions = {0, 1, 2, 0, 1, 2, 3, 4};
    MemcpyAsync(rotary_pos.GetPtr<void>(), positions.data(), positions.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── input[2]: slot_mapping [layer_num * slot_mapping_dim], int32 ─────────
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotMappingDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotMappingDim);
    for (int layer = 0; layer < kLayerNum; ++layer) {
      for (int t = 0; t < kSlotMappingDim; ++t) slots[layer * kSlotMappingDim + t] = t;
    }
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── input[3,4]: k_cache / v_cache [max_block_num, block_token_num, num_kv_heads, head_size], FP16
  Tensor k_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  Tensor v_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});

  // ── input[7]: atb_attention_attr [2], uint64, HOST ────────────────────────
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotMappingDim);  // layers_slot_mapping_dim_1
    p[1] = static_cast<uint64_t>(4);                // max_num_blocks_per_query
  }

  // ── output[0]: flash_attention_output [total_token_num, num_heads * head_size], FP16
  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                       {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kOutDim)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  // input[8], input[9]: well-formed QK-norm weights (identity, all 1.0f) — no placeholders,
  // the layer expects non-null norm inputs.
  Tensor q_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim, 1.0f);
    auto h = ToFloat16(fw);
    MemcpyAsync(q_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor k_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim, 1.0f);
    auto h = ToFloat16(fw);
    MemcpyAsync(k_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // input[10]: qlod_host_tensor [batch_size+1], int32, HOST — cumulative token offsets
  Tensor qlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = qlod_host.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kSeqLen0 + kSeqLen1;
  }

  // Device mirror of qlod (REQUIRED: the layer dereferences qlod_device unconditionally).
  Tensor qlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> lod = {0, kSeqLen0, kSeqLen0 + kSeqLen1};
    MemcpyAsync(qlod_dev.GetPtr<void>(), lod.data(), lod.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_FP16);

  // FlashAttentionLayer now takes a typed KunlunForwardParams struct instead of a Tensor vector.
  // Scalars come from the Kunlun 13-D forward_shape layout: shape[7]=batch_size,
  // shape[8]=max_tokens, shape[2]=layer_block_num.
  FlashAttentionLayer::KunlunForwardParams params;
  params.qkv = &qkv_tensor;
  params.rotary_embedding_pos = &rotary_pos;
  params.layers_slot_mapping = &slot_mapping;
  params.k_cache_blocks_base = &k_cache;
  params.v_cache_blocks_base = &v_cache;
  params.batch_size = kBatchSize;
  params.max_tokens = kTotalTokenNum;
  params.layer_block_num = 0;
  params.atb_attention_attr = &atb_attr;
  params.query_layernorm_weight = &q_norm_w;
  params.key_layernorm_weight = &k_norm_w;
  params.qlod = &qlod_host;
  params.qlod_device = &qlod_dev;
  params.use_cache = true;

  Status status = layer.Forward(params, &output_tensor);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_TRUE(status.OK()) << "FlashAttentionLayer::Forward() failed: " << status.ToString();

  EXPECT_EQ(output_tensor.shape[0], static_cast<size_t>(kTotalTokenNum));
  EXPECT_EQ(output_tensor.shape[1], static_cast<size_t>(kOutDim));

  // Read output back to host as float16, convert to float, verify finite + non-zero
  std::vector<uint16_t> out_f16(kTotalTokenNum * kOutDim);
  MemcpyAsync(out_f16.data(), output_tensor.GetPtr<void>(), out_f16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < out_f16.size(); ++i) {
    float v = HalfToFp32<float16>(out_f16[i]);
    ASSERT_TRUE(std::isfinite(v)) << "NaN/Inf at output[" << i << "]";
    if (std::fabs(v) > 1e-7f) ++nonzero_count;
    ++finite_count;
  }
  EXPECT_GT(nonzero_count, 0) << "All output elements are zero — FA likely not running";

  KLLM_LOG_INFO << "FlashAttentionLayer::Forward() FP16: batch=" << kBatchSize << " tokens=" << kTotalTokenNum
                << " out_dim=" << kOutDim << " finite=" << finite_count << " nonzero=" << nonzero_count;
}

// ── FlashAttentionLayer QK-norm (Qwen3-specific) ─────────────────────────────
// Same config as ForwardFloat16 but with use_qk_norm=true and extra inputs[8/9]
// for q/k norm weights. Verifies the per-head RMSNorm path before attention.
TEST_F(KunlunFlashAttentionTest, ForwardFloat16WithQkNorm) {
  constexpr int kQkvDim = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;
  constexpr int kOutDim = kNumHeads * kHeadDim;

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  // input[0]: qkv_tensor
  Tensor qkv_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                    {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kQkvDim)});
  {
    std::vector<float> f(kTotalTokenNum * kQkvDim);
    for (auto& v : f) v = dist(rng);
    auto h = ToFloat16(f);
    MemcpyAsync(qkv_tensor.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // input[1]: rotary positions
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokenNum)});
  {
    std::vector<int64_t> positions = {0, 1, 2, 0, 1, 2, 3, 4};
    MemcpyAsync(rotary_pos.GetPtr<void>(), positions.data(), positions.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // input[2]: slot_mapping
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotMappingDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotMappingDim);
    for (int l = 0; l < kLayerNum; ++l)
      for (int t = 0; t < kSlotMappingDim; ++t) slots[l * kSlotMappingDim + t] = t;
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // input[3,4]: k/v cache
  Tensor k_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  Tensor v_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});

  // input[7]: atb_attention_attr
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = kSlotMappingDim;
    p[1] = 4;
  }

  // input[8]: q_norm_weight [head_size], fp16 — non-unit weights to make the norm non-trivial
  Tensor q_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim);
    for (int i = 0; i < kHeadDim; ++i) fw[i] = 0.5f + static_cast<float>(i) * 0.001f;
    auto h = ToFloat16(fw);
    MemcpyAsync(q_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // input[9]: k_norm_weight [head_size], fp16
  Tensor k_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim);
    for (int i = 0; i < kHeadDim; ++i) fw[i] = 1.0f - static_cast<float>(i) * 0.001f;
    auto h = ToFloat16(fw);
    MemcpyAsync(k_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // output
  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                       {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kOutDim)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  // input[10]: qlod_host_tensor [batch_size+1], int32, HOST — cumulative token offsets
  Tensor qlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = qlod_host.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kSeqLen0 + kSeqLen1;
  }

  // Device mirror of qlod (REQUIRED: the layer dereferences qlod_device unconditionally).
  Tensor qlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> lod = {0, kSeqLen0, kSeqLen0 + kSeqLen1};
    MemcpyAsync(qlod_dev.GetPtr<void>(), lod.data(), lod.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_FP16, /*use_qk_norm=*/true);

  FlashAttentionLayer::KunlunForwardParams params;
  params.qkv = &qkv_tensor;
  params.rotary_embedding_pos = &rotary_pos;
  params.layers_slot_mapping = &slot_mapping;
  params.k_cache_blocks_base = &k_cache;
  params.v_cache_blocks_base = &v_cache;
  params.batch_size = kBatchSize;
  params.max_tokens = kTotalTokenNum;
  params.layer_block_num = 0;
  params.atb_attention_attr = &atb_attr;
  params.query_layernorm_weight = &q_norm_w;
  params.key_layernorm_weight = &k_norm_w;
  params.qlod = &qlod_host;
  params.qlod_device = &qlod_dev;
  params.use_cache = true;

  Status status = layer.Forward(params, &output_tensor);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_TRUE(status.OK()) << "FlashAttentionLayer::Forward(qk_norm=true) failed: " << status.ToString();
  EXPECT_EQ(output_tensor.shape[0], static_cast<size_t>(kTotalTokenNum));
  EXPECT_EQ(output_tensor.shape[1], static_cast<size_t>(kOutDim));

  std::vector<uint16_t> out_f16(kTotalTokenNum * kOutDim);
  MemcpyAsync(out_f16.data(), output_tensor.GetPtr<void>(), out_f16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  int nonzero_count = 0;
  for (size_t i = 0; i < out_f16.size(); ++i) {
    float v = HalfToFp32<float16>(out_f16[i]);
    ASSERT_TRUE(std::isfinite(v)) << "NaN/Inf at output[" << i << "]";
    if (std::fabs(v) > 1e-7f) ++nonzero_count;
  }
  EXPECT_GT(nonzero_count, 0) << "All outputs zero — QK-norm FA path likely not running";
  KLLM_LOG_INFO << "FlashAttentionLayer::Forward() FP16 qk_norm=true: tokens=" << kTotalTokenNum
                << " nonzero=" << nonzero_count;

  Tensor neox_cache(LOCATION_DEVICE, TYPE_FP16, {2, 8, kHeadDim});
  ASSERT_NO_FATAL_FAILURE(ExpectForwardNeoxRope(layer, neox_cache, context_->device->GetPrimaryComputeStream(),
                                                {0, 1, 2, 0, 1, 2, 3, 4},
                                                [&] { return layer.Forward(params, &output_tensor); }));

  params.query_layernorm_weight = nullptr;
  EXPECT_FALSE(layer.Forward(params, &output_tensor).OK());
}

// ── use_cache gating: KV scatter must be skipped when use_cache=false ────────
// Pre-fills k_cache/v_cache with a sentinel (7.0f), runs Forward with use_cache=false,
// then asserts the sentinel is intact (XpuReshapeCachedKV skipped) while the attention
// output itself is still valid (FA is NOT gated by use_cache).
TEST_F(KunlunFlashAttentionTest, KVScatterSkippedWhenUseCacheFalse) {
  constexpr int kQkvDim = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;
  constexpr int kOutDim = kNumHeads * kHeadDim;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  Tensor qkv_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                    {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kQkvDim)});
  {
    std::vector<float> f(kTotalTokenNum * kQkvDim);
    for (auto& v : f) v = dist(rng);
    auto h = ToFloat16(f);
    MemcpyAsync(qkv_tensor.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokenNum)});
  {
    std::vector<int64_t> positions = {0, 1, 2, 0, 1, 2, 3, 4};
    MemcpyAsync(rotary_pos.GetPtr<void>(), positions.data(), positions.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotMappingDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotMappingDim);
    for (int l = 0; l < kLayerNum; ++l)
      for (int t = 0; t < kSlotMappingDim; ++t) slots[l * kSlotMappingDim + t] = t;
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor k_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  Tensor v_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  // Sentinel: 7.0f is exactly representable in fp16 and far outside the (-0.3, 0.3) input range,
  // so any K/V scatter write would be distinguishable from the sentinel.
  const size_t cache_elems = static_cast<size_t>(kMaxBlockNum) * kBlockTokenNum * kNumKvHeads * kHeadDim;
  const uint16_t sentinel = Fp32ToHalf<float16>(7.0f);
  {
    std::vector<uint16_t> s(cache_elems, sentinel);
    MemcpyAsync(k_cache.GetPtr<void>(), s.data(), s.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(v_cache.GetPtr<void>(), s.data(), s.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotMappingDim);
    p[1] = 4;
  }

  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                       {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kOutDim)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  // Well-formed QK-norm weights (identity, all 1.0f) — no placeholders.
  Tensor q_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim, 1.0f);
    auto h = ToFloat16(fw);
    MemcpyAsync(q_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor k_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim, 1.0f);
    auto h = ToFloat16(fw);
    MemcpyAsync(k_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor qlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = qlod_host.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kSeqLen0 + kSeqLen1;
  }

  // Device mirror of qlod (REQUIRED: the layer dereferences qlod_device unconditionally).
  Tensor qlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> lod = {0, kSeqLen0, kSeqLen0 + kSeqLen1};
    MemcpyAsync(qlod_dev.GetPtr<void>(), lod.data(), lod.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_FP16);

  FlashAttentionLayer::KunlunForwardParams params;
  params.qkv = &qkv_tensor;
  params.rotary_embedding_pos = &rotary_pos;
  params.layers_slot_mapping = &slot_mapping;
  params.k_cache_blocks_base = &k_cache;
  params.v_cache_blocks_base = &v_cache;
  params.batch_size = kBatchSize;
  params.max_tokens = kTotalTokenNum;
  params.layer_block_num = 0;
  params.atb_attention_attr = &atb_attr;
  params.query_layernorm_weight = &q_norm_w;
  params.key_layernorm_weight = &k_norm_w;
  params.qlod = &qlod_host;
  params.qlod_device = &qlod_dev;
  params.use_cache = false;  // the flag under test

  Status status = layer.Forward(params, &output_tensor);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_TRUE(status.OK()) << "FlashAttentionLayer::Forward(use_cache=false) failed: " << status.ToString();

  // Attention output must still be valid (FA itself is NOT gated by use_cache).
  std::vector<uint16_t> out_f16(kTotalTokenNum * kOutDim);
  MemcpyAsync(out_f16.data(), output_tensor.GetPtr<void>(), out_f16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  int nonzero_count = 0;
  for (size_t i = 0; i < out_f16.size(); ++i) {
    float v = HalfToFp32<float16>(out_f16[i]);
    ASSERT_TRUE(std::isfinite(v)) << "NaN/Inf at output[" << i << "]";
    if (std::fabs(v) > 1e-7f) ++nonzero_count;
  }
  EXPECT_GT(nonzero_count, 0) << "FA output must be unaffected by use_cache=false";

  // KV cache sentinel must be intact: XpuReshapeCachedKV was skipped.
  std::vector<uint16_t> k_back(cache_elems), v_back(cache_elems);
  MemcpyAsync(k_back.data(), k_cache.GetPtr<void>(), cache_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  MemcpyAsync(v_back.data(), v_cache.GetPtr<void>(), cache_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  for (size_t i = 0; i < cache_elems; ++i) {
    ASSERT_EQ(k_back[i], sentinel) << "k_cache overwritten at " << i << " despite use_cache=false";
    ASSERT_EQ(v_back[i], sentinel) << "v_cache overwritten at " << i << " despite use_cache=false";
  }

  KLLM_LOG_INFO << "KVScatterSkippedWhenUseCacheFalse: sentinel intact, FA nonzero=" << nonzero_count;
}

// ── device lod path: wrapper output with qlod_device must match the nullptr fallback ─
// Calls XpuFlashAttentionContext directly (bypassing the layer, which REQUIRES a non-null
// qlod_device): run A passes nullptr (legacy kernel-internal H2D), run B passes the
// pre-uploaded device mirror. The xfa kernel is deterministic on identical inputs, so
// the outputs must match bit-exactly.
TEST_F(KunlunFlashAttentionTest, LodDevicePtrPathMatchesFallback) {
  constexpr int kOutDim = kNumHeads * kHeadDim;
  constexpr int kMaxSeqLen = kSeqLen1;  // max(kSeqLen0, kSeqLen1)

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  // Packed BLHD inputs consumed directly by the wrapper (already split, no RoPE):
  //   q: [total_tokens, num_heads, head_dim], k/v: [total_tokens, num_kv_heads, head_dim]
  Tensor q_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                  {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  Tensor k_tensor(
      MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
      {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  Tensor v_tensor(
      MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
      {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fq(kTotalTokenNum * kNumHeads * kHeadDim);
    for (auto& v : fq) v = dist(rng);
    auto hq = ToFloat16(fq);
    MemcpyAsync(q_tensor.GetPtr<void>(), hq.data(), hq.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());

    std::vector<float> fk(kTotalTokenNum * kNumKvHeads * kHeadDim);
    for (auto& v : fk) v = dist(rng);
    auto hk = ToFloat16(fk);
    MemcpyAsync(k_tensor.GetPtr<void>(), hk.data(), hk.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());

    std::vector<float> fv(kTotalTokenNum * kNumKvHeads * kHeadDim);
    for (auto& v : fv) v = dist(rng);
    auto hv = ToFloat16(fv);
    MemcpyAsync(v_tensor.GetPtr<void>(), hv.data(), hv.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor out_fallback(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                      {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kOutDim)});
  Tensor out_device(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                    {static_cast<size_t>(kTotalTokenNum), static_cast<size_t>(kOutDim)});

  // Host lod + device mirror (same content).
  std::vector<int32_t> qlod_host = {0, kSeqLen0, kSeqLen0 + kSeqLen1};
  Tensor qlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  MemcpyAsync(qlod_dev.GetPtr<void>(), qlod_host.data(), qlod_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  void* stream = context_->device->GetPrimaryComputeStream().Get();
  xdnn::Context* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));

  float16* q_ptr = q_tensor.GetPtr<float16>();
  float16* k_ptr = k_tensor.GetPtr<float16>();
  float16* v_ptr = v_tensor.GetPtr<float16>();
  int32_t* qlod_dev_ptr = qlod_dev.GetPtr<int32_t>();
  const int lod_len = static_cast<int>(qlod_host.size());

  // Run A: legacy fallback (nullptr → kernel-internal H2D).
  int ret_a = XpuFlashAttentionContext<float16, float16, int32_t>(
      xctx, q_ptr, k_ptr, v_ptr,
      /*k_cache=*/nullptr, /*v_cache=*/nullptr, out_fallback.GetPtr<float16>(), kBatchSize, kMaxSeqLen, kMaxSeqLen,
      /*max_seq_cache=*/0, kNumHeads, kNumKvHeads, kHeadDim, /*is_causal=*/true, /*softmax_scale=*/1.0f,
      qlod_host.data(), lod_len, qlod_host.data(), lod_len,
      /*cachelod=*/nullptr, /*cachelod_len=*/0,
      /*block_table=*/nullptr, /*block_size=*/-1, /*max_blocks_per_seq=*/-1,
      /*qlod_device=*/nullptr, /*kvlod_device=*/nullptr);
  ASSERT_EQ(ret_a, 0) << "XpuFlashAttentionContext(fallback lod) failed, ret=" << ret_a;

  // Run B: pre-uploaded device mirror.
  int ret_b = XpuFlashAttentionContext<float16, float16, int32_t>(
      xctx, q_ptr, k_ptr, v_ptr,
      /*k_cache=*/nullptr, /*v_cache=*/nullptr, out_device.GetPtr<float16>(), kBatchSize, kMaxSeqLen, kMaxSeqLen,
      /*max_seq_cache=*/0, kNumHeads, kNumKvHeads, kHeadDim, /*is_causal=*/true, /*softmax_scale=*/1.0f,
      qlod_host.data(), lod_len, qlod_host.data(), lod_len,
      /*cachelod=*/nullptr, /*cachelod_len=*/0,
      /*block_table=*/nullptr, /*block_size=*/-1, /*max_blocks_per_seq=*/-1,
      /*qlod_device=*/qlod_dev_ptr, /*kvlod_device=*/qlod_dev_ptr);
  ASSERT_EQ(ret_b, 0) << "XpuFlashAttentionContext(device lod) failed, ret=" << ret_b;

  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<uint16_t> fb(kTotalTokenNum * kOutDim), dv(kTotalTokenNum * kOutDim);
  MemcpyAsync(fb.data(), out_fallback.GetPtr<void>(), fb.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  MemcpyAsync(dv.data(), out_device.GetPtr<void>(), dv.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  for (size_t i = 0; i < fb.size(); ++i) {
    ASSERT_EQ(fb[i], dv[i]) << "device-lod path diverges from fallback at output[" << i << "]";
  }

  KLLM_LOG_INFO << "LodDevicePtrPathMatchesFallback: bit-exact match over " << fb.size() << " elements";
}

// ─────────────────────────────────────────────────────────────────────────────
// FlashAttentionLayer EXTEND path (EAGLE3 draft, draft_step=0): q_seq_len != kv_seq_len.
// Sets kvlod/kvlod_device/block_table so ForwardT takes the extend branch: kv = cached prefix
// (pre-filled in the paged draft pool, addressed by block_table) + new tokens; q = new tokens.
// This is the layer-level counterpart to the numeric kernel oracle in
// kunlun_attention_kernel_test.cpp (FlashAttentionContextExtend*Consistency). Here we assert the
// wiring runs end-to-end (extend branch selection, max_seq_q from qlod deltas, block_size/
// max_blocks) and that step-4 KV scatter wrote exactly the Σnew new-token slots (no overrun).
// ─────────────────────────────────────────────────────────────────────────────
TEST_F(KunlunFlashAttentionTest, ForwardFloat16Extend) {
  constexpr int kQkvDim = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;
  constexpr int kOutDim = kNumHeads * kHeadDim;

  // Extend geometry: per-seq (prefix, new). Prefix already in the draft pool; q = new tokens.
  constexpr int kPrefix0 = 5, kNew0 = 3;    // seq0 full = 8
  constexpr int kPrefix1 = 2, kNew1 = 2;    // seq1 full = 4
  constexpr int kNewTotal = kNew0 + kNew1;  // 5  (== qkv->shape[0])
  constexpr int kFull0 = kPrefix0 + kNew0;  // 8
  constexpr int kFull1 = kPrefix1 + kNew1;  // 4
  static_assert(kNewTotal <= kTotalTokenNum, "SetupForTest sizes workspace for kTotalTokenNum tokens");

  // Prefix occupies one block per seq (prefix <= block_token_num=16):
  //   seq0 prefix -> block 0 slots {0..4};  seq1 prefix -> block 1 slots {16,17}
  // New tokens continue in the same block AFTER the prefix:
  //   seq0 new -> slots {5,6,7};            seq1 new -> slots {18,19}
  const std::vector<int32_t> kPrefixSlots0 = {0, 1, 2, 3, 4};
  const std::vector<int32_t> kPrefixSlots1 = {16, 17};
  const std::vector<int32_t> kNewSlots = {5, 6, 7, 18, 19};
  constexpr int kMaxBlocksPerSeq = 1;  // prefix <= 16 => 1 block/seq

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  // k/v_cache physical layout (what reshape_and_cache writes / the FA kernel reads):
  //   [num_blocks, num_kv_heads, block_token_num, head_dim]  (head-major within a block).
  //   slot s -> block = s / block_token_num, pos = s % block_token_num.
  // See kunlun_attention_kernel_test.cpp lines 419-420, 481, 502 for the authoritative index.
  auto cache_idx = [](int slot, int h, int d) {
    int blk = slot / kBlockTokenNum;
    int pos = slot % kBlockTokenNum;
    return ((static_cast<size_t>(blk) * kNumKvHeads + h) * kBlockTokenNum + pos) * kHeadDim + d;
  };
  const size_t kCacheElems = static_cast<size_t>(kMaxBlockNum) * kBlockTokenNum * kNumKvHeads * kHeadDim;

  // ── qkv: NEW tokens only [kNewTotal, qkv_dim] ────────────────────────────
  Tensor qkv_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                    {static_cast<size_t>(kNewTotal), static_cast<size_t>(kQkvDim)});
  {
    std::vector<float> f(kNewTotal * kQkvDim);
    for (auto& v : f) v = dist(rng);
    auto h = ToFloat16(f);
    MemcpyAsync(qkv_tensor.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── rotary_embedding_pos [kNewTotal] (RoPE skipped: cos_sin_cache nullptr) ─
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kNewTotal)});
  {
    std::vector<int64_t> positions = {kPrefix0, kPrefix0 + 1, kPrefix0 + 2, kPrefix1, kPrefix1 + 1};
    MemcpyAsync(rotary_pos.GetPtr<void>(), positions.data(), positions.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── slot_mapping [layer_num * slot_mapping_dim_1], dim_1 = kNewTotal ──────
  const int kSlotDim = kNewTotal;
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotDim);
    for (int layer = 0; layer < kLayerNum; ++layer)
      for (int t = 0; t < kSlotDim; ++t) slots[layer * kSlotDim + t] = kNewSlots[t];
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── k_cache / v_cache: zero-init, prefix slots pre-filled with random KV ──
  // Physical layout [num_blocks, num_kv_heads, block_token_num, head_dim] (see cache_idx above).
  Tensor k_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kNumKvHeads),
                  static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kHeadDim)});
  Tensor v_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kNumKvHeads),
                  static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fk(kCacheElems, 0.0f), fv(kCacheElems, 0.0f);
    auto fill_prefix = [&](const std::vector<int32_t>& slots) {
      for (int slot : slots)
        for (int h = 0; h < kNumKvHeads; ++h)
          for (int d = 0; d < kHeadDim; ++d) {
            fk[cache_idx(slot, h, d)] = dist(rng);
            fv[cache_idx(slot, h, d)] = dist(rng);
          }
    };
    fill_prefix(kPrefixSlots0);
    fill_prefix(kPrefixSlots1);
    auto hk = ToFloat16(fk);
    auto hv = ToFloat16(fv);
    MemcpyAsync(k_cache.GetPtr<void>(), hk.data(), hk.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(v_cache.GetPtr<void>(), hv.data(), hv.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── atb_attention_attr [2]: [0]=slot_mapping_dim_1, [1]=max_blocks_per_seq ─
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotDim);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }

  // ── qlod: new-token cumsum; kvlod: full cumsum (prefix_len = kvlod-qlod) ──
  Tensor qlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = qlod_host.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kNew0;
    p[2] = kNew0 + kNew1;
  }
  Tensor qlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> lod = {0, kNew0, kNew0 + kNew1};
    MemcpyAsync(qlod_dev.GetPtr<void>(), lod.data(), lod.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor kvlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = kvlod_host.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kFull0;
    p[2] = kFull0 + kFull1;
  }
  Tensor kvlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> lod = {0, kFull0, kFull0 + kFull1};
    MemcpyAsync(kvlod_dev.GetPtr<void>(), lod.data(), lod.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // ── block_table [batch, max_blocks_per_seq] DEVICE int32: prefix blocks ───
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  {
    std::vector<int32_t> bt = {0, 1};  // seq0 -> block 0, seq1 -> block 1
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                       {static_cast<size_t>(kNewTotal), static_cast<size_t>(kOutDim)});
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_FP16);

  FlashAttentionLayer::KunlunForwardParams params;
  params.qkv = &qkv_tensor;
  params.rotary_embedding_pos = &rotary_pos;
  params.layers_slot_mapping = &slot_mapping;
  params.k_cache_blocks_base = &k_cache;
  params.v_cache_blocks_base = &v_cache;
  params.batch_size = kBatchSize;
  params.max_tokens = kNewTotal;
  params.layer_block_num = 0;
  params.atb_attention_attr = &atb_attr;
  params.query_layernorm_weight = nullptr;  // this draft path has no QK-norm
  params.key_layernorm_weight = nullptr;
  params.qlod = &qlod_host;
  params.qlod_device = &qlod_dev;
  params.kvlod = &kvlod_host;  // <-- extend geometry (full-length cumsum)
  params.kvlod_device = &kvlod_dev;
  params.block_table = &block_table;  // <-- extend = (block_table != nullptr)
  params.use_cache = true;

  Status status = layer.Forward(params, &output_tensor);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "FlashAttentionLayer::Forward() extend failed: " << status.ToString();

  EXPECT_EQ(output_tensor.shape[0], static_cast<size_t>(kNewTotal));
  EXPECT_EQ(output_tensor.shape[1], static_cast<size_t>(kOutDim));

  // Output: finite + nonzero (extend attention actually ran over prefix+new).
  std::vector<uint16_t> out_f16(kNewTotal * kOutDim);
  MemcpyAsync(out_f16.data(), output_tensor.GetPtr<void>(), out_f16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  int nonzero_count = 0;
  for (size_t i = 0; i < out_f16.size(); ++i) {
    float v = HalfToFp32<float16>(out_f16[i]);
    ASSERT_TRUE(std::isfinite(v)) << "NaN/Inf at extend output[" << i << "]";
    if (std::fabs(v) > 1e-7f) ++nonzero_count;
  }
  EXPECT_GT(nonzero_count, 0) << "All extend outputs zero — extend FA likely not running";

  // Step-4 scatter: exactly the Σnew new-token slots must have been written (they were zero
  // pre-Forward), while a slot outside {prefix ∪ new} must remain zero (scatter did not overrun).
  std::vector<uint16_t> k_after(kCacheElems);
  MemcpyAsync(k_after.data(), k_cache.GetPtr<void>(), k_after.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  auto slot_nonzero = [&](int slot) {
    for (int h = 0; h < kNumKvHeads; ++h)
      for (int d = 0; d < kHeadDim; ++d)
        if (std::fabs(HalfToFp32<float16>(k_after[cache_idx(slot, h, d)])) > 1e-7f) return true;
    return false;
  };
  for (int slot : kNewSlots) {
    EXPECT_TRUE(slot_nonzero(slot)) << "new-token slot " << slot << " not written by step-4 scatter";
  }
  const int kUntouchedSlot = 10;  // block 0, past seq0's {0..7}: neither prefix nor new
  EXPECT_FALSE(slot_nonzero(kUntouchedSlot)) << "scatter overran into untouched slot " << kUntouchedSlot;

  KLLM_LOG_INFO << "FlashAttentionLayer::Forward() FP16 EXTEND: new_tokens=" << kNewTotal << " prefix=[" << kPrefix0
                << "," << kPrefix1 << "] nonzero_out=" << nonzero_count;
}

// ─────────────────────────────────────────────────────────────────────────────
// PagedAttentionLayer tests (decode path, 1 token per sequence)
// Config: Qwen3-0.6B, batch=2, seq_len=[4,4], block_size=4, 4 blocks in cache
// ─────────────────────────────────────────────────────────────────────────────

static constexpr int kDecodeBatch = 2;
static constexpr int kDecodeSeqLen = 4;     // tokens per sequence after this decode step
static constexpr int kDecodeBlockSize = 4;  // block_token_num
static constexpr int kDecodeNumBlocks = 4;
static constexpr int kDecodeMaxBlocks = 2;  // max blocks per sequence

class TestablePagedAttentionLayer : public TestableAttentionRopeLayer<PagedAttentionLayer> {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, bool use_qk_norm = false) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    kv_cache_dtype_ = dtype;
    tp_size_ = 1;
    dp_size_ = 1;
    attn_dp_atp_size_ = 1;
    attn_dp_group_id_ = 0;
    attn_dp_rank_id_ = 0;

    layer_num_ = kLayerNum;
    layer_index_ = kLayerIndex;
    block_token_num_ = kDecodeBlockSize;
    block_size_ = kDecodeBlockSize * kNumKvHeads * kHeadDim * sizeof(uint16_t);
    num_heads_ = kNumHeads;
    num_kv_heads_ = kNumKvHeads;
    head_size_ = kHeadDim;
    stride_size_ = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;
    tensor_para_size_ = 1;
    max_position_embeddings_ = 32768;
    base_ = 1000000.0f;
    use_qk_norm_ = use_qk_norm;
    layernorm_eps_ = 1e-6f;
    enable_qk_pre_norm_before_rotary_pos_ = false;
    k_scale_ = 1.0f;
    v_scale_ = 1.0f;
    is_causal_ = true;
    rotary_embedding_klx_.reset();

    mm_quant_mode_ = QUANT_NONE;
    q_lora_rank_ = 0;
    kv_lora_rank_ = 0;
    qk_nope_head_dim_ = 0;
    qk_rope_head_dim_ = 0;
    v_head_dim_ = 0;
    attn_scale_ = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    attn_temperature_tuning_ = 0;
    floor_scale_ = 0;

    // workspace layout (decode, batch_size tokens):
    //   [q_cont | k_cont | v_cont | context_len_device (or qk_norm fp32)]
    // context_len_device shares the same base offset as the qk_norm scratch area;
    // the two uses are temporally non-overlapping, so we just need the larger.
    int q_dim = kNumHeads * kHeadDim;
    int kv_dim = kNumKvHeads * kHeadDim;
    size_t qkv_ws = static_cast<size_t>(kDecodeBatch) * (q_dim + 2 * kv_dim) * sizeof(uint16_t);
    size_t extra = use_qk_norm ? 2 * static_cast<size_t>(kHeadDim) * sizeof(float)
                               : static_cast<size_t>(kDecodeBatch) * sizeof(int32_t);
    workspace_buffer_ =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{qkv_ws + extra});
  }
};

class KunlunPagedAttentionTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
  }
  void TearDown() override {}

  std::shared_ptr<Context> context_{nullptr};
};

// Build the 8 mandatory PagedAttentionLayer input tensors.
// Optionally returns a pre-filled k/v cache (random fp16 data).
// slot_mapping: seq0 → slot (kDecodeSeqLen-1), seq1 → slot (kDecodeBlockSize + kDecodeSeqLen-1)
// block_table:  seq0 → block 0, seq1 → block 1
static void BuildPagedAttnInputs(std::shared_ptr<Context> ctx, std::vector<Tensor>& inputs, Tensor& output_tensor,
                                 bool pre_fill_cache = true) {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

  const int kQkvDim = (kNumHeads + 2 * kNumKvHeads) * kHeadDim;
  const int kOutDim = kNumHeads * kHeadDim;

  // input[0]: qkv [batch_size, qkv_dim]
  Tensor qkv(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
             {static_cast<size_t>(kDecodeBatch), static_cast<size_t>(kQkvDim)});
  {
    std::vector<float> f(kDecodeBatch * kQkvDim);
    for (auto& v : f) v = dist(rng);
    auto h = ToFloat16(f);
    MemcpyAsync(qkv.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
  }

  // input[1]: positions [batch_size], each = kDecodeSeqLen-1 (last position)
  Tensor pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kDecodeBatch)});
  {
    std::vector<int64_t> p(kDecodeBatch, static_cast<int64_t>(kDecodeSeqLen - 1));
    MemcpyAsync(pos.GetPtr<void>(), p.data(), p.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
  }

  // input[2]: slot_mapping [layer_num * batch_size]
  // layer_index=0 selects [0 .. batch_size)
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kDecodeBatch)});
  {
    std::vector<int32_t> s(kLayerNum * kDecodeBatch, 0);
    // seq0 → slot (kDecodeSeqLen-1) in block 0; seq1 → slot in block 1
    s[kLayerIndex * kDecodeBatch + 0] = kDecodeSeqLen - 1;
    s[kLayerIndex * kDecodeBatch + 1] = kDecodeBlockSize + kDecodeSeqLen - 1;
    MemcpyAsync(slot_mapping.GetPtr<void>(), s.data(), s.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
  }

  // input[3]: block_table [layer_num * batch_size * max_blocks_per_seq]
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kLayerNum * kDecodeBatch * kDecodeMaxBlocks)});
  {
    std::vector<int32_t> bt(kLayerNum * kDecodeBatch * kDecodeMaxBlocks, -1);
    int base = kLayerIndex * kDecodeBatch * kDecodeMaxBlocks;
    bt[base + 0 * kDecodeMaxBlocks + 0] = 0;  // seq0 → block 0
    bt[base + 1 * kDecodeMaxBlocks + 0] = 1;  // seq1 → block 1
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
  }

  // input[4,5]: k_cache, v_cache [num_blocks, block_token_num, num_kv_heads, head_dim]
  size_t cache_elems = static_cast<size_t>(kDecodeNumBlocks) * kDecodeBlockSize * kNumKvHeads * kHeadDim;
  Tensor k_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kDecodeNumBlocks), static_cast<size_t>(kDecodeBlockSize),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  Tensor v_cache(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                 {static_cast<size_t>(kDecodeNumBlocks), static_cast<size_t>(kDecodeBlockSize),
                  static_cast<size_t>(kNumKvHeads), static_cast<size_t>(kHeadDim)});
  if (pre_fill_cache) {
    std::vector<float> f(cache_elems);
    for (auto& v : f) v = dist(rng);
    auto hk = ToFloat16(f);
    for (auto& v : f) v = dist(rng);
    auto hv = ToFloat16(f);
    MemcpyAsync(k_cache.GetPtr<void>(), hk.data(), hk.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
    MemcpyAsync(v_cache.GetPtr<void>(), hv.data(), hv.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
  }

  // input[6]: context_len_device [batch_size], DEVICE — total tokens per seq after decode
  Tensor context_len_device(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kDecodeBatch)});
  {
    std::vector<int32_t> lens(kDecodeBatch, kDecodeSeqLen);
    MemcpyAsync(context_len_device.GetPtr<void>(), lens.data(), lens.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                ctx->device->GetMemoryManageStream());
  }

  // input[7]: forward_shape (CUDA 13D + Kunlun [13]), HOST
  // Decode test: 2 decode requests, no flash.
  // shape[9] = dp_single_token_request_num = kDecodeBatch (read by PagedAttentionLayer).
  Tensor forward_shape(
      MemoryLocation::LOCATION_HOST, TYPE_INT32,
      {0, 0, 0, static_cast<size_t>(kDecodeBatch), 1, 0, 0, 0, 0, static_cast<size_t>(kDecodeBatch), 1, 0, 0, 0});

  // input[8]: atb_attention_attr [2], HOST: {slot_mapping_dim_1, max_blocks_per_query}
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kDecodeBatch);  // slot_mapping_dim_1
    p[1] = static_cast<uint64_t>(kDecodeMaxBlocks);
  }

  StreamSynchronize(ctx->device->GetMemoryManageStream());

  inputs = {qkv, pos, slot_mapping, block_table, k_cache, v_cache, context_len_device, forward_shape, atb_attr};

  output_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                         {static_cast<size_t>(kDecodeBatch), static_cast<size_t>(kOutDim)});
}

TEST_F(KunlunPagedAttentionTest, ForwardFloat16) {
  std::vector<Tensor> inputs;
  Tensor output_tensor;
  BuildPagedAttnInputs(context_, inputs, output_tensor);

  TestablePagedAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_FP16);

  // PagedAttentionLayer now takes a typed PagedAttentionInputs struct; output stays a vector.
  PagedAttentionInputs pa_inputs;
  pa_inputs.qkv_tensor = &inputs[0];
  pa_inputs.rotary_embedding_pos = &inputs[1];
  pa_inputs.layers_slot_mapping = &inputs[2];
  pa_inputs.layers_block_table = &inputs[3];
  pa_inputs.k_cache_blocks_base = &inputs[4];
  pa_inputs.v_cache_blocks_base = &inputs[5];
  pa_inputs.context_len_device = &inputs[6];
  pa_inputs.forward_shape = &inputs[7];
  pa_inputs.atb_attention_attr = &inputs[8];

  std::vector<Tensor> outputs = {output_tensor};
  Status status = layer.Forward(pa_inputs, outputs);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_TRUE(status.OK()) << "PagedAttentionLayer::Forward() failed: " << status.ToString();
  EXPECT_EQ(outputs[0].shape[0], static_cast<size_t>(kDecodeBatch));
  EXPECT_EQ(outputs[0].shape[1], static_cast<size_t>(kNumHeads * kHeadDim));

  const int kOutDim = kNumHeads * kHeadDim;
  std::vector<uint16_t> out_f16(kDecodeBatch * kOutDim);
  MemcpyAsync(out_f16.data(), outputs[0].GetPtr<void>(), out_f16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  int nonzero = 0;
  for (size_t i = 0; i < out_f16.size(); ++i) {
    float v = HalfToFp32<float16>(out_f16[i]);
    ASSERT_TRUE(std::isfinite(v)) << "NaN/Inf at output[" << i << "]";
    if (std::fabs(v) > 1e-7f) ++nonzero;
  }
  EXPECT_GT(nonzero, 0) << "All outputs zero — paged attention layer likely not running";
  KLLM_LOG_INFO << "PagedAttentionLayer::Forward() FP16: batch=" << kDecodeBatch << " nonzero=" << nonzero;
}

// Qwen3 decode path: PagedAttentionLayer with use_qk_norm=true.
// Adds q_norm_weight (input[9]) and k_norm_weight (input[10]) — fp16 per-head scale tensors.
TEST_F(KunlunPagedAttentionTest, ForwardFloat16WithQkNorm) {
  std::vector<Tensor> inputs;
  Tensor output_tensor;
  BuildPagedAttnInputs(context_, inputs, output_tensor);

  // input[9]: q_norm_weight [head_dim], fp16
  Tensor q_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim);
    for (int i = 0; i < kHeadDim; ++i) fw[i] = 0.5f + static_cast<float>(i) * 0.001f;
    auto h = ToFloat16(fw);
    MemcpyAsync(q_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // input[10]: k_norm_weight [head_dim], fp16
  Tensor k_norm_w(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> fw(kHeadDim);
    for (int i = 0; i < kHeadDim; ++i) fw[i] = 1.0f - static_cast<float>(i) * 0.001f;
    auto h = ToFloat16(fw);
    MemcpyAsync(k_norm_w.GetPtr<void>(), h.data(), h.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  StreamSynchronize(context_->device->GetMemoryManageStream());
  inputs.push_back(q_norm_w);
  inputs.push_back(k_norm_w);

  TestablePagedAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_FP16, /*use_qk_norm=*/true);

  PagedAttentionInputs pa_inputs;
  pa_inputs.qkv_tensor = &inputs[0];
  pa_inputs.rotary_embedding_pos = &inputs[1];
  pa_inputs.layers_slot_mapping = &inputs[2];
  pa_inputs.layers_block_table = &inputs[3];
  pa_inputs.k_cache_blocks_base = &inputs[4];
  pa_inputs.v_cache_blocks_base = &inputs[5];
  pa_inputs.context_len_device = &inputs[6];
  pa_inputs.forward_shape = &inputs[7];
  pa_inputs.atb_attention_attr = &inputs[8];
  pa_inputs.query_layernorm_weight = &inputs[9];
  pa_inputs.key_layernorm_weight = &inputs[10];

  std::vector<Tensor> outputs = {output_tensor};
  Status status = layer.Forward(pa_inputs, outputs);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_TRUE(status.OK()) << "PagedAttentionLayer::Forward(qk_norm=true) failed: " << status.ToString();

  const int kOutDim = kNumHeads * kHeadDim;
  std::vector<uint16_t> out_f16(kDecodeBatch * kOutDim);
  MemcpyAsync(out_f16.data(), outputs[0].GetPtr<void>(), out_f16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  int nonzero = 0;
  for (size_t i = 0; i < out_f16.size(); ++i) {
    float v = HalfToFp32<float16>(out_f16[i]);
    ASSERT_TRUE(std::isfinite(v)) << "NaN/Inf at output[" << i << "]";
    if (std::fabs(v) > 1e-7f) ++nonzero;
  }
  EXPECT_GT(nonzero, 0) << "All outputs zero — QK-norm paged attention path likely not running";
  KLLM_LOG_INFO << "PagedAttentionLayer::Forward() FP16 qk_norm=true: batch=" << kDecodeBatch << " nonzero=" << nonzero;

  Tensor neox_cache(LOCATION_DEVICE, TYPE_FP16, {2, 8, kHeadDim});
  ASSERT_NO_FATAL_FAILURE(ExpectForwardNeoxRope(layer, neox_cache, context_->device->GetPrimaryComputeStream(),
                                                {kDecodeSeqLen - 1, kDecodeSeqLen - 1},
                                                [&] { return layer.Forward(pa_inputs, outputs); }));

  pa_inputs.query_layernorm_weight = nullptr;
  EXPECT_FALSE(layer.Forward(pa_inputs, outputs).OK());
}

// AttentionLayer::Init binds and fills caller-owned compact or NeoX cos/sin tables.
class TestableAttentionLayerForCache : public FlashAttentionLayer {
 public:
  const std::optional<kunlun::RotaryEmbedding>& Rotary() const { return rotary_embedding_klx_; }
  bool NoRope() const { return no_rope_; }
};

struct CacheInitOptions {
  int max_pos = 64;
  int rotary_dim = 128;
  float theta = 10000.0f;
  bool use_qk_norm = false;
  bool enable_qk_pre_norm = false;
  bool is_neox = true;
  PositionEncoding position_encoding = PositionEncoding::ROPE;
  uint32_t head_dim = kHeadDim;
  uint32_t rope_head_dim = 0;
  uint32_t nope_head_dim = 0;
  RoPEScalingFactor rope;
};

// Keep the positional Init interface in one place; test cases use named options.
static std::vector<std::any> BuildCacheInitParams(const CacheInitOptions& c, void* cache) {
  return {QUANT_NONE,
          1e-6f,
          c.use_qk_norm,
          0,
          kLayerNum,
          c.max_pos,
          kNumHeads,
          kNumKvHeads,
          c.head_dim,
          static_cast<int>((kNumHeads + 2 * kNumKvHeads) * c.head_dim),
          size_t{1},
          TYPE_FP16,
          1.0f,
          1.0f,
          static_cast<uint32_t>(c.rotary_dim),
          c.theta,
          c.rope_head_dim,
          c.nope_head_dim,
          uint32_t{0},
          uint32_t{0},
          uint32_t{0},
          c.is_neox,
          c.position_encoding,
          cache,
          c.rope,
          size_t{1},
          size_t{0},
          0.0f,
          size_t{0},
          false,
          nullptr,
          c.enable_qk_pre_norm};
}

static RoPEScalingFactor YarnConfig(float factor) {
  RoPEScalingFactor rope;
  rope.type = "yarn";
  rope.factor = factor;
  rope.original_max_position_embeddings = 4096;
  return rope;
}

static void ComputeRefCosSin(int max_pos, int rotary_dim, float theta, std::vector<float>& cos_vals,
                             std::vector<float>& sin_vals, const RoPEScalingFactor& rope_scaling = {}) {
  int half_dim = rotary_dim / 2;
  std::vector<float> freqs(half_dim);
  bool is_yarn = (rope_scaling.type == "yarn");

  if (is_yarn) {
    float scaling_factor = rope_scaling.factor;
    float beta_fast_val = rope_scaling.beta_fast;
    float beta_slow_val = rope_scaling.beta_slow;
    int orig_max_pos = rope_scaling.original_max_position_embeddings;

    float low_dim = (rotary_dim * std::log(static_cast<float>(orig_max_pos) / (beta_fast_val * 2.0f * M_PI))) /
                    (2.0f * std::log(theta));
    float low = std::max(std::floor(low_dim), 0.0f);
    float high_dim = (rotary_dim * std::log(static_cast<float>(orig_max_pos) / (beta_slow_val * 2.0f * M_PI))) /
                     (2.0f * std::log(theta));
    float high = std::min(std::ceil(high_dim), static_cast<float>(rotary_dim) - 1.0f);

    for (int i = 0; i < half_dim; ++i) {
      float pos_freqs = std::pow(theta, static_cast<float>(2 * i) / rotary_dim);
      float inv_freq_extrapolation = 1.0f / pos_freqs;
      float inv_freq_interpolation = 1.0f / (scaling_factor * pos_freqs);
      float ramp_mask = (low == high) ? (static_cast<float>(i) - low) / (high + 0.001f - low)
                                      : (static_cast<float>(i) - low) / (high - low);
      ramp_mask = std::max(0.0f, std::min(1.0f, ramp_mask));
      float inv_freq_mask = (1.0f - ramp_mask) * 1.0f;
      freqs[i] = inv_freq_interpolation * (1.0f - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask;
    }
  } else {
    for (int i = 0; i < half_dim; ++i) {
      freqs[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / rotary_dim);
    }
  }

  // mscale
  float cache_mscale = 1.0f;
  if (is_yarn) {
    bool is_deepseek_yarn = rope_scaling.use_deepseek_rope;
    if (is_deepseek_yarn) {
      auto yarn_get_mscale = [](float scale, float m) -> float {
        return (scale <= 1.0f) ? 1.0f : 0.1f * m * std::log(scale) + 1.0f;
      };
      cache_mscale = yarn_get_mscale(rope_scaling.factor, rope_scaling.mscale) /
                     yarn_get_mscale(rope_scaling.factor, rope_scaling.mscale_all_dim);
    } else {
      cache_mscale = (rope_scaling.factor <= 1.0f) ? 1.0f : 0.1f * std::log(rope_scaling.factor) + 1.0f;
    }
  }

  cos_vals.resize(static_cast<size_t>(max_pos) * half_dim);
  sin_vals.resize(static_cast<size_t>(max_pos) * half_dim);
  for (int pos = 0; pos < max_pos; ++pos) {
    for (int i = 0; i < half_dim; ++i) {
      float angle = pos * freqs[i];
      cos_vals[pos * half_dim + i] = std::cos(angle) * cache_mscale;
      sin_vals[pos * half_dim + i] = std::sin(angle) * cache_mscale;
    }
  }
}

class KunlunCosSinCacheTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
    runtime_.inter_data_type = TYPE_FP16;
    runtime_.attn_backend_config.block_token_num = kBlockTokenNum;
    runtime_.attn_backend_config.block_size = kBlockTokenNum * kNumKvHeads * kHeadDim * sizeof(uint16_t);
  }

  Status Init(TestableAttentionLayerForCache& layer, void* cache, const CacheInitOptions& options = {}) {
    return layer.Init(BuildCacheInitParams(options, cache), runtime_, context_, 0);
  }

  Tensor MakeCache(DataType dtype, std::vector<size_t> shape) {
    Tensor cache(LOCATION_DEVICE, dtype, shape);
    const std::vector<uint8_t> sentinel(cache.GetTotalBytes(), 0xA5);
    Memcpy(cache.GetPtr<void>(), sentinel.data(), cache.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    return cache;
  }

  template <typename T>
  std::vector<T> ReadCache(const Tensor& cache) {
    std::vector<T> host(cache.GetTotalBytes() / sizeof(T));
    Memcpy(host.data(), cache.GetPtr<void>(), cache.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return host;
  }

  template <typename T>
  void ExpectCache(const Tensor& cache, const CacheInitOptions& c,
                   kunlun::CosSinCacheLayout layout = kunlun::CosSinCacheLayout::kCosSin, float tolerance = 0.02f) {
    using HostType = std::conditional_t<std::is_same_v<T, float>, float, uint16_t>;
    const auto host = ReadCache<HostType>(cache);
    auto decode = [](HostType value) {
      if constexpr (std::is_same_v<T, float>) {
        return value;
      } else {
        return HalfToFp32<T>(value);
      }
    };
    std::vector<float> cos, sin;
    ComputeRefCosSin(c.max_pos, c.rotary_dim, c.theta, cos, sin, c.rope);
    const int half = c.rotary_dim / 2;
    const size_t plane = c.max_pos * c.rotary_dim;
    for (int pos = 0; pos < c.max_pos; ++pos) {
      for (int i = 0; i < half; ++i) {
        SCOPED_TRACE(testing::Message() << "pos=" << pos << " frequency=" << i);
        const size_t row = pos * c.rotary_dim;
        const float expected_cos = cos[pos * half + i], expected_sin = sin[pos * half + i];
        if (layout == kunlun::CosSinCacheLayout::kNeox) {
          for (int offset : {i, half + i}) {
            EXPECT_NEAR(decode(host[row + offset]), expected_cos, tolerance);
            EXPECT_NEAR(decode(host[plane + row + offset]), expected_sin, tolerance);
          }
        } else {
          EXPECT_NEAR(decode(host[row + i]), expected_cos, tolerance);
          EXPECT_NEAR(decode(host[row + half + i]), expected_sin, tolerance);
        }
      }
    }
  }

  std::shared_ptr<Context> context_;
  RuntimeConfig runtime_;
};

TEST_F(KunlunCosSinCacheTest, StandaloneCachesMatchReference) {
  for (bool yarn : {false, true}) {
    SCOPED_TRACE(testing::Message() << "yarn=" << yarn);
    CacheInitOptions c;
    if (yarn) c.rope = YarnConfig(4.0f);
    auto cache = MakeCache(TYPE_FP16, {size_t(c.max_pos), size_t(c.rotary_dim)});
    TestableAttentionLayerForCache layer;
    ASSERT_TRUE(Init(layer, cache.GetPtr<void>(), c).OK());
    ASSERT_TRUE(layer.Rotary().has_value());
    EXPECT_EQ(layer.Rotary()->GetCosSinCache(), cache.GetPtr<void>());
    EXPECT_EQ(layer.Rotary()->GetCosSinCacheLayout(), kunlun::CosSinCacheLayout::kCosSin);
    ExpectCache<float16>(cache, c);
  }
}

TEST_F(KunlunCosSinCacheTest, QkNormBuildsNeoxCache) {
  for (bool pre_norm : {false, true}) {
    SCOPED_TRACE(testing::Message() << "pre_norm=" << pre_norm);
    CacheInitOptions c;
    c.theta = 1000000.0f;
    c.use_qk_norm = !pre_norm;
    c.enable_qk_pre_norm = pre_norm;
    auto cache = MakeCache(TYPE_FP16, {2, size_t(c.max_pos), size_t(c.rotary_dim)});
    TestableAttentionLayerForCache layer;
    ASSERT_TRUE(Init(layer, cache.GetPtr<void>(), c).OK());
    ASSERT_TRUE(layer.Rotary().has_value());
    EXPECT_EQ(layer.Rotary()->GetCosSinCache(), cache.GetPtr<void>());
    EXPECT_EQ(layer.Rotary()->GetCosSinCacheLayout(), kunlun::CosSinCacheLayout::kNeox);
    ExpectCache<float16>(cache, c, kunlun::CosSinCacheLayout::kNeox);
  }
}

TEST_F(KunlunCosSinCacheTest, DeepSeekCachesUseDedicatedHeadDimension) {
  for (bool yarn : {false, true}) {
    SCOPED_TRACE(testing::Message() << "yarn=" << yarn);
    CacheInitOptions c;
    c.max_pos = yarn ? 64 : 16;
    // The default V4.1 path supplies only the dedicated RoPE dimension.
    c.rotary_dim = yarn ? 64 : 0;
    c.head_dim = yarn ? 192 : 512;
    c.rope_head_dim = 64;
    c.nope_head_dim = c.head_dim - c.rope_head_dim;
    c.is_neox = yarn;
    if (yarn) c.rope = YarnConfig(40.0f);
    c.rope.use_deepseek_rope = true;
    c.rope.mscale = c.rope.mscale_all_dim = 0.707f;
    runtime_.inter_data_type = yarn ? TYPE_FP16 : TYPE_FP32;
    auto cache = MakeCache(TYPE_FP32, {size_t(c.max_pos), c.rope_head_dim});
    TestableAttentionLayerForCache layer;
    ASSERT_TRUE(Init(layer, cache.GetPtr<void>(), c).OK());
    ASSERT_TRUE(layer.Rotary().has_value());
    EXPECT_EQ(layer.Rotary()->GetCosSinCache(), cache.GetPtr<void>());
    EXPECT_EQ(layer.Rotary()->GetCosSinCacheLayout(), kunlun::CosSinCacheLayout::kCosSin);
    EXPECT_EQ(layer.Rotary()->GetRotaryDim(), c.rope_head_dim);
    c.rotary_dim = c.rope_head_dim;
    ExpectCache<float>(cache, c, kunlun::CosSinCacheLayout::kCosSin, yarn ? 1e-4f : 1e-5f);
  }
}

TEST_F(KunlunCosSinCacheTest, SkippedRopeLeavesCallerBufferUntouched) {
  for (auto encoding : {PositionEncoding::NO_ROPE, PositionEncoding::LEARNED_ABSOLUTE, PositionEncoding::ROPE}) {
    SCOPED_TRACE(testing::Message() << "position_encoding=" << static_cast<int>(encoding));
    CacheInitOptions c;
    c.max_pos = 32;
    c.position_encoding = encoding;
    Tensor cache(LOCATION_DEVICE, TYPE_FP16, {size_t(c.max_pos), size_t(c.rotary_dim)});
    const std::vector<uint16_t> sentinel(cache.GetElementNumber(), 0xABCD);
    Memcpy(cache.GetPtr<void>(), sentinel.data(), cache.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    TestableAttentionLayerForCache layer;
    ASSERT_TRUE(Init(layer, encoding == PositionEncoding::ROPE ? nullptr : cache.GetPtr<void>(), c).OK());
    EXPECT_EQ(layer.NoRope(), encoding != PositionEncoding::ROPE);
    EXPECT_FALSE(layer.Rotary().has_value());
    EXPECT_EQ(ReadCache<uint16_t>(cache), sentinel);
  }
}

TEST_F(KunlunCosSinCacheTest, NeoxCacheSharedAcrossLayers) {
  CacheInitOptions c;
  c.max_pos = 32;
  c.theta = 1000000.0f;
  c.use_qk_norm = true;
  auto cache = MakeCache(TYPE_FP16, {2, size_t(c.max_pos), size_t(c.rotary_dim)});
  TestableAttentionLayerForCache first, second;
  ASSERT_TRUE(Init(first, cache.GetPtr<void>(), c).OK());
  const auto before = ReadCache<uint16_t>(cache);
  ASSERT_TRUE(Init(second, cache.GetPtr<void>(), c).OK());
  for (const auto* layer : {&first, &second}) {
    ASSERT_TRUE(layer->Rotary().has_value());
    EXPECT_EQ(layer->Rotary()->GetCosSinCache(), cache.GetPtr<void>());
    EXPECT_EQ(layer->Rotary()->GetCosSinCacheLayout(), kunlun::CosSinCacheLayout::kNeox);
  }
  EXPECT_EQ(ReadCache<uint16_t>(cache), before);
}

TEST_F(KunlunCosSinCacheTest, Bf16YarnLayoutsAgreeAndStayWithinAllocation) {
  constexpr int kMaxPos = 17, kRotaryDim = 64;
  constexpr size_t kGuardElements = 16;
  constexpr uint16_t kSentinel = 0x4321;
  kunlun::RotaryEmbeddingParam params;
  params.rotary_dim = kRotaryDim;
  params.max_position_embeddings = kMaxPos;
  params.rotary_embedding_type = kunlun::RotaryEmbeddingType::kYarnScaling;
  params.scaling_factor = 4.0f;
  params.original_max_position_embeddings = 4096;
  params.mscale = 1.25f;
  params.is_neox = false;
  const size_t plane_elements = kMaxPos * kRotaryDim;
  std::vector<std::vector<uint16_t>> caches;
  for (auto layout : {kunlun::CosSinCacheLayout::kCosSin, kunlun::CosSinCacheLayout::kNeox}) {
    SCOPED_TRACE(testing::Message() << "layout=" << static_cast<int>(layout));
    const size_t elements = plane_elements * (layout == kunlun::CosSinCacheLayout::kNeox ? 2 : 1);
    Tensor cache(LOCATION_DEVICE, TYPE_BF16, {elements + kGuardElements});
    const std::vector<uint16_t> sentinel(elements + kGuardElements, kSentinel);
    Memcpy(cache.GetPtr<void>(), sentinel.data(), cache.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    params.cache_layout = layout;
    kunlun::RotaryEmbedding rotary;
    rotary.SetConfig(cache.GetPtr<void>(), params);
    EXPECT_FALSE(rotary.GetIsNeox());
    EXPECT_EQ(rotary.GetCacheSize(TYPE_BF16), elements * sizeof(uint16_t));
    ASSERT_TRUE(rotary.InitCosSinCache(TYPE_BF16, context_->device->GetMemoryManageStream()).OK());
    auto host = ReadCache<uint16_t>(cache);
    EXPECT_TRUE(std::all_of(host.begin() + elements, host.end(), [](uint16_t value) { return value == kSentinel; }));
    caches.push_back(std::move(host));
  }
  for (int pos = 0; pos < kMaxPos; ++pos) {
    for (int i = 0; i < kRotaryDim / 2; ++i) {
      SCOPED_TRACE(testing::Message() << "pos=" << pos << " frequency=" << i);
      const size_t index = pos * kRotaryDim + i;
      EXPECT_EQ(caches[0][index], caches[1][index]);
      EXPECT_EQ(caches[0][index], caches[1][index + kRotaryDim / 2]);
      EXPECT_EQ(caches[0][index + kRotaryDim / 2], caches[1][plane_elements + index]);
      EXPECT_EQ(caches[0][index + kRotaryDim / 2], caches[1][plane_elements + index + kRotaryDim / 2]);
      const float cos = HalfToFp32<bfloat16>(caches[0][index]);
      const float sin = HalfToFp32<bfloat16>(caches[0][index + kRotaryDim / 2]);
      EXPECT_NEAR(cos * cos + sin * sin, params.mscale * params.mscale, 0.03f);
    }
  }
}

TEST_F(KunlunCosSinCacheTest, YarnHelperInitializesCallerOwnedFp32WithNvidiaScaling) {
  CacheInitOptions c;
  c.max_pos = 128;
  c.rotary_dim = 64;
  c.rope = YarnConfig(8.0f);
  c.rope.beta_fast = 16.0f;
  c.rope.beta_slow = 2.0f;
  c.rope.mscale = 1.3f;
  c.rope.mscale_all_dim = 0.7f;
  auto cache = MakeCache(TYPE_FP32, {size_t(c.max_pos), size_t(c.rotary_dim)});
  const struct {
    const char* name;
    bool deepseek;
    bool v4;
  } cases[] = {{"plain", false, false}, {"deepseek", true, false}, {"deepseek_v4", true, true}};
  for (const auto& test : cases) {
    SCOPED_TRACE(test.name);
    c.rope.use_deepseek_rope = test.deepseek;
    c.rope.use_deepseek_v4_rope = test.v4;
    std::optional<kunlun::RotaryEmbedding> rotary;
    ASSERT_TRUE(InitYarnRotaryEmbedding(rotary, c.rope, cache.GetPtr<void>(), c.theta, c.rotary_dim, c.max_pos, 512, 1,
                                        false, context_->device->GetPrimaryComputeStream())
                    .OK());
    ASSERT_TRUE(rotary.has_value());
    EXPECT_EQ(rotary->GetCosSinCache(), cache.GetPtr<void>());
    EXPECT_EQ(rotary->GetCosSinCacheLayout(), kunlun::CosSinCacheLayout::kCosSin);
    EXPECT_FALSE(rotary->GetIsNeox());
    // NVIDIA uses default betas for plain YaRN and unit amplitude for non-V4 DeepSeek.
    auto reference = c;
    if (!test.deepseek) {
      reference.rope.beta_fast = 32.0f;
      reference.rope.beta_slow = 1.0f;
    } else if (!test.v4) {
      reference.rope.mscale = reference.rope.mscale_all_dim;
    }
    ExpectCache<float>(cache, reference, kunlun::CosSinCacheLayout::kCosSin, 1e-4f);
  }
}

TEST_F(KunlunCosSinCacheTest, CompressorInitializesCallerBufferAndStoresXbf16C1C2) {
  constexpr int kMaxPos = 16;
  constexpr int kRopeDim = 64;
  constexpr int kLatentDim = 512;
  constexpr int kCacheTokens = 16;
  constexpr int64_t kPageBytes = kCacheTokens * kLatentDim * sizeof(uint16_t);
  auto rope_cache = MakeCache(TYPE_FP32, {kMaxPos, kRopeDim});
  auto rope = YarnConfig(8.0f);
  rope.use_deepseek_rope = true;
  RuntimeConfig runtime_config;
  runtime_config.parallel_basic_config.tensor_parallel_size = 1;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = 1;
  std::vector<std::any> params = {uint32_t{1},
                                  1,
                                  kLatentDim,
                                  kRopeDim,
                                  1e-6f,
                                  0,
                                  PositionEncoding::ROPE,
                                  10000.0f,
                                  rope_cache.GetPtr<void>(),
                                  static_cast<void*>(nullptr),
                                  rope,
                                  kMaxPos,
                                  kCacheTokens,
                                  kPageBytes,
                                  TYPE_BF16,
                                  TYPE_FP32};
  CompressorLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  CacheInitOptions c;
  c.max_pos = kMaxPos;
  c.rotary_dim = kRopeDim;
  c.rope = rope;
  ExpectCache<float>(rope_cache, c, kunlun::CosSinCacheLayout::kCosSin, 1e-4f);
  const auto actual = ReadCache<float>(rope_cache);

  Tensor input(LOCATION_DEVICE, TYPE_BF16, {1, kLatentDim});
  Tensor norm(LOCATION_DEVICE, TYPE_BF16, {kLatentDim});
  Tensor output(LOCATION_DEVICE, TYPE_BF16, {1, kLatentDim});
  Tensor kv_cache(LOCATION_DEVICE, TYPE_BF16, {1, kCacheTokens, kLatentDim});
  Tensor positions(LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor slots(LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor pool(LOCATION_HOST, TYPE_INT64, {3});
  pool.GetPtr<int64_t>()[0] = 1;
  pool.GetPtr<void*>()[1] = kv_cache.GetPtr<void>();
  pool.GetPtr<void*>()[2] = nullptr;
  std::vector<uint16_t> values(kLatentDim, Fp32ToHalf<bfloat16>(0.25f));
  Memcpy(input.GetPtr<void>(), values.data(), values.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  std::fill(values.begin(), values.end(), Fp32ToHalf<bfloat16>(1.0f));
  Memcpy(norm.GetPtr<void>(), values.data(), values.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  const int64_t zero = 0;
  Memcpy(positions.GetPtr<void>(), &zero, sizeof(zero), MEMCPY_HOST_TO_DEVICE);
  Memcpy(slots.GetPtr<void>(), &zero, sizeof(zero), MEMCPY_HOST_TO_DEVICE);
  ASSERT_TRUE(layer.ForwardC1(&input, &norm, &positions, &pool, &slots, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  ASSERT_EQ((XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xctx, kv_cache.GetPtr<xbfloat16_t>(), kv_cache.GetPtr<bfloat16>(),
                                                   kLatentDim)),
            0);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  Memcpy(values.data(), kv_cache.GetPtr<void>(), values.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  for (uint16_t value : values) {
    EXPECT_NEAR(HalfToFp32<bfloat16>(value), 1.0f, 0.01f);
  }

  // C2 writes XB rows into the same strided, cross-layer pool without changing its BF16 latent.
  params[0] = uint32_t{2};
  params[5] = 1;
  params[12] = 8;
  params[13] = int64_t{8 * kLatentDim * sizeof(uint16_t)};
  CompressorLayer c2;
  ASSERT_TRUE(c2.Init(params, runtime_config, context_, 0).OK());
  Tensor scores(LOCATION_DEVICE, TYPE_FP32, {4, 2 * kLatentDim});
  Tensor latent(LOCATION_DEVICE, TYPE_BF16, {4, kLatentDim});
  Tensor state(LOCATION_DEVICE, TYPE_FP32, {4, 2 * kLatentDim});
  Tensor state_pool(LOCATION_HOST, TYPE_INT64, {2});
  state_pool.GetPtr<void*>()[1] = state.GetPtr<void>();
  Tensor pos(LOCATION_DEVICE, TYPE_INT64, {4});
  Tensor loc(LOCATION_DEVICE, TYPE_INT64, {4});
  Tensor indices(LOCATION_DEVICE, TYPE_INT64, {4});
  Tensor qlod(LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor req_ids(LOCATION_DEVICE, TYPE_INT32, {4});
  std::vector<float> host_scores(4 * 2 * kLatentDim, 0.0f);
  for (int t = 0; t < 4; ++t) {
    std::fill_n(host_scores.begin() + t * 2 * kLatentDim, kLatentDim, 0.25f);
  }
  Memcpy(scores.GetPtr<void>(), host_scores.data(), scores.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  const std::vector<int64_t> host_indices{0, 1, 2, 3};
  const std::vector<int32_t> host_qlod{0, 4}, host_req_ids(4, 0);
  Memcpy(indices.GetPtr<void>(), host_indices.data(), indices.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(qlod.GetPtr<void>(), host_qlod.data(), qlod.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Memcpy(req_ids.GetPtr<void>(), host_req_ids.data(), req_ids.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Tensor strided_pool(LOCATION_HOST, TYPE_INT64, {5});
  strided_pool.GetPtr<int64_t>()[0] = 2;
  strided_pool.GetPtr<void*>()[3] = kv_cache.GetPtr<bfloat16>() + 4 * kLatentDim;
  std::vector<uint16_t> before(kCacheTokens * kLatentDim, 0x1234);
  Memcpy(kv_cache.GetPtr<void>(), before.data(), kv_cache.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Tensor decoded(LOCATION_DEVICE, TYPE_BF16, kv_cache.shape);
  c2.SetKunlunRequestGeometry(&qlod, &req_ids, 1);
  for (int phase = 0; phase < 2; ++phase) {
    const std::vector<int64_t> host_pos{phase * 4, phase * 4 + 1, phase * 4 + 2, phase * 4 + 3};
    const std::vector<int64_t> host_loc =
        phase == 0 ? std::vector<int64_t>{-1, 1, -1, 7} : std::vector<int64_t>{-1, 2, -1, -1};
    Memcpy(pos.GetPtr<void>(), host_pos.data(), pos.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Memcpy(loc.GetPtr<void>(), host_loc.data(), loc.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    const auto status =
        phase == 0 ? c2.ForwardC2Prefill(&scores, &pos, &indices, &state_pool, 4, &norm, &strided_pool, &loc, &latent)
                   : c2.ForwardC2Decode(&scores, &pos, &indices, &state_pool, 4, &norm, &strided_pool, &loc, &latent);
    ASSERT_TRUE(status.OK()) << status.ToString();
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    ASSERT_EQ((XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xctx, kv_cache.GetPtr<xbfloat16_t>(), decoded.GetPtr<bfloat16>(),
                                                     kv_cache.GetElementNumber())),
              0);
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint16_t> after(before.size()), host_latent(4 * kLatentDim), host_decoded(before.size());
    Memcpy(host_decoded.data(), decoded.GetPtr<void>(), decoded.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(after.data(), kv_cache.GetPtr<void>(), kv_cache.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(host_latent.data(), latent.GetPtr<void>(), latent.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (int t : {1, 3}) {
      if (host_loc[t] < 0) continue;
      const int row = 4 + (host_loc[t] / 4) * 8 + host_loc[t] % 4;
      const int group_pos = host_pos[t] - 1;
      for (int d = 0; d < kLatentDim; ++d) {
        EXPECT_NEAR(HalfToFp32<bfloat16>(host_latent[t * kLatentDim + d]), 1.0f, 0.01f);
        float expected = 1.0f;
        if (d >= kLatentDim - kRopeDim) {
          const int pair = (d - (kLatentDim - kRopeDim)) / 2;
          const float cos = actual[group_pos * kRopeDim + pair];
          const float sin = actual[group_pos * kRopeDim + kRopeDim / 2 + pair];
          expected = cos + (d % 2 ? sin : -sin);
        }
        EXPECT_NEAR(HalfToFp32<bfloat16>(host_decoded[row * kLatentDim + d]), expected, 0.015f);
      }
      std::copy_n(after.begin() + row * kLatentDim, kLatentDim, before.begin() + row * kLatentDim);
    }
    EXPECT_EQ(after, before);  // Untouched layers and previously encoded rows stay bitwise intact.
  }
}

}  // namespace ksana_llm
