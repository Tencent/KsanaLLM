/* Copyright 2026 Tencent Inc.  All rights reserved.

   W4A8 model layer unit tests for Kunlun XPU backend.
   Tests: SplitLayer, RmsnormSplitColLayer, BatchedMatMulLayer,
          KunlunInt8MatMulLayer, KunlunMoeLayer (W4A8 kernel-level),
          FlashMlaAttentionLayer, PagedMlaAttentionLayer.

   Build:
     cmake .. -DWITH_KUNLUN=ON -DWITH_TESTING=ON
     make kunlun_layer_test

   Run:
     ./bin/kunlun_layer_test --gtest_filter=KunlunW4A8LayerTest.*

==============================================================================*/

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "device/common_device.h"
#include "device/device_types.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/moe_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/batched_matmul_layer.h"
#include "layers/flash_mla_attention_layer.h"
#include "layers/kunlun_int8_matmul_layer.h"
#include "layers/kunlun_moe_layer.h"
#include "layers/kunlun_rmsnorm_split_col_layer.h"
#include "layers/paged_mla_attention_layer.h"
#include "layers/split_layer.h"
#include "test.h"

namespace ksana_llm {

using kunlun_host::Fp32ToHalf;
using kunlun_host::HalfToFp32;

// ══ Toy DeepSeek-V3 MLA Config ══════════════════════════════════════════════
// Use real DeepSeek-V3 MLA dimensions for attention tests (kernel has strict param constraints)
static constexpr int kNumHeads = 128;
static constexpr int kQLoraRank = 1536;
static constexpr int kKvLoraRank = 512;
static constexpr int kQkNopeHeadDim = 128;
static constexpr int kQkRopeHeadDim = 64;
static constexpr int kVHeadDim = 128;
static constexpr int kBlockTokenNum = 16;
static constexpr int kLayerNum = 2;
static constexpr int kLayerIndex = 0;
static constexpr int kMaxBlockNum = 32;
static constexpr int kMaxPositionEmbeddings = 256;

// ══ BF16 Helpers ═════════════════════════════════════════════════════════════
static std::vector<uint16_t> ToBf16(const std::vector<float>& f) {
  std::vector<uint16_t> h(f.size());
  for (size_t i = 0; i < f.size(); ++i) h[i] = Fp32ToHalf<bfloat16>(f[i]);
  return h;
}

static std::vector<float> FromBf16(const std::vector<uint16_t>& h) {
  std::vector<float> f(h.size());
  for (size_t i = 0; i < h.size(); ++i) f[i] = HalfToFp32<bfloat16>(h[i]);
  return f;
}

// ══ xbfloat16 ("fast bf16") Helpers ══════════════════════════════════════════
// xbfloat16 is a Kunlun 2-byte type that shares bf16's storage width (marked TYPE_FP16 in tensors)
// but uses a DISTINCT value encoding + compute path. Host bit-reinterpretation (Fp32ToHalf/HalfToFp32)
// is therefore WRONG for xbf16 — fill/read xbf16 device buffers through the deployed device cast
// (float↔xbfloat16), exactly as kunlun_gemm_kernel_test.cpp does. XpuCast has no xbfloat16_t
// instantiation, so this goes through the linked xdnn::cus_cast<float,xbfloat16> / <xbfloat16,float>.
static int CastToXbf16(xdnn::Context* ctx, const float* in, void* out, int64_t len) {
  return xdnn::cus_cast<float, xbfloat16>(ctx, in, reinterpret_cast<xbfloat16*>(out), len);
}
static int CastFromXbf16(xdnn::Context* ctx, const void* in, float* out, int64_t len) {
  return xdnn::cus_cast<xbfloat16, float>(ctx, reinterpret_cast<const xbfloat16*>(in), out, len);
}

// Upload host fp32 → device xbf16 (2-byte) via a fp32 staging tensor + device cast. Returns void so
// the ASSERT_EQ on the cast return is legal (gtest ASSERT macros require a void-returning function).
static void UploadXbf16(const std::shared_ptr<Context>& ctx, xdnn::Context* xctx, const std::vector<float>& src,
                        Tensor& dst_xbf16) {
  Tensor staging(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {src.size()});
  MemcpyAsync(staging.GetPtr<void>(), src.data(), src.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              ctx->device->GetMemoryManageStream());
  StreamSynchronize(ctx->device->GetMemoryManageStream());
  ASSERT_EQ(0, CastToXbf16(xctx, staging.GetPtr<float>(), dst_xbf16.GetPtr<void>(), static_cast<int64_t>(src.size())));
  StreamSynchronize(ctx->device->GetPrimaryComputeStream());
}

// Download device xbf16 → host fp32 via a fp32 staging tensor + device cast.
static std::vector<float> DownloadXbf16(const std::shared_ptr<Context>& ctx, xdnn::Context* xctx, const void* src_xbf16,
                                        int64_t len) {
  Tensor staging(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(len)});
  EXPECT_EQ(0, CastFromXbf16(xctx, src_xbf16, staging.GetPtr<float>(), len));
  StreamSynchronize(ctx->device->GetPrimaryComputeStream());
  std::vector<float> out(static_cast<size_t>(len));
  Memcpy(out.data(), staging.GetPtr<void>(), len * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  return out;
}

// ══ CPU Reference Implementations ═══════════════════════════════════════════
static void CpuRmsNorm(const float* x, float* out, int cols, float eps) {
  float ss = 0.0f;
  for (int j = 0; j < cols; ++j) ss += x[j] * x[j];
  float rms = 1.0f / std::sqrt(ss / static_cast<float>(cols) + eps);
  for (int j = 0; j < cols; ++j) out[j] = x[j] * rms;
}

static void CpuMatmulTransB(const float* A, const float* B, float* C, int m, int n, int k) {
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int l = 0; l < k; ++l) sum += A[i * k + l] * B[j * k + l];
      C[i * n + j] = sum;
    }
  }
}

static float CpuRelError(const std::vector<float>& ref, const std::vector<float>& act) {
  float max_abs_ref = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) max_abs_ref = std::max(max_abs_ref, std::fabs(ref[i]));
  // Skip elements whose |ref| is below 1% of max — they contribute noise to relative error
  float skip_threshold = max_abs_ref * 0.01f;

  float max_rel = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (std::fabs(ref[i]) < skip_threshold) continue;
    float denom = std::fabs(ref[i]);
    float rel = std::fabs(ref[i] - act[i]) / denom;
    if (rel > max_rel) max_rel = rel;
  }
  return max_rel;
}

// Mean relative error over the same retained elements as CpuRelError (|ref| ≥ 1% of max). Unlike the
// max-element metric, this is robust to a single near-threshold element whose tiny denominator inflates
// its relative error — the dominant failure mode when comparing two independent bf16/xbf16 kernel
// decompositions of the SAME math (e.g. full-causal golden vs self-attn + cross-attn + LSE-merge prefix
// path), where per-element ULP rounding differs but the aggregate stays small.
static float CpuMeanRelError(const std::vector<float>& ref, const std::vector<float>& act) {
  float max_abs_ref = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) max_abs_ref = std::max(max_abs_ref, std::fabs(ref[i]));
  float skip_threshold = max_abs_ref * 0.01f;

  double sum_rel = 0.0;
  size_t count = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (std::fabs(ref[i]) < skip_threshold) continue;
    sum_rel += std::fabs(ref[i] - act[i]) / std::fabs(ref[i]);
    ++count;
  }
  return count == 0 ? 0.0f : static_cast<float>(sum_rel / count);
}

// ══ Testable Subclasses ═════════════════════════════════════════════════════
class TestableSplitLayer : public SplitLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    tp_size_ = 1;
    dp_size_ = 1;
    attn_dp_atp_size_ = 1;
    attn_dp_group_id_ = 0;
    attn_dp_rank_id_ = 0;
  }
};

class TestableRmsnormSplitColLayer : public KunlunRmsnormSplitColLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, float eps, int64_t q_dim, int64_t kv_dim,
                    int64_t rot_dim) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    tp_size_ = 1;
    dp_size_ = 1;
    attn_dp_atp_size_ = 1;
    attn_dp_group_id_ = 0;
    attn_dp_rank_id_ = 0;
    rms_norm_eps_ = eps;
    q_dim_ = q_dim;
    kv_dim_ = kv_dim;
    rot_dim_ = rot_dim;
  }
};

class TestableBatchedMatMulLayer : public BatchedMatMulLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableFlashMlaAttentionLayer : public FlashMlaAttentionLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, size_t max_tokens) {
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
    num_heads_ = kNumHeads;
    num_kv_heads_ = 1;
    head_size_ = kQkNopeHeadDim + kQkRopeHeadDim;
    stride_size_ = kNumHeads * (kQkNopeHeadDim + kQkRopeHeadDim);
    tensor_para_size_ = 1;
    max_position_embeddings_ = kMaxPositionEmbeddings;
    base_ = 10000.0f;
    is_causal_ = true;
    rotary_embedding_klx_.reset();

    q_lora_rank_ = kQLoraRank;
    kv_lora_rank_ = kKvLoraRank;
    qk_nope_head_dim_ = kQkNopeHeadDim;
    qk_rope_head_dim_ = kQkRopeHeadDim;
    v_head_dim_ = kVHeadDim;
    attn_scale_ = 1.0f / std::sqrt(static_cast<float>(kQkNopeHeadDim + kQkRopeHeadDim));

    // Refactored FlashMlaAttentionLayer no longer has max_token_num_; workspace is sized from
    // max_chunked_kv_tokens_ (per-chunk prefix tokens). Set both to the test's token budget.
    max_step_token_num_ = max_tokens;
    max_chunked_kv_tokens_ = max_tokens;
    block_size_ = kBlockTokenNum * (kKvLoraRank + kQkRopeHeadDim) * sizeof(uint16_t);

    size_t ws_bytes = GetWorkspaceSize();
    // Region-A-only workspace (Region B removed with the in-place xbf16 casts): the size must be
    // exactly the prefix-temporary budget — Region A sized by max_chunked_kv_tokens_, nothing else.
    {
      const size_t kQkHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;
      const size_t elem_size = (dtype == DataType::TYPE_FP32) ? 4 : 2;
      const size_t region_a_elems =
          max_chunked_kv_tokens_ *
          (kKvLoraRank + kQkRopeHeadDim + kNumHeads * (kQkNopeHeadDim + kVHeadDim + kQkHeadDim + kVHeadDim));
      EXPECT_EQ(ws_bytes, region_a_elems * elem_size) << "workspace must be Region A only (no Region B)";
    }
    workspace_buffer_ =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  }

  void SetCosSinCache(void* ptr) {
    kunlun::RotaryEmbeddingParam params;
    params.rotary_dim = qk_rope_head_dim_;
    params.max_position_embeddings = max_position_embeddings_;
    params.base = base_;
    rotary_embedding_klx_.emplace();
    rotary_embedding_klx_->SetConfig(ptr, params);
  }
  void SetFastBf16(bool v) { enable_fast_xbfp16_attn_ = v; }
};

class TestablePagedMlaAttentionLayer : public PagedMlaAttentionLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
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
    num_heads_ = kNumHeads;
    num_kv_heads_ = 1;
    head_size_ = kQkNopeHeadDim + kQkRopeHeadDim;
    stride_size_ = kNumHeads * (kQkNopeHeadDim + kQkRopeHeadDim);
    tensor_para_size_ = 1;
    max_position_embeddings_ = kMaxPositionEmbeddings;
    base_ = 10000.0f;
    is_causal_ = true;
    rotary_embedding_klx_.reset();

    q_lora_rank_ = kQLoraRank;
    kv_lora_rank_ = kKvLoraRank;
    qk_nope_head_dim_ = kQkNopeHeadDim;
    qk_rope_head_dim_ = kQkRopeHeadDim;
    v_head_dim_ = kVHeadDim;
    attn_scale_ = 1.0f / std::sqrt(static_cast<float>(kQkNopeHeadDim + kQkRopeHeadDim));

    block_size_ = kBlockTokenNum * (kKvLoraRank + kQkRopeHeadDim) * sizeof(uint16_t);
  }

  void SetCosSinCache(void* ptr) {
    kunlun::RotaryEmbeddingParam params;
    params.rotary_dim = qk_rope_head_dim_;
    params.max_position_embeddings = max_position_embeddings_;
    params.base = base_;
    rotary_embedding_klx_.emplace();
    rotary_embedding_klx_->SetConfig(ptr, params);
  }
  void SetFastBf16(bool v) { enable_fast_xbfp16_attn_ = v; }
};

// Testable subclass for KunlunMoeLayer — sets protected members directly to
// bypass Init() (which requires a full RuntimeConfig with parallel_basic_config).
class TestableKunlunMoeLayer : public KunlunMoeLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, size_t max_token_num, int layer_idx,
                    size_t expert_num_per_node, size_t hidden_size, size_t inter_size, size_t topk,
                    bool is_w4a8_quantized, size_t ep_size, size_t ep_rank, const std::string& scoring_func = "softmax",
                    bool norm_topk_prob = false, float routed_scaling_factor = 1.0f, uint32_t num_expert_group = 1,
                    uint32_t topk_group = 1, bool use_e_score_correction_bias = false) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    max_token_num_ = max_token_num;
    layer_idx_ = layer_idx;
    expert_num_per_node_ = expert_num_per_node;
    expert_hidden_size_ = hidden_size;
    expert_inter_size_ = inter_size;
    expert_topk_ = topk;
    norm_topk_prob_ = norm_topk_prob;
    scoring_func_ = scoring_func;
    routed_scaling_factor_ = routed_scaling_factor;
    num_expert_group_ = num_expert_group;
    topk_group_ = topk_group;
    use_e_score_correction_bias_ = use_e_score_correction_bias;
    is_w4a8_quantized_ = is_w4a8_quantized;
    ep_size_ = ep_size;
    ep_rank_ = ep_rank;
    expert_num_total_ = expert_num_per_node_ * ep_size_;
  }
};

// ══ Test Fixture ═════════════════════════════════════════════════════════════
class KunlunW4A8LayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
  }
  void TearDown() override {}

  std::shared_ptr<Context> context_{nullptr};
};

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 1: SplitLayer BF16
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, SplitLayerBf16) {
  constexpr int kRows = 4;
  constexpr int kCol0 = 32, kCol1 = 32, kCol2 = 16;
  constexpr int kTotalCols = kCol0 + kCol1 + kCol2;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_input(kRows * kTotalCols);
  for (auto& v : h_input) v = dist(rng);
  auto h_input_bf16 = ToBf16(h_input);

  Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kRows), static_cast<size_t>(kTotalCols)});
  MemcpyAsync(input.GetPtr<void>(), h_input_bf16.data(), h_input_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  std::vector<Tensor> outputs(3);
  outputs[0] =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kCol0)});
  outputs[1] =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kCol1)});
  outputs[2] =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kCol2)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableSplitLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  Status status =
      layer.Forward(&input, {static_cast<size_t>(kCol0), static_cast<size_t>(kCol1), static_cast<size_t>(kCol2)},
                    {&outputs[0], &outputs[1], &outputs[2]});
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();

  // Verify: bit-exact match (copy only, no computation)
  int cols[3] = {kCol0, kCol1, kCol2};
  int col_offset = 0;
  for (int s = 0; s < 3; ++s) {
    std::vector<uint16_t> h_out(kRows * cols[s]);
    Memcpy(h_out.data(), outputs[s].GetPtr<void>(), h_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < cols[s]; ++c) {
        EXPECT_EQ(h_out[r * cols[s] + c], h_input_bf16[r * kTotalCols + col_offset + c])
            << "Mismatch at split=" << s << " row=" << r << " col=" << c;
      }
    }
    col_offset += cols[s];
  }
  printf("SplitLayer BF16: rows=%d cols=[%d,%d,%d] — bit-exact PASS\n", kRows, kCol0, kCol1, kCol2);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 2: RmsnormSplitColLayer BF16
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, RmsnormSplitColBf16) {
  constexpr int kRows = 4;
  constexpr int64_t kQDim = 1536;
  constexpr int64_t kKvDim = 512;
  constexpr int64_t kRotDim = 64;
  constexpr int64_t kInputCols = kQDim + kKvDim + kRotDim;  // 2112
  constexpr float kEps = 1e-6f;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // Input hidden states [rows, input_cols] BF16
  std::vector<float> h_input(kRows * kInputCols);
  for (auto& v : h_input) v = dist(rng);

  // Weights [q_dim] and [kv_dim]. Since commit 5416bef, norm weights keep their native
  // activation dtype (BF16 here) instead of being cast to FP32, and KunlunRmsnormSplitColLayer
  // reads them as T (BF16). Build the weight tensors as BF16 to match the layer's GetPtr<T>().
  std::vector<float> h_q_weight(kQDim), h_kv_weight(kKvDim);
  for (auto& v : h_q_weight) v = dist(rng) + 1.0f;
  for (auto& v : h_kv_weight) v = dist(rng) + 1.0f;

  // Upload to device
  auto h_input_bf16 = ToBf16(h_input);
  auto h_q_weight_bf16 = ToBf16(h_q_weight);
  auto h_kv_weight_bf16 = ToBf16(h_kv_weight);
  // BF16-rounded weights for the CPU reference, so it compares apples-to-apples with the
  // BF16 weights actually consumed by the kernel.
  auto h_q_weight_ref = FromBf16(h_q_weight_bf16);
  auto h_kv_weight_ref = FromBf16(h_kv_weight_bf16);
  Tensor input_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kRows), static_cast<size_t>(kInputCols)});
  Tensor q_weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kQDim)});
  Tensor kv_weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kKvDim)});

  MemcpyAsync(input_tensor.GetPtr<void>(), h_input_bf16.data(), h_input_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(q_weight_tensor.GetPtr<void>(), h_q_weight_bf16.data(), kQDim * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(kv_weight_tensor.GetPtr<void>(), h_kv_weight_bf16.data(), kKvDim * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());

  // Output tensors
  Tensor out_q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kQDim)});
  Tensor out_kv(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kKvDim)});
  Tensor out_latent(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(kRows), static_cast<size_t>(kKvDim + kRotDim)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableRmsnormSplitColLayer layer;
  layer.SetupForTest(context_, TYPE_BF16, kEps, kQDim, kKvDim, kRotDim);

  std::vector<Tensor> inputs = {input_tensor, q_weight_tensor, kv_weight_tensor};
  std::vector<Tensor> outputs = {out_q, out_kv, out_latent};
  Status status = layer.Forward(inputs, outputs);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();

  // D2H
  std::vector<uint16_t> h_out_q_bf16(kRows * kQDim);
  std::vector<uint16_t> h_out_kv_bf16(kRows * kKvDim);
  std::vector<uint16_t> h_out_latent_bf16(kRows * (kKvDim + kRotDim));
  Memcpy(h_out_q_bf16.data(), outputs[0].GetPtr<void>(), h_out_q_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_out_kv_bf16.data(), outputs[1].GetPtr<void>(), h_out_kv_bf16.size() * sizeof(uint16_t),
         MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_out_latent_bf16.data(), outputs[2].GetPtr<void>(), h_out_latent_bf16.size() * sizeof(uint16_t),
         MEMCPY_DEVICE_TO_HOST);

  auto act_q = FromBf16(h_out_q_bf16);
  auto act_kv = FromBf16(h_out_kv_bf16);
  auto act_latent = FromBf16(h_out_latent_bf16);

  // CPU reference: RMSNorm each row of q-portion, apply q_weight; same for kv portion
  std::vector<float> ref_q(kRows * kQDim), ref_kv(kRows * kKvDim);
  std::vector<float> ref_latent(kRows * (kKvDim + kRotDim));
  for (int r = 0; r < kRows; ++r) {
    const float* row = h_input.data() + r * kInputCols;
    // Q portion: first q_dim elements
    std::vector<float> normed_q(kQDim);
    CpuRmsNorm(row, normed_q.data(), kQDim, kEps);
    for (int j = 0; j < kQDim; ++j) ref_q[r * kQDim + j] = normed_q[j] * h_q_weight_ref[j];

    // KV portion: elements [q_dim, q_dim+kv_dim)
    std::vector<float> normed_kv(kKvDim);
    CpuRmsNorm(row + kQDim, normed_kv.data(), kKvDim, kEps);
    for (int j = 0; j < kKvDim; ++j) ref_kv[r * kKvDim + j] = normed_kv[j] * h_kv_weight_ref[j];

    // Latent: normed_kv + rot portion (raw copy of last rot_dim elements)
    for (int j = 0; j < kKvDim; ++j) ref_latent[r * (kKvDim + kRotDim) + j] = ref_kv[r * kKvDim + j];
    for (int j = 0; j < kRotDim; ++j) ref_latent[r * (kKvDim + kRotDim) + kKvDim + j] = row[kQDim + kKvDim + j];
  }

  float rel_q = CpuRelError(ref_q, act_q);
  float rel_kv = CpuRelError(ref_kv, act_kv);
  float rel_latent = CpuRelError(ref_latent, act_latent);
  printf("RmsnormSplitCol BF16: rel_err q=%.4f kv=%.4f latent=%.4f\n", rel_q, rel_kv, rel_latent);
  EXPECT_LT(rel_q, 0.02f);
  EXPECT_LT(rel_kv, 0.02f);
  EXPECT_LT(rel_latent, 0.02f);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 3a: BatchedMatMulLayer BF16
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, BatchedMatMulBf16) {
  constexpr int M = 4, B = 8, N = 32, K = 32;

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // A [M, B, K]
  std::vector<float> h_a(M * B * K);
  for (auto& v : h_a) v = dist(rng);
  // B_weight [B, N, K] (trans_b=true)
  std::vector<float> h_b(B * N * K);
  for (auto& v : h_b) v = dist(rng);

  auto h_a_bf16 = ToBf16(h_a);
  auto h_b_bf16 = ToBf16(h_b);

  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(K)});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(B), static_cast<size_t>(N), static_cast<size_t>(K)});
  Tensor c_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(N)});

  MemcpyAsync(a_tensor.GetPtr<void>(), h_a_bf16.data(), h_a_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b_bf16.data(), h_b_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableBatchedMatMulLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);

  std::vector<Tensor> outputs = {c_tensor};
  Status status = layer.Forward(&a_tensor, &b_tensor, &outputs[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();

  // D2H
  std::vector<uint16_t> h_c_bf16(M * B * N);
  Memcpy(h_c_bf16.data(), outputs[0].GetPtr<void>(), h_c_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_c = FromBf16(h_c_bf16);

  // CPU reference: per-batch C[m,b,n] = sum_k A[m,b,k] * B[b,n,k]
  std::vector<float> ref_c(M * B * N, 0.0f);
  for (int b = 0; b < B; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
          sum += h_a[m * B * K + b * K + k] * h_b[b * N * K + n * K + k];
        }
        ref_c[m * B * N + b * N + n] = sum;
      }
    }
  }

  float rel = CpuRelError(ref_c, act_c);
  printf("BatchedMatMul BF16: M=%d B=%d N=%d K=%d rel_err=%.4f\n", M, B, N, K, rel);
  EXPECT_LT(rel, 0.15f);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 3b: BatchedMatMulLayer INT8
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, BatchedMatMulInt8) {
  constexpr int M = 4, B = 8, N = 32, K = 32;

  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> int_dist(-64, 63);

  // A [M, B, K] BF16
  std::vector<float> h_a(M * B * K);
  for (auto& v : h_a) v = dist(rng);
  auto h_a_bf16 = ToBf16(h_a);

  // B [B, N, K] INT8
  std::vector<int8_t> h_b(B * N * K);
  for (auto& v : h_b) v = static_cast<int8_t>(int_dist(rng));

  // weight_scales [B, N] FP32
  std::vector<float> h_scales(B * N);
  for (auto& v : h_scales) v = 0.01f + dist(rng) * 0.005f;

  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(K)});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                  {static_cast<size_t>(B), static_cast<size_t>(N), static_cast<size_t>(K)});
  Tensor scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(B), static_cast<size_t>(N)});
  Tensor c_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(N)});

  MemcpyAsync(a_tensor.GetPtr<void>(), h_a_bf16.data(), h_a_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(scale_tensor.GetPtr<void>(), h_scales.data(), h_scales.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // Bind weight_scales
  b_tensor.weight_scales = &scale_tensor;

  TestableBatchedMatMulLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);

  std::vector<Tensor> outputs = {c_tensor};
  Status status = layer.Forward(&a_tensor, &b_tensor, &outputs[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();

  // D2H
  std::vector<uint16_t> h_c_bf16(M * B * N);
  Memcpy(h_c_bf16.data(), outputs[0].GetPtr<void>(), h_c_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_c = FromBf16(h_c_bf16);

  // CPU reference: C[m,b,n] = sum_k(A_fp[m,b,k] * B_int8[b,n,k]) * scale[b,n] / 127
  // weight_scale is pre-multiplied by 127 (Kunlun convention)
  std::vector<float> ref_c(M * B * N, 0.0f);
  for (int b = 0; b < B; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        float s = h_scales[b * N + n] / 127.0f;
        for (int k = 0; k < K; ++k) {
          sum += h_a[m * B * K + b * K + k] * static_cast<float>(h_b[b * N * K + n * K + k]) * s;
        }
        ref_c[m * B * N + b * N + n] = sum;
      }
    }
  }

  float rel = CpuRelError(ref_c, act_c);
  printf("BatchedMatMul INT8: M=%d B=%d N=%d K=%d rel_err=%.4f\n", M, B, N, K, rel);
  EXPECT_LT(rel, 0.20f);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 3c: BatchedMatMulLayer mixed-dtype INT8 — bf16 input / xbf16 output
//
// Exercises the Kunlun fast-bf16 absorb bmm (w_uk_t / decode-q direction): the activation is bf16
// (== inter_data_type_) and the output is xbf16 (marked TYPE_FP16). BatchedMatMulLayer::ForwardT
// sees a.dtype != output.dtype → mixed path, and output.dtype == TYPE_FP16 →
// XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>. The xbf16 output is read back through the device
// cast (host bit-reinterpretation is invalid for xbf16). Weight is per-channel int8-quantized with
// scale = max_abs (the kernel dequants by scale/127), mirroring kunlun_gemm_kernel_test.cpp.
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, BatchedMatMulBf16ToXbf16) {
  constexpr int M = 4, B = 8, N = 32, K = 32;

  std::mt19937 rng(2027);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // A [M, B, K] fp32 → bf16
  std::vector<float> h_a(M * B * K);
  for (auto& v : h_a) v = dist(rng);
  auto h_a_bf16 = ToBf16(h_a);

  // Weight [B, N, K] fp32 → per-channel int8 (scale = max_abs; kernel dequants by scale/127)
  std::vector<float> h_b_f(B * N * K);
  for (auto& v : h_b_f) v = dist(rng);
  std::vector<int8_t> h_b(B * N * K);
  std::vector<float> h_scales(B * N);
  for (int b = 0; b < B; ++b) {
    for (int n = 0; n < N; ++n) {
      float max_abs = 1e-8f;
      for (int k = 0; k < K; ++k) max_abs = std::max(max_abs, std::fabs(h_b_f[b * N * K + n * K + k]));
      h_scales[b * N + n] = max_abs;
      for (int k = 0; k < K; ++k) {
        int q = static_cast<int>(std::round(h_b_f[b * N * K + n * K + k] / max_abs * 127.0f));
        h_b[b * N * K + n * K + k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }
  }

  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(K)});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                  {static_cast<size_t>(B), static_cast<size_t>(N), static_cast<size_t>(K)});
  Tensor scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(B), static_cast<size_t>(N)});
  // xbf16 output: 2-byte, marked TYPE_FP16 (same width as bf16) so ForwardT takes the mixed T→xbf16 path.
  Tensor c_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(N)});

  MemcpyAsync(a_tensor.GetPtr<void>(), h_a_bf16.data(), h_a_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(scale_tensor.GetPtr<void>(), h_scales.data(), h_scales.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  b_tensor.weight_scales = &scale_tensor;

  TestableBatchedMatMulLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);  // inter_data_type_ = bf16 (T); output xbf16 → mixed path

  std::vector<Tensor> outputs = {c_tensor};
  Status status = layer.Forward(&a_tensor, &b_tensor, &outputs[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();
  EXPECT_EQ(outputs[0].dtype, TYPE_FP16) << "mixed path must preserve the xbf16 (TYPE_FP16) output marker";

  // Read xbf16 output back through the device cast (host reinterpretation is invalid for xbf16).
  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  auto act_c = DownloadXbf16(context_, xctx, outputs[0].GetPtr<void>(), M * B * N);

  // fp32 golden (INT8 reference): C[m,b,n] = sum_k A[m,b,k] * B_int8[b,n,k] * (scale[b,n] / 127).
  // Computed on the DEQUANTIZED int8 weights, so int8 quantization is not an error source here —
  // the only differences from the kernel are the bf16 activation rounding and the xbf16 output rounding.
  std::vector<float> ref_c(M * B * N, 0.0f);
  for (int b = 0; b < B; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        float s = h_scales[b * N + n] / 127.0f;
        for (int k = 0; k < K; ++k) {
          sum += h_a[m * B * K + b * K + k] * static_cast<float>(h_b[b * N * K + n * K + k]) * s;
        }
        ref_c[m * B * N + b * N + n] = sum;
      }
    }
  }

  // Nonfast reference: rerun the SAME int8 matmul with a bf16 output (a.dtype == output.dtype == bf16 →
  // the plain, non-mixed path). This isolates xbf16's contribution: fast(xbf16) vs nonfast(bf16) should
  // differ only by the two encodings' output rounding (bf16 e8m7 is coarser than xbf16 e5m10).
  Tensor c_bf16_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(N)});
  std::vector<Tensor> nonfast_outputs = {c_bf16_tensor};
  Status nonfast_status = layer.Forward(&a_tensor, &b_tensor, &nonfast_outputs[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(nonfast_status.OK()) << nonfast_status.ToString();
  ASSERT_EQ(nonfast_outputs[0].dtype, TYPE_BF16) << "nonfast path must produce a bf16 output";
  std::vector<uint16_t> h_c_bf16(M * B * N);
  Memcpy(h_c_bf16.data(), nonfast_outputs[0].GetPtr<void>(), h_c_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto nonfast_c = FromBf16(h_c_bf16);

  // (1) fast(xbf16) vs fp32 golden — report max/mean absolute and relative errors, then bound them.
  // Relative error skips references below 1% of the max magnitude (near-zero denominators are noise:
  // the bf16-activation rounding contributes a roughly constant ABSOLUTE error, so a tiny output shows
  // a huge relative error that reflects cancellation, not a kernel defect). The hard bound therefore
  // uses the (|ref|+1)-normalized error — a genuine 6× tightening of the previous 0.3 — while max/mean
  // relative are logged so an accuracy drift that stays within the bound is still visible in regressions.
  float max_abs_ref = 0.0f;
  for (float r : ref_c) max_abs_ref = std::max(max_abs_ref, std::fabs(r));
  const float rel_skip = max_abs_ref * 0.01f;
  double sum_abs = 0.0, sum_rel = 0.0;
  float max_abs = 0.0f, max_rel = 0.0f, max_norm = 0.0f;
  int rel_count = 0;
  for (int i = 0; i < M * B * N; ++i) {
    ASSERT_TRUE(std::isfinite(act_c[i])) << "NaN/Inf at [" << i << "]";
    float abs_err = std::fabs(act_c[i] - ref_c[i]);
    sum_abs += abs_err;
    max_abs = std::max(max_abs, abs_err);
    max_norm = std::max(max_norm, abs_err / (std::fabs(ref_c[i]) + 1.0f));
    if (std::fabs(ref_c[i]) >= rel_skip) {
      float rel = abs_err / std::fabs(ref_c[i]);
      sum_rel += rel;
      max_rel = std::max(max_rel, rel);
      ++rel_count;
    }
  }
  float mean_abs = static_cast<float>(sum_abs / (M * B * N));
  float mean_rel = rel_count ? static_cast<float>(sum_rel / rel_count) : 0.0f;

  // (2) fast(xbf16) vs nonfast(bf16) — relative L2 over the whole output.
  double l2_diff = 0.0, l2_ref = 0.0;
  for (int i = 0; i < M * B * N; ++i) {
    double d = static_cast<double>(act_c[i]) - static_cast<double>(nonfast_c[i]);
    l2_diff += d * d;
    l2_ref += static_cast<double>(nonfast_c[i]) * static_cast<double>(nonfast_c[i]);
  }
  float rel_l2 = l2_ref > 0.0 ? static_cast<float>(std::sqrt(l2_diff / l2_ref)) : 0.0f;

  printf(
      "BatchedMatMul bf16→xbf16: M=%d B=%d N=%d K=%d | vs fp32 golden: max_abs=%.5f mean_abs=%.5f "
      "max_rel=%.4f mean_rel=%.4f norm_err=%.5f | fast-vs-nonfast rel_L2=%.5f\n",
      M, B, N, K, max_abs, mean_abs, max_rel, mean_rel, max_norm, rel_l2);

  // xbf16 output tracks the fp32 golden tightly (only bf16-activation + xbf16-output rounding remain).
  EXPECT_LT(max_norm, 0.05f) << "xbf16 vs fp32 golden regressed (|ref|+1-normalized max error)";
  // fast vs nonfast: xbf16 (e5m10) is strictly finer than bf16 (e8m7) on this range, so they must agree
  // to well within bf16's output-rounding granularity.
  EXPECT_LT(rel_l2, 1e-2f) << "xbf16 vs bf16 output diverged beyond the expected rounding gap";
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 3d: BatchedMatMulLayer mixed-dtype INT8 — xbf16 input / bf16 output
//
// Exercises the fast-bf16 absorb bmm (w_uv direction): the activation is xbf16 (marked TYPE_FP16) and
// the output is bf16 (== inter_data_type_). ForwardT sees a.dtype != output.dtype → mixed path, and
// output.dtype != TYPE_FP16 → XpuBatchedMatMulInt8Mixed<xbfloat16_t, bfloat16>. The xbf16 activation
// is uploaded through the device cast; the bf16 output is read with the usual host conversion.
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, BatchedMatMulXbf16ToBf16) {
  constexpr int M = 4, B = 8, N = 32, K = 32;

  std::mt19937 rng(2028);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // A [M, B, K] fp32 → xbf16 (uploaded via device cast below)
  std::vector<float> h_a(M * B * K);
  for (auto& v : h_a) v = dist(rng);

  // Weight [B, N, K] fp32 → per-channel int8 (scale = max_abs; kernel dequants by scale/127)
  std::vector<float> h_b_f(B * N * K);
  for (auto& v : h_b_f) v = dist(rng);
  std::vector<int8_t> h_b(B * N * K);
  std::vector<float> h_scales(B * N);
  for (int b = 0; b < B; ++b) {
    for (int n = 0; n < N; ++n) {
      float max_abs = 1e-8f;
      for (int k = 0; k < K; ++k) max_abs = std::max(max_abs, std::fabs(h_b_f[b * N * K + n * K + k]));
      h_scales[b * N + n] = max_abs;
      for (int k = 0; k < K; ++k) {
        int q = static_cast<int>(std::round(h_b_f[b * N * K + n * K + k] / max_abs * 127.0f));
        h_b[b * N * K + n * K + k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }
  }

  // xbf16 activation: 2-byte, marked TYPE_FP16 so ForwardT takes the mixed xbf16→T path.
  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(K)});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                  {static_cast<size_t>(B), static_cast<size_t>(N), static_cast<size_t>(K)});
  Tensor scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(B), static_cast<size_t>(N)});
  Tensor c_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(M), static_cast<size_t>(B), static_cast<size_t>(N)});

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  UploadXbf16(context_, xctx, h_a, a_tensor);
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(scale_tensor.GetPtr<void>(), h_scales.data(), h_scales.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  b_tensor.weight_scales = &scale_tensor;

  TestableBatchedMatMulLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);  // inter_data_type_ = bf16 (T); xbf16 input → mixed path

  std::vector<Tensor> outputs = {c_tensor};
  Status status = layer.Forward(&a_tensor, &b_tensor, &outputs[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();
  EXPECT_EQ(outputs[0].dtype, TYPE_BF16) << "mixed path must preserve the caller-set bf16 output dtype";

  std::vector<uint16_t> h_c_bf16(M * B * N);
  Memcpy(h_c_bf16.data(), outputs[0].GetPtr<void>(), h_c_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_c = FromBf16(h_c_bf16);

  // CPU reference: C[m,b,n] = sum_k A[m,b,k] * B_int8[b,n,k] * (scale[b,n] / 127)
  std::vector<float> ref_c(M * B * N, 0.0f);
  for (int b = 0; b < B; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        float s = h_scales[b * N + n] / 127.0f;
        for (int k = 0; k < K; ++k) {
          sum += h_a[m * B * K + b * K + k] * static_cast<float>(h_b[b * N * K + n * K + k]) * s;
        }
        ref_c[m * B * N + b * N + n] = sum;
      }
    }
  }

  int checked = 0;
  for (int i = 0; i < M * B * N; ++i) {
    ASSERT_TRUE(std::isfinite(act_c[i])) << "NaN/Inf at [" << i << "]";
    float abs_err = std::fabs(act_c[i] - ref_c[i]);
    float scale = std::fabs(ref_c[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.3f) << "mismatch at [" << i << "] got=" << act_c[i] << " ref=" << ref_c[i];
    ++checked;
  }
  printf("BatchedMatMul xbf16→bf16: M=%d B=%d N=%d K=%d checked=%d — PASS\n", M, B, N, K, checked);
}
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, Int8MatMulBf16) {
  constexpr int kM = 8, kN = 32, kK = 64;

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> int_dist(-64, 63);

  // x [m, k] BF16
  std::vector<float> h_x(kM * kK);
  for (auto& v : h_x) v = dist(rng);
  auto h_x_bf16 = ToBf16(h_x);

  // w [n, k] INT8
  std::vector<int8_t> h_w(kN * kK);
  for (auto& v : h_w) v = static_cast<int8_t>(int_dist(rng));

  // weight_scales [n] FP32
  std::vector<float> h_scales(kN);
  for (auto& v : h_scales) v = 0.01f + std::fabs(dist(rng)) * 0.01f;

  Tensor x_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kK)});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {static_cast<size_t>(kN), static_cast<size_t>(kK)});
  Tensor scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kN)});
  Tensor y_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kN)});

  MemcpyAsync(x_tensor.GetPtr<void>(), h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(scale_tensor.GetPtr<void>(), h_scales.data(), h_scales.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  w_tensor.weight_scales = &scale_tensor;

  context_->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
  RuntimeConfig runtime_config;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.max_step_token_num = kM;
  KunlunInt8MatMulLayer layer;
  ASSERT_TRUE(layer.Init({size_t{kK}}, runtime_config, context_, 0).OK());
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(workspace).OK());

  std::vector<Tensor> outputs = {y_tensor};
  Status status = layer.Forward(&x_tensor, &w_tensor, &outputs[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << status.ToString();

  // D2H
  std::vector<uint16_t> h_y_bf16(kM * kN);
  Memcpy(h_y_bf16.data(), outputs[0].GetPtr<void>(), h_y_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_y = FromBf16(h_y_bf16);

  // CPU reference: y[m,n] = sum_k(x_fp[m,k] * w_int8[n,k]) * scale_w[n] / 127
  // Note: kernel does dynamic per-token quant on x, then int8 gemm, then dequant with scale_x * scale_w.
  // The scale_w passed to kernel is pre-multiplied by quantization range (127 for INT8),
  // so the effective dequant factor per output element is scale_w / 127.
  std::vector<float> ref_y(kM * kN, 0.0f);
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < kK; ++k) {
        sum += h_x[m * kK + k] * static_cast<float>(h_w[n * kK + k]);
      }
      ref_y[m * kN + n] = sum * h_scales[n] / 127.0f;
    }
  }

  float rel = CpuRelError(ref_y, act_y);
  printf("KunlunInt8MatMul: m=%d n=%d k=%d rel_err=%.4f\n", kM, kN, kK, rel);
  EXPECT_LT(rel, 0.15f);

  // Verify outputs are finite and non-zero
  int nonzero = 0;
  for (auto v : act_y) {
    ASSERT_TRUE(std::isfinite(v));
    if (std::fabs(v) > 1e-7f) ++nonzero;
  }
  EXPECT_GT(nonzero, 0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 5: KunlunMoeLayer W4A8 Kernel-Level Test
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, MoeW4A8KernelFcFusion) {
  // Directly test XpuMoeW4A8FcFusion kernel without going through KunlunMoeLayer
  // (which requires ep_size==8).
  constexpr int kNumTokens = 4;
  constexpr int kTopK = 2;
  constexpr int kMTotal = kNumTokens * kTopK;  // 8
  constexpr int kNumExperts = 4;
  constexpr int kHidden = 64;
  constexpr int kInter = 128;

  std::mt19937 rng(99);
  std::uniform_int_distribution<int> int_dist(-60, 60);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.02f);

  // Input activation [m_total, hidden] INT8
  std::vector<int8_t> h_act(kMTotal * kHidden);
  for (auto& v : h_act) v = static_cast<int8_t>(int_dist(rng));

  // Per-token activation scale [m_total] FP32
  std::vector<float> h_act_scale(kMTotal);
  for (auto& v : h_act_scale) v = scale_dist(rng);

  // Weight [num_experts, inter, hidden/2] INT4x2 packed
  // Each byte stores 2 INT4 values: low_nibble (bits 0-3) | high_nibble (bits 4-7)
  const int kPackedK = kHidden / 2;
  std::vector<int8_t> h_weight(kNumExperts * kInter * kPackedK);
  std::uniform_int_distribution<int> nibble_dist(-7, 7);
  for (auto& v : h_weight) {
    int low = nibble_dist(rng) & 0xF;
    int high = nibble_dist(rng) & 0xF;
    v = static_cast<int8_t>(low | (high << 4));
  }

  // Per-channel weight scale [num_experts * inter] FP32
  std::vector<float> h_weight_scale(kNumExperts * kInter);
  for (auto& v : h_weight_scale) v = scale_dist(rng);

  // Routing info: sorted_tokens_ids [m_total], sorted_tokens_num_lod [num_experts+1]
  // Simple: tokens 0-1 → expert 0, 2-3 → expert 1, 4-5 → expert 2, 6-7 → expert 3
  std::vector<int> h_sorted_ids(kMTotal);
  std::iota(h_sorted_ids.begin(), h_sorted_ids.end(), 0);
  std::vector<int> h_lod = {0, 2, 4, 6, 8};

  // Allocate device tensors
  Tensor act_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                    {static_cast<size_t>(kMTotal), static_cast<size_t>(kHidden)});
  Tensor act_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kMTotal)});
  Tensor weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                       {static_cast<size_t>(kNumExperts), static_cast<size_t>(kInter), static_cast<size_t>(kPackedK)});
  Tensor weight_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kNumExperts * kInter)});
  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMTotal), static_cast<size_t>(kInter)});
  Tensor sorted_ids_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kMTotal)});
  Tensor lod_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kNumExperts + 1)});

  MemcpyAsync(act_tensor.GetPtr<void>(), h_act.data(), h_act.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(act_scale_tensor.GetPtr<void>(), h_act_scale.data(), h_act_scale.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(weight_tensor.GetPtr<void>(), h_weight.data(), h_weight.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(weight_scale_tensor.GetPtr<void>(), h_weight_scale.data(), h_weight_scale.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(sorted_ids_tensor.GetPtr<void>(), h_sorted_ids.data(), h_sorted_ids.size() * sizeof(int),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(lod_tensor.GetPtr<void>(), h_lod.data(), h_lod.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // Get xdnn context and call kernel directly
  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  int ret = XpuMoeW4A8FcFusion<bfloat16, int>(
      xctx, act_tensor.GetPtr<int8_t>(), weight_tensor.GetPtr<void>(), output_tensor.GetPtr<bfloat16>(),
      act_scale_tensor.GetPtr<float>(), weight_scale_tensor.GetPtr<float>(),
      /*tokens=*/kMTotal, /*topk=*/1, /*m_total=*/kMTotal, /*n=*/kInter, /*k=*/kHidden, /*num_experts=*/kNumExperts,
      sorted_ids_tensor.GetPtr<int>(), lod_tensor.GetPtr<int>());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_EQ(ret, 0) << "XpuMoeW4A8FcFusion failed with ret=" << ret;

  // D2H and verify finite + non-zero
  std::vector<uint16_t> h_out_bf16(kMTotal * kInter);
  Memcpy(h_out_bf16.data(), output_tensor.GetPtr<void>(), h_out_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_out = FromBf16(h_out_bf16);

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < act_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(act_out[i])) << "NaN/Inf at output[" << i << "]";
    ++finite_count;
    if (std::fabs(act_out[i]) > 1e-7f) ++nonzero_count;
  }
  EXPECT_GT(nonzero_count, 0) << "All output elements are zero";

  // CPU approximate reference: y[t,n] = act_scale[t] * sum_k(act_int8[t,k] * unpack(w[expert,n,k/2]) *
  // w_scale[expert*inter+n]) For simplicity, verify a subset of outputs against loose tolerance
  std::vector<float> ref_out(kMTotal * kInter, 0.0f);
  for (int t = 0; t < kMTotal; ++t) {
    int expert_id = -1;
    for (int e = 0; e < kNumExperts; ++e) {
      if (t >= h_lod[e] && t < h_lod[e + 1]) {
        expert_id = e;
        break;
      }
    }
    for (int n = 0; n < kInter; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < kHidden; ++k) {
        int packed_idx = expert_id * kInter * kPackedK + n * kPackedK + k / 2;
        int8_t packed = h_weight[packed_idx];
        int w_val;
        if (k % 2 == 0) {
          w_val = (packed & 0xF);
          if (w_val >= 8) w_val -= 16;
        } else {
          w_val = ((packed >> 4) & 0xF);
          if (w_val >= 8) w_val -= 16;
        }
        sum += static_cast<float>(h_act[t * kHidden + k]) * static_cast<float>(w_val);
      }
      ref_out[t * kInter + n] = sum * h_act_scale[t] * h_weight_scale[expert_id * kInter + n] / (127.0f * 7.0f);
    }
  }

  float rel = CpuRelError(ref_out, act_out);
  printf("MoeW4A8 kernel: tokens=%d experts=%d hidden=%d inter=%d rel_err=%.4f finite=%d nonzero=%d\n", kMTotal,
         kNumExperts, kHidden, kInter, rel, finite_count, nonzero_count);
  EXPECT_LT(rel, 0.15f);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 6: FlashMlaAttentionLayer BF16 (functional verification)
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, FlashMlaAttentionBf16) {
  constexpr int kBatchSize = 2;
  constexpr int kSeqLen0 = 3, kSeqLen1 = 5;
  constexpr int kTotalTokens = kSeqLen0 + kSeqLen1;
  constexpr int kSlotDim = kTotalTokens;
  constexpr int kQDim = kNumHeads * (kQkNopeHeadDim + kQkRopeHeadDim);  // 8 * 48 = 384
  constexpr int kKvDim = kKvLoraRank * 2;                               // 64 (kv projection output)
  constexpr int kLatentDim = kKvLoraRank + kQkRopeHeadDim;              // 48
  constexpr int kOutDim = kNumHeads * kVHeadDim;                        // 256

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

  // Prepare cos_sin_cache on device: [max_pos, rope_dim] float, layout: [cos_half | sin_half]
  const int rope_dim = kQkRopeHeadDim;
  std::vector<float> h_cos_sin(kMaxPositionEmbeddings * rope_dim);
  for (int pos = 0; pos < kMaxPositionEmbeddings; ++pos) {
    for (int d = 0; d < rope_dim / 2; ++d) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * d / static_cast<float>(rope_dim));
      h_cos_sin[pos * rope_dim + d] = std::cos(pos * freq);
      h_cos_sin[pos * rope_dim + rope_dim / 2 + d] = std::sin(pos * freq);
    }
  }
  Tensor cos_sin_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                        {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(rope_dim)});
  MemcpyAsync(cos_sin_tensor.GetPtr<void>(), h_cos_sin.data(), h_cos_sin.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  // KV cache: [max_block_num, block_token_num, latent_dim] BF16
  Tensor kv_cache(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kLatentDim)});

  // [0] dp_input_offset HOST: [batch+1] int64
  Tensor dp_input_offset(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize + 1)});
  {
    int64_t* p = dp_input_offset.GetPtr<int64_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }

  // [1] dp_input_offset_int32 DEVICE: [batch+1] int32
  Tensor dp_input_offset_int32(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> d = {0, kSeqLen0, kTotalTokens};
    MemcpyAsync(dp_input_offset_int32.GetPtr<void>(), d.data(), d.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [2] kv_list (placeholder)
  Tensor kv_list(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  // [3] dp_input_prefix HOST: [batch] int64 (all zeros, no prefix)
  Tensor dp_input_prefix(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize)});
  memset(dp_input_prefix.GetPtr<void>(), 0, kBatchSize * sizeof(int64_t));

  // [4] dp_prefill_q_offset HOST: [batch+1] int64
  Tensor dp_prefill_q_offset(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize + 1)});
  {
    int64_t* p = dp_prefill_q_offset.GetPtr<int64_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }

  // [5] dp_prefill_q_offset_int32 DEVICE
  Tensor dp_prefill_q_offset_int32(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> d = {0, kSeqLen0, kTotalTokens};
    MemcpyAsync(dp_prefill_q_offset_int32.GetPtr<void>(), d.data(), d.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [6] kv_cache_offset (placeholder)
  Tensor kv_cache_offset(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  // [7] rotary_embedding_pos DEVICE: [total_tokens] int64
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokens)});
  {
    std::vector<int64_t> positions = {0, 1, 2, 0, 1, 2, 3, 4};
    MemcpyAsync(rotary_pos.GetPtr<void>(), positions.data(), positions.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [8] rotary_embedding_mask (placeholder)
  Tensor rotary_mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  // [9-16] 8 placeholder tensors (prefix cache, unused)
  Tensor placeholder(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  // [17] forward_shape HOST: CUDA 13D layout + Kunlun [13].
  // Test scenario: pure flash (no decode, no prefix), kBatchSize flash requests.
  //   [0] multi_token_request_num      = kBatchSize
  //   [1] multi_token_request_max_tokens = kSeqLen1 (max of kSeqLen0/kSeqLen1)
  //   [2] context_kv_cache_block_num   = 0 (test doesn't allocate real blocks)
  //   [3] single_token_request_num     = 0 (no decode)
  //   [4] single_token_request_max_tokens = 0
  //   [5] decode_kv_cache_block_num    = 0
  //   [6] dp_max_forwarding_tokens     = kSeqLen1
  //   [7] dp_multi_token_request_num   = kBatchSize (DP-group flash count = len(qlod)-1)
  //   [8] dp_multi_token_request_max_tokens = kSeqLen1
  //   [9] dp_single_token_request_num  = 0
  //   [10] dp_single_token_request_max_tokens = 0
  //   [11] dp_total_prefix_len         = 0 (no prefix in this test)
  //   [12] dp_decode_tokens            = 0
  //   [13] dp_multi_token_request_max_prefix_tokens = 0 (no prefix)
  //   [14] dp_multi_token_request_max_new_tokens    = kSeqLen1 (no prefix ⇒ max q_len == max total_len;
  //         consumed by FlashMlaAttentionLayer self-attn as max_seq_q/kv)
  Tensor forward_shape(
      MemoryLocation::LOCATION_HOST, TYPE_INT32,
      {static_cast<size_t>(kBatchSize), static_cast<size_t>(kSeqLen1), 0, 0, 0, 0, static_cast<size_t>(kSeqLen1),
       static_cast<size_t>(kBatchSize), static_cast<size_t>(kSeqLen1), 0, 0, 0, 0, 0,
       static_cast<size_t>(kSeqLen1)});

  // [18] layer_kv_cache: metadata containing [int64_t block_num, void* kv_cache_ptr]
  Tensor layer_kv_cache(MemoryLocation::LOCATION_HOST, TYPE_INT64, {4});
  {
    int64_t* meta = layer_kv_cache.GetPtr<int64_t>();
    meta[0] = kMaxBlockNum;
    void** ptr_slot = reinterpret_cast<void**>(&meta[1]);
    *ptr_slot = kv_cache.GetPtr<void>();
  }

  // [19] block_table DEVICE: [batch, max_blocks_per_seq] int32
  constexpr int kMaxBlocksPerSeq = 4;
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  {
    std::vector<int32_t> bt(kBatchSize * kMaxBlocksPerSeq, 0);
    bt[0] = 0;
    bt[1] = 1;  // seq0: blocks 0,1
    bt[kMaxBlocksPerSeq] = 2;
    bt[kMaxBlocksPerSeq + 1] = 3;  // seq1: blocks 2,3
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [20] q_nope_rope_tensor DEVICE: [total_tokens, num_heads, qk_nope+qk_rope] BF16
  constexpr int kQHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;
  Tensor q_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQHeadDim)});
  {
    std::vector<float> f(kTotalTokens * kNumHeads * kQHeadDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(q_tensor.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [21] kv_buffer DEVICE: [total_tokens, num_heads, qk_nope_head_dim + v_head_dim] BF16
  // This is the output of kv_b_proj_combined (a single matmul that produces K_nope and V combined)
  constexpr int kMlaKvHeadDim = kQkNopeHeadDim + kVHeadDim;  // 256
  Tensor kv_buffer(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads), static_cast<size_t>(kMlaKvHeadDim)});
  {
    size_t n = kTotalTokens * kNumHeads * kMlaKvHeadDim;
    std::vector<float> f(n);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(kv_buffer.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [22] k_rope_buffer (latent_cache): [total_tokens, 1, kv_lora_rank + qk_rope] BF16
  Tensor latent_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTotalTokens), 1, static_cast<size_t>(kLatentDim)});
  {
    std::vector<float> f(kTotalTokens * kLatentDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(latent_cache.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [23-25] weight placeholders (unused on Kunlun)
  Tensor w_placeholder(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1});

  // [26] k_buffer workspace
  size_t k_ws_size = kTotalTokens * kNumHeads * kQHeadDim;
  Tensor k_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {k_ws_size});

  // [27] v_buffer workspace (= reduce_buffer). Since the layer SWAPS the RoPE k/v targets — new_k
  // (H*qk_head_dim) lands in v_buffer, new_v (H*v_head_dim) lands in k_buffer — v_buffer must be
  // sized for new_k. This mirrors production, where reduce_buffer's per-token capacity is
  // head_num * max(qk_head_dim, v_head_dim) (forwarding_context.cpp), i.e. H*qk_head_dim here.
  size_t v_ws_size = kTotalTokens * kNumHeads * kQHeadDim;
  Tensor v_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {v_ws_size});

  // [28] qlod HOST: [batch+1] int32
  Tensor qlod(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = qlod.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }

  // [29] kvlod HOST: [batch+1] int32
  Tensor kvlod(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = kvlod.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }

  // [30] layers_slot_mapping DEVICE: [layer_num * slot_dim] int32
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotDim);
    for (int l = 0; l < kLayerNum; ++l)
      for (int t = 0; t < kSlotDim; ++t) slots[l * kSlotDim + t] = t;
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [31] atb_attention_attr HOST: [2] uint64
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotDim);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }

  // Output buffer (hidden_buffer_0). In the Kunlun no-prefix MLA path the combined kv_b_proj
  // output is read back from this buffer, so it must hold total_tokens * num_heads *
  // (qk_nope_head_dim + v_head_dim) elements — larger than the final attention output
  // (total_tokens * num_heads * v_head_dim). Pre-fill it with the combined-kv activations since
  // this test skips the kv_b_proj module that would normally write here.
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads * kMlaKvHeadDim)});
  {
    std::vector<float> f(static_cast<size_t>(kTotalTokens) * kNumHeads * kMlaKvHeadDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(output.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  StreamSynchronize(context_->device->GetMemoryManageStream());

  // Setup layer
  TestableFlashMlaAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_BF16, kTotalTokens);
  layer.SetCosSinCache(cos_sin_tensor.GetPtr<void>());

  // The refactored FlashMlaAttentionLayer takes a typed FlashMlaAttentionInputs struct.
  // Only the fields the Kunlun no-prefix path dereferences are populated; all other pointers
  // remain nullptr (value-initialized), which is safe because dp_total_prefix_len == 0 here.
  FlashMlaAttentionInputs mla_inputs{};
  mla_inputs.dp_input_offset = &dp_input_offset;
  mla_inputs.dp_input_offset_int32 = &dp_input_offset_int32;
  mla_inputs.kv_list = &kv_list;
  mla_inputs.dp_input_prefix = &dp_input_prefix;
  mla_inputs.dp_prefill_q_offset = &dp_prefill_q_offset;
  mla_inputs.dp_prefill_q_offset_int32 = &dp_prefill_q_offset_int32;
  mla_inputs.kv_cache_offset = &kv_cache_offset;
  mla_inputs.rotary_embedding_pos = &rotary_pos;
  mla_inputs.rotary_embedding_mask = &rotary_mask;
  mla_inputs.forward_shape = &forward_shape;
  mla_inputs.layer_kv_cache = &layer_kv_cache;
  mla_inputs.block_table = &block_table;
  mla_inputs.q_nope_rope = &q_tensor;
  mla_inputs.kv_buffer = &kv_buffer;
  mla_inputs.k_rope_buffer = &latent_cache;
  mla_inputs.k_buffer = &k_buffer;
  mla_inputs.v_buffer = &v_buffer;
  mla_inputs.qlod_host_tensor = &qlod;
  mla_inputs.kvlod_host_tensor = &kvlod;
  mla_inputs.layers_slot_mapping = &slot_mapping;
  mla_inputs.atb_attention_attr = &atb_attr;

  Status status = layer.Forward(mla_inputs, &output);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "FlashMlaAttentionLayer::Forward() failed: " << status.ToString();

  // Verify shape
  EXPECT_EQ(output.shape[0], static_cast<size_t>(kTotalTokens));

  // Verify outputs: with random data at large scale, some NaN/Inf may occur due to softmax overflow.
  // Primary assertion is that Forward() succeeded (kernel executed without error).
  std::vector<uint16_t> h_out(kTotalTokens * kOutDim);
  Memcpy(h_out.data(), output.GetPtr<void>(), h_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < h_out.size(); ++i) {
    float v = HalfToFp32<bfloat16>(h_out[i]);
    if (std::isfinite(v)) ++finite_count;
    if (std::isfinite(v) && std::fabs(v) > 1e-7f) ++nonzero_count;
  }
  // At least batch0's tokens (kSeqLen0 * kOutDim elements) should be finite
  int batch0_finite = 0;
  for (int i = 0; i < kSeqLen0 * kOutDim; ++i) {
    float v = HalfToFp32<bfloat16>(h_out[i]);
    if (std::isfinite(v)) ++batch0_finite;
  }
  EXPECT_EQ(batch0_finite, kSeqLen0 * kOutDim) << "Batch0 outputs contain NaN/Inf";

  // ── CPU naive causal attention reference for batch0 ──
  // After Forward, the layer SWAPS the RoPE k/v targets: new_k=[tokens, heads, qk_head_dim] lands in
  // v_buffer (reduce_buffer) and new_v=[tokens, heads, v_head_dim] lands in k_buffer (hidden_buffer_1).
  // q_tensor has been modified in-place (RoPE applied to rope portion). Read them back from the
  // swapped buffers and compute naive attention for batch0 (seq_len=3).
  const int kQkHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;  // 192
  std::vector<uint16_t> h_q_after(kTotalTokens * kNumHeads * kQkHeadDim);
  std::vector<uint16_t> h_k(kTotalTokens * kNumHeads * kQkHeadDim);
  std::vector<uint16_t> h_v(kTotalTokens * kNumHeads * kVHeadDim);
  Memcpy(h_q_after.data(), q_tensor.GetPtr<void>(), h_q_after.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_k.data(), v_buffer.GetPtr<void>(), h_k.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_v.data(), k_buffer.GetPtr<void>(), h_v.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // Naive causal attention for batch0 (tokens 0..kSeqLen0-1), first head only (spot-check)
  float prefill_alpha = (1.0f / std::sqrt(static_cast<float>(kQkHeadDim))) *
                        std::sqrt(static_cast<float>(kQkHeadDim));  // attn_scale * sqrt(head_dim) = 1.0
  // Actually: attn_scale_ = 1/sqrt(qk_nope+qk_rope), prefill_alpha = attn_scale_ * sqrt(qk_head_dim) = 1.0
  // xfa internally divides by sqrt(qk_head_dim), net effect = attn_scale_
  float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kQkHeadDim));

  // Check head 0, token kSeqLen0-1 (last token of batch0, attends to all 3 kv tokens)
  int check_token = kSeqLen0 - 1;  // token index 2
  int head = 0;
  // Q[check_token, head, :] dot K[t, head, :] for t=0..check_token
  std::vector<float> scores(kSeqLen0);
  for (int t = 0; t <= check_token; ++t) {
    float dot = 0.0f;
    for (int d = 0; d < kQkHeadDim; ++d) {
      float q_val = HalfToFp32<bfloat16>(h_q_after[(check_token * kNumHeads + head) * kQkHeadDim + d]);
      float k_val = HalfToFp32<bfloat16>(h_k[(t * kNumHeads + head) * kQkHeadDim + d]);
      dot += q_val * k_val;
    }
    scores[t] = dot * softmax_scale;
  }
  // Softmax
  float max_score = *std::max_element(scores.begin(), scores.begin() + kSeqLen0);
  float sum_exp = 0.0f;
  for (int t = 0; t < kSeqLen0; ++t) {
    scores[t] = std::exp(scores[t] - max_score);
    sum_exp += scores[t];
  }
  for (int t = 0; t < kSeqLen0; ++t) scores[t] /= sum_exp;

  // Weighted sum of V
  std::vector<float> ref_out(kVHeadDim, 0.0f);
  for (int t = 0; t < kSeqLen0; ++t) {
    for (int d = 0; d < kVHeadDim; ++d) {
      float v_val = HalfToFp32<bfloat16>(h_v[(t * kNumHeads + head) * kVHeadDim + d]);
      ref_out[d] += scores[t] * v_val;
    }
  }

  // Compare with GPU output for this token/head
  // GPU output layout: [total_tokens, num_heads * v_head_dim]
  std::vector<float> gpu_out(kVHeadDim);
  for (int d = 0; d < kVHeadDim; ++d) {
    gpu_out[d] = HalfToFp32<bfloat16>(h_out[check_token * kOutDim + head * kVHeadDim + d]);
  }

  float rel = CpuRelError(ref_out, gpu_out);
  printf("FlashMlaAttention BF16 CPU-ref: token=%d head=%d rel_err=%.4f (ref[0]=%.6f gpu[0]=%.6f)\n", check_token, head,
         rel, ref_out[0], gpu_out[0]);
  EXPECT_LT(rel, 0.05f) << "Flash attention output diverges from naive CPU attention";

  printf("FlashMlaAttention BF16: batch=%d tokens=%d out_dim=%d finite=%d/%zu — PASS\n", kBatchSize, kTotalTokens,
         kOutDim, finite_count, h_out.size());
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 6b: FlashMlaAttentionLayer fast-bf16 (xbfloat16) — no-prefix self-attention
// ═══════════════════════════════════════════════════════════════════════════════
// Exercises enable_fast_xbfp16_attn_ on the no-prefix flash path. The fast path casts the roped
// q/new_k/new_v (bf16) → xbf16 in place (clobbering k_buffer/v_buffer/reduce workspace), runs
// XpuFlashMlaAttention<xbfloat16_t> into the layer workspace, then casts the xbf16 result back to
// bf16 into the output tensor (output stays TYPE_BF16, unlike the paged path).
//
// A CPU-naive reference on the FAST output is impossible: the xbf16 cast chain overwrites the very
// k_buffer/v_buffer we would read back as K/V. So this test runs TWICE on the same inputs:
//   (1) non-fast bf16 forward — validated against CPU-naive causal attention (confirms the reference
//       is correct), and its output is captured as the golden bf16 result;
//   (2) fast xbf16 forward — after restoring the three in-place-mutated device inputs (q, combined-kv
//       in the output buffer, latent_cache) from retained host copies. The fast output is then
//       cross-checked against the non-fast golden output (xbf16 ≈ bf16, within a loose tolerance).
TEST_F(KunlunW4A8LayerTest, FlashMlaAttentionFastBf16) {
  constexpr int kBatchSize = 2;
  constexpr int kSeqLen0 = 3, kSeqLen1 = 5;
  constexpr int kTotalTokens = kSeqLen0 + kSeqLen1;
  constexpr int kSlotDim = kTotalTokens;
  constexpr int kLatentDim = kKvLoraRank + kQkRopeHeadDim;  // 576
  constexpr int kOutDim = kNumHeads * kVHeadDim;            // 128 * 128
  constexpr int kQHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;
  constexpr int kMlaKvHeadDim = kQkNopeHeadDim + kVHeadDim;

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

  // cos_sin_cache: [max_pos, rope_dim] float, layout [cos_half | sin_half]
  const int rope_dim = kQkRopeHeadDim;
  std::vector<float> h_cos_sin(kMaxPositionEmbeddings * rope_dim);
  for (int pos = 0; pos < kMaxPositionEmbeddings; ++pos) {
    for (int d = 0; d < rope_dim / 2; ++d) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * d / static_cast<float>(rope_dim));
      h_cos_sin[pos * rope_dim + d] = std::cos(pos * freq);
      h_cos_sin[pos * rope_dim + rope_dim / 2 + d] = std::sin(pos * freq);
    }
  }
  Tensor cos_sin_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                        {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(rope_dim)});
  MemcpyAsync(cos_sin_tensor.GetPtr<void>(), h_cos_sin.data(), h_cos_sin.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  Tensor kv_cache(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kLatentDim)});

  // [0] dp_input_offset HOST
  Tensor dp_input_offset(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize + 1)});
  {
    int64_t* p = dp_input_offset.GetPtr<int64_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }
  // [1] dp_input_offset_int32 DEVICE
  Tensor dp_input_offset_int32(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> d = {0, kSeqLen0, kTotalTokens};
    MemcpyAsync(dp_input_offset_int32.GetPtr<void>(), d.data(), d.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  // [2] kv_list placeholder
  Tensor kv_list(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  // [3] dp_input_prefix HOST (no prefix)
  Tensor dp_input_prefix(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize)});
  memset(dp_input_prefix.GetPtr<void>(), 0, kBatchSize * sizeof(int64_t));
  // [4] dp_prefill_q_offset HOST
  Tensor dp_prefill_q_offset(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize + 1)});
  {
    int64_t* p = dp_prefill_q_offset.GetPtr<int64_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }
  // [5] dp_prefill_q_offset_int32 DEVICE
  Tensor dp_prefill_q_offset_int32(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    std::vector<int32_t> d = {0, kSeqLen0, kTotalTokens};
    MemcpyAsync(dp_prefill_q_offset_int32.GetPtr<void>(), d.data(), d.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  // [6] kv_cache_offset placeholder
  Tensor kv_cache_offset(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  // [7] rotary_embedding_pos DEVICE
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokens)});
  {
    std::vector<int64_t> positions = {0, 1, 2, 0, 1, 2, 3, 4};
    MemcpyAsync(rotary_pos.GetPtr<void>(), positions.data(), positions.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  // [8] rotary_embedding_mask placeholder
  Tensor rotary_mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  // forward_shape HOST (pure flash, no decode, no prefix)
  Tensor forward_shape(
      MemoryLocation::LOCATION_HOST, TYPE_INT32,
      {static_cast<size_t>(kBatchSize), static_cast<size_t>(kSeqLen1), 0, 0, 0, 0, static_cast<size_t>(kSeqLen1),
       static_cast<size_t>(kBatchSize), static_cast<size_t>(kSeqLen1), 0, 0, 0, 0, 0});

  // layer_kv_cache metadata
  Tensor layer_kv_cache(MemoryLocation::LOCATION_HOST, TYPE_INT64, {4});
  {
    int64_t* meta = layer_kv_cache.GetPtr<int64_t>();
    meta[0] = kMaxBlockNum;
    void** ptr_slot = reinterpret_cast<void**>(&meta[1]);
    *ptr_slot = kv_cache.GetPtr<void>();
  }

  // block_table DEVICE
  constexpr int kMaxBlocksPerSeq = 4;
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  {
    std::vector<int32_t> bt(kBatchSize * kMaxBlocksPerSeq, 0);
    bt[0] = 0;
    bt[1] = 1;
    bt[kMaxBlocksPerSeq] = 2;
    bt[kMaxBlocksPerSeq + 1] = 3;
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // q_nope_rope DEVICE bf16 — retain host bf16 copy for restore between the two runs.
  Tensor q_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQHeadDim)});
  std::vector<uint16_t> h_q_bf;
  {
    std::vector<float> f(kTotalTokens * kNumHeads * kQHeadDim);
    for (auto& v : f) v = dist(rng);
    h_q_bf = ToBf16(f);
    MemcpyAsync(q_tensor.GetPtr<void>(), h_q_bf.data(), h_q_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // kv_buffer DEVICE bf16 (input slot; the layer actually reads combined-kv from the output buffer)
  Tensor kv_buffer(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads), static_cast<size_t>(kMlaKvHeadDim)});
  {
    size_t n = kTotalTokens * kNumHeads * kMlaKvHeadDim;
    std::vector<float> f(n);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(kv_buffer.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // latent_cache (k_rope_buffer) DEVICE bf16 — retain host bf16 copy for restore.
  Tensor latent_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTotalTokens), 1, static_cast<size_t>(kLatentDim)});
  std::vector<uint16_t> h_lat_bf;
  {
    std::vector<float> f(kTotalTokens * kLatentDim);
    for (auto& v : f) v = dist(rng);
    h_lat_bf = ToBf16(f);
    MemcpyAsync(latent_cache.GetPtr<void>(), h_lat_bf.data(), h_lat_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // workspace buffers
  size_t k_ws_size = kTotalTokens * kNumHeads * kQHeadDim;
  Tensor k_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {k_ws_size});
  // reduce_buffer holds new_v (width v_head_dim) on the non-fast path, but on the fast path the xbf16
  // cast chain rotates k_xbf16 (width qk_head_dim > v_head_dim) into this slot — so size it for the
  // wider qk_head_dim layout (mirrors the module's shared reduce_buffer) to avoid an OOB write.
  size_t v_ws_size = kTotalTokens * kNumHeads * kQHeadDim;
  Tensor v_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {v_ws_size});

  // qlod / kvlod HOST
  Tensor qlod(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = qlod.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }
  Tensor kvlod(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = kvlod.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kSeqLen0;
    p[2] = kTotalTokens;
  }

  // layers_slot_mapping DEVICE
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotDim);
    for (int l = 0; l < kLayerNum; ++l)
      for (int t = 0; t < kSlotDim; ++t) slots[l * kSlotDim + t] = t;
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // atb_attention_attr HOST
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotDim);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }

  // Output buffer (hidden_buffer_0): pre-filled with the combined kv_b_proj activations (the layer
  // reads these back as the Step-1 kv input). Retain the host bf16 copy for restore.
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads * kMlaKvHeadDim)});
  std::vector<uint16_t> h_out_kv_bf;
  {
    std::vector<float> f(static_cast<size_t>(kTotalTokens) * kNumHeads * kMlaKvHeadDim);
    for (auto& v : f) v = dist(rng);
    h_out_kv_bf = ToBf16(f);
    MemcpyAsync(output.GetPtr<void>(), h_out_kv_bf.data(), h_out_kv_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashMlaAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_BF16, kTotalTokens);
  layer.SetCosSinCache(cos_sin_tensor.GetPtr<void>());

  FlashMlaAttentionInputs mla_inputs{};
  mla_inputs.dp_input_offset = &dp_input_offset;
  mla_inputs.dp_input_offset_int32 = &dp_input_offset_int32;
  mla_inputs.kv_list = &kv_list;
  mla_inputs.dp_input_prefix = &dp_input_prefix;
  mla_inputs.dp_prefill_q_offset = &dp_prefill_q_offset;
  mla_inputs.dp_prefill_q_offset_int32 = &dp_prefill_q_offset_int32;
  mla_inputs.kv_cache_offset = &kv_cache_offset;
  mla_inputs.rotary_embedding_pos = &rotary_pos;
  mla_inputs.rotary_embedding_mask = &rotary_mask;
  mla_inputs.forward_shape = &forward_shape;
  mla_inputs.layer_kv_cache = &layer_kv_cache;
  mla_inputs.block_table = &block_table;
  mla_inputs.q_nope_rope = &q_tensor;
  mla_inputs.kv_buffer = &kv_buffer;
  mla_inputs.k_rope_buffer = &latent_cache;
  mla_inputs.k_buffer = &k_buffer;
  mla_inputs.v_buffer = &v_buffer;
  mla_inputs.qlod_host_tensor = &qlod;
  mla_inputs.kvlod_host_tensor = &kvlod;
  mla_inputs.layers_slot_mapping = &slot_mapping;
  mla_inputs.atb_attention_attr = &atb_attr;

  // ── Run 1: non-fast bf16 (golden) ──────────────────────────────────────────
  Status status = layer.Forward(mla_inputs, &output);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "FlashMlaAttentionLayer::Forward() (non-fast) failed: " << status.ToString();
  EXPECT_EQ(output.dtype, TYPE_BF16) << "Non-fast flash output must stay bf16";

  std::vector<uint16_t> h_out_ref(kTotalTokens * kOutDim);
  Memcpy(h_out_ref.data(), output.GetPtr<void>(), h_out_ref.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // Confirm the golden output via CPU-naive causal attention (batch0, head 0, last token).
  // The layer SWAPS the RoPE k/v targets: new_k lands in v_buffer (reduce_buffer), new_v in k_buffer
  // (hidden_buffer_1) — read them back from the swapped buffers.
  const int kQkHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;
  std::vector<uint16_t> h_q_after(kTotalTokens * kNumHeads * kQkHeadDim);
  std::vector<uint16_t> h_k(kTotalTokens * kNumHeads * kQkHeadDim);
  std::vector<uint16_t> h_v(kTotalTokens * kNumHeads * kVHeadDim);
  Memcpy(h_q_after.data(), q_tensor.GetPtr<void>(), h_q_after.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_k.data(), v_buffer.GetPtr<void>(), h_k.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_v.data(), k_buffer.GetPtr<void>(), h_v.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kQkHeadDim));
  int check_token = kSeqLen0 - 1;
  int head = 0;
  std::vector<float> scores(kSeqLen0);
  for (int t = 0; t <= check_token; ++t) {
    float dot = 0.0f;
    for (int d = 0; d < kQkHeadDim; ++d) {
      float q_val = HalfToFp32<bfloat16>(h_q_after[(check_token * kNumHeads + head) * kQkHeadDim + d]);
      float k_val = HalfToFp32<bfloat16>(h_k[(t * kNumHeads + head) * kQkHeadDim + d]);
      dot += q_val * k_val;
    }
    scores[t] = dot * softmax_scale;
  }
  float max_score = *std::max_element(scores.begin(), scores.begin() + kSeqLen0);
  float sum_exp = 0.0f;
  for (int t = 0; t < kSeqLen0; ++t) {
    scores[t] = std::exp(scores[t] - max_score);
    sum_exp += scores[t];
  }
  for (int t = 0; t < kSeqLen0; ++t) scores[t] /= sum_exp;
  std::vector<float> ref_out(kVHeadDim, 0.0f);
  for (int t = 0; t < kSeqLen0; ++t)
    for (int d = 0; d < kVHeadDim; ++d)
      ref_out[d] += scores[t] * HalfToFp32<bfloat16>(h_v[(t * kNumHeads + head) * kVHeadDim + d]);
  std::vector<float> gpu_out(kVHeadDim);
  for (int d = 0; d < kVHeadDim; ++d)
    gpu_out[d] = HalfToFp32<bfloat16>(h_out_ref[check_token * kOutDim + head * kVHeadDim + d]);
  float ref_rel = CpuRelError(ref_out, gpu_out);
  printf("FlashMlaAttention fast-bf16 golden CPU-ref: rel_err=%.4f\n", ref_rel);
  EXPECT_LT(ref_rel, 0.05f) << "Non-fast golden output diverges from naive CPU attention";

  // ── Restore the three in-place-mutated device inputs, then run the fast path ────────────────────
  MemcpyAsync(q_tensor.GetPtr<void>(), h_q_bf.data(), h_q_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(latent_cache.GetPtr<void>(), h_lat_bf.data(), h_lat_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(output.GetPtr<void>(), h_out_kv_bf.data(), h_out_kv_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());
  // Forward mutates output.shape/dtype; reset the metadata the layer expects for its kv input read.
  output.shape = {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads * kMlaKvHeadDim)};
  output.dtype = TYPE_BF16;

  // ── Run 2: fast xbf16 ───────────────────────────────────────────────────────
  layer.SetFastBf16(true);
  Status fast_status = layer.Forward(mla_inputs, &output);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(fast_status.OK()) << "FlashMlaAttentionLayer::Forward() (fast) failed: " << fast_status.ToString();
  // Fast no-prefix flash casts the xbf16 result back to bf16 into the output — output stays bf16.
  EXPECT_EQ(output.dtype, TYPE_BF16) << "Fast flash output should be cast back to bf16";
  EXPECT_EQ(output.shape[0], static_cast<size_t>(kTotalTokens));

  std::vector<uint16_t> h_out_fast(kTotalTokens * kOutDim);
  Memcpy(h_out_fast.data(), output.GetPtr<void>(), h_out_fast.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // Cross-check the fast (xbf16) output against the non-fast (bf16) golden output over batch0. xbf16
  // is a reduced-precision fast path, so the tolerance is loose — this is a functional (not bitwise)
  // equivalence check.
  int fast_finite = 0;
  std::vector<float> ref_b0, fast_b0;
  ref_b0.reserve(kSeqLen0 * kOutDim);
  fast_b0.reserve(kSeqLen0 * kOutDim);
  for (int i = 0; i < kSeqLen0 * kOutDim; ++i) {
    float rv = HalfToFp32<bfloat16>(h_out_ref[i]);
    float fv = HalfToFp32<bfloat16>(h_out_fast[i]);
    if (std::isfinite(fv)) ++fast_finite;
    ref_b0.push_back(rv);
    fast_b0.push_back(fv);
  }
  EXPECT_EQ(fast_finite, kSeqLen0 * kOutDim) << "Fast batch0 outputs contain NaN/Inf";
  float cross_rel = CpuRelError(ref_b0, fast_b0);
  printf("FlashMlaAttention fast-bf16 xbf16-vs-bf16: batch0 rel_err=%.4f (ref[0]=%.6f fast[0]=%.6f)\n", cross_rel,
         ref_b0[0], fast_b0[0]);
  EXPECT_LT(cross_rel, 0.2f) << "Fast xbf16 flash output diverges too far from the bf16 golden output";

  printf("FlashMlaAttention fast-bf16 (xbf16): batch=%d tokens=%d out_dim=%d — PASS\n", kBatchSize, kTotalTokens,
         kOutDim);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Prefix-cache host helpers (kv_b_proj reference for reconstructing prefix K/V)
// ═══════════════════════════════════════════════════════════════════════════════
// The prefix path reconstructs each prefix token's K/V from the cached compressed latent via
// kv_b_proj: combined_kv[t, n] = Σ_k kv_c[t,k] * W[n,k]  (W is [N, K], the XpuFcFusion w_trans=true
// convention). To make the golden (no-prefix) run's self-attention K/V agree with the prefix run's
// reconstructed K/V, the golden's combined-KV activation is built on the host with the SAME weight.
static std::vector<float> CpuKvBProjBf16(const std::vector<float>& kvc, const std::vector<float>& w, int T, int N,
                                         int K) {
  std::vector<float> out(static_cast<size_t>(T) * N, 0.0f);
  for (int t = 0; t < T; ++t) {
    for (int n = 0; n < N; ++n) {
      const float* a = &kvc[static_cast<size_t>(t) * K];
      const float* wr = &w[static_cast<size_t>(n) * K];
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s += a[k] * wr[k];
      out[static_cast<size_t>(t) * N + n] = s;
    }
  }
  return out;
}
// int8 kv_b_proj convention (matches XpuInt8ScaledMM / Int8MatMulBf16):
//   combined_kv[t, n] = (Σ_k kv_c[t,k] * W_int8[n,k]) * scale[n] / 127
static std::vector<float> CpuKvBProjInt8(const std::vector<float>& kvc, const std::vector<int8_t>& w,
                                         const std::vector<float>& scales, int T, int N, int K) {
  std::vector<float> out(static_cast<size_t>(T) * N, 0.0f);
  for (int t = 0; t < T; ++t) {
    for (int n = 0; n < N; ++n) {
      const float* a = &kvc[static_cast<size_t>(t) * K];
      const int8_t* wr = &w[static_cast<size_t>(n) * K];
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s += a[k] * static_cast<float>(wr[k]);
      out[static_cast<size_t>(t) * N + n] = s * scales[n] / 127.0f;
    }
  }
  return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 6c: FlashMlaAttentionLayer BF16 — Prefix cache path (non-fast)
// ═══════════════════════════════════════════════════════════════════════════════
// Validates FlashMlaAttentionLayer's prefix-cache branch (forward_shape[11] > 0) WITHOUT a bespoke CPU
// reference, by reusing the (already CPU-validated) no-prefix path as the golden.
//
// Key equivalence: for a request [prefix ++ new], the prefix path computes, for each NEW token,
//   • self-attention over the causal new keys (o_new + lse_new, run once over the full batch), and
//   • cross-attention over ALL prefix keys (o_prefix + lse_prefix, per chunk),
// then merges the two via their LSEs. That merge is exactly a single joint softmax over
// [all prefix keys ++ causal new keys] — i.e. full causal attention over the concatenated sequence,
// restricted to the new-token rows. So running the SAME request as pure prefill (no prefix) must
// produce, on the new-token rows, the same output the prefix run produces.
//
// The two paths draw the prefix region's K/V from different sources (the no-prefix golden from the
// combined-KV activation buffer; the prefix run from kv_b_proj(cached latent)). They are made to agree
// by construction: the golden's combined-KV activation is built on the host as W·kv_c using the SAME
// weight the layer uses for kv_b_proj, and the prefix run gathers the very latent the golden wrote to
// the paged cache. Every Phase-B (prefix) input array is a row-gather of the Phase-A (golden) arrays by
// a single `map`, and that same `map` picks the golden row each prefix output row must match.
//
// Geometry: batch=2, full lengths L=[6,8], prefix P=[2,3], new N=[4,5]; each request fits one 16-token
// block (req0→block 0, req1→block 2).
TEST_F(KunlunW4A8LayerTest, FlashMlaAttentionPrefixBf16) {
  constexpr int kBatchSize = 2;
  const int L[kBatchSize] = {6, 8};           // full request lengths (Phase A / golden)
  const int P[kBatchSize] = {2, 3};           // prefix lengths (cached)
  const int block_base[kBatchSize] = {0, 2};  // first block id per request
  const int N0 = L[0] - P[0], N1 = L[1] - P[1];
  const int La = L[0] + L[1];  // 14 golden tokens
  const int Nb = N0 + N1;      // 9 new tokens
  const int Pb = P[0] + P[1];  // 5 prefix tokens

  constexpr int kQkHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;  // 192
  constexpr int kMlaKvHeadDim = kQkNopeHeadDim + kVHeadDim;    // 256
  constexpr int kLatentDim = kKvLoraRank + kQkRopeHeadDim;     // 576
  constexpr int kOutDim = kNumHeads * kVHeadDim;               // combined attn output width
  constexpr int kKvInDim = kNumHeads * kMlaKvHeadDim;          // combined-KV (Step-1 kv) width
  constexpr int kN = kNumHeads * kMlaKvHeadDim;                // kv_b_proj N dim (== kKvInDim)
  constexpr int kK = kKvLoraRank;                              // kv_b_proj K dim
  constexpr int kR = kQkRopeHeadDim;                           // rope width
  constexpr int kMaxBlocksPerSeq = 4;

  std::mt19937 rng(2027);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);
  std::uniform_real_distribution<float> wdist(-0.05f, 0.05f);

  // ── Per-request → packed-token bookkeeping (Phase A golden order: req0 tokens, then req1 tokens) ──
  int A_start[kBatchSize];
  {
    int acc = 0;
    for (int r = 0; r < kBatchSize; ++r) {
      A_start[r] = acc;
      acc += L[r];
    }
  }
  std::vector<int64_t> posA;   // rope position per golden token
  std::vector<int32_t> slotA;  // paged-cache slot per golden token
  for (int r = 0; r < kBatchSize; ++r) {
    for (int t = 0; t < L[r]; ++t) {
      posA.push_back(t);
      slotA.push_back(block_base[r] * kBlockTokenNum + t);
    }
  }
  // `map`: new-token (Phase B) packed index → golden (Phase A) packed index. Also the golden row each
  // prefix output row must match. Phase B new token (r, j) corresponds to golden token (r, P[r]+j).
  std::vector<int> map;
  for (int r = 0; r < kBatchSize; ++r)
    for (int j = 0; j < (L[r] - P[r]); ++j) map.push_back(A_start[r] + P[r] + j);
  auto gather_rows_bf = [&](const std::vector<uint16_t>& src, int rowlen) {
    std::vector<uint16_t> out(static_cast<size_t>(map.size()) * rowlen);
    for (size_t i = 0; i < map.size(); ++i)
      std::copy_n(&src[static_cast<size_t>(map[i]) * rowlen], rowlen, &out[i * rowlen]);
    return out;
  };

  // ── cos_sin_cache ──────────────────────────────────────────────────────────
  const int rope_dim = kQkRopeHeadDim;
  std::vector<float> h_cos_sin(kMaxPositionEmbeddings * rope_dim);
  for (int pos = 0; pos < kMaxPositionEmbeddings; ++pos) {
    for (int d = 0; d < rope_dim / 2; ++d) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * d / static_cast<float>(rope_dim));
      h_cos_sin[pos * rope_dim + d] = std::cos(pos * freq);
      h_cos_sin[pos * rope_dim + rope_dim / 2 + d] = std::sin(pos * freq);
    }
  }
  Tensor cos_sin_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                        {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(rope_dim)});
  MemcpyAsync(cos_sin_tensor.GetPtr<void>(), h_cos_sin.data(), h_cos_sin.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  // ── Shared paged KV cache (Phase A writes the roped latent; Phase B gathers its prefix region) ──
  Tensor kv_cache(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kLatentDim)});

  // ── kv_b_proj weight W [N, K] bf16 (no scales → the layer takes the XpuFcFusion path) ──
  std::vector<float> w_fp(static_cast<size_t>(kN) * kK);
  for (auto& v : w_fp) v = wdist(rng);
  auto w_bf = ToBf16(w_fp);
  auto w_host = FromBf16(w_bf);  // exact bf16 values, so the host reference matches the device inputs
  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kN), static_cast<size_t>(kK)});
  MemcpyAsync(weight.GetPtr<void>(), w_bf.data(), w_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  // ── Compressed latent (kv_c || k_pe) and q for all golden tokens ──
  std::vector<float> kvc_fp(static_cast<size_t>(La) * kK);
  for (auto& v : kvc_fp) v = dist(rng);
  auto kvc_bf = ToBf16(kvc_fp);
  auto kvc_host = FromBf16(kvc_bf);
  std::vector<float> kpe_fp(static_cast<size_t>(La) * kR);
  for (auto& v : kpe_fp) v = dist(rng);
  auto kpe_bf = ToBf16(kpe_fp);
  std::vector<float> qA_fp(static_cast<size_t>(La) * kNumHeads * kQkHeadDim);
  for (auto& v : qA_fp) v = dist(rng);
  auto qA_bf = ToBf16(qA_fp);

  // combined-KV activation = kv_b_proj(kv_c) with W — golden reads this as the Step-1 kv input, and the
  // prefix run reconstructs the identical values from the cached kv_c on device.
  auto comb_full = CpuKvBProjBf16(kvc_host, w_host, La, kN, kK);
  auto comb_bf = ToBf16(comb_full);

  // Latent [La, 576] = kv_c || k_pe, interleaved per token.
  std::vector<uint16_t> latentA_bf(static_cast<size_t>(La) * kLatentDim);
  for (int t = 0; t < La; ++t) {
    std::copy_n(&kvc_bf[static_cast<size_t>(t) * kK], kK, &latentA_bf[static_cast<size_t>(t) * kLatentDim]);
    std::copy_n(&kpe_bf[static_cast<size_t>(t) * kR], kR, &latentA_bf[static_cast<size_t>(t) * kLatentDim + kK]);
  }

  // ── Shared scratch / metadata ──
  // The layer SWAPS the RoPE k/v targets: new_k (H*qk_head_dim) lands in v_buffer (reduce_buffer),
  // new_v (H*v_head_dim) in k_buffer (hidden_buffer_1) — v_buffer must be sized for new_k (mirrors
  // production reduce capacity H*max(qk_head_dim, v_head_dim)). In the prefix phase k_buffer also
  // holds o_new in its back half (v front + o_new back = 2*total_q*H*v_head), mirroring production
  // hb1's per-token capacity H*(qk_nope+v_head) at max_step=La.
  size_t k_ws = static_cast<size_t>(La) * kNumHeads * kMlaKvHeadDim;
  size_t v_ws = static_cast<size_t>(La) * kNumHeads * kQkHeadDim;
  Tensor k_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {k_ws});
  Tensor v_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {v_ws});
  Tensor kv_list(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor kv_cache_offset(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor rotary_mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor dp_input_prefix(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize)});
  memset(dp_input_prefix.GetPtr<void>(), 0, kBatchSize * sizeof(int64_t));

  Tensor layer_kv_cache(MemoryLocation::LOCATION_HOST, TYPE_INT64, {4});
  {
    int64_t* meta = layer_kv_cache.GetPtr<int64_t>();
    meta[0] = kMaxBlockNum;
    *reinterpret_cast<void**>(&meta[1]) = kv_cache.GetPtr<void>();
  }
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  {
    std::vector<int32_t> bt(kBatchSize * kMaxBlocksPerSeq, 0);
    for (int r = 0; r < kBatchSize; ++r)
      bt[r * kMaxBlocksPerSeq + 0] = block_base[r], bt[r * kMaxBlocksPerSeq + 1] = block_base[r] + 1;
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(La);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }

  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashMlaAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_BF16, La);
  layer.SetCosSinCache(cos_sin_tensor.GetPtr<void>());

  // ════════════ Phase A: no-prefix golden over full-length requests ════════════
  Tensor q_A(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
             {static_cast<size_t>(La), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQkHeadDim)});
  MemcpyAsync(q_A.GetPtr<void>(), qA_bf.data(), qA_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor latent_A(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(La), 1, static_cast<size_t>(kLatentDim)});
  MemcpyAsync(latent_A.GetPtr<void>(), latentA_bf.data(), latentA_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor out_A(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(La), static_cast<size_t>(kKvInDim)});
  MemcpyAsync(out_A.GetPtr<void>(), comb_bf.data(), comb_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor posA_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(La)});
  MemcpyAsync(posA_dev.GetPtr<void>(), posA.data(), posA.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor slot_A(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * La)});
  {
    std::vector<int32_t> s(kLayerNum * La);
    for (int l = 0; l < kLayerNum; ++l) std::copy(slotA.begin(), slotA.end(), s.begin() + l * La);
    MemcpyAsync(slot_A.GetPtr<void>(), s.data(), s.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  auto make_lod_host = [&](std::initializer_list<int32_t> vals) {
    Tensor t(MemoryLocation::LOCATION_HOST, TYPE_INT32, {vals.size()});
    int32_t* p = t.GetPtr<int32_t>();
    int i = 0;
    for (int32_t v : vals) p[i++] = v;
    return t;
  };
  auto make_lod_dev = [&](std::vector<int32_t> vals) {
    Tensor t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {vals.size()});
    MemcpyAsync(t.GetPtr<void>(), vals.data(), vals.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    return t;
  };
  Tensor qlod_A = make_lod_host({0, L[0], La});
  Tensor kvlod_A = make_lod_host({0, L[0], La});
  Tensor qlod_A_dev = make_lod_dev({0, L[0], La});
  Tensor kvlod_A_dev = make_lod_dev({0, L[0], La});
  Tensor fshape_A(MemoryLocation::LOCATION_HOST, TYPE_INT32,
                  {static_cast<size_t>(kBatchSize), static_cast<size_t>(L[1]), 0, 0, 0, 0, static_cast<size_t>(L[1]),
                   static_cast<size_t>(kBatchSize), static_cast<size_t>(L[1]), 0, 0, 0, 0, 0});
  StreamSynchronize(context_->device->GetMemoryManageStream());

  FlashMlaAttentionInputs in_a{};
  in_a.dp_input_offset = &dp_input_prefix;  // unused host int64 slot
  in_a.dp_input_offset_int32 = &kvlod_A_dev;
  in_a.kv_list = &kv_list;
  in_a.dp_input_prefix = &dp_input_prefix;
  in_a.dp_prefill_q_offset = &dp_input_prefix;
  in_a.dp_prefill_q_offset_int32 = &qlod_A_dev;
  in_a.kv_cache_offset = &kv_cache_offset;
  in_a.rotary_embedding_pos = &posA_dev;
  in_a.rotary_embedding_mask = &rotary_mask;
  in_a.forward_shape = &fshape_A;
  in_a.layer_kv_cache = &layer_kv_cache;
  in_a.block_table = &block_table;
  in_a.q_nope_rope = &q_A;
  in_a.k_rope_buffer = &latent_A;
  in_a.k_buffer = &k_buffer;
  in_a.v_buffer = &v_buffer;
  in_a.qlod_host_tensor = &qlod_A;
  in_a.kvlod_host_tensor = &kvlod_A;
  in_a.layers_slot_mapping = &slot_A;
  in_a.atb_attention_attr = &atb_attr;

  Status sa = layer.Forward(in_a, &out_A);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(sa.OK()) << "Phase A (golden) Forward failed: " << sa.ToString();
  std::vector<uint16_t> h_golden(static_cast<size_t>(La) * kOutDim);
  Memcpy(h_golden.data(), out_A.GetPtr<void>(), h_golden.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // ════════════ Phase B: prefix path over the new tokens ════════════
  // Every Phase-B array is a row-gather of the Phase-A arrays by `map`, so new-token K/V/q match the
  // golden exactly and prefix K/V is reconstructed (on device) from the cache Phase A just wrote.
  auto qB_bf = gather_rows_bf(qA_bf, kNumHeads * kQkHeadDim);
  auto combB_bf = gather_rows_bf(comb_bf, kN);
  std::vector<uint16_t> latentB_bf(static_cast<size_t>(Nb) * kLatentDim);
  for (int i = 0; i < Nb; ++i) {
    int g = map[i];
    std::copy_n(&kvc_bf[static_cast<size_t>(g) * kK], kK, &latentB_bf[static_cast<size_t>(i) * kLatentDim]);
    std::copy_n(&kpe_bf[static_cast<size_t>(g) * kR], kR, &latentB_bf[static_cast<size_t>(i) * kLatentDim + kK]);
  }
  std::vector<int64_t> posB(Nb);
  std::vector<int32_t> slotB(Nb);
  for (int i = 0; i < Nb; ++i) posB[i] = posA[map[i]], slotB[i] = slotA[map[i]];

  Tensor q_B(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
             {static_cast<size_t>(Nb), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQkHeadDim)});
  MemcpyAsync(q_B.GetPtr<void>(), qB_bf.data(), qB_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  // latent_B doubles as the prefix path's LSE scratch (4 zones of Nb*num_heads floats), so size it for
  // the larger of the latent input and the LSE budget.
  size_t latentB_elems = std::max<size_t>(static_cast<size_t>(Nb) * kLatentDim,
                                          4ull * Nb * kNumHeads * (sizeof(float) / sizeof(uint16_t)));
  Tensor latent_B(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {latentB_elems});
  MemcpyAsync(latent_B.GetPtr<void>(), latentB_bf.data(), latentB_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor out_B(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(Nb), static_cast<size_t>(kKvInDim)});
  MemcpyAsync(out_B.GetPtr<void>(), combB_bf.data(), combB_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor posB_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(Nb)});
  MemcpyAsync(posB_dev.GetPtr<void>(), posB.data(), posB.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor slot_B(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * Nb)});
  {
    std::vector<int32_t> s(kLayerNum * Nb);
    for (int l = 0; l < kLayerNum; ++l) std::copy(slotB.begin(), slotB.end(), s.begin() + l * Nb);
    MemcpyAsync(slot_B.GetPtr<void>(), s.data(), s.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor qlod_B = make_lod_host({0, N0, Nb});
  Tensor kvlod_B = make_lod_host({0, N0, Nb});
  Tensor prefix_kvlod_B = make_lod_host({0, P[0], Pb});
  Tensor qlod_B_dev = make_lod_dev({0, N0, Nb});
  Tensor kvlod_B_dev = make_lod_dev({0, N0, Nb});
  Tensor prefix_kvlod_B_dev = make_lod_dev({0, P[0], Pb});
  Tensor chunk_starts(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = chunk_starts.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kBatchSize;  // single chunk covering the whole batch (shape[0] set below → num_chunks = 1)
    chunk_starts.shape[0] = 2;
  }
  // Per-chunk cross-attn max_seq hints (normally filled by the attention-meta builder's PrepareChunkKV).
  Tensor chunk_max_q_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  Tensor chunk_max_prefix_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  chunk_max_q_host.GetPtr<int32_t>()[0] = std::max(N0, N1);
  chunk_max_prefix_host.GetPtr<int32_t>()[0] = std::max(P[0], P[1]);
  Tensor dp_prefill_q_offset_host(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {static_cast<size_t>(kBatchSize + 1)});
  {
    size_t* p = dp_prefill_q_offset_host.GetPtr<size_t>();
    p[0] = 0;
    p[1] = static_cast<size_t>(N0);
    p[2] = static_cast<size_t>(Nb);
  }
  Tensor atb_attr_B(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr_B.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(Nb);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }
  Tensor fshape_B(MemoryLocation::LOCATION_HOST, TYPE_INT32,
                  {static_cast<size_t>(kBatchSize), static_cast<size_t>(N1), 0, 0, 0, 0, static_cast<size_t>(N1),
                   static_cast<size_t>(kBatchSize), static_cast<size_t>(N1), 0, 0, static_cast<size_t>(Pb), 0,
                   static_cast<size_t>(std::max(P[0], P[1]))});
  StreamSynchronize(context_->device->GetMemoryManageStream());

  FlashMlaAttentionInputs in_b{};
  in_b.dp_input_offset = &dp_input_prefix;
  in_b.dp_input_offset_int32 = &kvlod_B_dev;
  in_b.kv_list = &kv_list;
  in_b.dp_input_prefix = &dp_input_prefix;
  in_b.dp_prefill_q_offset = &dp_input_prefix;
  in_b.dp_prefill_q_offset_host = &dp_prefill_q_offset_host;
  in_b.dp_prefill_q_offset_int32 = &qlod_B_dev;
  in_b.chunk_kv_batch_starts_host = &chunk_starts;
  in_b.chunk_kv_max_q_host = &chunk_max_q_host;
  in_b.chunk_kv_max_prefix_host = &chunk_max_prefix_host;
  in_b.kv_cache_offset = &kv_cache_offset;
  in_b.rotary_embedding_pos = &posB_dev;
  in_b.rotary_embedding_mask = &rotary_mask;
  in_b.forward_shape = &fshape_B;
  in_b.layer_kv_cache = &layer_kv_cache;
  in_b.block_table = &block_table;
  in_b.q_nope_rope = &q_B;
  in_b.k_rope_buffer = &latent_B;
  in_b.k_buffer = &k_buffer;
  in_b.v_buffer = &v_buffer;
  in_b.qlod_host_tensor = &qlod_B;
  in_b.kvlod_host_tensor = &kvlod_B;
  in_b.layers_slot_mapping = &slot_B;
  in_b.atb_attention_attr = &atb_attr_B;
  in_b.prefix_kvlod_host_tensor = &prefix_kvlod_B;
  in_b.prefix_kvlod_dev_tensor = &prefix_kvlod_B_dev;
  in_b.kv_b_proj_combined_weight = &weight;

  Status sb = layer.Forward(in_b, &out_B);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(sb.OK()) << "Phase B (prefix) Forward failed: " << sb.ToString();
  EXPECT_EQ(out_B.shape[0], static_cast<size_t>(Nb));
  std::vector<uint16_t> h_prefix(static_cast<size_t>(Nb) * kOutDim);
  Memcpy(h_prefix.data(), out_B.GetPtr<void>(), h_prefix.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // ── Compare: prefix output row i must match golden output row map[i] over all heads ──
  std::vector<float> ref, act;
  ref.reserve(static_cast<size_t>(Nb) * kOutDim);
  act.reserve(static_cast<size_t>(Nb) * kOutDim);
  int finite = 0;
  for (int i = 0; i < Nb; ++i) {
    int grow = map[i];
    for (int d = 0; d < kOutDim; ++d) {
      float rv = HalfToFp32<bfloat16>(h_golden[static_cast<size_t>(grow) * kOutDim + d]);
      float av = HalfToFp32<bfloat16>(h_prefix[static_cast<size_t>(i) * kOutDim + d]);
      if (std::isfinite(av)) ++finite;
      ref.push_back(rv);
      act.push_back(av);
    }
  }
  EXPECT_EQ(finite, Nb * kOutDim) << "Prefix output contains NaN/Inf";
  // Golden (single full-causal flash kernel) and prefix (self-attn + cross-attn + LSE merge) are two
  // finite-precision bf16 decompositions of the SAME math, so a few near-threshold elements diverge at
  // the ULP scale — assert on the mean relative error (robust to those), keep max-rel as a diagnostic.
  float mean_rel = CpuMeanRelError(ref, act);
  float max_rel = CpuRelError(ref, act);
  printf(
      "FlashMlaAttention prefix BF16: batch=%d L=[%d,%d] P=[%d,%d] new=%d mean_rel=%.4f max_rel=%.4f "
      "(golden[0]=%.6f prefix[0]=%.6f)\n",
      kBatchSize, L[0], L[1], P[0], P[1], Nb, mean_rel, max_rel, ref[0], act[0]);
  EXPECT_LT(mean_rel, 0.05f) << "Prefix-cache output diverges from the no-prefix golden";
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 6d: FlashMlaAttentionLayer fast-bf16 (xbfloat16) — Prefix cache path
// ═══════════════════════════════════════════════════════════════════════════════
// Same golden-vs-prefix equivalence as FlashMlaAttentionPrefixBf16, but with enable_fast_xbfp16_attn_ on
// for BOTH phases so the whole pipeline stays in the xbf16 domain (the fast prefix path REQUIRES an
// int8-quantized kv_b_proj weight — weight_scales != nullptr — else the layer errors out). Running both
// phases fast keeps the comparison valid: the paged cache is written and read as xbf16 throughout, and
// both outputs are cast back to bf16 for the final compare.
TEST_F(KunlunW4A8LayerTest, FlashMlaAttentionPrefixFastBf16) {
  constexpr int kBatchSize = 2;
  const int L[kBatchSize] = {6, 8};
  const int P[kBatchSize] = {2, 3};
  const int block_base[kBatchSize] = {0, 2};
  const int N0 = L[0] - P[0], N1 = L[1] - P[1];
  const int La = L[0] + L[1];  // 14
  const int Nb = N0 + N1;      // 9
  const int Pb = P[0] + P[1];  // 5

  constexpr int kQkHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;  // 192
  constexpr int kMlaKvHeadDim = kQkNopeHeadDim + kVHeadDim;    // 256
  constexpr int kLatentDim = kKvLoraRank + kQkRopeHeadDim;     // 576
  constexpr int kOutDim = kNumHeads * kVHeadDim;
  constexpr int kKvInDim = kNumHeads * kMlaKvHeadDim;
  constexpr int kN = kNumHeads * kMlaKvHeadDim;
  constexpr int kK = kKvLoraRank;
  constexpr int kR = kQkRopeHeadDim;
  constexpr int kMaxBlocksPerSeq = 4;

  std::mt19937 rng(3031);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);
  std::uniform_int_distribution<int> int_dist(-64, 63);

  int A_start[kBatchSize];
  {
    int acc = 0;
    for (int r = 0; r < kBatchSize; ++r) A_start[r] = acc, acc += L[r];
  }
  std::vector<int64_t> posA;
  std::vector<int32_t> slotA;
  for (int r = 0; r < kBatchSize; ++r)
    for (int t = 0; t < L[r]; ++t) posA.push_back(t), slotA.push_back(block_base[r] * kBlockTokenNum + t);
  std::vector<int> map;
  for (int r = 0; r < kBatchSize; ++r)
    for (int j = 0; j < (L[r] - P[r]); ++j) map.push_back(A_start[r] + P[r] + j);

  // ── cos_sin_cache ──
  const int rope_dim = kQkRopeHeadDim;
  std::vector<float> h_cos_sin(kMaxPositionEmbeddings * rope_dim);
  for (int pos = 0; pos < kMaxPositionEmbeddings; ++pos)
    for (int d = 0; d < rope_dim / 2; ++d) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * d / static_cast<float>(rope_dim));
      h_cos_sin[pos * rope_dim + d] = std::cos(pos * freq);
      h_cos_sin[pos * rope_dim + rope_dim / 2 + d] = std::sin(pos * freq);
    }
  Tensor cos_sin_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                        {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(rope_dim)});
  MemcpyAsync(cos_sin_tensor.GetPtr<void>(), h_cos_sin.data(), h_cos_sin.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  Tensor kv_cache(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kLatentDim)});

  // ── int8 kv_b_proj weight W [N, K] + per-channel scales (REQUIRED by the fast prefix path) ──
  std::vector<int8_t> w_i8(static_cast<size_t>(kN) * kK);
  for (auto& v : w_i8) v = static_cast<int8_t>(int_dist(rng));
  std::vector<float> w_scales(kN);
  {
    std::uniform_real_distribution<float> sd(0.0f, 1.0f);
    for (auto& v : w_scales) v = 0.01f + sd(rng) * 0.01f;
  }
  Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {static_cast<size_t>(kN), static_cast<size_t>(kK)});
  Tensor w_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kN)});
  MemcpyAsync(weight.GetPtr<void>(), w_i8.data(), w_i8.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_scale_tensor.GetPtr<void>(), w_scales.data(), w_scales.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  weight.weight_scales = &w_scale_tensor;

  // ── latent (kv_c || k_pe) and q for all golden tokens ──
  std::vector<float> kvc_fp(static_cast<size_t>(La) * kK);
  for (auto& v : kvc_fp) v = dist(rng);
  auto kvc_bf = ToBf16(kvc_fp);
  auto kvc_host = FromBf16(kvc_bf);
  std::vector<float> kpe_fp(static_cast<size_t>(La) * kR);
  for (auto& v : kpe_fp) v = dist(rng);
  auto kpe_bf = ToBf16(kpe_fp);
  std::vector<float> qA_fp(static_cast<size_t>(La) * kNumHeads * kQkHeadDim);
  for (auto& v : qA_fp) v = dist(rng);
  auto qA_bf = ToBf16(qA_fp);

  // combined-KV via the int8 kv_b_proj convention (matches XpuInt8ScaledMM on device).
  auto comb_full = CpuKvBProjInt8(kvc_host, w_i8, w_scales, La, kN, kK);
  auto comb_bf = ToBf16(comb_full);

  std::vector<uint16_t> latentA_bf(static_cast<size_t>(La) * kLatentDim);
  for (int t = 0; t < La; ++t) {
    std::copy_n(&kvc_bf[static_cast<size_t>(t) * kK], kK, &latentA_bf[static_cast<size_t>(t) * kLatentDim]);
    std::copy_n(&kpe_bf[static_cast<size_t>(t) * kR], kR, &latentA_bf[static_cast<size_t>(t) * kLatentDim + kK]);
  }

  // The layer SWAPS the RoPE k/v targets and casts in-place: new_k (H*qk_head_dim) lands in
  // v_buffer (reduce_buffer) — v_buffer must be sized for new_k (mirrors production reduce capacity
  // H*max(qk_head_dim, v_head_dim)). k_buffer (hidden_buffer_1) holds new_v in its front half and,
  // in the prefix phase, o_new in its back half (v front + o_new back = 2*total_q*H*v_head),
  // mirroring production hb1's per-token capacity H*(qk_nope+v_head) at max_step=La.
  size_t k_ws = static_cast<size_t>(La) * kNumHeads * kMlaKvHeadDim;
  size_t v_ws = static_cast<size_t>(La) * kNumHeads * kQkHeadDim;
  Tensor k_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {k_ws});
  Tensor v_buffer(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {v_ws});
  Tensor kv_list(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor kv_cache_offset(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor rotary_mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor dp_input_prefix(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(kBatchSize)});
  memset(dp_input_prefix.GetPtr<void>(), 0, kBatchSize * sizeof(int64_t));

  Tensor layer_kv_cache(MemoryLocation::LOCATION_HOST, TYPE_INT64, {4});
  {
    int64_t* meta = layer_kv_cache.GetPtr<int64_t>();
    meta[0] = kMaxBlockNum;
    *reinterpret_cast<void**>(&meta[1]) = kv_cache.GetPtr<void>();
  }
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  {
    std::vector<int32_t> bt(kBatchSize * kMaxBlocksPerSeq, 0);
    for (int r = 0; r < kBatchSize; ++r)
      bt[r * kMaxBlocksPerSeq + 0] = block_base[r], bt[r * kMaxBlocksPerSeq + 1] = block_base[r] + 1;
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  auto make_lod_host = [&](std::initializer_list<int32_t> vals) {
    Tensor t(MemoryLocation::LOCATION_HOST, TYPE_INT32, {vals.size()});
    int32_t* p = t.GetPtr<int32_t>();
    int i = 0;
    for (int32_t v : vals) p[i++] = v;
    return t;
  };
  auto make_lod_dev = [&](std::vector<int32_t> vals) {
    Tensor t(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {vals.size()});
    MemcpyAsync(t.GetPtr<void>(), vals.data(), vals.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    return t;
  };
  auto gather_rows_bf = [&](const std::vector<uint16_t>& src, int rowlen) {
    std::vector<uint16_t> out(static_cast<size_t>(map.size()) * rowlen);
    for (size_t i = 0; i < map.size(); ++i)
      std::copy_n(&src[static_cast<size_t>(map[i]) * rowlen], rowlen, &out[i * rowlen]);
    return out;
  };

  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableFlashMlaAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_BF16, La);
  layer.SetCosSinCache(cos_sin_tensor.GetPtr<void>());
  layer.SetFastBf16(true);

  // ════════════ Phase A: fast no-prefix golden ════════════
  Tensor q_A(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
             {static_cast<size_t>(La), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQkHeadDim)});
  MemcpyAsync(q_A.GetPtr<void>(), qA_bf.data(), qA_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor latent_A(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(La), 1, static_cast<size_t>(kLatentDim)});
  MemcpyAsync(latent_A.GetPtr<void>(), latentA_bf.data(), latentA_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor out_A(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(La), static_cast<size_t>(kKvInDim)});
  MemcpyAsync(out_A.GetPtr<void>(), comb_bf.data(), comb_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor posA_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(La)});
  MemcpyAsync(posA_dev.GetPtr<void>(), posA.data(), posA.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor slot_A(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * La)});
  {
    std::vector<int32_t> s(kLayerNum * La);
    for (int l = 0; l < kLayerNum; ++l) std::copy(slotA.begin(), slotA.end(), s.begin() + l * La);
    MemcpyAsync(slot_A.GetPtr<void>(), s.data(), s.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor qlod_A = make_lod_host({0, L[0], La});
  Tensor kvlod_A = make_lod_host({0, L[0], La});
  Tensor qlod_A_dev = make_lod_dev({0, L[0], La});
  Tensor kvlod_A_dev = make_lod_dev({0, L[0], La});
  Tensor atb_attr_A(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr_A.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(La);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }
  Tensor fshape_A(MemoryLocation::LOCATION_HOST, TYPE_INT32,
                  {static_cast<size_t>(kBatchSize), static_cast<size_t>(L[1]), 0, 0, 0, 0, static_cast<size_t>(L[1]),
                   static_cast<size_t>(kBatchSize), static_cast<size_t>(L[1]), 0, 0, 0, 0, 0});
  StreamSynchronize(context_->device->GetMemoryManageStream());

  FlashMlaAttentionInputs in_a{};
  in_a.dp_input_offset = &dp_input_prefix;
  in_a.dp_input_offset_int32 = &kvlod_A_dev;
  in_a.kv_list = &kv_list;
  in_a.dp_input_prefix = &dp_input_prefix;
  in_a.dp_prefill_q_offset = &dp_input_prefix;
  in_a.dp_prefill_q_offset_int32 = &qlod_A_dev;
  in_a.kv_cache_offset = &kv_cache_offset;
  in_a.rotary_embedding_pos = &posA_dev;
  in_a.rotary_embedding_mask = &rotary_mask;
  in_a.forward_shape = &fshape_A;
  in_a.layer_kv_cache = &layer_kv_cache;
  in_a.block_table = &block_table;
  in_a.q_nope_rope = &q_A;
  in_a.k_rope_buffer = &latent_A;
  in_a.k_buffer = &k_buffer;
  in_a.v_buffer = &v_buffer;
  in_a.qlod_host_tensor = &qlod_A;
  in_a.kvlod_host_tensor = &kvlod_A;
  in_a.layers_slot_mapping = &slot_A;
  in_a.atb_attention_attr = &atb_attr_A;

  Status sa = layer.Forward(in_a, &out_A);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(sa.OK()) << "Phase A (fast golden) Forward failed: " << sa.ToString();
  std::vector<uint16_t> h_golden(static_cast<size_t>(La) * kOutDim);
  Memcpy(h_golden.data(), out_A.GetPtr<void>(), h_golden.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // ════════════ Phase B: fast prefix path ════════════
  auto qB_bf = gather_rows_bf(qA_bf, kNumHeads * kQkHeadDim);
  auto combB_bf = gather_rows_bf(comb_bf, kN);
  std::vector<uint16_t> latentB_bf(static_cast<size_t>(Nb) * kLatentDim);
  for (int i = 0; i < Nb; ++i) {
    int g = map[i];
    std::copy_n(&kvc_bf[static_cast<size_t>(g) * kK], kK, &latentB_bf[static_cast<size_t>(i) * kLatentDim]);
    std::copy_n(&kpe_bf[static_cast<size_t>(g) * kR], kR, &latentB_bf[static_cast<size_t>(i) * kLatentDim + kK]);
  }
  std::vector<int64_t> posB(Nb);
  std::vector<int32_t> slotB(Nb);
  for (int i = 0; i < Nb; ++i) posB[i] = posA[map[i]], slotB[i] = slotA[map[i]];

  Tensor q_B(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
             {static_cast<size_t>(Nb), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQkHeadDim)});
  MemcpyAsync(q_B.GetPtr<void>(), qB_bf.data(), qB_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  size_t latentB_elems = std::max<size_t>(static_cast<size_t>(Nb) * kLatentDim,
                                          4ull * Nb * kNumHeads * (sizeof(float) / sizeof(uint16_t)));
  Tensor latent_B(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {latentB_elems});
  MemcpyAsync(latent_B.GetPtr<void>(), latentB_bf.data(), latentB_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor out_B(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(Nb), static_cast<size_t>(kKvInDim)});
  MemcpyAsync(out_B.GetPtr<void>(), combB_bf.data(), combB_bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor posB_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(Nb)});
  MemcpyAsync(posB_dev.GetPtr<void>(), posB.data(), posB.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  Tensor slot_B(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * Nb)});
  {
    std::vector<int32_t> s(kLayerNum * Nb);
    for (int l = 0; l < kLayerNum; ++l) std::copy(slotB.begin(), slotB.end(), s.begin() + l * Nb);
    MemcpyAsync(slot_B.GetPtr<void>(), s.data(), s.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor qlod_B = make_lod_host({0, N0, Nb});
  Tensor kvlod_B = make_lod_host({0, N0, Nb});
  Tensor prefix_kvlod_B = make_lod_host({0, P[0], Pb});
  Tensor qlod_B_dev = make_lod_dev({0, N0, Nb});
  Tensor kvlod_B_dev = make_lod_dev({0, N0, Nb});
  Tensor prefix_kvlod_B_dev = make_lod_dev({0, P[0], Pb});
  Tensor chunk_starts(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  {
    int32_t* p = chunk_starts.GetPtr<int32_t>();
    p[0] = 0;
    p[1] = kBatchSize;
    chunk_starts.shape[0] = 2;
  }
  // Per-chunk cross-attn max_seq hints (normally filled by the attention-meta builder's PrepareChunkKV).
  Tensor chunk_max_q_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  Tensor chunk_max_prefix_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  chunk_max_q_host.GetPtr<int32_t>()[0] = std::max(N0, N1);
  chunk_max_prefix_host.GetPtr<int32_t>()[0] = std::max(P[0], P[1]);
  Tensor dp_prefill_q_offset_host(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {static_cast<size_t>(kBatchSize + 1)});
  {
    size_t* p = dp_prefill_q_offset_host.GetPtr<size_t>();
    p[0] = 0;
    p[1] = static_cast<size_t>(N0);
    p[2] = static_cast<size_t>(Nb);
  }
  Tensor atb_attr_B(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr_B.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(Nb);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }
  Tensor fshape_B(MemoryLocation::LOCATION_HOST, TYPE_INT32,
                  {static_cast<size_t>(kBatchSize), static_cast<size_t>(N1), 0, 0, 0, 0, static_cast<size_t>(N1),
                   static_cast<size_t>(kBatchSize), static_cast<size_t>(N1), 0, 0, static_cast<size_t>(Pb), 0,
                   static_cast<size_t>(std::max(P[0], P[1]))});
  StreamSynchronize(context_->device->GetMemoryManageStream());

  FlashMlaAttentionInputs in_b{};
  in_b.dp_input_offset = &dp_input_prefix;
  in_b.dp_input_offset_int32 = &kvlod_B_dev;
  in_b.kv_list = &kv_list;
  in_b.dp_input_prefix = &dp_input_prefix;
  in_b.dp_prefill_q_offset = &dp_input_prefix;
  in_b.dp_prefill_q_offset_host = &dp_prefill_q_offset_host;
  in_b.dp_prefill_q_offset_int32 = &qlod_B_dev;
  in_b.chunk_kv_batch_starts_host = &chunk_starts;
  in_b.chunk_kv_max_q_host = &chunk_max_q_host;
  in_b.chunk_kv_max_prefix_host = &chunk_max_prefix_host;
  in_b.kv_cache_offset = &kv_cache_offset;
  in_b.rotary_embedding_pos = &posB_dev;
  in_b.rotary_embedding_mask = &rotary_mask;
  in_b.forward_shape = &fshape_B;
  in_b.layer_kv_cache = &layer_kv_cache;
  in_b.block_table = &block_table;
  in_b.q_nope_rope = &q_B;
  in_b.k_rope_buffer = &latent_B;
  in_b.k_buffer = &k_buffer;
  in_b.v_buffer = &v_buffer;
  in_b.qlod_host_tensor = &qlod_B;
  in_b.kvlod_host_tensor = &kvlod_B;
  in_b.layers_slot_mapping = &slot_B;
  in_b.atb_attention_attr = &atb_attr_B;
  in_b.prefix_kvlod_host_tensor = &prefix_kvlod_B;
  in_b.prefix_kvlod_dev_tensor = &prefix_kvlod_B_dev;
  in_b.kv_b_proj_combined_weight = &weight;

  Status sb = layer.Forward(in_b, &out_B);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(sb.OK()) << "Phase B (fast prefix) Forward failed: " << sb.ToString();
  EXPECT_EQ(out_B.shape[0], static_cast<size_t>(Nb));
  std::vector<uint16_t> h_prefix(static_cast<size_t>(Nb) * kOutDim);
  Memcpy(h_prefix.data(), out_B.GetPtr<void>(), h_prefix.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // ── Compare prefix row i vs golden row map[i]. Both ran fast (xbf16), so the tolerance is loose. ──
  std::vector<float> ref, act;
  ref.reserve(static_cast<size_t>(Nb) * kOutDim);
  act.reserve(static_cast<size_t>(Nb) * kOutDim);
  int finite = 0;
  for (int i = 0; i < Nb; ++i) {
    int grow = map[i];
    for (int d = 0; d < kOutDim; ++d) {
      float rv = HalfToFp32<bfloat16>(h_golden[static_cast<size_t>(grow) * kOutDim + d]);
      float av = HalfToFp32<bfloat16>(h_prefix[static_cast<size_t>(i) * kOutDim + d]);
      if (std::isfinite(av)) ++finite;
      ref.push_back(rv);
      act.push_back(av);
    }
  }
  EXPECT_EQ(finite, Nb * kOutDim) << "Fast prefix output contains NaN/Inf";
  // Both phases ran fast (xbf16); the two decompositions round per-element differently, so assert on the
  // mean relative error and keep max-rel as a diagnostic (xbf16 is coarser than bf16 → looser bound).
  float mean_rel = CpuMeanRelError(ref, act);
  float max_rel = CpuRelError(ref, act);
  printf(
      "FlashMlaAttention prefix fast-bf16 (xbf16): batch=%d L=[%d,%d] P=[%d,%d] new=%d mean_rel=%.4f "
      "max_rel=%.4f — PASS\n",
      kBatchSize, L[0], L[1], P[0], P[1], Nb, mean_rel, max_rel);
  EXPECT_LT(mean_rel, 0.08f) << "Fast prefix-cache output diverges from the fast no-prefix golden";
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 7: PagedMlaAttentionLayer BF16 (functional verification)
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, PagedMlaAttentionBf16) {
  constexpr int kBatchSize = 2;
  constexpr int kContextLen0 = 4, kContextLen1 = 6;
  constexpr int kTotalTokens = kBatchSize;  // decode: 1 token per seq
  constexpr int kSlotDim = kTotalTokens;
  constexpr int kLatentDim = kKvLoraRank + kQkRopeHeadDim;  // 48
  constexpr int kOutDim = kNumHeads * kVHeadDim;            // 256
  constexpr int kMaxBlocksPerSeq = 4;

  std::mt19937 rng(55);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

  // Prepare cos_sin_cache on device
  const int rope_dim = kQkRopeHeadDim;
  std::vector<float> h_cos_sin(kMaxPositionEmbeddings * rope_dim);
  for (int pos = 0; pos < kMaxPositionEmbeddings; ++pos) {
    for (int d = 0; d < rope_dim / 2; ++d) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * d / static_cast<float>(rope_dim));
      h_cos_sin[pos * rope_dim + d] = std::cos(pos * freq);
      h_cos_sin[pos * rope_dim + rope_dim / 2 + d] = std::sin(pos * freq);
    }
  }
  Tensor cos_sin_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                        {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(rope_dim)});
  MemcpyAsync(cos_sin_tensor.GetPtr<void>(), h_cos_sin.data(), h_cos_sin.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  // KV cache blocks: [max_block_num, block_token_num, latent_dim] BF16
  // Pre-fill with random data to simulate prefill phase having written cache
  Tensor kv_cache_blocks(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kLatentDim)});
  {
    size_t n = kMaxBlockNum * kBlockTokenNum * kLatentDim;
    std::vector<float> f(n);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(kv_cache_blocks.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [0] hidden_buffer_1 (workspace): the layer reserves a q region (now unused — q lives in
  // inputs.q_nope after the q_concat elimination) followed by the k_concat region. k_workspace is
  // taken at offset total_tokens * num_heads * q_head_dim, so keep the q region in the sizing.
  size_t ws_elements = kTotalTokens * kNumHeads * kLatentDim + kTotalTokens * kLatentDim;
  Tensor workspace(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {ws_elements + 1024});

  // [1] context_len_host HOST: [batch] int32 — context lengths
  Tensor context_len_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  {
    int32_t* p = context_len_host.GetPtr<int32_t>();
    p[0] = kContextLen0;
    p[1] = kContextLen1;
  }

  // context_len_device DEVICE: [batch] int32 — same context lengths, on device.
  // The refactored PagedMlaAttentionInputs requires this as a distinct field (the kernel reads
  // context lengths from device memory in addition to the HOST copy above).
  Tensor context_len_device(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  {
    std::vector<int32_t> d = {static_cast<int32_t>(kContextLen0), static_cast<int32_t>(kContextLen1)};
    MemcpyAsync(context_len_device.GetPtr<void>(), d.data(), d.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // valid_batch HOST + DEVICE: [0, 1, ..., batch-1] prefix sequence for xfa MLA kernel.
  // Pre-uploaded so the kernel's VectorParam::to_xpu() skips its per-forward H2D copy.
  Tensor valid_batch_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  Tensor valid_batch_device(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  {
    int32_t* p = valid_batch_host.GetPtr<int32_t>();
    for (int i = 0; i < kBatchSize; ++i) p[i] = i;
    MemcpyAsync(valid_batch_device.GetPtr<void>(), valid_batch_host.GetPtr<void>(), kBatchSize * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  }

  // forward_shape HOST scalar vector: Kunlun layout. PagedMlaAttentionLayer reads max_context_len from
  // shape[10] (dp_single_token_request_max_tokens, decode-batch max total_len) and derives
  // batch_size = shape[9] (= dp_single_token_request_num, the decode request count).
  Tensor forward_shape(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  forward_shape.shape = {
      0, 0, 0, 0, 0, 0, 0, 0, 0, static_cast<size_t>(kBatchSize),
      static_cast<size_t>(std::max(kContextLen0, kContextLen1)), 0, 0, 0, 0};

  // [2] k_cache_blocks_base DEVICE
  // Just use the kv_cache_blocks tensor directly as the base
  Tensor& k_cache_base = kv_cache_blocks;

  // [3] layers_slot_mapping DEVICE: [layer_num * slot_dim] int32
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotDim)});
  {
    // Decode tokens get slots after prefill tokens
    std::vector<int32_t> slots(kLayerNum * kSlotDim);
    for (int l = 0; l < kLayerNum; ++l) {
      slots[l * kSlotDim + 0] = kContextLen0;       // seq0 decode token → slot after its context
      slots[l * kSlotDim + 1] = kContextLen1 + 16;  // seq1 decode token → slot in its block
    }
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [4] rotary_embedding_pos DEVICE: [batch] int64
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokens)});
  {
    std::vector<int64_t> pos = {static_cast<int64_t>(kContextLen0), static_cast<int64_t>(kContextLen1)};
    MemcpyAsync(rotary_pos.GetPtr<void>(), pos.data(), pos.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [5] rotary_embedding_mask (placeholder)
  Tensor rotary_mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  // [6] layer_kv_cache metadata HOST
  Tensor layer_kv_cache(MemoryLocation::LOCATION_HOST, TYPE_INT64, {4});
  {
    int64_t* meta = layer_kv_cache.GetPtr<int64_t>();
    meta[0] = kMaxBlockNum;
    // Not used in decode (kv_cache_base is used directly)
  }

  // [7] layers_block_table DEVICE: [layer_num * batch * max_blocks_per_seq] int32
  const int bt_size = kLayerNum * kBatchSize * kMaxBlocksPerSeq;
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(bt_size)});
  {
    std::vector<int32_t> bt(bt_size, 0);
    for (int l = 0; l < kLayerNum; ++l) {
      int base = l * kBatchSize * kMaxBlocksPerSeq;
      bt[base + 0] = 0;
      bt[base + 1] = 1;  // seq0: blocks 0,1
      bt[base + kMaxBlocksPerSeq + 0] = 2;
      bt[base + kMaxBlocksPerSeq + 1] = 3;  // seq1: blocks 2,3
    }
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [8] q_nope_tensor: [batch, num_heads, kv_lora_rank + qk_rope_head_dim] BF16.
  // Since the q_split/concat elimination refactor, PagedMlaAttentionLayer no longer concatenates
  // q_nope with q_pe into a workspace. Instead the caller (w_uk_t bmm) hands over q_nope already
  // laid out as [tokens, heads, kv_lora_rank + qk_rope_head_dim]: the nope region [..., :kv_lora_rank]
  // holds the bmm output and the rope tail [..., kv_lora_rank:] holds the raw (un-roped) q_pe that
  // Step 3's in-place XpuDpskDecodeRotaryEmbedding rotates directly here. Fill the whole buffer
  // (nope + raw rope tail) with random data.
  Tensor q_nope(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads),
                 static_cast<size_t>(kKvLoraRank + kQkRopeHeadDim)});
  {
    std::vector<float> f(static_cast<size_t>(kTotalTokens) * kNumHeads * (kKvLoraRank + kQkRopeHeadDim));
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(q_nope.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [9] q_pe_tensor: [batch, num_heads, qk_rope_head_dim] BF16.
  // The BF16 non-fast path no longer consumes q_pe (the rope tail now lives inside q_nope, above);
  // only the fast xbf16 path reads it as RoPE-v2 query_in. But PagedMlaAttentionLayer::ForwardT still
  // unconditionally dereferences inputs.q_pe, so provide a valid (unused) tensor to keep it non-null.
  Tensor q_pe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads), static_cast<size_t>(kQkRopeHeadDim)});
  {
    std::vector<float> f(kTotalTokens * kNumHeads * kQkRopeHeadDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(q_pe.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [10] compressed_kv_tensor: [batch, kv_lora_rank] BF16
  Tensor compressed_kv(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kKvLoraRank)});
  {
    std::vector<float> f(kTotalTokens * kKvLoraRank);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(compressed_kv.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [11] k_pe_tensor: [batch, qk_rope_head_dim] BF16
  Tensor k_pe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kQkRopeHeadDim)});
  {
    std::vector<float> f(kTotalTokens * kQkRopeHeadDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(k_pe.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [12-13] placeholder (tile_scheduler, num_splits)
  Tensor ph12(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  Tensor ph13(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});

  // [14] atb_attention_attr HOST: [2] uint64
  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotDim);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }

  // Output buffer. XpuPagedMlaAttention writes the absorbed MLA decode result
  // [total_tokens, num_heads, kv_lora_rank], which is larger than num_heads * v_head_dim,
  // so size the buffer for the wider layout to avoid an out-of-bounds write.
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads * kKvLoraRank)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  // Setup layer
  TestablePagedMlaAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  layer.SetCosSinCache(cos_sin_tensor.GetPtr<void>());

  // The refactored PagedMlaAttentionLayer takes a typed PagedMlaAttentionInputs struct.
  PagedMlaAttentionInputs mla_inputs{};
  mla_inputs.hidden_buffer_1 = &workspace;
  mla_inputs.context_len_host = &context_len_host;
  mla_inputs.k_cache_blocks_base = &k_cache_base;
  mla_inputs.layers_slot_mapping = &slot_mapping;
  mla_inputs.rotary_embedding_pos = &rotary_pos;
  mla_inputs.rotary_embedding_mask = &rotary_mask;
  mla_inputs.layer_kv_cache = &layer_kv_cache;
  mla_inputs.layers_block_table = &block_table;
  mla_inputs.q_nope = &q_nope;
  mla_inputs.q_pe = &q_pe;
  mla_inputs.compressed_kv = &compressed_kv;
  mla_inputs.k_pe = &k_pe;
  mla_inputs.tile_scheduler_metadata = &ph12;
  mla_inputs.num_splits = &ph13;
  mla_inputs.atb_attention_attr = &atb_attr;
  mla_inputs.context_len_device = &context_len_device;
  mla_inputs.valid_batch_host = &valid_batch_host;
  mla_inputs.valid_batch_device = &valid_batch_device;
  mla_inputs.forward_shape = &forward_shape;

  Status status = layer.Forward(mla_inputs, &output);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "PagedMlaAttentionLayer::Forward() failed: " << status.ToString();

  // Verify outputs: with random data, some NaN/Inf may occur. Primary check is status.OK().
  std::vector<uint16_t> h_out(kTotalTokens * kOutDim);
  Memcpy(h_out.data(), output.GetPtr<void>(), h_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < h_out.size(); ++i) {
    float v = HalfToFp32<bfloat16>(h_out[i]);
    if (std::isfinite(v)) ++finite_count;
    if (std::isfinite(v) && std::fabs(v) > 1e-7f) ++nonzero_count;
  }
  EXPECT_EQ(finite_count, static_cast<int>(h_out.size())) << "Some output elements are NaN/Inf";
  EXPECT_GT(nonzero_count, 0) << "All output elements are zero";
  printf("PagedMlaAttention BF16: batch=%d context=[%d,%d] out_dim=%d finite=%d/%zu nonzero=%d — PASS\n", kBatchSize,
         kContextLen0, kContextLen1, kOutDim, finite_count, h_out.size(), nonzero_count);

  // ── CPU naive MLA-decode attention reference (absorb form) ──
  // Decode attention runs on the compressed latent cache directly (absorb form): the query is the
  // roped q_nope [tokens, heads, kv_lora_rank + qk_rope_head_dim] (nope from the w_uk_t bmm, rope
  // tail rotated in place by Step 3), and each context token contributes a single shared latent
  // vector [kv_lora_rank + qk_rope_head_dim] (kv_c || k_pe) rather than a per-head K/V. The score is
  // q · latent over the full q_head_dim, softmax over the context, and the output is the softmax-
  // weighted sum of the kv_lora_rank part of the latent → [tokens, heads, kv_lora_rank].
  //
  // To read the context latents back we reuse the prefix-cache gather kernel (XpuGatherMlaCache),
  // exactly like FlashMlaAttentionLayer's prefix phase: build a RAW block_table (no layer offset)
  // and a CSR seq_lod, then gather kv_c/k_pe for tokens [0, context_len) of each sequence.
  const int64_t kQHeadDim = kKvLoraRank + kQkRopeHeadDim;  // 576

  // 1) Read back the roped query (Step 3 modified q_nope's rope tail in place on device).
  std::vector<uint16_t> h_q_after(static_cast<size_t>(kTotalTokens) * kNumHeads * kQHeadDim);
  Memcpy(h_q_after.data(), q_nope.GetPtr<void>(), h_q_after.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // 2) Gather the context latents from the paged cache. seq b gathers its first context_len[b]
  //    tokens; sum over the batch gives the total gathered rows (CSR layout).
  const int ctx_lens[kBatchSize] = {kContextLen0, kContextLen1};
  std::vector<int32_t> h_gather_lod(kBatchSize + 1, 0);
  for (int b = 0; b < kBatchSize; ++b) h_gather_lod[b + 1] = h_gather_lod[b] + ctx_lens[b];
  const int gather_tokens = h_gather_lod[kBatchSize];

  // RAW block_table [batch, max_blocks_per_seq]: seq0→blocks{0,1}, seq1→blocks{2,3} (layer 0, no
  // layer offset — matches the layers_block_table layer-0 slice used by the decode Forward above).
  std::vector<int32_t> h_gather_bt(kBatchSize * kMaxBlocksPerSeq, -1);
  h_gather_bt[0] = 0;
  h_gather_bt[1] = 1;
  h_gather_bt[kMaxBlocksPerSeq + 0] = 2;
  h_gather_bt[kMaxBlocksPerSeq + 1] = 3;

  Tensor gather_lod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  Tensor gather_bt_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                       {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  Tensor gathered_kvc(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(gather_tokens), static_cast<size_t>(kKvLoraRank)});
  Tensor gathered_kpe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(gather_tokens), static_cast<size_t>(kQkRopeHeadDim)});
  MemcpyAsync(gather_lod_dev.GetPtr<void>(), h_gather_lod.data(), h_gather_lod.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(gather_bt_dev.GetPtr<void>(), h_gather_bt.data(), h_gather_bt.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  xdnn::Context* gather_xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  int gret = XpuGatherMlaCache<bfloat16, int32_t>(
      gather_xctx, k_cache_base.GetPtr<bfloat16>(), gathered_kvc.GetPtr<bfloat16>(), gathered_kpe.GetPtr<bfloat16>(),
      static_cast<int64_t>(kKvLoraRank), static_cast<int64_t>(kQkRopeHeadDim), h_gather_lod.data(), kBatchSize + 1,
      gather_lod_dev.GetPtr<int32_t>(), gather_bt_dev.GetPtr<int32_t>(), static_cast<int64_t>(kBlockTokenNum),
      static_cast<int64_t>(kMaxBlocksPerSeq));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_EQ(gret, 0) << "XpuGatherMlaCache for CPU reference failed, ret=" << gret;

  std::vector<uint16_t> h_kvc(static_cast<size_t>(gather_tokens) * kKvLoraRank);
  std::vector<uint16_t> h_kpe(static_cast<size_t>(gather_tokens) * kQkRopeHeadDim);
  Memcpy(h_kvc.data(), gathered_kvc.GetPtr<void>(), h_kvc.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_kpe.data(), gathered_kpe.GetPtr<void>(), h_kpe.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // 3) Reassemble each context token's latent [kv_lora_rank || qk_rope] and run naive attention.
  //    Spot-check seq0 (context_len=4), head 0. The decode kernel passes attn_scale_ directly as the
  //    softmax scale (unlike the flash path, which pre-multiplies by sqrt(head_dim)).
  const int check_seq = 0;
  const int head = 0;
  const int ctx_len = ctx_lens[check_seq];
  const int lod_base = h_gather_lod[check_seq];
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kQkNopeHeadDim + kQkRopeHeadDim));

  std::vector<float> scores(ctx_len);
  for (int t = 0; t < ctx_len; ++t) {
    float dot = 0.0f;
    // nope part: q_nope[..., :kv_lora_rank] · kv_c
    for (int d = 0; d < kKvLoraRank; ++d) {
      float q_val = HalfToFp32<bfloat16>(h_q_after[(check_seq * kNumHeads + head) * kQHeadDim + d]);
      float k_val = HalfToFp32<bfloat16>(h_kvc[(lod_base + t) * kKvLoraRank + d]);
      dot += q_val * k_val;
    }
    // rope part: q_nope[..., kv_lora_rank:] · k_pe
    for (int d = 0; d < kQkRopeHeadDim; ++d) {
      float q_val = HalfToFp32<bfloat16>(h_q_after[(check_seq * kNumHeads + head) * kQHeadDim + kKvLoraRank + d]);
      float k_val = HalfToFp32<bfloat16>(h_kpe[(lod_base + t) * kQkRopeHeadDim + d]);
      dot += q_val * k_val;
    }
    scores[t] = dot * softmax_scale;
  }
  // Softmax
  float max_score = *std::max_element(scores.begin(), scores.end());
  float sum_exp = 0.0f;
  for (int t = 0; t < ctx_len; ++t) {
    scores[t] = std::exp(scores[t] - max_score);
    sum_exp += scores[t];
  }
  for (int t = 0; t < ctx_len; ++t) scores[t] /= sum_exp;

  // Output = softmax-weighted sum of the kv_lora_rank part of the latent → [kv_lora_rank]
  std::vector<float> ref_out(kKvLoraRank, 0.0f);
  for (int t = 0; t < ctx_len; ++t) {
    for (int d = 0; d < kKvLoraRank; ++d) {
      ref_out[d] += scores[t] * HalfToFp32<bfloat16>(h_kvc[(lod_base + t) * kKvLoraRank + d]);
    }
  }

  // GPU decode output layout: [total_tokens, num_heads, kv_lora_rank]
  std::vector<float> gpu_out(kKvLoraRank);
  for (int d = 0; d < kKvLoraRank; ++d) {
    gpu_out[d] = HalfToFp32<bfloat16>(h_out[(check_seq * kNumHeads + head) * kKvLoraRank + d]);
  }

  float rel = CpuRelError(ref_out, gpu_out);
  printf("PagedMlaAttention BF16 CPU-ref: seq=%d head=%d ctx_len=%d rel_err=%.4f (ref[0]=%.6f gpu[0]=%.6f)\n",
         check_seq, head, ctx_len, rel, ref_out[0], gpu_out[0]);
  EXPECT_LT(rel, 0.05f) << "Paged MLA decode output diverges from naive CPU attention";
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 7b: PagedMlaAttentionLayer fast-bf16 (xbfloat16) decode
// ═══════════════════════════════════════════════════════════════════════════════
// Exercises enable_fast_xbfp16_attn_ on the MLA decode path. The fast path:
//   • RoPE v2 reads the RAW q (bf16) from the q_pe slot laid out as [tokens, heads, qk_nope+qk_rope]
//     and writes the roped rope tail into q_nope's tail [..., kv_lora_rank:] as xbf16; q_nope's nope
//     region [..., :kv_lora_rank] is the (xbf16) w_uk_t bmm output, pre-filled here via UploadXbf16;
//   • writes the paged KV cache as xbf16 (reshape_and_cache_cast, bf16→xbf16);
//   • runs XpuPagedMlaAttention<xbfloat16_t> (query/cache/output all xbf16) and marks output TYPE_FP16.
//
// A cross-check against the bf16 test is NOT valid: the pre-filled cache holds random bf16 bytes that
// the fast path reinterprets as xbf16 — a different value. So this test uses a SELF-CONSISTENT xbf16
// reference: read the roped query back as xbf16 (DownloadXbf16), gather the same context latents with
// XpuGatherMlaCache<bfloat16> (a raw 2-byte copy that preserves the xbf16 bit pattern) and decode them
// as xbf16, run naive absorb-form attention in fp32, and decode the xbf16 GPU output the same way.
TEST_F(KunlunW4A8LayerTest, PagedMlaAttentionFastBf16) {
  constexpr int kBatchSize = 2;
  constexpr int kContextLen0 = 4, kContextLen1 = 6;
  constexpr int kTotalTokens = kBatchSize;  // decode: 1 token per seq
  constexpr int kSlotDim = kTotalTokens;
  constexpr int kLatentDim = kKvLoraRank + kQkRopeHeadDim;       // 576
  constexpr int kRawQHeadDim = kQkNopeHeadDim + kQkRopeHeadDim;  // 192 (raw q per-head)
  constexpr int kMaxBlocksPerSeq = 4;

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // cos_sin_cache
  const int rope_dim = kQkRopeHeadDim;
  std::vector<float> h_cos_sin(kMaxPositionEmbeddings * rope_dim);
  for (int pos = 0; pos < kMaxPositionEmbeddings; ++pos) {
    for (int d = 0; d < rope_dim / 2; ++d) {
      float freq = 1.0f / std::pow(10000.0f, 2.0f * d / static_cast<float>(rope_dim));
      h_cos_sin[pos * rope_dim + d] = std::cos(pos * freq);
      h_cos_sin[pos * rope_dim + rope_dim / 2 + d] = std::sin(pos * freq);
    }
  }
  Tensor cos_sin_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                        {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(rope_dim)});
  MemcpyAsync(cos_sin_tensor.GetPtr<void>(), h_cos_sin.data(), h_cos_sin.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  // KV cache blocks — pre-filled with random bf16 bytes. The fast path (and the self-consistent
  // reference) both reinterpret these bytes as xbf16, so the pre-fill dtype does not matter.
  Tensor kv_cache_blocks(
      MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
      {static_cast<size_t>(kMaxBlockNum), static_cast<size_t>(kBlockTokenNum), static_cast<size_t>(kLatentDim)});
  {
    size_t n = kMaxBlockNum * kBlockTokenNum * kLatentDim;
    std::vector<float> f(n);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(kv_cache_blocks.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // workspace (k_workspace region), sized like the bf16 test
  size_t ws_elements = kTotalTokens * kNumHeads * kLatentDim + kTotalTokens * kLatentDim;
  Tensor workspace(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {ws_elements + 1024});

  // context_len_host + context_len_device
  Tensor context_len_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  {
    int32_t* p = context_len_host.GetPtr<int32_t>();
    p[0] = kContextLen0;
    p[1] = kContextLen1;
  }
  Tensor context_len_device(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  {
    std::vector<int32_t> d = {static_cast<int32_t>(kContextLen0), static_cast<int32_t>(kContextLen1)};
    MemcpyAsync(context_len_device.GetPtr<void>(), d.data(), d.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // valid_batch host + device
  Tensor valid_batch_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  Tensor valid_batch_device(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize)});
  {
    int32_t* p = valid_batch_host.GetPtr<int32_t>();
    for (int i = 0; i < kBatchSize; ++i) p[i] = i;
    MemcpyAsync(valid_batch_device.GetPtr<void>(), valid_batch_host.GetPtr<void>(), kBatchSize * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  }

  // forward_shape: shape[10] = decode max_context_len (dp_single_token_request_max_tokens),
  // shape[9] = decode request count (batch_size).
  Tensor forward_shape(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  forward_shape.shape = {
      0, 0, 0, 0, 0, 0, 0, 0, 0, static_cast<size_t>(kBatchSize),
      static_cast<size_t>(std::max(kContextLen0, kContextLen1)), 0, 0, 0, 0};

  Tensor& k_cache_base = kv_cache_blocks;

  // layers_slot_mapping
  Tensor slot_mapping(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLayerNum * kSlotDim)});
  {
    std::vector<int32_t> slots(kLayerNum * kSlotDim);
    for (int l = 0; l < kLayerNum; ++l) {
      slots[l * kSlotDim + 0] = kContextLen0;
      slots[l * kSlotDim + 1] = kContextLen1 + 16;
    }
    MemcpyAsync(slot_mapping.GetPtr<void>(), slots.data(), slots.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // rotary_embedding_pos
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTotalTokens)});
  {
    std::vector<int64_t> pos = {static_cast<int64_t>(kContextLen0), static_cast<int64_t>(kContextLen1)};
    MemcpyAsync(rotary_pos.GetPtr<void>(), pos.data(), pos.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor rotary_mask(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});

  Tensor layer_kv_cache(MemoryLocation::LOCATION_HOST, TYPE_INT64, {4});
  {
    int64_t* meta = layer_kv_cache.GetPtr<int64_t>();
    meta[0] = kMaxBlockNum;
  }

  // layers_block_table
  const int bt_size = kLayerNum * kBatchSize * kMaxBlocksPerSeq;
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(bt_size)});
  {
    std::vector<int32_t> bt(bt_size, 0);
    for (int l = 0; l < kLayerNum; ++l) {
      int base = l * kBatchSize * kMaxBlocksPerSeq;
      bt[base + 0] = 0;
      bt[base + 1] = 1;
      bt[base + kMaxBlocksPerSeq + 0] = 2;
      bt[base + kMaxBlocksPerSeq + 1] = 3;
    }
    MemcpyAsync(block_table.GetPtr<void>(), bt.data(), bt.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [8] q_nope: [tokens, heads, kv_lora_rank + qk_rope_head_dim] holding XBF16 data. The nope region
  // [..., :kv_lora_rank] is the (xbf16) w_uk_t bmm output; the rope tail [..., kv_lora_rank:] is
  // overwritten by RoPE v2. Upload the whole buffer as xbf16 (via device cast) so the nope region
  // carries valid xbf16 values the decode attention will consume.
  Tensor q_nope(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads),
                 static_cast<size_t>(kKvLoraRank + kQkRopeHeadDim)});
  {
    std::vector<float> f(static_cast<size_t>(kTotalTokens) * kNumHeads * (kKvLoraRank + kQkRopeHeadDim));
    for (auto& v : f) v = dist(rng);
    UploadXbf16(context_, xctx, f, q_nope);
  }

  // [9] q_pe carries the RAW (un-roped) q as bf16, laid out [tokens, heads, qk_nope + qk_rope]. RoPE v2
  // reads it as query_in (nope_dim = qk_nope_head_dim, rope_dim = qk_rope_head_dim) and writes the
  // roped rope tail into q_nope's tail as xbf16.
  Tensor q_pe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads), static_cast<size_t>(kRawQHeadDim)});
  {
    std::vector<float> f(static_cast<size_t>(kTotalTokens) * kNumHeads * kRawQHeadDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(q_pe.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  // [10] compressed_kv (bf16) + [11] k_pe (bf16). Concatenated to k_workspace (bf16), RoPE'd in place,
  // then cast+written to the paged cache as xbf16.
  Tensor compressed_kv(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kKvLoraRank)});
  {
    std::vector<float> f(kTotalTokens * kKvLoraRank);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(compressed_kv.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  Tensor k_pe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kQkRopeHeadDim)});
  {
    std::vector<float> f(kTotalTokens * kQkRopeHeadDim);
    for (auto& v : f) v = dist(rng);
    auto bf = ToBf16(f);
    MemcpyAsync(k_pe.GetPtr<void>(), bf.data(), bf.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }

  Tensor ph12(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  Tensor ph13(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});

  Tensor atb_attr(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {2});
  {
    uint64_t* p = atb_attr.GetPtr<uint64_t>();
    p[0] = static_cast<uint64_t>(kSlotDim);
    p[1] = static_cast<uint64_t>(kMaxBlocksPerSeq);
  }

  // Output buffer: XpuPagedMlaAttention writes [tokens, heads, kv_lora_rank] as xbf16.
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTotalTokens), static_cast<size_t>(kNumHeads * kKvLoraRank)});

  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestablePagedMlaAttentionLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  layer.SetCosSinCache(cos_sin_tensor.GetPtr<void>());
  layer.SetFastBf16(true);

  PagedMlaAttentionInputs mla_inputs{};
  mla_inputs.hidden_buffer_1 = &workspace;
  mla_inputs.context_len_host = &context_len_host;
  mla_inputs.k_cache_blocks_base = &k_cache_base;
  mla_inputs.layers_slot_mapping = &slot_mapping;
  mla_inputs.rotary_embedding_pos = &rotary_pos;
  mla_inputs.rotary_embedding_mask = &rotary_mask;
  mla_inputs.layer_kv_cache = &layer_kv_cache;
  mla_inputs.layers_block_table = &block_table;
  mla_inputs.q_nope = &q_nope;
  mla_inputs.q_pe = &q_pe;
  mla_inputs.compressed_kv = &compressed_kv;
  mla_inputs.k_pe = &k_pe;
  mla_inputs.tile_scheduler_metadata = &ph12;
  mla_inputs.num_splits = &ph13;
  mla_inputs.atb_attention_attr = &atb_attr;
  mla_inputs.context_len_device = &context_len_device;
  mla_inputs.valid_batch_host = &valid_batch_host;
  mla_inputs.valid_batch_device = &valid_batch_device;
  mla_inputs.forward_shape = &forward_shape;

  Status status = layer.Forward(mla_inputs, &output);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "PagedMlaAttentionLayer::Forward() (fast) failed: " << status.ToString();
  // Fast path emits xbf16, marked TYPE_FP16 (same 2-byte width) so the downstream w_uv bmm dispatches
  // to the mixed xbf16→bf16 path.
  EXPECT_EQ(output.dtype, TYPE_FP16) << "Fast paged decode output must be marked TYPE_FP16 (xbf16)";

  // ── Self-consistent xbf16 reference ─────────────────────────────────────────
  const int64_t kQHeadDim = kKvLoraRank + kQkRopeHeadDim;  // 576

  // 1) Roped query, decoded as xbf16.
  std::vector<float> h_q_after =
      DownloadXbf16(context_, xctx, q_nope.GetPtr<void>(), static_cast<int64_t>(kTotalTokens) * kNumHeads * kQHeadDim);

  // 2) Gather the context latents (raw 2-byte copy preserves the xbf16 bit pattern), then decode xbf16.
  const int ctx_lens[kBatchSize] = {kContextLen0, kContextLen1};
  std::vector<int32_t> h_gather_lod(kBatchSize + 1, 0);
  for (int b = 0; b < kBatchSize; ++b) h_gather_lod[b + 1] = h_gather_lod[b] + ctx_lens[b];
  const int gather_tokens = h_gather_lod[kBatchSize];

  std::vector<int32_t> h_gather_bt(kBatchSize * kMaxBlocksPerSeq, -1);
  h_gather_bt[0] = 0;
  h_gather_bt[1] = 1;
  h_gather_bt[kMaxBlocksPerSeq + 0] = 2;
  h_gather_bt[kMaxBlocksPerSeq + 1] = 3;

  Tensor gather_lod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  Tensor gather_bt_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                       {static_cast<size_t>(kBatchSize), static_cast<size_t>(kMaxBlocksPerSeq)});
  Tensor gathered_kvc(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(gather_tokens), static_cast<size_t>(kKvLoraRank)});
  Tensor gathered_kpe(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(gather_tokens), static_cast<size_t>(kQkRopeHeadDim)});
  MemcpyAsync(gather_lod_dev.GetPtr<void>(), h_gather_lod.data(), h_gather_lod.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(gather_bt_dev.GetPtr<void>(), h_gather_bt.data(), h_gather_bt.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  int gret = XpuGatherMlaCache<bfloat16, int32_t>(
      xctx, k_cache_base.GetPtr<bfloat16>(), gathered_kvc.GetPtr<bfloat16>(), gathered_kpe.GetPtr<bfloat16>(),
      static_cast<int64_t>(kKvLoraRank), static_cast<int64_t>(kQkRopeHeadDim), h_gather_lod.data(), kBatchSize + 1,
      gather_lod_dev.GetPtr<int32_t>(), gather_bt_dev.GetPtr<int32_t>(), static_cast<int64_t>(kBlockTokenNum),
      static_cast<int64_t>(kMaxBlocksPerSeq));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_EQ(gret, 0) << "XpuGatherMlaCache for xbf16 reference failed, ret=" << gret;

  std::vector<float> h_kvc =
      DownloadXbf16(context_, xctx, gathered_kvc.GetPtr<void>(), static_cast<int64_t>(gather_tokens) * kKvLoraRank);
  std::vector<float> h_kpe =
      DownloadXbf16(context_, xctx, gathered_kpe.GetPtr<void>(), static_cast<int64_t>(gather_tokens) * kQkRopeHeadDim);

  // 3) Naive absorb-form attention, spot-check seq0 head 0.
  const int check_seq = 0;
  const int head = 0;
  const int ctx_len = ctx_lens[check_seq];
  const int lod_base = h_gather_lod[check_seq];
  const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kQkNopeHeadDim + kQkRopeHeadDim));

  std::vector<float> scores(ctx_len);
  for (int t = 0; t < ctx_len; ++t) {
    float dot = 0.0f;
    for (int d = 0; d < kKvLoraRank; ++d) {
      float q_val = h_q_after[(check_seq * kNumHeads + head) * kQHeadDim + d];
      float k_val = h_kvc[(lod_base + t) * kKvLoraRank + d];
      dot += q_val * k_val;
    }
    for (int d = 0; d < kQkRopeHeadDim; ++d) {
      float q_val = h_q_after[(check_seq * kNumHeads + head) * kQHeadDim + kKvLoraRank + d];
      float k_val = h_kpe[(lod_base + t) * kQkRopeHeadDim + d];
      dot += q_val * k_val;
    }
    scores[t] = dot * softmax_scale;
  }
  float max_score = *std::max_element(scores.begin(), scores.end());
  float sum_exp = 0.0f;
  for (int t = 0; t < ctx_len; ++t) {
    scores[t] = std::exp(scores[t] - max_score);
    sum_exp += scores[t];
  }
  for (int t = 0; t < ctx_len; ++t) scores[t] /= sum_exp;

  std::vector<float> ref_out(kKvLoraRank, 0.0f);
  for (int t = 0; t < ctx_len; ++t)
    for (int d = 0; d < kKvLoraRank; ++d) ref_out[d] += scores[t] * h_kvc[(lod_base + t) * kKvLoraRank + d];

  // 4) Decode the xbf16 GPU output and compare.
  std::vector<float> h_out = DownloadXbf16(context_, xctx, output.GetPtr<void>(),
                                           static_cast<int64_t>(kTotalTokens) * kNumHeads * kKvLoraRank);
  int finite_count = 0;
  for (float v : h_out)
    if (std::isfinite(v)) ++finite_count;
  EXPECT_EQ(finite_count, static_cast<int>(h_out.size())) << "Some fast-path output elements are NaN/Inf";

  std::vector<float> gpu_out(kKvLoraRank);
  for (int d = 0; d < kKvLoraRank; ++d) gpu_out[d] = h_out[(check_seq * kNumHeads + head) * kKvLoraRank + d];

  float rel = CpuRelError(ref_out, gpu_out);
  printf(
      "PagedMlaAttention fast-bf16 (xbf16) CPU-ref: seq=%d head=%d ctx_len=%d rel_err=%.4f (ref[0]=%.6f gpu[0]=%.6f)\n",
      check_seq, head, ctx_len, rel, ref_out[0], gpu_out[0]);
  EXPECT_LT(rel, 0.08f) << "Fast xbf16 MLA decode output diverges from the self-consistent xbf16 reference";

  printf("PagedMlaAttention fast-bf16 (xbf16): batch=%d context=[%d,%d] — PASS\n", kBatchSize, kContextLen0,
         kContextLen1);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 8: KunlunMoeLayer W4A8 Layer-Level Forward (Kimi-K2.6 config, ep_size=64)
//
// Exercises the full KunlunMoeLayer::Forward() W4A8 code path using
// Kimi-K2.6 model parameters. The EP kernel (moe_ep_pre_sorted_quant2d)
// requires ep_size>1 and production-scale dimensions to satisfy its
// internal constraints.
//
// 参数选择说明：
//   - hidden_size/inter_size/num_experts_total/topk/scoring_func 必须使用真实模型
//     参数，infer_ops EP quant kernel 对这些维度有未文档化的最低要求，缩小会返回
//     错误码 1（invalid param）。
//   - ep_size 设为 64（2 的幂）以减少 local expert 数（384/64=6），从而控制权重
//     内存（~130MB vs ep_size=8 时 ~1GB）和测试耗时（~2s vs ~16s）。ep_size 只
//     影响权重 batch 维度，不影响 kernel 链路的正确性验证。
//
// Flow: gating(sigmoid+bias) → topk → EpPreSortedQuant2d → W4A8 FC1 →
//       SiluAndMulQuantUnt → W4A8 FC2 → EpFfnPostFusion → output
//
// Verifies: status OK, output finite, output non-zero.
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, MoeW4A8LayerForwardEp8) {
  // ── Config (Kimi-K2.6 W4A8 model parameters) ───────────────────────────────
  // Prefill-sized scratch exceeds P800's L3 capacity and must stay in workspace.
  constexpr int kNumTokens = 2048;
  constexpr int kTopK = 8;
  constexpr int kNumExpertsTotal = 384;  // n_routed_experts (Kimi-K2.6)
  constexpr int kEpSize = 64;            // 2的幂，减少local expert数以控制耗时
  constexpr int kEpRank = 0;
  constexpr int kNumExpertsPerNode = kNumExpertsTotal / kEpSize;  // 6 local experts
  constexpr int kHidden = 7168;
  constexpr int kInter = 2048;  // moe_intermediate_size
  constexpr int kPackedK = kHidden / 2;

  std::mt19937 rng(2024);
  std::uniform_real_distribution<float> fp_dist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> int_dist(-60, 60);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.02f);
  std::uniform_int_distribution<int> nibble_dist(-7, 7);

  // ── Prepare host data ────────────────────────────────────────────────────────
  // hidden_states [m, H] BF16
  std::vector<float> h_hidden(kNumTokens * kHidden);
  for (auto& v : h_hidden) v = fp_dist(rng);
  auto h_hidden_bf16 = ToBf16(h_hidden);

  // gating_output [m, num_experts_total] BF16 — random logits
  std::vector<float> h_gating(kNumTokens * kNumExpertsTotal);
  for (auto& v : h_gating) v = fp_dist(rng);
  auto h_gating_bf16 = ToBf16(h_gating);

  // up_gate_proj_weight [E_local, 2*inter, hidden/2] INT4x2 packed
  std::vector<int8_t> h_w1(kNumExpertsPerNode * 2 * kInter * kPackedK);
  for (auto& v : h_w1) {
    int low = nibble_dist(rng) & 0xF;
    int high = nibble_dist(rng) & 0xF;
    v = static_cast<int8_t>(low | (high << 4));
  }
  // w1 scale [E_local * 2*inter] FP32
  std::vector<float> h_w1_scale(kNumExpertsPerNode * 2 * kInter);
  for (auto& v : h_w1_scale) v = scale_dist(rng);

  // down_proj_weight [E_local, hidden, inter/2] INT4x2 packed
  std::vector<int8_t> h_w2(kNumExpertsPerNode * kHidden * (kInter / 2));
  for (auto& v : h_w2) {
    int low = nibble_dist(rng) & 0xF;
    int high = nibble_dist(rng) & 0xF;
    v = static_cast<int8_t>(low | (high << 4));
  }
  // w2 scale [E_local * hidden] FP32
  std::vector<float> h_w2_scale(kNumExpertsPerNode * kHidden);
  for (auto& v : h_w2_scale) v = scale_dist(rng);

  // ── Upload to device ─────────────────────────────────────────────────────────
  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kNumTokens), static_cast<size_t>(kHidden)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kNumTokens), static_cast<size_t>(kNumExpertsTotal)});
  Tensor w1_tensor(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
      {static_cast<size_t>(kNumExpertsPerNode), static_cast<size_t>(2 * kInter), static_cast<size_t>(kPackedK)});
  Tensor w1_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                         {static_cast<size_t>(kNumExpertsPerNode * 2 * kInter)});
  Tensor w2_tensor(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
      {static_cast<size_t>(kNumExpertsPerNode), static_cast<size_t>(kHidden), static_cast<size_t>(kInter / 2)});
  Tensor w2_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                         {static_cast<size_t>(kNumExpertsPerNode * kHidden)});
  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kNumTokens), static_cast<size_t>(kHidden)});

  MemcpyAsync(hidden_tensor.GetPtr<void>(), h_hidden_bf16.data(), h_hidden_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(gating_tensor.GetPtr<void>(), h_gating_bf16.data(), h_gating_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(w1_tensor.GetPtr<void>(), h_w1.data(), h_w1.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w1_scale_tensor.GetPtr<void>(), h_w1_scale.data(), h_w1_scale.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(w2_tensor.GetPtr<void>(), h_w2.data(), h_w2.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w2_scale_tensor.GetPtr<void>(), h_w2_scale.data(), h_w2_scale.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // Bind weight_scales (W4A8 path reads input_tensors[2].weight_scales / [3].weight_scales)
  w1_tensor.weight_scales = &w1_scale_tensor;
  w2_tensor.weight_scales = &w2_scale_tensor;

  // ── Setup layer ───────────────────────────────────────────────────────────────
  TestableKunlunMoeLayer layer;
  layer.SetupForTest(/*ctx=*/context_, /*dtype=*/TYPE_BF16, /*max_token_num=*/kNumTokens, /*layer_idx=*/0,
                     /*expert_num_per_node=*/kNumExpertsPerNode, /*hidden_size=*/kHidden, /*inter_size=*/kInter,
                     /*topk=*/kTopK, /*is_w4a8_quantized=*/true, /*ep_size=*/kEpSize, /*ep_rank=*/kEpRank,
                     /*scoring_func=*/"sigmoid", /*norm_topk_prob=*/true, /*routed_scaling_factor=*/2.827f,
                     /*num_expert_group=*/1, /*topk_group=*/1, /*use_e_score_correction_bias=*/true);

  // Allocate exactly the reported capacity, plus a guard to detect overruns.
  size_t ws_bytes = layer.GetWorkspaceSize();
  constexpr size_t kGuardBytes = 256;
  auto ws_buffer =
      std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes + kGuardBytes});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws_buffer).OK());
  std::vector<uint8_t> guard(kGuardBytes, 0x5A);
  MemcpyAsync(ws_buffer->GetPtr<uint8_t>() + ws_bytes, guard.data(), kGuardBytes, MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // ── Forward ───────────────────────────────────────────────────────────────────
  //   [0] hidden_states [m, H]
  //   [1] gating_output [m, num_experts_total]
  //   [2] up_gate_proj_weight [E_local, 2*I, H/2] (INT4x2 packed, weight_scales bound)
  //   [3] down_proj_weight [E_local, H, I/2] (INT4x2 packed, weight_scales bound)
  //   [4] expert_map (ignored for kunlun)
  //   [5] e_score_correction_bias [num_experts_total] FP32
  Tensor bias_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kNumExpertsTotal)});
  {
    std::vector<float> h_bias(kNumExpertsTotal);
    for (auto& v : h_bias) v = fp_dist(rng) * 0.1f;
    MemcpyAsync(bias_tensor.GetPtr<void>(), h_bias.data(), h_bias.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
  }
  // eplb_map is ignored on Kunlun; workspace param is unused (buffer carved from workspace_buffer_
  // set via SetWorkspaceBuffer above). e_score_correction_bias is consumed (use_e_score_..._bias=true).
  Tensor eplb_map(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor dummy_ws(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {1});
  std::vector<Tensor> outputs = {output_tensor};

  Status status = layer.Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor, &eplb_map, &outputs[0],
                                &dummy_ws, &bias_tensor);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "KunlunMoeLayer W4A8 ep=8 Forward failed: " << status.ToString();

  // ── Verify output shape ───────────────────────────────────────────────────────
  EXPECT_EQ(outputs[0].shape[0], static_cast<size_t>(kNumTokens));
  EXPECT_EQ(outputs[0].shape[1], static_cast<size_t>(kHidden));

  // ── D2H and verify finite + non-zero ──────────────────────────────────────────
  std::vector<uint16_t> h_out_bf16(kNumTokens * kHidden);
  Memcpy(h_out_bf16.data(), outputs[0].GetPtr<void>(), h_out_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_out = FromBf16(h_out_bf16);

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < act_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(act_out[i])) << "NaN/Inf at output[" << i << "]";
    ++finite_count;
    if (std::fabs(act_out[i]) > 1e-7f) ++nonzero_count;
  }
  EXPECT_EQ(finite_count, kNumTokens * kHidden) << "Output contains NaN/Inf";
  EXPECT_GT(nonzero_count, 0) << "All output elements are zero";

  // Build individually synchronized references, then enqueue changing token
  // counts on one workspace without intervening synchronization. Every result
  // must survive reuse of the scratch by later forwards, including an empty one.
  const std::vector<size_t> token_counts = {1, 63, 0, 32, 64, kNumTokens};
  std::vector<Tensor> queued_outputs;
  std::vector<std::vector<uint16_t>> references;
  queued_outputs.reserve(token_counts.size());
  for (size_t tokens : token_counts) {
    hidden_tensor.shape[0] = tokens;
    gating_tensor.shape[0] = tokens;
    queued_outputs.emplace_back(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                                std::vector<size_t>{std::max(tokens, size_t{1}), kHidden});
    ASSERT_TRUE(layer
                    .Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor, &eplb_map, &queued_outputs.back(),
                             &dummy_ws, &bias_tensor)
                    .OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    references.emplace_back(tokens * kHidden);
    if (tokens != 0) {
      Memcpy(references.back().data(), queued_outputs.back().GetPtr<void>(),
             references.back().size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    }
  }
  for (size_t i = 0; i < token_counts.size(); ++i) {
    hidden_tensor.shape[0] = token_counts[i];
    gating_tensor.shape[0] = token_counts[i];
    ASSERT_TRUE(layer
                    .Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor, &eplb_map, &queued_outputs[i],
                             &dummy_ws, &bias_tensor)
                    .OK());
  }
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  for (size_t i = 0; i < token_counts.size(); ++i) {
    SCOPED_TRACE(token_counts[i]);
    EXPECT_EQ(queued_outputs[i].shape, (std::vector<size_t>{token_counts[i], kHidden}));
    if (token_counts[i] == 0) continue;
    std::vector<uint16_t> actual(references[i].size());
    Memcpy(actual.data(), queued_outputs[i].GetPtr<void>(), actual.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual, references[i]);
  }
  Memcpy(guard.data(), ws_buffer->GetPtr<uint8_t>() + ws_bytes, kGuardBytes, MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(guard, std::vector<uint8_t>(kGuardBytes, 0x5A));

  printf(
      "MoeW4A8LayerForward ep=8: tokens=%d experts_per_node=%d experts_total=%d topk=%d hidden=%d inter=%d finite=%d "
      "nonzero=%d — PASS\n",
      kNumTokens, kNumExpertsPerNode, kNumExpertsTotal, kTopK, kHidden, kInter, finite_count, nonzero_count);
}

// ═══════════════════════════════════════════════════════════════════════════════
// TEST 9: KunlunMoeLayer BF16 Layer-Level Forward (ep_size=1, sanity baseline)
//
// Exercises the BF16 (non-quantized) MoE code path as a baseline sanity check
// using the same test harness. This validates the TestableKunlunMoeLayer setup
// is correct by running a simpler (non-W4A8) path.
// ═══════════════════════════════════════════════════════════════════════════════
TEST_F(KunlunW4A8LayerTest, MoeBf16LayerForwardEp1) {
  constexpr int kNumTokens = 4;
  constexpr int kTopK = 2;
  constexpr int kNumExperts = 4;
  constexpr int kHidden = 64;
  constexpr int kInter = 128;

  std::mt19937 rng(314);
  std::uniform_real_distribution<float> fp_dist(-0.5f, 0.5f);

  std::vector<float> h_hidden(kNumTokens * kHidden);
  for (auto& v : h_hidden) v = fp_dist(rng);
  auto h_hidden_bf16 = ToBf16(h_hidden);

  std::vector<float> h_gating(kNumTokens * kNumExperts);
  for (auto& v : h_gating) v = fp_dist(rng);
  auto h_gating_bf16 = ToBf16(h_gating);

  // BF16 weights [E, 2*inter, hidden], [E, hidden, inter]
  std::vector<float> h_w1(kNumExperts * 2 * kInter * kHidden);
  for (auto& v : h_w1) v = fp_dist(rng) * 0.1f;
  auto h_w1_bf16 = ToBf16(h_w1);

  std::vector<float> h_w2(kNumExperts * kHidden * kInter);
  for (auto& v : h_w2) v = fp_dist(rng) * 0.1f;
  auto h_w2_bf16 = ToBf16(h_w2);

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kNumTokens), static_cast<size_t>(kHidden)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kNumTokens), static_cast<size_t>(kNumExperts)});
  Tensor w1_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                   {static_cast<size_t>(kNumExperts), static_cast<size_t>(2 * kInter), static_cast<size_t>(kHidden)});
  Tensor w2_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                   {static_cast<size_t>(kNumExperts), static_cast<size_t>(kHidden), static_cast<size_t>(kInter)});
  Tensor output_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kNumTokens), static_cast<size_t>(kHidden)});

  MemcpyAsync(hidden_tensor.GetPtr<void>(), h_hidden_bf16.data(), h_hidden_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(gating_tensor.GetPtr<void>(), h_gating_bf16.data(), h_gating_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(w1_tensor.GetPtr<void>(), h_w1_bf16.data(), h_w1_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w2_tensor.GetPtr<void>(), h_w2_bf16.data(), h_w2_bf16.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableKunlunMoeLayer layer;
  layer.SetupForTest(/*ctx=*/context_, /*dtype=*/TYPE_BF16, /*max_token_num=*/kNumTokens, /*layer_idx=*/0,
                     /*expert_num_per_node=*/kNumExperts, /*hidden_size=*/kHidden, /*inter_size=*/kInter,
                     /*topk=*/kTopK, /*is_w4a8_quantized=*/false, /*ep_size=*/1, /*ep_rank=*/0,
                     /*scoring_func=*/"softmax", /*norm_topk_prob=*/false);

  size_t ws_bytes = layer.GetWorkspaceSize();
  auto ws_buffer = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  layer.SetWorkspaceBuffer(ws_buffer);

  Tensor eplb_map(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1});
  Tensor dummy_ws(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {1});
  std::vector<Tensor> outputs = {output_tensor};

  // No e_score bias in the BF16 baseline path (use_e_score_correction_bias=false).
  Status status =
      layer.Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor, &eplb_map, &outputs[0], &dummy_ws);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  ASSERT_TRUE(status.OK()) << "KunlunMoeLayer BF16 ep=1 Forward failed: " << status.ToString();

  EXPECT_EQ(outputs[0].shape[0], static_cast<size_t>(kNumTokens));
  EXPECT_EQ(outputs[0].shape[1], static_cast<size_t>(kHidden));

  std::vector<uint16_t> h_out_bf16(kNumTokens * kHidden);
  Memcpy(h_out_bf16.data(), outputs[0].GetPtr<void>(), h_out_bf16.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  auto act_out = FromBf16(h_out_bf16);

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < act_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(act_out[i])) << "NaN/Inf at output[" << i << "]";
    ++finite_count;
    if (std::fabs(act_out[i]) > 1e-7f) ++nonzero_count;
  }
  EXPECT_EQ(finite_count, kNumTokens * kHidden);
  EXPECT_GT(nonzero_count, 0);

  printf("MoeBf16LayerForward ep=1: tokens=%d experts=%d topk=%d hidden=%d inter=%d finite=%d nonzero=%d — PASS\n",
         kNumTokens, kNumExperts, kTopK, kHidden, kInter, finite_count, nonzero_count);
}

}  // namespace ksana_llm
