/* Copyright 2026 Tencent Inc.  All rights reserved.

 * kunlun_layer_test.cpp — 在 XPU 上通过 KsanaLLM 框架真正调用 Layer::Forward()
 *
 * 这是真正的框架级验证：
 *   DeviceContext 初始化 → Tensor 分配 → AddLayer::Init() → AddLayer::Forward() → 验证
 *
 * 编译：
 *   cd /data/KsanaLLM/build
 *   cmake .. -DWITH_KUNLUN=ON -DWITH_TESTING=ON
 *   make kunlun_layer_test
 *
 * 运行：
 *   ./bin/kunlun_layer_test

==============================================================================*/

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "configure/env_setup.h"
#include "device/common_device.h"
#include "device/device_types.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/argmax.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/activation_layer.h"
#include "layers/add_layer.h"
#include "layers/add_norm_layer.h"
#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/cast_layer.h"
#include "layers/concat_layer.h"
#include "layers/copy_layer.h"
#include "layers/emb_lookup_layer.h"
#include "layers/gather_first_dim_layer.h"
#include "layers/kunlun_moe_layer.h"
#include "layers/layernorm_layer.h"
#include "layers/matmul_layer.h"
#include "layers/mla_output_gate_layer.h"
#include "layers/mul_layer.h"
#include "layers/silu_mul_layer.h"
#include "layers/split_layer.h"
#include "test.h"
#include "utils/logger.h"
#include "utils/status.h"

namespace ksana_llm {

namespace {

// This target uses gtest_main, so inject the defaults normally set by tests/test.cpp
// before any test touches device memory (including CUDA compatibility memset).
class PlatformRuntimeEnv : public testing::Environment {
 public:
  void SetUp() override { SetupDefaultRuntimeEnv(); }
};

const bool kPlatformRuntimeEnvRegistered = [] {
  testing::AddGlobalTestEnvironment(new PlatformRuntimeEnv());
  return true;
}();

}  // namespace

// Test helper: expose protected members for direct setup (bypass Init which needs GlobalContext)
class TestableAddLayer : public AddLayer {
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

// Testable helpers for layers whose Init() requires GlobalContext / parameters.
class TestableMatMulLayer : public MatMulLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableSiluMulLayer : public SiluMulLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableLayernormLayer : public LayernormLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, float eps, NormType norm_type = NormType::RMSNORM) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    rms_norm_eps_ = eps;
    norm_type_ = norm_type;
  }
};

class TestableActivationLayer : public ActivationLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, ActivationType act_type) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    activation_type_ = act_type;
  }
};

class TestableSigmoidLayer : public SigmoidLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableMulLayer : public MulLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableCastLayer : public CastLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableAddNormLayer : public AddNormLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, float eps) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    rms_norm_eps_ = eps;
  }
};

class TestableSplitLayer : public SplitLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableConcatLayer : public ConcatLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, size_t dim) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    concat_dim = dim;
  }
};

class TestableAssembleTokensHiddenLayer : public AssembleTokensHiddenLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableGatherFirstDimLayer : public GatherFirstDimLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

// Qwen3.5 full-attention 的 attn_output_gate（out = x * sigmoid(gate)）。
class TestableMlaOutputGateLayer : public MlaOutputGateLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

class TestableEmbLookupLayer : public EmbLookupLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }

  // LEARNED_ABSOLUTE setup (gpt_moe style): additionally binds the GPT-2 style
  // position table (device pointer) and pre-sizes pos_emb_buffer_ to
  // [max_token_num, pos_hidden], mirroring what Init() does on that path.
  void SetupForTestWithPosition(std::shared_ptr<Context> ctx, DataType dtype, void* pos_weight_device_ptr,
                                size_t pos_num, size_t pos_hidden, size_t max_token_num) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    pos_weight_ = pos_weight_device_ptr;
    pos_num_ = pos_num;
    pos_hidden_ = pos_hidden;
    max_token_num_ = max_token_num;
    pos_emb_buffer_ = std::make_shared<Tensor>();
    pos_emb_buffer_->ReallocateMemory(MemoryLocation::LOCATION_DEVICE, dtype, {max_token_num, pos_hidden});
  }
};

// Testable KunlunMoeLayer for this file. Named differently from the
// TestableKunlunMoeLayer in kunlun_w4a8_layer_test.cpp (both TUs link into the
// same kunlun_layer_test binary) and additionally drives act_type_/is_gated_ so
// the non-gated GELU expert path (gpt_moe) can be exercised.
class KunlunMoeLayerUnderTest : public KunlunMoeLayer {
 public:
  // ep_size/ep_rank default to the single-node (ep=1) case; pass ep_size>1 to drive the
  // expert-parallel kernel chain (XpuMoeEpFfnPreSorted/PostFusion). expert_num_per_node_ is the
  // LOCAL weight batch, so the routing dim (gating width) is expert_num_per_node_ * ep_size.
  // enable_moe_int8 selects the legacy INT8 (W8A8) expert branch; the caller must then pass int8
  // expert weights with weight_scales bound, exactly as GptMoeWeightLoader produces them.
  // is_w8a8_quantized selects the checkpoint-quantized (hy_v3) branch, which the factory turns on
  // for QUANT_W8A8_KLX through MoeLayerParameters::int_weight_dtype; pass the int8 weights built
  // by QuantizeExpertWeightsInt8 below.
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype, size_t max_token_num, size_t expert_num_per_node,
                    size_t hidden_size, size_t inter_size, size_t topk, ActivationType act_type, bool norm_topk_prob,
                    size_t ep_size = 1, size_t ep_rank = 0, bool enable_moe_int8 = false,
                    bool is_w8a8_quantized = false) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
    max_token_num_ = max_token_num;
    layer_idx_ = 0;
    expert_num_per_node_ = expert_num_per_node;
    expert_hidden_size_ = hidden_size;
    expert_inter_size_ = inter_size;
    expert_topk_ = topk;
    norm_topk_prob_ = norm_topk_prob;
    scoring_func_ = "softmax";
    routed_scaling_factor_ = 1.0f;
    num_expert_group_ = 1;
    topk_group_ = 1;
    use_e_score_correction_bias_ = false;
    is_w4a8_quantized_ = false;
    act_type_ = act_type;
    is_gated_ = (act_type == ActivationType::Swiglu);
    ep_size_ = ep_size;
    ep_rank_ = ep_rank;
    expert_num_total_ = expert_num_per_node_ * ep_size_;
    enable_moe_int8_ = enable_moe_int8;
    is_w8a8_quantized_ = is_w8a8_quantized;
  }
};

// Testable CopyLayer: the layer holds no config beyond context_, so SetupForTest only
// binds the device context. Forward() reads its dispatch dtype from the SOURCE tensor
// (not inter_data_type_), so inter_data_type_ is set only to satisfy BaseLayer.
class TestableCopyLayer : public CopyLayer {
 public:
  void SetupForTest(std::shared_ptr<Context> ctx, DataType dtype) {
    context_ = ctx;
    rank_ = 0;
    inter_data_type_ = dtype;
  }
};

// Minimal Context setup for single-card XPU test (no Environment/GlobalContext needed)
class KunlunLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    // Create Context with minimal GlobalContext (tp=1)
    context_ = std::make_shared<Context>();

    // We need a minimal GlobalContext. Use a simple mock approach:
    // GlobalContext needs Environment, but we can work around it by
    // just creating the DeviceContext (which manages streams).
    context_->device = std::make_shared<DeviceContext>(1);

    // Set runtime config
    runtime_config.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config.inter_data_type = TYPE_FP32;
  }

  void TearDown() override {}

 protected:
  RuntimeConfig runtime_config;
  std::shared_ptr<Context> context_{nullptr};
};

TEST_F(KunlunLayerTest, AddLayerTest) {
  constexpr int kDeviceRank = 0;

  // 创建 Tensor（框架自动在 XPU 设备上分配内存）
  Tensor input_a = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 256});
  Tensor input_b = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 256});
  std::vector<Tensor> output(1);
  output[0] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4, 256});

  // 准备 host 数据
  size_t num_elements = 4 * 256;
  std::vector<float> h_a(num_elements), h_b(num_elements);
  for (size_t i = 0; i < num_elements; ++i) {
    h_a[i] = static_cast<float>(i) * 0.01f;
    h_b[i] = 1.0f;
  }

  // H2D 拷贝（通过框架的 MemcpyAsync）
  MemcpyAsync(input_a.GetPtr<void>(), h_a.data(), num_elements * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(input_b.GetPtr<void>(), h_b.data(), num_elements * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // 通过框架调用 AddLayer::Forward()
  // 使用 TestableAddLayer 绕过 Init()（它需要 GlobalContext）
  TestableAddLayer add_layer;
  add_layer.SetupForTest(context_, TYPE_FP32);
  add_layer.Forward(&input_a, &input_b, &output[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // D2H 拷贝验证
  std::vector<float> h_out(num_elements);
  Memcpy(h_out.data(), output[0].GetPtr<void>(), num_elements * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  // 验证
  float max_diff = 0.0f;
  for (size_t i = 0; i < num_elements; ++i) {
    float expected = h_a[i] + h_b[i];
    float diff = std::fabs(h_out[i] - expected);
    if (diff > max_diff) max_diff = diff;
  }
  KLLM_LOG_INFO << "AddLayer::Forward() on XPU: max_diff = " << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── ArgMax precision test ─────────────────────────────────────────────────────
// ArgMax takes Stream& from the framework (not raw XPUStream).
// Construct input with known per-row argmax, verify output matches exactly.
TEST_F(KunlunLayerTest, ArgMaxTest) {
  constexpr int kBatch = 4;
  constexpr int kVocab = 16;

  // Expected argmax per row: spread across range to catch off-by-one bugs.
  const std::vector<int> expected_idx = {0, 5, 10, 15};

  std::vector<float> h_input(kBatch * kVocab, -1.0f);
  for (int b = 0; b < kBatch; ++b) {
    h_input[b * kVocab + expected_idx[b]] = 1.0f;
  }

  Tensor input_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                      {static_cast<size_t>(kBatch), static_cast<size_t>(kVocab)});
  Tensor result_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT32, {static_cast<size_t>(kBatch)});

  Stream& stream = context_->device->GetPrimaryComputeStream();

  MemcpyAsync(input_tensor.GetPtr<void>(), h_input.data(), h_input.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // ArgMax on Kunlun requires xpukernel::Context* (not xdnn::Context*) and a pre-allocated int64 buffer.
  void* raw_xpuctx = context_->device->ext->GetXpuKernelContext(stream.Get());
  Tensor buffer_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kBatch)});

  Status status = ArgMax<float>(input_tensor.GetPtr<float>(), kBatch, kVocab, result_tensor.GetPtr<uint32_t>(), stream,
                                raw_xpuctx, buffer_tensor.GetPtr<void>());
  ASSERT_TRUE(status.OK()) << "ArgMax failed: " << status.ToString();
  StreamSynchronize(stream);

  std::vector<uint32_t> h_result(kBatch);
  Memcpy(h_result.data(), result_tensor.GetPtr<void>(), kBatch * sizeof(uint32_t), MEMCPY_DEVICE_TO_HOST);

  for (int b = 0; b < kBatch; ++b) {
    EXPECT_EQ(static_cast<int>(h_result[b]), expected_idx[b]) << "ArgMax mismatch at batch=" << b;
  }
  KLLM_LOG_INFO << "ArgMax: batch=" << kBatch << " vocab=" << kVocab << " — all indices match";
}

// ── MatMulLayer test ──────────────────────────────────────────────────────────
// Validates y[m,n] = x[m,k] × w^T[n,k] (w stored as [n,k], w_trans=true)
TEST_F(KunlunLayerTest, MatMulLayerTest) {
  constexpr int64_t M = 8;
  constexpr int64_t K = 16;
  constexpr int64_t N = 12;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_x(M * K), h_w(N * K), h_ref(M * N, 0.0f);
  for (auto& v : h_x) v = dist(rng);
  for (auto& v : h_w) v = dist(rng);

  // CPU reference: y[i,j] = sum_l x[i,l] * w[j,l]
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      float s = 0.0f;
      for (int64_t l = 0; l < K; ++l) s += h_x[i * K + l] * h_w[j * K + l];
      h_ref[i * N + j] = s;
    }

  Tensor x_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, K});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {N, K});
  Tensor y_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(x_tensor.GetPtr<void>(), h_x.data(), h_x.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableMatMulLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&x_tensor, &w_tensor, &y_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), y_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "MatMulLayer: M=" << M << " K=" << K << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

TEST_F(KunlunLayerTest, MatMulLayerFp32Output) {
  constexpr int64_t K = 128, N = 32;
  for (DataType dtype : {TYPE_BF16, TYPE_FP16}) {
    for (bool fast_bfp16 : {false, true}) {
      if (dtype == TYPE_FP16 && fast_bfp16) continue;
      for (int64_t M : {1, 7, 129}) {
        SCOPED_TRACE(fmt::format("dtype={} fast_bfp16={} rows={}", dtype, fast_bfp16, M));
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> dist(-255, 255);
        std::vector<float> h_x(M * K), h_w(N * K), h_ref(M * N, 0.0f);
        std::vector<uint16_t> x_bits(M * K), w_bits(N * K);
        // These inputs are exactly representable in both BF16 and FP16.
        auto fill = [&](std::vector<float>& values, std::vector<uint16_t>& bits) {
          for (size_t i = 0; i < values.size(); ++i) {
            values[i] = dist(rng) / 256.0f;
            bits[i] = dtype == TYPE_BF16 ? kunlun_host::Fp32ToHalf<bfloat16>(values[i])
                                         : kunlun_host::Fp32ToHalf<float16>(values[i]);
          }
        };
        fill(h_x, x_bits);
        fill(h_w, w_bits);
        for (int64_t i = 0; i < M; ++i)
          for (int64_t j = 0; j < N; ++j)
            for (int64_t l = 0; l < K; ++l) h_ref[i * N + j] += h_x[i * K + l] * h_w[j * K + l];

        Tensor x(LOCATION_DEVICE, dtype, {static_cast<size_t>(M), K});
        Tensor w(LOCATION_DEVICE, dtype, {N, K});
        Tensor y(LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(M), N});
        Memcpy(x.GetPtr<void>(), x_bits.data(), x_bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
        Memcpy(w.GetPtr<void>(), w_bits.data(), w_bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
        runtime_config.inter_data_type = dtype;
        runtime_config.use_fast_bfp16_fc = fast_bfp16;
        runtime_config.max_step_token_num = M;
        TestableMatMulLayer layer;
        ASSERT_TRUE(layer.Init({}, runtime_config, context_, 0).OK());
        // FP32 output must work without the fast BF16 workspace or weight rewrite.
        for (int pass = 0; pass < 2; ++pass) {
          Status st = layer.Forward(&x, &w, &y);
          ASSERT_TRUE(st.OK()) << st.GetMessage();
          StreamSynchronize(context_->device->GetPrimaryComputeStream());
          EXPECT_EQ(y.dtype, TYPE_FP32);
          EXPECT_EQ(y.shape, (std::vector<size_t>{static_cast<size_t>(M), N}));
          std::vector<float> actual(h_ref.size());
          Memcpy(actual.data(), y.GetPtr<void>(), actual.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
          bool retained_fp32_precision = false;
          for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], h_ref[i], 1e-5f) << "element " << i;
            const float rounded = dtype == TYPE_BF16
                                      ? kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToHalf<bfloat16>(h_ref[i]))
                                      : kunlun_host::HalfToFp32<float16>(kunlun_host::Fp32ToHalf<float16>(h_ref[i]));
            retained_fp32_precision |= std::fabs(actual[i] - rounded) > 1e-4f;
          }
          EXPECT_TRUE(retained_fp32_precision);
        }
        std::vector<uint16_t> actual_weights(w_bits.size());
        Memcpy(actual_weights.data(), w.GetPtr<void>(), actual_weights.size() * sizeof(uint16_t),
               MEMCPY_DEVICE_TO_HOST);
        EXPECT_EQ(actual_weights, w_bits);
      }
    }
  }
}

TEST_F(KunlunLayerTest, MatMulLayerFastBfp16Fc) {
  constexpr int64_t M = 4;
  constexpr int64_t K = 16;
  constexpr int64_t N = 8;

  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> h_x(M * K), h_w(N * K), h_ref(M * N, 0.0f);
  for (auto& v : h_x) v = dist(rng);
  for (auto& v : h_w) v = dist(rng);
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < N; ++j) {
      float s = 0.0f;
      for (int64_t l = 0; l < K; ++l) s += h_x[i * K + l] * h_w[j * K + l];
      h_ref[i * N + j] = s;
    }
  }

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.use_fast_bfp16_fc = true;
  runtime_config.max_step_token_num = static_cast<size_t>(M);
  // Same as KunlunGemmKernelTest.FcFusionXbf16MatchesNaive / yaml parser:
  // XpuFcFusionXbf16 keys on getenv != nullptr (static, first call wins).
  setenv("XSGL_INTERTYPE_BFP16", "1", 1);

  TestableMatMulLayer layer;
  std::vector<std::any> no_params;
  ASSERT_TRUE(layer.Init(no_params, runtime_config, context_, 0).OK());
  // Init sizes workspace from Environment hidden/inter (may be a tiny leftover
  // config). This GEMM is K=16, so size for the actual m*k, not GetWorkspaceSize alone.
  const size_t need_ws =
      static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t) + static_cast<size_t>(M) * sizeof(float);
  const size_t ws_bytes = std::max(layer.GetWorkspaceSize(), need_ws);
  ASSERT_GT(ws_bytes, 0u);
  auto ws = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws).OK());

  namespace xpukernel = xpytorch::xpu::api;
  void* stream_ptr = context_->device->GetPrimaryComputeStream().Get();
  auto* xpuctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream_ptr));

  Tensor x_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, K});
  Tensor w_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {N, K});
  MemcpyAsync(x_fp32.GetPtr<void>(), h_x.data(), h_x.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_fp32.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  Tensor x_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {M, K});
  Tensor w_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {N, K});
  Tensor y_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {M, N});
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, x_fp32.GetPtr<float>(), x_bf16.GetPtr<bfloat16>(), M * K)));
  ASSERT_EQ(0, (XpuCast<float, bfloat16>(xpuctx, w_fp32.GetPtr<float>(), w_bf16.GetPtr<bfloat16>(), N * K)));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  {
    Status st = layer.Forward(&x_bf16, &w_bf16, &y_bf16);
    ASSERT_TRUE(st.OK()) << st.GetMessage();
  }
  {
    Status st = layer.Forward(&x_bf16, &w_bf16, &y_bf16);
    ASSERT_TRUE(st.OK()) << "second forward should reuse converted weight: " << st.GetMessage();
  }
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  Tensor y_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  ASSERT_EQ(0, (XpuCast<bfloat16, float>(xpuctx, y_bf16.GetPtr<bfloat16>(), y_fp32.GetPtr<float>(), M * N)));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), y_fp32.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  for (size_t i = 0; i < h_out.size(); ++i) {
    float abs_err = std::fabs(h_out[i] - h_ref[i]);
    float scale = std::fabs(h_ref[i]) + 1.0f;
    EXPECT_LT(abs_err / scale, 0.35f) << "fast-bfp16 mismatch at " << i;
  }
  unsetenv("XSGL_INTERTYPE_BFP16");
}

TEST_F(KunlunLayerTest, MatMulLayerFastBfp16WorkspaceTooSmall) {
  constexpr int64_t M = 4;
  constexpr int64_t K = 16;
  constexpr int64_t N = 8;
  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.use_fast_bfp16_fc = true;
  runtime_config.max_step_token_num = static_cast<size_t>(M);

  TestableMatMulLayer layer;
  std::vector<std::any> no_params;
  ASSERT_TRUE(layer.Init(no_params, runtime_config, context_, 0).OK());

  Tensor x_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {M, K});
  Tensor w_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {N, K});
  Tensor y_bf16(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {M, N});
  Status st = layer.Forward(&x_bf16, &w_bf16, &y_bf16);
  EXPECT_FALSE(st.OK());
  EXPECT_NE(st.GetMessage().find("workspace too small"), std::string::npos);
}

// ── SiluMulLayer (two-input mode) test ────────────────────────────────────────
// output = silu(input) * gate
TEST_F(KunlunLayerTest, SiluMulLayerTwoInputTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  std::vector<float> h_in(M * N), h_gate(M * N), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);
  for (auto& v : h_gate) v = dist(rng);

  for (size_t i = 0; i < h_in.size(); ++i) {
    float silu = h_in[i] / (1.0f + std::exp(-h_in[i]));
    h_ref[i] = silu * h_gate[i];
  }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor gate_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(gate_tensor.GetPtr<void>(), h_gate.data(), h_gate.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableSiluMulLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&in_tensor, &gate_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "SiluMulLayer(two-input): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-5);
}

// ── SiluMulLayer (row-based split mode) test ──────────────────────────────────
// input [m, 2n] → output[m,n]; output = silu(left) * right
TEST_F(KunlunLayerTest, SiluMulLayerRowBasedTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 16;  // output cols; input cols = 2*N
  constexpr int64_t input_cols = 2 * N;

  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  std::vector<float> h_in(M * input_cols), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);

  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      float left = h_in[i * input_cols + j];
      float right = h_in[i * input_cols + N + j];
      h_ref[i * N + j] = (left / (1.0f + std::exp(-left))) * right;
    }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, input_cols});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableSiluMulLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&in_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "SiluMulLayer(row-based): M=" << M << " N=" << N << " max_diff=" << max_diff;
  // fp32 silu involves exp; XPU math library may differ slightly from host libm.
  EXPECT_LT(max_diff, 2e-5);
}

// ── LayernormLayer (RMSNorm path, no bias) test ───────────────────────────────
TEST_F(KunlunLayerTest, RmsNormLayerTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;
  const float eps = 1e-6f;

  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_in(M * N), h_w(N, 1.0f), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);
  for (int64_t i = 0; i < N; ++i) h_w[i] = 0.5f + 0.01f * static_cast<float>(i);

  for (int64_t i = 0; i < M; ++i) {
    float ms = 0.0f;
    for (int64_t j = 0; j < N; ++j) ms += h_in[i * N + j] * h_in[i * N + j];
    float rms = std::sqrt(ms / static_cast<float>(N) + eps);
    for (int64_t j = 0; j < N; ++j) h_ref[i * N + j] = (h_in[i * N + j] / rms) * h_w[j];
  }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableLayernormLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, eps, NormType::RMSNORM);
  ASSERT_TRUE(layer.Forward(&in_tensor, &w_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "RmsNormLayer: M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

// ── LayernormLayer (LayerNorm path, with bias) test ───────────────────────────
TEST_F(KunlunLayerTest, LayerNormWithBiasTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;
  const float eps = 1e-5f;

  std::mt19937 rng(9);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_in(M * N), h_w(N), h_b(N), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);
  for (int64_t i = 0; i < N; ++i) {
    h_w[i] = 0.5f + 0.01f * static_cast<float>(i);
    h_b[i] = 0.1f * static_cast<float>(i);
  }

  for (int64_t i = 0; i < M; ++i) {
    float mean = 0.0f;
    for (int64_t j = 0; j < N; ++j) mean += h_in[i * N + j];
    mean /= static_cast<float>(N);
    float var = 0.0f;
    for (int64_t j = 0; j < N; ++j) {
      float d = h_in[i * N + j] - mean;
      var += d * d;
    }
    var /= static_cast<float>(N);
    float inv = 1.0f / std::sqrt(var + eps);
    for (int64_t j = 0; j < N; ++j) h_ref[i * N + j] = ((h_in[i * N + j] - mean) * inv) * h_w[j] + h_b[j];
  }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {N});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableLayernormLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, eps, NormType::LAYERNORM);
  ASSERT_TRUE(layer.Forward(&in_tensor, &w_tensor, &out_tensor, &b_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "LayerNorm(with bias): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

// ── ActivationLayer (Gelu) test ────────────────────────────────────────────────
TEST_F(KunlunLayerTest, ActivationGeluTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;

  std::mt19937 rng(3);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  std::vector<float> h_in(M * N), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);

  // gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
  for (size_t i = 0; i < h_in.size(); ++i) {
    float x = h_in[i];
    h_ref[i] = 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
  }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableActivationLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, ActivationType::Gelu);
  ASSERT_TRUE(layer.Forward(&in_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "Activation(Gelu): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

// ── ActivationLayer (Swiglu, two-input) test ──────────────────────────────────
TEST_F(KunlunLayerTest, ActivationSwigluTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;

  std::mt19937 rng(15);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  std::vector<float> h_in(M * N), h_gate(M * N), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);
  for (auto& v : h_gate) v = dist(rng);

  for (size_t i = 0; i < h_in.size(); ++i) {
    float silu = h_in[i] / (1.0f + std::exp(-h_in[i]));
    h_ref[i] = silu * h_gate[i];
  }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor gate_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(gate_tensor.GetPtr<void>(), h_gate.data(), h_gate.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableActivationLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, ActivationType::Swiglu);
  ASSERT_TRUE(layer.Forward(&in_tensor, &out_tensor, &gate_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "Activation(Swiglu): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-5);
}

// ── MulLayer (element-wise) test ─────────────────────────────────────────────
TEST_F(KunlunLayerTest, MulLayerElementwiseTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 64;

  std::mt19937 rng(20);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_a(M * N), h_b(M * N), h_ref(M * N);
  for (size_t i = 0; i < h_a.size(); ++i) {
    h_a[i] = dist(rng);
    h_b[i] = dist(rng);
    h_ref[i] = h_a[i] * h_b[i];
  }

  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(a_tensor.GetPtr<void>(), h_a.data(), h_a.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableMulLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&a_tensor, &b_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "MulLayer(element-wise): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── MulLayer (broadcast [m,1] × [m,n]) test ───────────────────────────────────
TEST_F(KunlunLayerTest, MulLayerBroadcastTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 64;

  std::mt19937 rng(25);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_gate(M, 1.0f), h_data(M * N), h_ref(M * N);
  for (int64_t i = 0; i < M; ++i) h_gate[i] = dist(rng);
  for (auto& v : h_data) v = dist(rng);

  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) h_ref[i * N + j] = h_gate[i] * h_data[i * N + j];

  // input[0] is gate [m,1], input[1] is data [m,n]  (per MulLayer broadcast path)
  Tensor gate_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, 1});
  Tensor data_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(gate_tensor.GetPtr<void>(), h_gate.data(), h_gate.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(data_tensor.GetPtr<void>(), h_data.data(), h_data.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableMulLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&gate_tensor, &data_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "MulLayer(broadcast): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── CastLayer test (bf16 → fp32) ──────────────────────────────────────────────
// CastLayer::ForwardT dispatches by inter_data_type_ which must be FP16/BF16/FP32
// (DISPATCH_BY_3_DTYPE does not support INT32). Cast is always SRC→FP32.
TEST_F(KunlunLayerTest, CastLayerBf16ToFp32Test) {
  constexpr int64_t LEN = 64;

  std::mt19937 rng(88);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

  std::vector<float> h_in_fp32(LEN);
  for (auto& v : h_in_fp32) v = dist(rng);

  // CPU reference: bf16→fp32 is lossy (~7-bit mantissa), so compare against
  // the bf16-truncated value, not the original fp32.
  auto bf16_from_float = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
    // Round-to-nearest-even truncation to bf16 (upper 16 bits)
    uint32_t lsb = (bits >> 16) & 1;
    uint32_t rounding_bias = 0x7FFF + lsb;
    uint32_t rounded = bits + rounding_bias;
    return static_cast<uint16_t>(rounded >> 16);
  };
  auto float_from_bf16 = [](uint16_t bf) -> float {
    uint32_t bits = static_cast<uint32_t>(bf) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
  };

  std::vector<float> h_ref(LEN);
  for (int64_t i = 0; i < LEN; ++i) h_ref[i] = float_from_bf16(bf16_from_float(h_in_fp32[i]));

  // Step 1: Prepare bf16 input on device via XpuCast from fp32
  namespace xpukernel = xpytorch::xpu::api;
  void* stream_ptr = context_->device->GetPrimaryComputeStream().Get();
  auto* xpuctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream_ptr));

  Tensor in_fp32_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {LEN});
  MemcpyAsync(in_fp32_tensor.GetPtr<void>(), h_in_fp32.data(), LEN * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  Tensor in_bf16_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {LEN});
  int ret_cast =
      XpuCast<float, bfloat16>(xpuctx, in_fp32_tensor.GetPtr<float>(), in_bf16_tensor.GetPtr<bfloat16>(), LEN);
  ASSERT_EQ(ret_cast, 0);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // Step 2: Run CastLayer (bf16 → fp32)
  // Typed interface: cast whole input at byte_offset=0. vocab_size/vocab_size_pad
  // are unused by the kunlun impl (length taken from input element count).
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {LEN});

  TestableCastLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  ASSERT_TRUE(layer
                  .Forward(&in_bf16_tensor, /*byte_offset=*/0, /*vocab_size=*/LEN,
                           /*vocab_size_pad=*/LEN, &out_tensor)
                  .OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(LEN);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), LEN * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (int64_t i = 0; i < LEN; ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "CastLayer(bf16→fp32): len=" << LEN << " max_diff=" << max_diff;
  // bf16→fp32 cast is exact (fp32 can represent all bf16 values exactly)
  EXPECT_LT(max_diff, 1e-6);
}

// ── AddNormLayer test (in-place fused add+rmsnorm) ────────────────────────────
// Uses N=128 to match kernel's SIMD alignment requirements (same as
// FusedAddRmsNormTest in kunlun_kernel_test.cpp).
TEST_F(KunlunLayerTest, AddNormLayerTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 128;
  const float eps = 1e-6f;

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_input(M * N), h_residual(M * N), h_w(N, 1.0f), h_ref(M * N);
  for (auto& v : h_input) v = dist(rng);
  for (auto& v : h_residual) v = dist(rng);

  // CPU ref: residual_after_add = input + residual; output = residual_after_add * rms_inv * weight
  // where rms_inv = 1 / sqrt(ss/n + eps)
  // NOTE: must not modify h_residual in-place — it's used for H2D copy below.
  std::vector<float> ref_residual(M * N);
  for (int64_t i = 0; i < M; ++i) {
    float ss = 0.0f;
    for (int64_t j = 0; j < N; ++j) {
      ref_residual[i * N + j] = h_input[i * N + j] + h_residual[i * N + j];
      ss += ref_residual[i * N + j] * ref_residual[i * N + j];
    }
    float rms_inv = 1.0f / std::sqrt(ss / static_cast<float>(N) + eps);
    for (int64_t j = 0; j < N; ++j) h_ref[i * N + j] = ref_residual[i * N + j] * rms_inv * h_w[j];
  }

  Tensor input_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor residual_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {N});

  // H2D: h_residual is the ORIGINAL (unmodified) residual here.
  MemcpyAsync(input_tensor.GetPtr<void>(), h_input.data(), h_input.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(residual_tensor.GetPtr<void>(), h_residual.data(), h_residual.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableAddNormLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, eps);
  ASSERT_TRUE(layer.Forward(&input_tensor, &residual_tensor, &w_tensor, &input_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), input_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "AddNormLayer: M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

// ── SplitLayer test ───────────────────────────────────────────────────────────
// Split input [M, total_cols] into multiple outputs along axis=1
TEST_F(KunlunLayerTest, SplitLayerTest) {
  constexpr int64_t M = 4;
  constexpr int64_t part0_cols = 16;
  constexpr int64_t part1_cols = 24;
  constexpr int64_t total_cols = part0_cols + part1_cols;

  std::mt19937 rng(44);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_in(M * total_cols);
  for (auto& v : h_in) v = dist(rng);

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, total_cols});
  Tensor out0(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, part0_cols});
  Tensor out1(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, part1_cols});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableSplitLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(
      layer.Forward(&in_tensor, {static_cast<size_t>(part0_cols), static_cast<size_t>(part1_cols)}, {&out0, &out1})
          .OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out0(M * part0_cols), h_out1(M * part1_cols);
  Memcpy(h_out0.data(), out0.GetPtr<void>(), h_out0.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  Memcpy(h_out1.data(), out1.GetPtr<void>(), h_out1.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < part0_cols; ++j)
      max_diff = std::max(max_diff, std::fabs(h_out0[i * part0_cols + j] - h_in[i * total_cols + j]));
    for (int64_t j = 0; j < part1_cols; ++j)
      max_diff = std::max(max_diff, std::fabs(h_out1[i * part1_cols + j] - h_in[i * total_cols + part0_cols + j]));
  }
  KLLM_LOG_INFO << "SplitLayer: M=" << M << " cols=[" << part0_cols << "," << part1_cols << "] max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── ConcatLayer test (concat along last dim) ─────────────────────────────────
// Inverse of SplitLayer: two [M, Cx] tensors → [M, Ca+Cb]. ForwardT overwrites
// output->shape/dtype from a, widening concat_dim by b's extent, then XpuConcat
// copies a's columns first and b's columns after.
TEST_F(KunlunLayerTest, ConcatLayerDim1Test) {
  constexpr int64_t M = 4;
  constexpr int64_t Ca = 16;
  constexpr int64_t Cb = 24;
  constexpr int64_t Cout = Ca + Cb;

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_a(M * Ca), h_b(M * Cb);
  for (auto& v : h_a) v = dist(rng);
  for (auto& v : h_b) v = dist(rng);

  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, Ca});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, Cb});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, Cout});

  MemcpyAsync(a_tensor.GetPtr<void>(), h_a.data(), h_a.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableConcatLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, /*dim=*/1);
  ASSERT_TRUE(layer.Forward(&a_tensor, &b_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // ForwardT must have widened the concat dim and kept the rest.
  ASSERT_EQ(out_tensor.shape.size(), 2u);
  EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(M));
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(Cout));

  std::vector<float> h_out(M * Cout);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < Ca; ++j) max_diff = std::max(max_diff, std::fabs(h_out[i * Cout + j] - h_a[i * Ca + j]));
    for (int64_t j = 0; j < Cb; ++j)
      max_diff = std::max(max_diff, std::fabs(h_out[i * Cout + Ca + j] - h_b[i * Cb + j]));
  }
  KLLM_LOG_INFO << "ConcatLayer dim=1: M=" << M << " cols=[" << Ca << "," << Cb << "] max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// Concat along the first dim: stack rows [Ma, N] + [Mb, N] → [Ma+Mb, N].
TEST_F(KunlunLayerTest, ConcatLayerDim0Test) {
  constexpr int64_t Ma = 3;
  constexpr int64_t Mb = 5;
  constexpr int64_t N = 32;
  constexpr int64_t Mout = Ma + Mb;

  std::mt19937 rng(78);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_a(Ma * N), h_b(Mb * N);
  for (auto& v : h_a) v = dist(rng);
  for (auto& v : h_b) v = dist(rng);

  Tensor a_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {Ma, N});
  Tensor b_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {Mb, N});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {Mout, N});

  MemcpyAsync(a_tensor.GetPtr<void>(), h_a.data(), h_a.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(b_tensor.GetPtr<void>(), h_b.data(), h_b.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableConcatLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, /*dim=*/0);
  ASSERT_TRUE(layer.Forward(&a_tensor, &b_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  ASSERT_EQ(out_tensor.shape.size(), 2u);
  EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(Mout));
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(N));

  std::vector<float> h_out(Mout * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (int64_t i = 0; i < Ma * N; ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_a[i]));
  for (int64_t i = 0; i < Mb * N; ++i) max_diff = std::max(max_diff, std::fabs(h_out[Ma * N + i] - h_b[i]));
  KLLM_LOG_INFO << "ConcatLayer dim=0: rows=[" << Ma << "," << Mb << "] N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── AssembleTokensHiddenLayer test ───────────────────────────────────────────
// Gather rows from hidden_states by index → output[num_logits, hidden_size]
TEST_F(KunlunLayerTest, AssembleTokensHiddenLayerTest) {
  constexpr int64_t total_tokens = 16;
  constexpr int64_t hidden_size = 32;
  constexpr int64_t num_logits = 5;

  std::mt19937 rng(55);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_hidden(total_tokens * hidden_size);
  for (auto& v : h_hidden) v = dist(rng);

  // Select indices: spread across the range, including edge values.
  std::vector<int64_t> h_idx = {0, 3, 7, 15, 10};

  // CPU reference
  std::vector<float> h_ref(num_logits * hidden_size);
  for (int64_t i = 0; i < num_logits; ++i) {
    int64_t row = h_idx[i];
    for (int64_t j = 0; j < hidden_size; ++j) h_ref[i * hidden_size + j] = h_hidden[row * hidden_size + j];
  }

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {total_tokens, hidden_size});
  // indices are uint64_t (bit-compatible int64)
  Tensor idx_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {num_logits});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {num_logits, hidden_size});

  MemcpyAsync(hidden_tensor.GetPtr<void>(), h_hidden.data(), h_hidden.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(idx_tensor.GetPtr<void>(), h_idx.data(), h_idx.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableAssembleTokensHiddenLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&hidden_tensor, &idx_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(num_logits * hidden_size);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "AssembleTokensHidden: total=" << total_tokens << " hidden=" << hidden_size
                << " num_logits=" << num_logits << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── EmbLookupLayer test ──────────────────────────────────────────────────────
// Look up token embeddings by id from a weight table.
TEST_F(KunlunLayerTest, EmbLookupLayerTest) {
  constexpr int64_t vocab_size = 16;
  constexpr int64_t hidden_size = 32;
  constexpr int64_t token_num = 5;

  std::mt19937 rng(66);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Build embedding table [vocab_size, hidden_size]
  std::vector<float> h_weight(vocab_size * hidden_size);
  for (auto& v : h_weight) v = dist(rng);

  // Token IDs to look up
  std::vector<int32_t> h_ids = {0, 5, 10, 15, 3};
  std::vector<float> h_ref(token_num * hidden_size);
  for (int64_t i = 0; i < token_num; ++i) {
    int32_t id = h_ids[i];
    for (int64_t j = 0; j < hidden_size; ++j) h_ref[i * hidden_size + j] = h_weight[id * hidden_size + j];
  }

  // Input tensors: [ids, ids_offsets, prefix_offsets, weight, steps]
  // ids_offsets and prefix_offsets are not used by the kunlun impl (only ids + weight).
  // Create minimal dummy tensors for them.
  Tensor ids_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_num});
  Tensor offsets_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor prefix_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {vocab_size, hidden_size});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hidden_size});

  MemcpyAsync(ids_tensor.GetPtr<void>(), h_ids.data(), h_ids.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(weight_tensor.GetPtr<void>(), h_weight.data(), h_weight.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableEmbLookupLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  ASSERT_TRUE(layer.Forward(&ids_tensor, &offsets_tensor, &prefix_tensor, &weight_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(token_num * hidden_size);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "EmbLookup: vocab=" << vocab_size << " hidden=" << hidden_size << " tokens=" << token_num
                << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-6);
}

// ── SigmoidLayer test (in-place) ──────────────────────────────────────────────
TEST_F(KunlunLayerTest, SigmoidLayerTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 64;
  const size_t num_elements = M * N;

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

  std::vector<float> h_in(num_elements), h_ref(num_elements);
  for (size_t i = 0; i < num_elements; ++i) {
    h_in[i] = dist(rng);
    h_ref[i] = 1.0f / (1.0f + std::exp(-h_in[i]));
  }

  // SigmoidLayer operates in-place: output[0] == input[0].
  Tensor data_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  MemcpyAsync(data_tensor.GetPtr<void>(), h_in.data(), num_elements * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableSigmoidLayer layer;
  layer.SetupForTest(context_, TYPE_FP32);
  // Sigmoid operates in-place on the tensor.
  Tensor out_tensor = data_tensor;
  ASSERT_TRUE(layer.Forward(&data_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(num_elements);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), num_elements * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < num_elements; ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "SigmoidLayer: M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-5);
}

// ── GatherFirstDimLayer test ─────────────────────────────────────────────────
// Gather rows from data by int32 indices → output[len, hidden]. This is the op
// behind KUNLUN BatchShared prefix de-dup/restore; it must handle both shrink
// (len < token_num, unique idx) and expand (len > token_num, repeated idx).
TEST_F(KunlunLayerTest, GatherFirstDimLayerTest) {
  // fp32 path: shrink with unique indices.
  {
    constexpr int64_t token_num = 16;
    constexpr int64_t hidden = 32;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_data(token_num * hidden);
    for (auto& v : h_data) v = dist(rng);

    std::vector<int32_t> h_idx = {0, 3, 7, 15, 10};  // unique, len 5 < 16
    const int64_t len = static_cast<int64_t>(h_idx.size());

    std::vector<float> h_ref(len * hidden);
    for (int64_t i = 0; i < len; ++i)
      for (int64_t j = 0; j < hidden; ++j) h_ref[i * hidden + j] = h_data[h_idx[i] * hidden + j];

    Tensor data_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hidden});
    Tensor idx_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(len)});
    Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(len), hidden});
    MemcpyAsync(data_tensor.GetPtr<void>(), h_data.data(), h_data.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(idx_tensor.GetPtr<void>(), h_idx.data(), h_idx.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    TestableGatherFirstDimLayer layer;
    layer.SetupForTest(context_, TYPE_FP32);
    ASSERT_TRUE(layer.Forward(&data_tensor, &idx_tensor, &out_tensor).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(len));
    EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(hidden));
    std::vector<float> h_out(len * hidden);
    Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
    float max_diff = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
    KLLM_LOG_INFO << "GatherFirstDim shrink fp32: max_diff=" << max_diff;
    EXPECT_EQ(max_diff, 0.0f);  // pure copy → exact
  }

  // fp16 path: expand with repeated indices (len > token_num).
  // On Kunlun float16 is int16_t storage; gather is a pure byte-copy that never
  // interprets the values, so we fill raw distinct int16 bit patterns and compare
  // exactly as int16 — no float/half encoding is involved or needed.
  {
    constexpr int64_t token_num = 4;
    constexpr int64_t hidden = 8;
    std::vector<float16> h_data(token_num * hidden);
    for (size_t i = 0; i < h_data.size(); ++i) h_data[i] = static_cast<float16>(i + 1);  // distinct patterns

    std::vector<int32_t> h_idx = {0, 1, 2, 0, 1, 3, 0};  // repeated, len 7 > 4
    const int64_t len = static_cast<int64_t>(h_idx.size());

    std::vector<float16> h_ref(len * hidden);
    for (int64_t i = 0; i < len; ++i)
      for (int64_t j = 0; j < hidden; ++j) h_ref[i * hidden + j] = h_data[h_idx[i] * hidden + j];

    Tensor data_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {token_num, hidden});
    Tensor idx_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(len)});
    Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(len), hidden});
    MemcpyAsync(data_tensor.GetPtr<void>(), h_data.data(), h_data.size() * sizeof(float16), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(idx_tensor.GetPtr<void>(), h_idx.data(), h_idx.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    TestableGatherFirstDimLayer layer;
    layer.SetupForTest(context_, TYPE_FP16);
    ASSERT_TRUE(layer.Forward(&data_tensor, &idx_tensor, &out_tensor).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(len));
    std::vector<float16> h_out(len * hidden);
    Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float16), MEMCPY_DEVICE_TO_HOST);
    int mismatches = 0;
    for (size_t i = 0; i < h_out.size(); ++i)
      if (h_out[i] != h_ref[i]) ++mismatches;
    KLLM_LOG_INFO << "GatherFirstDim expand fp16: mismatches=" << mismatches;
    EXPECT_EQ(mismatches, 0);  // pure copy → exact bit match
  }

  // Empty-index path: len == 0 → OK, output shape {0, hidden}, no kernel launch.
  {
    constexpr int64_t token_num = 4;
    constexpr int64_t hidden = 8;
    Tensor data_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hidden});
    Tensor idx_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0});
    Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hidden});

    TestableGatherFirstDimLayer layer;
    layer.SetupForTest(context_, TYPE_FP32);
    ASSERT_TRUE(layer.Forward(&data_tensor, &idx_tensor, &out_tensor).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    EXPECT_EQ(out_tensor.shape[0], 0u);
    EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(hidden));
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Coverage-gap tests (added):
//   emb_lookup_layer.cpp       — LEARNED_ABSOLUTE position-add path + BF16 lookup
//   gather_first_dim_layer.cpp — BF16 (production dtype) gather
//   kunlun_moe_layer.cpp       — numerical-correctness tests (routing × activation
//                                × dtype), plus the zero-token early return
//   layernorm_layer.cpp        — weight-only (bias-less) LayerNorm + unsupported
//                                paths returning RET_RUNTIME_FAILED
// ═══════════════════════════════════════════════════════════════════════════════

namespace {

// Per-token gating logits: random permutation of evenly spaced base values plus
// small jitter. The 0.4 spacing is far above bf16 resolution (~0.008 at |x|≈1),
// so the softmax top-k SET is identical between the fp32 CPU reference and the
// (possibly bf16-rounded) device routing — and the weighted-sum reference is
// order-invariant, so only the set matters.
std::vector<float> MakeSeparatedGating(std::mt19937& rng, int64_t m, int64_t e_total) {
  std::vector<float> gating(m * e_total);
  std::uniform_real_distribution<float> jitter(-0.03f, 0.03f);
  const float denom = static_cast<float>(std::max<int64_t>(e_total - 1, 1));
  for (int64_t t = 0; t < m; ++t) {
    std::vector<int> perm(e_total);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int64_t e = 0; e < e_total; ++e) {
      const float base = -0.6f + 1.2f * static_cast<float>(perm[e]) / denom;
      gating[t * e_total + e] = base + jitter(rng);
    }
  }
  return gating;
}

// CPU routing reference: per-token softmax → top-k → optional renormalize.
void MoeSoftmaxTopkRef(const std::vector<float>& gating, int64_t m, int64_t e_total, int64_t topk, bool renorm,
                       std::vector<float>& scores, std::vector<int>& experts) {
  scores.assign(m * topk, 0.0f);
  experts.assign(m * topk, 0);
  for (int64_t t = 0; t < m; ++t) {
    const float* g = gating.data() + t * e_total;
    const float max_logit = *std::max_element(g, g + e_total);
    std::vector<float> prob(e_total);
    float denom = 0.0f;
    for (int64_t e = 0; e < e_total; ++e) {
      prob[e] = std::exp(g[e] - max_logit);
      denom += prob[e];
    }
    for (auto& p : prob) p /= denom;
    std::vector<int> order(e_total);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prob[a] > prob[b]; });
    float topk_sum = 0.0f;
    for (int64_t k = 0; k < topk; ++k) topk_sum += prob[order[k]];
    for (int64_t k = 0; k < topk; ++k) {
      experts[t * topk + k] = order[k];
      scores[t * topk + k] = renorm ? prob[order[k]] / topk_sum : prob[order[k]];
    }
  }
}

// CPU reference of one expert FFN. gated=true: w1 is [2I, H] fused gate|up and
// the activation is silu(gate)*up (matching XpuSwiglu's [gate|up] row layout);
// gated=false: w1 is [I, H] single up-projection with erf-based GELU.
std::vector<float> MoeExpertFfnRef(const float* x, const float* w1, const float* w2, int64_t hidden, int64_t inter,
                                   bool gated) {
  const int64_t fc1_dim = gated ? 2 * inter : inter;
  std::vector<float> fc1(fc1_dim, 0.0f);
  for (int64_t j = 0; j < fc1_dim; ++j)
    for (int64_t h = 0; h < hidden; ++h) fc1[j] += x[h] * w1[j * hidden + h];

  std::vector<float> act(inter);
  for (int64_t j = 0; j < inter; ++j) {
    if (gated) {
      const float gate = fc1[j];
      const float up = fc1[inter + j];
      act[j] = (gate / (1.0f + std::exp(-gate))) * up;
    } else {
      const float v = fc1[j];
      act[j] = 0.5f * v * (1.0f + std::erf(v / std::sqrt(2.0f)));
    }
  }

  std::vector<float> out(hidden, 0.0f);
  for (int64_t h = 0; h < hidden; ++h)
    for (int64_t j = 0; j < inter; ++j) out[h] += act[j] * w2[h * inter + j];
  return out;
}

// Quantize a merged expert weight [rows, cols] to INT8 exactly as the w8a8_int8 checkpoint stores
// it: one scale per output channel (row), scale = row_absmax / 127, q = round(w / scale) clamped
// to [-127, 127]. `kernel_scales` receives the max-abs form (row_absmax) that W8A8KlxMethod binds
// to the weight for the Kunlun kernels.
void QuantizeWeightPerChannelInt8(const std::vector<float>& w, int64_t rows, int64_t cols, std::vector<int8_t>& q,
                                  std::vector<float>& kernel_scales) {
  q.resize(static_cast<size_t>(rows * cols));
  kernel_scales.resize(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int64_t c = 0; c < cols; ++c) {
      max_abs = std::max(max_abs, std::fabs(w[r * cols + c]));
    }
    kernel_scales[r] = max_abs;
    const float denom = (max_abs > 0.0f) ? max_abs : 1.0f;
    for (int64_t c = 0; c < cols; ++c) {
      const int64_t quantized = static_cast<int64_t>(std::lround(w[r * cols + c] / denom * 127.0f));
      q[r * cols + c] = static_cast<int8_t>(std::max<int64_t>(-127, std::min<int64_t>(127, quantized)));
    }
  }
}

// Full CPU MoE reference: softmax routing (optionally renormalized) + per-expert
// FFN + weighted sum. Mirrors the ep_size=1 non-quantized path of
// KunlunMoeLayer::ForwardT (XpuMoeSoftmaxTopk[Norm] → FfnPreSorted → FcFusion →
// SwiGLU/GELU → FcFusion → FfnPostFusionF32Score).
std::vector<float> MoeForwardRef(const std::vector<float>& hidden, const std::vector<float>& gating,
                                 const std::vector<float>& w1, const std::vector<float>& w2, int64_t m,
                                 int64_t hidden_size, int64_t inter_size, int64_t expert_num, int64_t topk, bool renorm,
                                 bool gated) {
  std::vector<float> scores;
  std::vector<int> experts;
  MoeSoftmaxTopkRef(gating, m, expert_num, topk, renorm, scores, experts);

  const int64_t fc1_dim = gated ? 2 * inter_size : inter_size;
  std::vector<float> out(m * hidden_size, 0.0f);
  for (int64_t t = 0; t < m; ++t) {
    for (int64_t k = 0; k < topk; ++k) {
      const int64_t e = experts[t * topk + k];
      const float* w1_e = w1.data() + e * fc1_dim * hidden_size;
      const float* w2_e = w2.data() + e * hidden_size * inter_size;
      std::vector<float> expert_out =
          MoeExpertFfnRef(hidden.data() + t * hidden_size, w1_e, w2_e, hidden_size, inter_size, gated);
      for (int64_t h = 0; h < hidden_size; ++h) out[t * hidden_size + h] += scores[t * topk + k] * expert_out[h];
    }
  }
  return out;
}

// Shared driver for the KunlunMoeLayer numerical tests (softmax routing, ep=1,
// non-quantized experts, dims matching the known-working MoeBf16LayerForwardEp1
// sanity test). ASSERTs inside require the void return type.
void RunMoeNumericalScenario(const std::shared_ptr<Context>& context, DataType dtype, bool renorm, bool gated,
                             float rel_tol, uint32_t seed) {
  constexpr int64_t kM = 8;
  constexpr int64_t kH = 64;
  constexpr int64_t kI = 128;
  constexpr int64_t kE = 4;
  constexpr int64_t kK = 2;
  const int64_t fc1_dim = gated ? 2 * kI : kI;
  const bool is_half = (dtype == TYPE_BF16 || dtype == TYPE_FP16);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_hidden(kM * kH);
  for (auto& v : h_hidden) v = dist(rng);
  std::vector<float> h_gating = MakeSeparatedGating(rng, kM, kE);
  std::vector<float> h_w1(kE * fc1_dim * kH);
  for (auto& v : h_w1) v = dist(rng);
  std::vector<float> h_w2(kE * kH * kI);
  for (auto& v : h_w2) v = dist(rng);

  const std::vector<float> h_ref = MoeForwardRef(h_hidden, h_gating, h_w1, h_w2, kM, kH, kI, kE, kK, renorm, gated);

  // For half precision (bf16/fp16) the host payload is truncated to the device dtype first (matching
  // how the device reads it); the fp32 reference above stays the single source of truth and only the
  // tolerance differs. bf16 has ~7-bit mantissa, fp16 ~10-bit.
  auto to_half_bits = [&](const std::vector<float>& v) {
    std::vector<uint16_t> bits(v.size());
    if (dtype == TYPE_BF16) {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<bfloat16>(v[i]);
    } else {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<float16>(v[i]);
    }
    return bits;
  };
  auto upload = [&](Tensor& t, const std::vector<float>& v) {
    if (is_half) {
      const auto bits = to_half_bits(v);
      MemcpyAsync(t.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                  context->device->GetMemoryManageStream());
    } else {
      MemcpyAsync(t.GetPtr<void>(), v.data(), v.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                  context->device->GetMemoryManageStream());
    }
  };

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kE)});
  Tensor w1_tensor(MemoryLocation::LOCATION_DEVICE, dtype,
                   {static_cast<size_t>(kE), static_cast<size_t>(fc1_dim), static_cast<size_t>(kH)});
  Tensor w2_tensor(MemoryLocation::LOCATION_DEVICE, dtype,
                   {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kH)});

  upload(hidden_tensor, h_hidden);
  upload(gating_tensor, h_gating);
  upload(w1_tensor, h_w1);
  upload(w2_tensor, h_w2);
  StreamSynchronize(context->device->GetMemoryManageStream());

  KunlunMoeLayerUnderTest layer;
  layer.SetupForTest(context, dtype, /*max_token_num=*/kM, /*expert_num_per_node=*/kE, /*hidden_size=*/kH,
                     /*inter_size=*/kI, /*topk=*/kK, gated ? ActivationType::Swiglu : ActivationType::Gelu,
                     /*norm_topk_prob=*/renorm);
  const size_t ws_bytes = layer.GetWorkspaceSize();
  ASSERT_GT(ws_bytes, 0u);
  auto ws_buffer = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws_buffer).OK());

  // Reuse the same slices across prefill/decode sizes, then grow the shared tensor
  // without rebinding it. Every output must still match the corresponding CPU rows.
  for (const int64_t token_count : {kM, int64_t{3}, int64_t{1}, kM}) {
    if (token_count == 1) {
      ws_buffer->ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {ws_bytes + 256});
    }
    hidden_tensor.shape[0] = static_cast<size_t>(token_count);
    gating_tensor.shape[0] = static_cast<size_t>(token_count);
    // eplb_map / the workspace argument are unused by the kunlun impl (workspace
    // is carved from the buffer bound via SetWorkspaceBuffer).
    ASSERT_TRUE(layer
                    .Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor,
                             /*eplb_map=*/nullptr, &out_tensor, /*workspace=*/nullptr)
                    .OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());

    EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(token_count));
    EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(kH));
    EXPECT_EQ(out_tensor.dtype, dtype);

    std::vector<float> h_out(token_count * kH);
    if (is_half) {
      std::vector<uint16_t> h_out_bits(token_count * kH);
      Memcpy(h_out_bits.data(), out_tensor.GetPtr<void>(), h_out_bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
      if (dtype == TYPE_BF16) {
        for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<bfloat16>(h_out_bits[i]);
      } else {
        for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<float16>(h_out_bits[i]);
      }
    } else {
      Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
    }

    // Scaled error: rel_tol relative to |ref| with an absolute floor (outputs are
    // O(0.1–2)). fp32 only pays for accumulation order (~1e-6); bf16/fp16 additionally
    // pay for the fc1/act/fc2 intermediate roundings (bf16 ~2-3%, fp16 tighter); gelu's
    // looser budget also covers a possible tanh-approximation inside XpuGatedGelu.
    const char* dtype_name = (dtype == TYPE_BF16) ? "bf16" : (dtype == TYPE_FP16) ? "fp16" : "fp32";
    float max_scaled_diff = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) {
      const float diff = std::fabs(h_out[i] - h_ref[i]);
      max_scaled_diff = std::max(max_scaled_diff, diff / (std::fabs(h_ref[i]) + 0.5f));
    }
    KLLM_LOG_INFO << "KunlunMoeLayer(" << dtype_name << ", " << (gated ? "swiglu" : "gelu") << ", renorm=" << renorm
                  << ", tokens=" << token_count << "): max_scaled_diff=" << max_scaled_diff;
    EXPECT_LT(max_scaled_diff, rel_tol);
  }
}

// Functional driver for the expert-parallel (ep_size>1) KunlunMoeLayer path. Unlike the ep=1 case,
// ep>1 cannot be numerically verified on a single physical card: only the LOCAL rank's experts have
// weights, so tokens routed to non-local experts are dropped by XpuMoeEpFfnPreSorted (in a real
// deployment they cross ranks via all-to-all). We therefore drive the full EP kernel chain
// (softmax topk over E_total → EP pre-sort → FC1 → act → FC2 → EP post-fusion) and assert the output
// is finite and non-trivial (not all-zero), mirroring the ep=64 W4A8 functional test but for the
// NON-quantized bf16/fp16 path. gated=true → SwiGLU (w1 [E,2I,H]); gated=false → GELU (w1 [E,I,H]).
// w8a8=true drives the checkpoint-quantized (hy_v3) gated chain instead, with INT8 experts and
// per-channel max-abs scales, so the EP pre-sort/quant fusion kernel is covered as well.
void RunMoeEpFunctionalScenario(const std::shared_ptr<Context>& context, DataType dtype, bool gated, size_t ep_size,
                                uint32_t seed, bool w8a8 = false, int64_t inter_size = 0) {
  const int64_t kM = w8a8 ? 64 : 16;
  // XpuMoeEpPreSortedQuant2d requires a quantization width aligned to 512.
  const int64_t kH = w8a8 ? 512 : 128;
  const int64_t kI = inter_size > 0 ? inter_size : (w8a8 ? 512 : 256);
  constexpr int64_t kE_local = 4;  // local experts per node (weight batch)
  constexpr int64_t kK = 2;
  const int64_t E_total = kE_local * static_cast<int64_t>(ep_size);  // routing dim (gating width)
  const int64_t fc1_dim = gated ? 2 * kI : kI;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_hidden(kM * kH);
  for (auto& v : h_hidden) v = dist(rng);
  // Separated gating over ALL routed experts so the top-k set is stable; with ep_size local experts
  // covering the low half of the id range, enough tokens route locally to keep the output non-zero.
  std::vector<float> h_gating = MakeSeparatedGating(rng, kM, E_total);
  std::vector<float> h_w1(kE_local * fc1_dim * kH);
  for (auto& v : h_w1) v = dist(rng) * 0.1f;
  std::vector<float> h_w2(kE_local * kH * kI);
  for (auto& v : h_w2) v = dist(rng) * 0.1f;

  std::vector<int8_t> h_w1_q;
  std::vector<float> h_w1_scale;
  std::vector<int8_t> h_w2_q;
  std::vector<float> h_w2_scale;
  if (w8a8) {
    QuantizeWeightPerChannelInt8(h_w1, kE_local * fc1_dim, kH, h_w1_q, h_w1_scale);
    QuantizeWeightPerChannelInt8(h_w2, kE_local * kH, kI, h_w2_q, h_w2_scale);
  }

  auto to_half_bits = [&](const std::vector<float>& v) {
    std::vector<uint16_t> bits(v.size());
    if (dtype == TYPE_BF16) {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<bfloat16>(v[i]);
    } else {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<float16>(v[i]);
    }
    return bits;
  };
  auto upload = [&](Tensor& t, const std::vector<float>& v) {
    const auto bits = to_half_bits(v);
    MemcpyAsync(t.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context->device->GetMemoryManageStream());
    StreamSynchronize(context->device->GetMemoryManageStream());
  };

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(E_total)});
  Tensor w1_tensor;
  Tensor w2_tensor;
  Tensor w1_scale_tensor;
  Tensor w2_scale_tensor;
  const DataType weight_dtype = w8a8 ? TYPE_INT8 : dtype;
  w1_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, weight_dtype,
                     {static_cast<size_t>(kE_local), static_cast<size_t>(fc1_dim), static_cast<size_t>(kH)});
  w2_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, weight_dtype,
                     {static_cast<size_t>(kE_local), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kH)});

  upload(hidden_tensor, h_hidden);
  upload(gating_tensor, h_gating);
  if (w8a8) {
    // The kernels take the max-abs scale, i.e. checkpoint scale * 127.
    w1_scale_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE_local * fc1_dim)});
    w2_scale_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE_local * kH)});
    MemcpyAsync(w1_tensor.GetPtr<void>(), h_w1_q.data(), h_w1_q.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
                context->device->GetMemoryManageStream());
    MemcpyAsync(w2_tensor.GetPtr<void>(), h_w2_q.data(), h_w2_q.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
                context->device->GetMemoryManageStream());
    MemcpyAsync(w1_scale_tensor.GetPtr<void>(), h_w1_scale.data(), h_w1_scale.size() * sizeof(float),
                MEMCPY_HOST_TO_DEVICE, context->device->GetMemoryManageStream());
    MemcpyAsync(w2_scale_tensor.GetPtr<void>(), h_w2_scale.data(), h_w2_scale.size() * sizeof(float),
                MEMCPY_HOST_TO_DEVICE, context->device->GetMemoryManageStream());
    w1_tensor.weight_scales = &w1_scale_tensor;
    w2_tensor.weight_scales = &w2_scale_tensor;
  } else {
    upload(w1_tensor, h_w1);
    upload(w2_tensor, h_w2);
  }
  StreamSynchronize(context->device->GetMemoryManageStream());

  KunlunMoeLayerUnderTest layer;
  layer.SetupForTest(context, dtype, /*max_token_num=*/kM, /*expert_num_per_node=*/kE_local, /*hidden_size=*/kH,
                     /*inter_size=*/kI, /*topk=*/kK, gated ? ActivationType::Swiglu : ActivationType::Gelu,
                     /*norm_topk_prob=*/true, /*ep_size=*/ep_size, /*ep_rank=*/0,
                     /*enable_moe_int8=*/false, /*is_w8a8_quantized=*/w8a8);
  const size_t ws_bytes = layer.GetWorkspaceSize();
  ASSERT_GT(ws_bytes, 0u);
  auto ws_buffer = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws_buffer).OK());

  const Status forward_status = layer.Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor,
                                              /*eplb_map=*/nullptr, &out_tensor, /*workspace=*/nullptr);
  ASSERT_TRUE(forward_status.OK()) << forward_status.ToString();
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(kM));
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(kH));
  EXPECT_EQ(out_tensor.dtype, dtype);

  std::vector<uint16_t> h_out_bits(kM * kH);
  Memcpy(h_out_bits.data(), out_tensor.GetPtr<void>(), h_out_bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  std::vector<float> h_out(kM * kH);
  if (dtype == TYPE_BF16) {
    for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<bfloat16>(h_out_bits[i]);
  } else {
    for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<float16>(h_out_bits[i]);
  }

  int finite_count = 0, nonzero_count = 0;
  for (size_t i = 0; i < h_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    ++finite_count;
    if (std::fabs(h_out[i]) > 1e-6f) ++nonzero_count;
  }
  const char* dtype_name = (dtype == TYPE_BF16) ? "bf16" : "fp16";
  KLLM_LOG_INFO << "KunlunMoeLayer EP(" << dtype_name << ", " << (gated ? "swiglu" : "gelu") << ", ep_size=" << ep_size
                << ", E_total=" << E_total << "): finite=" << finite_count << " nonzero=" << nonzero_count;
  EXPECT_EQ(finite_count, static_cast<int>(kM * kH));
  EXPECT_GT(nonzero_count, 0);
}

// INT8 (W8A8) expert driver — the KunlunMoeLayer::ForwardT INT8 branch, which the non-quantized
// drivers above never reach. Two conditions switch it on: RuntimeConfig::enable_moe_int8 (here
// enable_moe_int8_ via SetupForTest) and int8 expert weights with weight_scales bound. The weights are
// quantized exactly the way GptMoeWeightLoader does it at load time — per-output-channel scales over
// the flattened [E*n, k] view of the merged expert tensor — so this covers the loader's contract too.
// Only ep=1 non-gated GELU is supported on that path, so gated is fixed to false.
void RunMoeInt8NumericalScenario(const std::shared_ptr<Context>& context, DataType dtype, float rel_tol,
                                 uint32_t seed) {
  constexpr int64_t kM = 8;
  constexpr int64_t kH = 64;
  constexpr int64_t kI = 128;
  constexpr int64_t kE = 4;
  constexpr int64_t kK = 2;
  constexpr bool gated = false;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_hidden(kM * kH);
  for (auto& v : h_hidden) v = dist(rng);
  std::vector<float> h_gating = MakeSeparatedGating(rng, kM, kE);
  std::vector<float> h_w1(kE * kI * kH);  // non-gated: FC1 is a single [I, H] up-projection
  for (auto& v : h_w1) v = dist(rng);
  std::vector<float> h_w2(kE * kH * kI);
  for (auto& v : h_w2) v = dist(rng);

  // The reference stays the fp32 chain over the ORIGINAL weights; the tolerance absorbs the int8 round
  // trips (activation quant, weight quant, and the FC1-output quant before FC2) plus the half rounding.
  const std::vector<float> h_ref =
      MoeForwardRef(h_hidden, h_gating, h_w1, h_w2, kM, kH, kI, kE, kK, /*renorm=*/true, gated);

  auto to_half_bits = [&](const std::vector<float>& v) {
    std::vector<uint16_t> bits(v.size());
    if (dtype == TYPE_BF16) {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<bfloat16>(v[i]);
    } else {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<float16>(v[i]);
    }
    return bits;
  };
  auto upload = [&](Tensor& t, const std::vector<float>& v) {
    const auto bits = to_half_bits(v);
    MemcpyAsync(t.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context->device->GetMemoryManageStream());
  };

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kE)});
  Tensor w1_tensor(MemoryLocation::LOCATION_DEVICE, dtype,
                   {static_cast<size_t>(kE), static_cast<size_t>(kI), static_cast<size_t>(kH)});
  Tensor w2_tensor(MemoryLocation::LOCATION_DEVICE, dtype,
                   {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor w1_int8_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                        {static_cast<size_t>(kE), static_cast<size_t>(kI), static_cast<size_t>(kH)});
  Tensor w2_int8_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                        {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor w1_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE * kI)});
  Tensor w2_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE * kH)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(kM), static_cast<size_t>(kH)});

  upload(hidden_tensor, h_hidden);
  upload(gating_tensor, h_gating);
  upload(w1_tensor, h_w1);
  upload(w2_tensor, h_w2);
  StreamSynchronize(context->device->GetMemoryManageStream());

  auto* xdnn_ctx =
      static_cast<xdnn::Context*>(context->device->ext->GetXdnnContext(context->device->GetMemoryManageStream().Get()));
  // Mirrors GptMoeWeightLoader's QuantizeWeightToInt8: rows = product of the leading dims, cols = k.
  auto quantize_weight = [&](Tensor& src, Tensor& dst_q, Tensor& dst_scale, int64_t rows, int64_t cols) {
    if (dtype == TYPE_BF16) {
      ASSERT_EQ(0, (XpuPerTokenQuantInt8<bfloat16>(xdnn_ctx, src.GetPtr<bfloat16>(), dst_q.GetPtr<int8_t>(),
                                                   dst_scale.GetPtr<float>(), rows, cols)));
    } else {
      ASSERT_EQ(0, (XpuPerTokenQuantInt8<float16>(xdnn_ctx, src.GetPtr<float16>(), dst_q.GetPtr<int8_t>(),
                                                  dst_scale.GetPtr<float>(), rows, cols)));
    }
  };
  quantize_weight(w1_tensor, w1_int8_tensor, w1_scale_tensor, kE * kI, kH);
  quantize_weight(w2_tensor, w2_int8_tensor, w2_scale_tensor, kE * kH, kI);
  // The quantization above is enqueued on the memory-manage stream (GetXdnnContext re-points the
  // per-device context at the stream it is handed), so drain THAT stream before Forward reads the int8
  // weights on the primary compute stream.
  StreamSynchronize(context->device->GetMemoryManageStream());

  // The int8 weight dtype plus the bound scales are what make ForwardT take its INT8 branch.
  w1_int8_tensor.weight_scales = &w1_scale_tensor;
  w2_int8_tensor.weight_scales = &w2_scale_tensor;

  KunlunMoeLayerUnderTest layer;
  layer.SetupForTest(context, dtype, /*max_token_num=*/kM, /*expert_num_per_node=*/kE, /*hidden_size=*/kH,
                     /*inter_size=*/kI, /*topk=*/kK, ActivationType::Gelu, /*norm_topk_prob=*/true, /*ep_size=*/1,
                     /*ep_rank=*/0, /*enable_moe_int8=*/true);
  const size_t ws_bytes = layer.GetWorkspaceSize();
  ASSERT_GT(ws_bytes, 0u);
  auto ws_buffer = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws_buffer).OK());

  ASSERT_TRUE(layer
                  .Forward(&hidden_tensor, &gating_tensor, &w1_int8_tensor, &w2_int8_tensor,
                           /*eplb_map=*/nullptr, &out_tensor, /*workspace=*/nullptr)
                  .OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(kM));
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(kH));
  EXPECT_EQ(out_tensor.dtype, dtype);

  std::vector<uint16_t> h_out_bits(kM * kH);
  Memcpy(h_out_bits.data(), out_tensor.GetPtr<void>(), h_out_bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  std::vector<float> h_out(kM * kH);
  if (dtype == TYPE_BF16) {
    for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<bfloat16>(h_out_bits[i]);
  } else {
    for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<float16>(h_out_bits[i]);
  }

  const char* dtype_name = (dtype == TYPE_BF16) ? "bf16" : "fp16";
  float max_scaled_diff = 0.0f;
  int nonzero_ref = 0;
  for (size_t i = 0; i < h_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    const float diff = std::fabs(h_out[i] - h_ref[i]);
    max_scaled_diff = std::max(max_scaled_diff, diff / (std::fabs(h_ref[i]) + 0.5f));
    if (std::fabs(h_ref[i]) > 1e-4f) ++nonzero_ref;
  }
  KLLM_LOG_INFO << "KunlunMoeLayer INT8(" << dtype_name << ", gelu, ep=1): max_scaled_diff=" << max_scaled_diff;
  // Guard against a degenerate pass: the reference must actually be non-trivial.
  EXPECT_GT(nonzero_ref, static_cast<int>(kM * kH) / 4);
  EXPECT_LT(max_scaled_diff, rel_tol);
}

// Quantization-aware CPU reference of the gated W8A8 expert chain, mirroring
// XpuMoeFfnPreSorted → XpuPerTokenQuantInt8 → XpuMoeFcFusionInt8 → XpuSiluAndMulQuantUnt →
// XpuMoeFcFusionInt8 → post-fusion. Both the activation and weight scales are held as max-abs and
// dequantized by /127; integer dot products accumulate exactly, so only the missing fp16/bf16
// rounding of the FC1/FC2 outputs separates this from the device result.
std::vector<float> MoeGatedW8A8ForwardRef(const std::vector<float>& hidden, const std::vector<float>& gating,
                                          const std::vector<int8_t>& w1, const std::vector<float>& w1_scale,
                                          const std::vector<int8_t>& w2, const std::vector<float>& w2_scale, int64_t m,
                                          int64_t hidden_size, int64_t inter_size, int64_t expert_num, int64_t topk,
                                          bool renorm) {
  std::vector<float> scores;
  std::vector<int> experts;
  MoeSoftmaxTopkRef(gating, m, expert_num, topk, renorm, scores, experts);

  std::vector<float> out(m * hidden_size, 0.0f);
  std::vector<int8_t> x_q(hidden_size);
  std::vector<int8_t> act_q(inter_size);
  for (int64_t t = 0; t < m; ++t) {
    // Dynamic per-token activation quantization of the expert input.
    float x_max = 0.0f;
    for (int64_t h = 0; h < hidden_size; ++h) {
      x_max = std::max(x_max, std::fabs(hidden[t * hidden_size + h]));
    }
    const float x_scale = (x_max > 0.0f) ? x_max : 1.0f;
    for (int64_t h = 0; h < hidden_size; ++h) {
      const int64_t quantized = static_cast<int64_t>(std::lround(hidden[t * hidden_size + h] / x_scale * 127.0f));
      x_q[h] = static_cast<int8_t>(std::max<int64_t>(-127, std::min<int64_t>(127, quantized)));
    }

    for (int64_t k = 0; k < topk; ++k) {
      const int64_t e = experts[t * topk + k];
      const int8_t* w1_e = w1.data() + e * 2 * inter_size * hidden_size;
      const int8_t* w2_e = w2.data() + e * hidden_size * inter_size;
      const float* w1_e_scale = w1_scale.data() + e * 2 * inter_size;
      const float* w2_e_scale = w2_scale.data() + e * hidden_size;

      std::vector<float> fc1(2 * inter_size);
      for (int64_t j = 0; j < 2 * inter_size; ++j) {
        int32_t acc = 0;
        for (int64_t h = 0; h < hidden_size; ++h) acc += x_q[h] * w1_e[j * hidden_size + h];
        fc1[j] = static_cast<float>(acc) * x_scale * w1_e_scale[j] / (127.0f * 127.0f);
      }

      // SwiGLU on the fused [gate|up] FC1 output, then per-token INT8 quantization for FC2.
      float act_max = 0.0f;
      std::vector<float> act(inter_size);
      for (int64_t j = 0; j < inter_size; ++j) {
        const float gate = fc1[j];
        const float up = fc1[inter_size + j];
        act[j] = (gate / (1.0f + std::exp(-gate))) * up;
        act_max = std::max(act_max, std::fabs(act[j]));
      }
      const float act_scale = (act_max > 0.0f) ? act_max : 1.0f;
      for (int64_t j = 0; j < inter_size; ++j) {
        const int64_t quantized = static_cast<int64_t>(std::lround(act[j] / act_scale * 127.0f));
        act_q[j] = static_cast<int8_t>(std::max<int64_t>(-127, std::min<int64_t>(127, quantized)));
      }

      for (int64_t h = 0; h < hidden_size; ++h) {
        int32_t acc = 0;
        for (int64_t j = 0; j < inter_size; ++j) acc += act_q[j] * w2_e[h * inter_size + j];
        const float fc2 = static_cast<float>(acc) * act_scale * w2_e_scale[h] / (127.0f * 127.0f);
        out[t * hidden_size + h] += scores[t * topk + k] * fc2;
      }
    }
  }
  return out;
}

// Compare checkpoint-quantized SwiGLU MoE against a host reference.
void RunMoeW8A8GatedScenario(const std::shared_ptr<Context>& context, DataType dtype, int64_t tokens, float rel_tol,
                             uint32_t seed, bool verify_shared_output = false) {
  const int64_t kH = 64;
  const int64_t kI = 128;
  const int64_t kE = 4;
  const int64_t kK = 2;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> h_hidden(tokens * kH);
  for (auto& v : h_hidden) v = dist(rng);
  std::vector<float> h_gating = MakeSeparatedGating(rng, tokens, kE);
  std::vector<float> h_w1_f(kE * 2 * kI * kH);
  for (auto& v : h_w1_f) v = dist(rng);
  std::vector<float> h_w2_f(kE * kH * kI);
  for (auto& v : h_w2_f) v = dist(rng);
  std::vector<int8_t> h_w1;
  std::vector<float> h_w1_scale;
  std::vector<int8_t> h_w2;
  std::vector<float> h_w2_scale;
  QuantizeWeightPerChannelInt8(h_w1_f, kE * 2 * kI, kH, h_w1, h_w1_scale);
  QuantizeWeightPerChannelInt8(h_w2_f, kE * kH, kI, h_w2, h_w2_scale);

  auto to_half_bits = [&](const std::vector<float>& v) {
    std::vector<uint16_t> bits(v.size());
    if (dtype == TYPE_BF16) {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<bfloat16>(v[i]);
    } else {
      for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<float16>(v[i]);
    }
    return bits;
  };
  auto upload = [&](Tensor& t, const std::vector<float>& v) {
    const auto bits = to_half_bits(v);
    MemcpyAsync(t.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context->device->GetMemoryManageStream());
  };

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(tokens), static_cast<size_t>(kH)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(tokens), static_cast<size_t>(kE)});
  Tensor w1_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                   {static_cast<size_t>(kE), static_cast<size_t>(2 * kI), static_cast<size_t>(kH)});
  Tensor w2_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                   {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor w1_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE * 2 * kI)});
  Tensor w2_scale_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE * kH)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, dtype, {static_cast<size_t>(tokens), static_cast<size_t>(kH)});

  upload(hidden_tensor, h_hidden);
  upload(gating_tensor, h_gating);
  MemcpyAsync(w1_tensor.GetPtr<void>(), h_w1.data(), h_w1.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
  MemcpyAsync(w2_tensor.GetPtr<void>(), h_w2.data(), h_w2.size() * sizeof(int8_t), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
  MemcpyAsync(w1_scale_tensor.GetPtr<void>(), h_w1_scale.data(), h_w1_scale.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context->device->GetMemoryManageStream());
  MemcpyAsync(w2_scale_tensor.GetPtr<void>(), h_w2_scale.data(), h_w2_scale.size() * sizeof(float),
              MEMCPY_HOST_TO_DEVICE, context->device->GetMemoryManageStream());
  StreamSynchronize(context->device->GetMemoryManageStream());

  w1_tensor.weight_scales = &w1_scale_tensor;
  w2_tensor.weight_scales = &w2_scale_tensor;

  KunlunMoeLayerUnderTest layer;
  layer.SetupForTest(context, dtype, /*max_token_num=*/tokens, /*expert_num_per_node=*/kE, /*hidden_size=*/kH,
                     /*inter_size=*/kI, /*topk=*/kK, ActivationType::Swiglu, /*norm_topk_prob=*/true, /*ep_size=*/1,
                     /*ep_rank=*/0, /*enable_moe_int8=*/false, /*is_w8a8_quantized=*/true);
  const size_t ws_bytes = layer.GetWorkspaceSize();
  ASSERT_GT(ws_bytes, 0u);
  auto ws_buffer = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws_buffer).OK());

  ASSERT_TRUE(layer
                  .Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor, /*eplb_map=*/nullptr, &out_tensor,
                           /*workspace=*/nullptr)
                  .OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(tokens));
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(kH));
  EXPECT_EQ(out_tensor.dtype, dtype);

  std::vector<uint16_t> h_out_bits(tokens * kH);
  Memcpy(h_out_bits.data(), out_tensor.GetPtr<void>(), h_out_bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  std::vector<float> h_out(tokens * kH);
  if (dtype == TYPE_BF16) {
    for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<bfloat16>(h_out_bits[i]);
  } else {
    for (size_t i = 0; i < h_out_bits.size(); ++i) h_out[i] = kunlun_host::HalfToFp32<float16>(h_out_bits[i]);
  }

  const std::vector<float> h_ref =
      MoeGatedW8A8ForwardRef(h_hidden, h_gating, h_w1, h_w1_scale, h_w2, h_w2_scale, tokens, kH, kI, kE, kK,
                             /*renorm=*/true);

  const char* dtype_name = (dtype == TYPE_BF16) ? "bf16" : "fp16";
  float max_scaled_diff = 0.0f;
  int nonzero_ref = 0;
  for (size_t i = 0; i < h_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(h_out[i])) << "NaN/Inf at output[" << i << "]";
    const float diff = std::fabs(h_out[i] - h_ref[i]);
    max_scaled_diff = std::max(max_scaled_diff, diff / (std::fabs(h_ref[i]) + 0.5f));
    if (std::fabs(h_ref[i]) > 1e-4f) ++nonzero_ref;
  }
  KLLM_LOG_INFO << "KunlunMoeLayer W8A8(" << dtype_name << ", swiglu, ep=1, batch=" << tokens
                << "): max_scaled_diff=" << max_scaled_diff;
  EXPECT_GT(nonzero_ref, static_cast<int>(tokens * kH) / 4);
  EXPECT_LT(max_scaled_diff, rel_tol);

  if (verify_shared_output) {
    Tensor shared_tensor(MemoryLocation::LOCATION_DEVICE, dtype,
                         {static_cast<size_t>(tokens), static_cast<size_t>(kH)});
    std::vector<float> h_shared(tokens * kH);
    for (size_t i = 0; i < h_shared.size(); ++i) {
      h_shared[i] = (i % 2 == 0 ? 1.f : -1.f) * (1.f + 0.25f * (i % 4));
    }
    const auto shared_bits = to_half_bits(h_shared);
    Stream& shared_stream = context->device->GetPrimaryComputeStream();
    Stream& routed_stream = context->device->GetSecondaryComputeStream();
    MemcpyAsync(shared_tensor.GetPtr<void>(), shared_bits.data(), shared_bits.size() * sizeof(uint16_t),
                MEMCPY_HOST_TO_DEVICE, shared_stream);
    EventRecord(context->device->GetComputeSyncEvent(), shared_stream);
    const LayerExecContext exec_ctx(routed_stream);
    const Status status = layer.Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor, &shared_tensor,
                                        &out_tensor, /*workspace=*/nullptr, /*e_score_bias=*/nullptr,
                                        /*input_ids=*/nullptr, exec_ctx);
    StreamSynchronize(routed_stream);
    StreamSynchronize(shared_stream);
    ASSERT_TRUE(status.OK()) << status.ToString();
    Memcpy(h_out_bits.data(), out_tensor.GetPtr<void>(), h_out_bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < h_out.size(); ++i) {
      const float actual = dtype == TYPE_BF16 ? kunlun_host::HalfToFp32<bfloat16>(h_out_bits[i])
                                             : kunlun_host::HalfToFp32<float16>(h_out_bits[i]);
      const float expected = h_out[i] + h_shared[i];
      const float tolerance = (dtype == TYPE_BF16 ? 0.02f : 0.003f) * (std::fabs(expected) + 1.f);
      EXPECT_NEAR(actual, expected, tolerance) << "shared output index " << i;
    }
  }
}

}  // namespace

// ── KunlunMoeLayer (non-gated GELU experts, gpt_moe style, ep=1, FP16) ───────
// act_type_=Gelu → is_gated_=false: FC1 is a single [I, H] up-projection and the
// activation is plain GELU (XpuGatedGelu with gated_weight=nullptr). Numerical
// check of the ep=1 chain in the fp16 production dtype (ForwardT<float16>); fp16's
// ~10-bit mantissa keeps this tighter than the bf16 SwiGLU test below.
TEST_F(KunlunLayerTest, KunlunMoeLayerGeluEp1Fp16Test) {
  RunMoeNumericalScenario(context_, TYPE_FP16, /*renorm=*/true, /*gated=*/false, /*rel_tol=*/3e-2f, /*seed=*/47);
}

// ── KunlunMoeLayer (non-gated GELU experts, expert-parallel ep>1, FP16) ──────
// Drives the EP kernel chain (XpuMoeEpFfnPreSorted/PostFusion) with a non-gated
// GELU expert. ep>1 is not numerically verifiable single-card (non-local experts
// are dropped), so this is a finite + non-zero functional check.
TEST_F(KunlunLayerTest, KunlunMoeLayerGeluEpNFp16Test) {
  RunMoeEpFunctionalScenario(context_, TYPE_FP16, /*gated=*/false, /*ep_size=*/2, /*seed=*/57);
}

// ── KunlunMoeLayer (gated SwiGLU experts, expert-parallel ep>1, BF16) ────────
// Same EP kernel chain as above but the gated SwiGLU expert (fused gate|up FC1 →
// XpuSwiglu) in the bf16 production dtype. Non-quantized counterpart of the ep=64
// W4A8 functional test in kunlun_w4a8_layer_test.cpp.
TEST_F(KunlunLayerTest, KunlunMoeLayerSwigluEpNBf16Test) {
  RunMoeEpFunctionalScenario(context_, TYPE_BF16, /*gated=*/true, /*ep_size=*/2, /*seed=*/59);
}

// ── KunlunMoeLayer (softmax + renorm, SwiGLU, BF16) ──────────────────────────
// Production dtype dispatch (ForwardT<bfloat16>) against the same reference;
// the looser tolerance absorbs the bf16 roundings of the fc1/act/fc2
// intermediates.
TEST_F(KunlunLayerTest, KunlunMoeLayerSoftmaxNormBf16Test) {
  RunMoeNumericalScenario(context_, TYPE_BF16, /*renorm=*/true, /*gated=*/true, /*rel_tol=*/8e-2f, /*seed=*/53);
}

// ── KunlunMoeLayer (INT8/W8A8 experts, non-gated GELU, ep=1, FP16) ───────────
// The quantized-expert branch of ForwardT (setting.global.enable_moe_int8 + int8 weights with
// weight_scales): activation quant → int8 FC1 (GELU folded into the epilogue) → activation quant →
// int8 FC2 → post-fusion, against the fp32 chain. The tolerance is looser than the non-quantized
// fp16 test (3e-2) because it additionally carries three int8 round trips.
TEST_F(KunlunLayerTest, KunlunMoeLayerInt8GeluEp1Fp16Test) {
  RunMoeInt8NumericalScenario(context_, TYPE_FP16, /*rel_tol=*/1e-1f, /*seed=*/61);
}

// ── KunlunMoeLayer (INT8/W8A8 experts, non-gated GELU, ep=1, BF16) ───────────
// Same branch in the bf16 production dtype (ForwardT<bfloat16>).
TEST_F(KunlunLayerTest, KunlunMoeLayerInt8GeluEp1Bf16Test) {
  RunMoeInt8NumericalScenario(context_, TYPE_BF16, /*rel_tol=*/15e-2f, /*seed=*/63);
}

// Compare checkpoint-quantized SwiGLU MoE against a quantization-aware CPU reference.
// Separate batch sizes expose batch-dependent failures.
TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SwiGLUEp1Batch1Fp16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_FP16, /*tokens=*/1, /*rel_tol=*/6e-2f, /*seed=*/71);
}

TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SwiGLUEp1Batch2Fp16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_FP16, /*tokens=*/2, /*rel_tol=*/6e-2f, /*seed=*/72);
}

TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SwiGLUEp1Batch4Fp16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_FP16, /*tokens=*/4, /*rel_tol=*/6e-2f, /*seed=*/73);
}

TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SwiGLUEp1Batch8Fp16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_FP16, /*tokens=*/8, /*rel_tol=*/6e-2f, /*seed=*/74);
}

// Same chain in bf16, the explicit-dtype variant of the same checkpoint.
TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SwiGLUEp1Batch2Bf16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_BF16, /*tokens=*/2, /*rel_tol=*/12e-2f, /*seed=*/75);
}

TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SharedOutputStreamFp16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_FP16, /*tokens=*/2, /*rel_tol=*/6e-2f, /*seed=*/77,
                          /*verify_shared_output=*/true);
}

TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SharedOutputStreamBf16Test) {
  RunMoeW8A8GatedScenario(context_, TYPE_BF16, /*tokens=*/2, /*rel_tol=*/12e-2f, /*seed=*/78,
                          /*verify_shared_output=*/true);
}

// EP chain for the checkpoint-quantized path: XpuMoeEpPreSortedQuant2d fuses the pre-sort with
// the activation quant, then the same INT8 FC1/SwiGLU/FC2 and XpuMoeEpFfnPostFusion. ep>1 is not
// numerically verifiable single-card (non-local experts have no weights), so this is finite +
// non-zero, like the non-quantized EP tests.
TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8SwiGLUEpNFp16Test) {
  RunMoeEpFunctionalScenario(context_, TYPE_FP16, /*gated=*/true, /*ep_size=*/2, /*seed=*/76, /*w8a8=*/true);
}

// ── KunlunMoeLayer (zero tokens) ─────────────────────────────────────────────
// m == 0 must return OK early (no kernel launch) with output shape {0, H}.
TEST_F(KunlunLayerTest, KunlunMoeLayerEmptyTokensTest) {
  constexpr int64_t kH = 64;
  constexpr int64_t kI = 128;
  constexpr int64_t kE = 4;

  Tensor hidden_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, static_cast<size_t>(kH)});
  Tensor gating_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, static_cast<size_t>(kE)});
  Tensor w1_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                   {static_cast<size_t>(kE), static_cast<size_t>(2 * kI), static_cast<size_t>(kH)});
  Tensor w2_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                   {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, static_cast<size_t>(kH)});

  KunlunMoeLayerUnderTest layer;
  layer.SetupForTest(context_, TYPE_BF16, /*max_token_num=*/1, kE, kH, kI, /*topk=*/2, ActivationType::Swiglu,
                     /*norm_topk_prob=*/true);
  auto ws_buffer = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws_buffer).OK());

  Status st = layer.Forward(&hidden_tensor, &gating_tensor, &w1_tensor, &w2_tensor,
                            /*eplb_map=*/nullptr, &out_tensor, /*workspace=*/nullptr);
  ASSERT_TRUE(st.OK()) << st.ToString();
  EXPECT_EQ(out_tensor.shape[0], 0u);
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(kH));
}

// Layer-level smoke for VL (image-span) routing on the sqrtsoftplus gate. Unlike the kernel test this
// drives KunlunMoeLayer::Forward end to end, so it proves the VL branch is reached, the workspace
// carve-out for image_mask is consistent with GetWorkspaceSize, and the entry checks accept a valid
// configuration. It is not a numerical comparison (that lives on the dev branch).
namespace {
class KunlunMoeLayerVlUnderTest : public KunlunMoeLayerUnderTest {
 public:
  void SetupVl(std::shared_ptr<Context> ctx, DataType dtype, size_t max_token_num, size_t expert_num, size_t hidden,
               size_t inter, size_t topk) {
    SetupForTest(ctx, dtype, max_token_num, expert_num, hidden, inter, topk, ActivationType::Swiglu,
                 /*norm_topk_prob=*/true);
    scoring_func_ = "sqrtsoftplus";
    routed_scaling_factor_ = 1.5f;
    use_e_score_correction_bias_ = true;
    params_.layer_idx = 0;
    params_.num_hash_layers = 0;
  }
};
}  // namespace

TEST_F(KunlunLayerTest, KunlunMoeLayerSqrtSoftplusVlSmokeTest) {
  constexpr int64_t kM = 4, kH = 64, kI = 128, kE = 16, kK = 2;
  constexpr int32_t kImageTokenId = 42;

  KunlunMoeLayerVlUnderTest layer;
  layer.SetupVl(context_, TYPE_BF16, kM, kE, kH, kI, kK);
  auto ws = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                                     std::vector<size_t>{layer.GetWorkspaceSize()});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws).OK());

  Tensor hidden(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor gating(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kE)});
  Tensor w1(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
            {static_cast<size_t>(kE), static_cast<size_t>(2 * kI), static_cast<size_t>(kH)});
  Tensor w2(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
            {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor text_bias(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE)});
  Tensor vl_bias(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE)});
  Tensor ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kM)});

  // Two of the four tokens are image-span tokens.
  const std::vector<int32_t> host_ids = {7, kImageTokenId, 8, kImageTokenId};
  MemcpyAsync(ids.GetPtr<void>(), host_ids.data(), host_ids.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  LayerExecContext exec_ctx;
  exec_ctx.vl_correction_bias = &vl_bias;
  exec_ctx.image_token_id = kImageTokenId;
  Status st = layer.Forward(&hidden, &gating, &w1, &w2, /*eplb_map=*/nullptr, &out, /*workspace=*/nullptr, &text_bias,
                            &ids, exec_ctx);
  ASSERT_TRUE(st.OK()) << st.ToString();
  EXPECT_EQ(out.shape[0], static_cast<size_t>(kM));
  EXPECT_EQ(out.shape[1], static_cast<size_t>(kH));
}

TEST_F(KunlunLayerTest, KunlunMoeLayerSqrtSoftplusVlRejectsBadBiasTest) {
  constexpr int64_t kM = 4, kH = 64, kI = 128, kE = 16, kK = 2;
  KunlunMoeLayerVlUnderTest layer;
  layer.SetupVl(context_, TYPE_BF16, kM, kE, kH, kI, kK);
  auto ws = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                                     std::vector<size_t>{layer.GetWorkspaceSize()});
  ASSERT_TRUE(layer.SetWorkspaceBuffer(ws).OK());

  Tensor hidden(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor gating(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kE)});
  Tensor w1(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
            {static_cast<size_t>(kE), static_cast<size_t>(2 * kI), static_cast<size_t>(kH)});
  Tensor w2(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
            {static_cast<size_t>(kE), static_cast<size_t>(kH), static_cast<size_t>(kI)});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kM), static_cast<size_t>(kH)});
  Tensor text_bias(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kE)});
  Tensor ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kM)});
  // VL bias in BF16 is invalid: the entry check requires FP32 (see Forward's VL pre-checks).
  Tensor bad_vl_bias(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kE)});
  LayerExecContext exec_ctx;
  exec_ctx.vl_correction_bias = &bad_vl_bias;
  exec_ctx.image_token_id = 42;
  EXPECT_THROW(layer.Forward(&hidden, &gating, &w1, &w2, nullptr, &out, nullptr, &text_bias, &ids, exec_ctx),
               std::runtime_error);
}

// ── EmbLookupLayer (LEARNED_ABSOLUTE position add, gpt_moe style) test ───────
// output[i,:] = weight[ids[i],:] + pos_weight[steps[i],:]. Kunlun's
// XpuEmbeddingLookup only does the token lookup, so the position rows are
// gathered into pos_emb_buffer_ (XpuIndexSelect by step) and added (XpuAdd) —
// a path the basic EmbLookupLayerTest never reaches.
TEST_F(KunlunLayerTest, EmbLookupLayerWithPositionTest) {
  constexpr int64_t vocab_size = 16;
  constexpr int64_t hidden_size = 32;
  constexpr int64_t token_num = 5;
  constexpr int64_t pos_num = 24;  // max_pos; > token_num so steps may exceed it
  constexpr size_t max_token_num = 64;

  std::mt19937 rng(69);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_weight(vocab_size * hidden_size);
  std::vector<float> h_pos(pos_num * hidden_size);
  for (auto& v : h_weight) v = dist(rng);
  for (auto& v : h_pos) v = dist(rng);

  const std::vector<int32_t> h_ids = {0, 5, 10, 15, 3};
  const std::vector<int64_t> h_steps = {2, 0, 23, 7, 13};  // all within [0, pos_num)

  std::vector<float> h_ref(token_num * hidden_size);
  for (int64_t i = 0; i < token_num; ++i)
    for (int64_t j = 0; j < hidden_size; ++j)
      h_ref[i * hidden_size + j] = h_weight[h_ids[i] * hidden_size + j] + h_pos[h_steps[i] * hidden_size + j];

  Tensor ids_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(token_num)});
  Tensor offsets_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor prefix_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                       {static_cast<size_t>(vocab_size), static_cast<size_t>(hidden_size)});
  Tensor pos_weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                           {static_cast<size_t>(pos_num), static_cast<size_t>(hidden_size)});
  Tensor steps_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(token_num)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                    {static_cast<size_t>(token_num), static_cast<size_t>(hidden_size)});

  MemcpyAsync(ids_tensor.GetPtr<void>(), h_ids.data(), h_ids.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(weight_tensor.GetPtr<void>(), h_weight.data(), h_weight.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(pos_weight_tensor.GetPtr<void>(), h_pos.data(), h_pos.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(steps_tensor.GetPtr<void>(), h_steps.data(), h_steps.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableEmbLookupLayer layer;
  layer.SetupForTestWithPosition(context_, TYPE_FP32, pos_weight_tensor.GetPtr<void>(),
                                 /*pos_num=*/pos_num, /*pos_hidden=*/hidden_size, max_token_num);
  ASSERT_TRUE(
      layer.Forward(&ids_tensor, &offsets_tensor, &prefix_tensor, &weight_tensor, &out_tensor, &steps_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(token_num * hidden_size);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "EmbLookup(position add): vocab=" << vocab_size << " hidden=" << hidden_size
                << " tokens=" << token_num << " pos_num=" << pos_num << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-5);
}

// ── EmbLookupLayer (BF16) test ───────────────────────────────────────────────
// bf16 dispatch (ForwardT<bfloat16>). The lookup is a pure row copy, so the
// output must match the bf16-rounded table rows bit-exactly.
TEST_F(KunlunLayerTest, EmbLookupLayerBf16Test) {
  constexpr int64_t vocab_size = 16;
  constexpr int64_t hidden_size = 32;
  constexpr int64_t token_num = 5;

  std::mt19937 rng(71);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_weight_fp32(vocab_size * hidden_size);
  for (auto& v : h_weight_fp32) v = dist(rng);
  std::vector<uint16_t> h_weight_bf16(vocab_size * hidden_size);
  for (size_t i = 0; i < h_weight_fp32.size(); ++i)
    h_weight_bf16[i] = kunlun_host::Fp32ToHalf<bfloat16>(h_weight_fp32[i]);

  const std::vector<int32_t> h_ids = {3, 12, 1, 15, 8};

  Tensor ids_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(token_num)});
  Tensor offsets_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor prefix_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
  Tensor weight_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(vocab_size), static_cast<size_t>(hidden_size)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(token_num), static_cast<size_t>(hidden_size)});

  MemcpyAsync(ids_tensor.GetPtr<void>(), h_ids.data(), h_ids.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(weight_tensor.GetPtr<void>(), h_weight_bf16.data(), h_weight_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableEmbLookupLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  ASSERT_TRUE(layer.Forward(&ids_tensor, &offsets_tensor, &prefix_tensor, &weight_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  EXPECT_EQ(out_tensor.dtype, TYPE_BF16);
  std::vector<uint16_t> h_out(token_num * hidden_size);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int mismatches = 0;
  for (int64_t i = 0; i < token_num; ++i)
    for (int64_t j = 0; j < hidden_size; ++j)
      if (h_out[i * hidden_size + j] != h_weight_bf16[h_ids[i] * hidden_size + j]) ++mismatches;
  KLLM_LOG_INFO << "EmbLookup(bf16): vocab=" << vocab_size << " hidden=" << hidden_size << " tokens=" << token_num
                << " mismatches=" << mismatches;
  EXPECT_EQ(mismatches, 0);  // pure copy → exact bit match
}

// ── GatherFirstDimLayer (BF16, expand with repeated indices) test ────────────
// bf16 is the production serving dtype; the gather is a pure byte copy, so the
// output is compared against the bf16-rounded rows bit-exactly.
TEST_F(KunlunLayerTest, GatherFirstDimLayerBf16Test) {
  constexpr int64_t token_num = 4;
  constexpr int64_t hidden = 8;

  std::mt19937 rng(73);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> h_data_fp32(token_num * hidden);
  for (auto& v : h_data_fp32) v = dist(rng);
  std::vector<uint16_t> h_data_bf16(token_num * hidden);
  for (size_t i = 0; i < h_data_fp32.size(); ++i) h_data_bf16[i] = kunlun_host::Fp32ToHalf<bfloat16>(h_data_fp32[i]);

  const std::vector<int32_t> h_idx = {3, 3, 0, 1, 0, 2, 2};  // repeated, len 7 > 4
  const int64_t len = static_cast<int64_t>(h_idx.size());

  Tensor data_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                     {static_cast<size_t>(token_num), static_cast<size_t>(hidden)});
  Tensor idx_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(len)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(len), static_cast<size_t>(hidden)});

  MemcpyAsync(data_tensor.GetPtr<void>(), h_data_bf16.data(), h_data_bf16.size() * sizeof(uint16_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(idx_tensor.GetPtr<void>(), h_idx.data(), h_idx.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableGatherFirstDimLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  ASSERT_TRUE(layer.Forward(&data_tensor, &idx_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  EXPECT_EQ(out_tensor.shape[0], static_cast<size_t>(len));
  EXPECT_EQ(out_tensor.shape[1], static_cast<size_t>(hidden));
  std::vector<uint16_t> h_out(len * hidden);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int mismatches = 0;
  for (int64_t i = 0; i < len; ++i)
    for (int64_t j = 0; j < hidden; ++j)
      if (h_out[i * hidden + j] != h_data_bf16[h_idx[i] * hidden + j]) ++mismatches;
  KLLM_LOG_INFO << "GatherFirstDim(bf16 expand): len=" << len << " hidden=" << hidden << " mismatches=" << mismatches;
  EXPECT_EQ(mismatches, 0);  // pure copy → exact bit match
}

// ── LayernormLayer (weight-only LayerNorm, no bias) test ─────────────────────
// GPT-style LayerNorm has weight but no bias yet still subtracts the mean. The
// kunlun impl must key the mean subtraction off norm_type_ (not off bias
// presence) — a weight-only forward with norm_type_=LAYERNORM must NOT silently
// degrade to RMSNorm.
TEST_F(KunlunLayerTest, LayerNormWeightOnlyNoBiasTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;
  const float eps = 1e-5f;

  std::mt19937 rng(23);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_in(M * N), h_w(N), h_ref(M * N);
  for (auto& v : h_in) v = dist(rng);
  for (int64_t i = 0; i < N; ++i) h_w[i] = 0.5f + 0.01f * static_cast<float>(i);

  for (int64_t i = 0; i < M; ++i) {
    float mean = 0.0f;
    for (int64_t j = 0; j < N; ++j) mean += h_in[i * N + j];
    mean /= static_cast<float>(N);
    float var = 0.0f;
    for (int64_t j = 0; j < N; ++j) {
      float d = h_in[i * N + j] - mean;
      var += d * d;
    }
    var /= static_cast<float>(N);
    float inv = 1.0f / std::sqrt(var + eps);
    for (int64_t j = 0; j < N; ++j) h_ref[i * N + j] = ((h_in[i * N + j] - mean) * inv) * h_w[j];
  }

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(M), static_cast<size_t>(N)});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(N)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(M), static_cast<size_t>(N)});

  MemcpyAsync(in_tensor.GetPtr<void>(), h_in.data(), h_in.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w.data(), h_w.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableLayernormLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, eps, NormType::LAYERNORM);
  // 3-arg Forward: bias defaults to nullptr.
  ASSERT_TRUE(layer.Forward(&in_tensor, &w_tensor, &out_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out(M * N);
  Memcpy(h_out.data(), out_tensor.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);

  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
  KLLM_LOG_INFO << "LayerNorm(weight-only, no bias): M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

// ── LayernormLayer paths on Kunlun ──────────────────────────────────────────
// The no-weight per-head RMSNorm is still unimplemented and must fail with
// RET_RUNTIME_FAILED instead of crashing; the parallel two-path RMSNorm is what
// the V4.1 Q path runs (query and KV halves of one fused projection), so it is
// checked against a CPU reference here.
TEST_F(KunlunLayerTest, LayerNormUnsupportedPathsTest) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;
  constexpr float eps = 1e-6f;

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(M), static_cast<size_t>(N)});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(N)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(M), static_cast<size_t>(N)});
  Tensor out2_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(M), static_cast<size_t>(N)});

  TestableLayernormLayer layer;
  layer.SetupForTest(context_, TYPE_FP32, eps, NormType::RMSNORM);

  // No-weight per-head RMSNorm: unsupported on Kunlun.
  Status st = layer.Forward(&in_tensor, &out_tensor);
  EXPECT_FALSE(st.OK());
  EXPECT_EQ(st.GetCode(), RET_RUNTIME_FAILED);

  // Parallel two-path RMSNorm: both rows normalize with their own weight.
  std::vector<float> h_in2(M * N), h_w2(N), h_ref2(M * N);
  for (int64_t i = 0; i < M * N; ++i) h_in2[i] = 0.1f * static_cast<float>((i * 7) % 11) - 0.5f;
  for (int64_t j = 0; j < N; ++j) h_w2[j] = 0.5f + 0.01f * static_cast<float>(j);
  for (int64_t i = 0; i < M; ++i) {
    float sq = 0.0f;
    for (int64_t j = 0; j < N; ++j) sq += h_in2[i * N + j] * h_in2[i * N + j];
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(N) + eps);
    for (int64_t j = 0; j < N; ++j) h_ref2[i * N + j] = h_in2[i * N + j] * inv * h_w2[j];
  }
  MemcpyAsync(in_tensor.GetPtr<void>(), h_in2.data(), h_in2.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), h_w2.data(), h_w2.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  Status st2 = layer.Forward(&in_tensor, &w_tensor, &in_tensor, &w_tensor, &out_tensor, &out2_tensor,
                             /*stride1=*/0, /*stride2=*/0);
  ASSERT_TRUE(st2.OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<float> h_out2(M * N);
  Memcpy(h_out2.data(), out2_tensor.GetPtr<void>(), h_out2.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  float max_diff = 0.0f;
  for (size_t i = 0; i < h_out2.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_out2[i] - h_ref2[i]));
  KLLM_LOG_INFO << "Parallel RMSNorm: M=" << M << " N=" << N << " max_diff=" << max_diff;
  EXPECT_LT(max_diff, 1e-4);
}

namespace {

template <typename T>
void RunParallelRmsnormScenario(const std::shared_ptr<Context>& context, DataType dtype, size_t rows, bool fused_input,
                                size_t q_dim = 1536, size_t kv_dim = 512) {
  constexpr float eps = 1e-6f;
  const size_t stride_q = fused_input ? q_dim + kv_dim : q_dim + 32;
  const size_t stride_kv = fused_input ? stride_q : kv_dim + 64;
  SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " rows=" << rows << " fused_input=" << fused_input
                                    << " q_dim=" << q_dim << " kv_dim=" << kv_dim);

  // Separate inputs have different padded strides; fused inputs share [q | kv] rows.
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto make_payload = [&](size_t count, float shift) {
    std::vector<uint16_t> values(count);
    for (auto& value : values) value = kunlun_host::Fp32ToHalf<T>(dist(rng) + shift);
    return values;
  };
  const auto h_q = make_payload(rows * stride_q, 0.0f);
  const auto h_kv = make_payload(rows * stride_kv, 2.0f);
  const auto h_wq = make_payload(q_dim, 1.0f);
  const auto h_wkv = make_payload(kv_dim, 0.5f);

  Tensor q_storage(MemoryLocation::LOCATION_DEVICE, dtype, {rows, stride_q});
  Tensor kv_storage(MemoryLocation::LOCATION_DEVICE, dtype, {rows, stride_kv});
  Tensor in_q = q_storage.GetView({rows, q_dim});
  Tensor in_kv = fused_input ? q_storage.GetView({rows, kv_dim}, q_dim) : kv_storage.GetView({rows, kv_dim});
  Tensor wq(MemoryLocation::LOCATION_DEVICE, dtype, {q_dim});
  Tensor wkv(MemoryLocation::LOCATION_DEVICE, dtype, {kv_dim});
  Tensor out_q(MemoryLocation::LOCATION_DEVICE, dtype, {rows, q_dim});
  Tensor out_kv(MemoryLocation::LOCATION_DEVICE, dtype, {rows, kv_dim});
  auto upload = [&](Tensor& tensor, const std::vector<uint16_t>& values) {
    MemcpyAsync(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context->device->GetMemoryManageStream());
  };
  upload(q_storage, h_q);
  if (!fused_input) upload(kv_storage, h_kv);
  upload(wq, h_wq);
  upload(wkv, h_wkv);
  StreamSynchronize(context->device->GetMemoryManageStream());

  TestableLayernormLayer layer;
  layer.SetupForTest(context, dtype, eps);
  ASSERT_TRUE(
      layer.Forward(&in_q, &wq, &in_kv, &wkv, &out_q, &out_kv, static_cast<int>(stride_q), static_cast<int>(stride_kv))
          .OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  auto check_output = [&](const Tensor& output, const uint16_t* input, const std::vector<uint16_t>& weight, size_t dim,
                          size_t stride) {
    EXPECT_EQ(output.shape, (std::vector<size_t>{rows, dim}));
    EXPECT_EQ(output.dtype, dtype);
    std::vector<uint16_t> actual(rows * dim);
    Memcpy(actual.data(), output.GetPtr<void>(), actual.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    const float tolerance = std::is_same_v<T, bfloat16> ? 1e-2f : 2e-3f;
    for (size_t row = 0; row < rows; ++row) {
      float sum_sq = 0.0f;
      for (size_t col = 0; col < dim; ++col) {
        const float value = kunlun_host::HalfToFp32<T>(input[row * stride + col]);
        sum_sq += value * value;
      }
      const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
      for (size_t col = 0; col < dim; ++col) {
        const float expected =
            kunlun_host::HalfToFp32<T>(input[row * stride + col]) * inv_rms * kunlun_host::HalfToFp32<T>(weight[col]);
        const float value = kunlun_host::HalfToFp32<T>(actual[row * dim + col]);
        ASSERT_TRUE(std::isfinite(value)) << "row=" << row << " col=" << col;
        ASSERT_NEAR(value, expected, tolerance * (1.0f + std::fabs(expected))) << "row=" << row << " col=" << col;
      }
    }
  };
  check_output(out_q, h_q.data(), h_wq, q_dim, stride_q);
  check_output(out_kv, fused_input ? h_q.data() + q_dim : h_kv.data(), h_wkv, kv_dim, stride_kv);
}

}  // namespace

TEST_F(KunlunLayerTest, ParallelRmsNormFp16Test) {
  RunParallelRmsnormScenario<float16>(context_, TYPE_FP16, /*rows=*/1, /*fused_input=*/false);
  RunParallelRmsnormScenario<float16>(context_, TYPE_FP16, /*rows=*/4, /*fused_input=*/true, /*q_dim=*/1024);
  RunParallelRmsnormScenario<float16>(context_, TYPE_FP16, /*rows=*/4, /*fused_input=*/false, /*q_dim=*/1280);
  RunParallelRmsnormScenario<float16>(context_, TYPE_FP16, /*rows=*/4, /*fused_input=*/true, /*q_dim=*/64,
                                      /*kv_dim=*/32);
}

TEST_F(KunlunLayerTest, ParallelRmsNormBf16Test) {
  RunParallelRmsnormScenario<bfloat16>(context_, TYPE_BF16, /*rows=*/1, /*fused_input=*/false);
  RunParallelRmsnormScenario<bfloat16>(context_, TYPE_BF16, /*rows=*/4, /*fused_input=*/true, /*q_dim=*/1024);
  RunParallelRmsnormScenario<bfloat16>(context_, TYPE_BF16, /*rows=*/4, /*fused_input=*/false, /*q_dim=*/1280);
  RunParallelRmsnormScenario<bfloat16>(context_, TYPE_BF16, /*rows=*/4, /*fused_input=*/true, /*q_dim=*/64,
                                       /*kv_dim=*/32);
}

// ═══════════════════════════════════════════════════════════════════════════════
// LayernormLayer::ForwardWeightT — 16-bit (bf16) dtype dispatch, both norm types.
//
// The existing RmsNormLayerTest / LayerNormWithBiasTest / LayerNormWeightOnlyNoBiasTest
// all exercise ForwardWeightT in fp32. These two add the production 16-bit path
// (ForwardWeightT<bfloat16>): the affine weights are stored native 16-bit (TW=T), so
// the kernel reads scale/bias as T directly. The fp32 reference is the source of truth;
// inputs/weights are truncated to bf16 first and the tolerance absorbs bf16's ~7-bit
// mantissa across the mean/var/normalize + affine chain.
// ═══════════════════════════════════════════════════════════════════════════════
namespace {

// Runs LayernormLayer::ForwardWeightT<bfloat16> and compares against an fp32 CPU
// reference computed from the bf16-rounded inputs. norm_type selects the branch:
//   LAYERNORM → mean-subtracted, affine weight + optional bias (XpuLayerNorm)
//   RMSNORM   → no mean subtraction, no bias (XpuRmsLayerNorm)
void RunLayernormWeightTBf16Scenario(const std::shared_ptr<Context>& context, NormType norm_type, bool with_bias,
                                     float eps, uint32_t seed) {
  constexpr int64_t M = 4;
  constexpr int64_t N = 32;
  const bool is_layernorm = (norm_type == NormType::LAYERNORM);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Build fp32 payloads, then truncate to bf16 (matching how the device reads them).
  std::vector<float> h_in(M * N), h_w(N), h_bias(N, 0.0f);
  for (auto& v : h_in) v = dist(rng);
  for (int64_t j = 0; j < N; ++j) h_w[j] = 0.5f + 0.01f * static_cast<float>(j);
  if (with_bias) {
    for (int64_t j = 0; j < N; ++j) h_bias[j] = 0.1f * dist(rng);
  }

  auto trunc_bf16 = [](std::vector<float>& v) {
    for (auto& x : v) x = kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToHalf<bfloat16>(x));
  };
  trunc_bf16(h_in);
  trunc_bf16(h_w);
  if (with_bias) trunc_bf16(h_bias);

  // fp32 reference from the bf16-rounded inputs.
  std::vector<float> h_ref(M * N);
  for (int64_t i = 0; i < M; ++i) {
    const float* row = h_in.data() + i * N;
    float inv;
    float mean = 0.0f;
    if (is_layernorm) {
      for (int64_t j = 0; j < N; ++j) mean += row[j];
      mean /= static_cast<float>(N);
      float var = 0.0f;
      for (int64_t j = 0; j < N; ++j) {
        const float d = row[j] - mean;
        var += d * d;
      }
      var /= static_cast<float>(N);
      inv = 1.0f / std::sqrt(var + eps);
    } else {
      float ms = 0.0f;
      for (int64_t j = 0; j < N; ++j) ms += row[j] * row[j];
      inv = 1.0f / std::sqrt(ms / static_cast<float>(N) + eps);
    }
    for (int64_t j = 0; j < N; ++j) {
      const float centered = is_layernorm ? (row[j] - mean) : row[j];
      h_ref[i * N + j] = centered * inv * h_w[j] + (is_layernorm ? h_bias[j] : 0.0f);
    }
  }

  auto to_bf16 = [](const std::vector<float>& v) {
    std::vector<uint16_t> bits(v.size());
    for (size_t i = 0; i < v.size(); ++i) bits[i] = kunlun_host::Fp32ToHalf<bfloat16>(v[i]);
    return bits;
  };
  const auto in_bits = to_bf16(h_in);
  const auto w_bits = to_bf16(h_w);
  const auto bias_bits = to_bf16(h_bias);

  Tensor in_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(M), static_cast<size_t>(N)});
  Tensor w_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(N)});
  Tensor bias_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(N)});
  Tensor out_tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(M), static_cast<size_t>(N)});

  MemcpyAsync(in_tensor.GetPtr<void>(), in_bits.data(), in_bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
  MemcpyAsync(w_tensor.GetPtr<void>(), w_bits.data(), w_bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
  if (with_bias)
    MemcpyAsync(bias_tensor.GetPtr<void>(), bias_bits.data(), bias_bits.size() * sizeof(uint16_t),
                MEMCPY_HOST_TO_DEVICE, context->device->GetMemoryManageStream());
  StreamSynchronize(context->device->GetMemoryManageStream());

  TestableLayernormLayer layer;
  layer.SetupForTest(context, TYPE_BF16, eps, norm_type);
  // LAYERNORM path may carry an optional bias; RMSNORM ignores it (4-arg Forward → bias=nullptr).
  const Tensor* bias_ptr = (is_layernorm && with_bias) ? &bias_tensor : nullptr;
  ASSERT_TRUE(layer.Forward(&in_tensor, &w_tensor, &out_tensor, bias_ptr).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  EXPECT_EQ(out_tensor.dtype, TYPE_BF16);
  std::vector<uint16_t> h_out_bits(M * N);
  Memcpy(h_out_bits.data(), out_tensor.GetPtr<void>(), h_out_bits.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  // Scaled error with an absolute floor; bf16 pays ~7-bit mantissa across the norm + affine chain.
  float max_scaled_diff = 0.0f;
  for (size_t i = 0; i < h_out_bits.size(); ++i) {
    const float out = kunlun_host::HalfToFp32<bfloat16>(h_out_bits[i]);
    max_scaled_diff = std::max(max_scaled_diff, std::fabs(out - h_ref[i]) / (std::fabs(h_ref[i]) + 0.5f));
  }
  KLLM_LOG_INFO << "LayernormLayer::ForwardWeightT(bf16, " << (is_layernorm ? "LAYERNORM" : "RMSNORM")
                << ", bias=" << with_bias << "): M=" << M << " N=" << N << " max_scaled_diff=" << max_scaled_diff;
  EXPECT_LT(max_scaled_diff, 5e-2f);
}

}  // namespace

// ── LayernormLayer::ForwardWeightT (LAYERNORM branch, bf16) ──────────────────
// norm_type_=LAYERNORM → XpuLayerNorm (mean-subtracted) with a bias, in bf16.
TEST_F(KunlunLayerTest, LayernormForwardWeightLayerNormBf16Test) {
  RunLayernormWeightTBf16Scenario(context_, NormType::LAYERNORM, /*with_bias=*/true, /*eps=*/1e-5f, /*seed=*/83);
}

// ── LayernormLayer::ForwardWeightT (RMSNORM branch, bf16) ────────────────────
// norm_type_=RMSNORM → XpuRmsLayerNorm (no mean subtraction, no bias), in bf16.
TEST_F(KunlunLayerTest, LayernormForwardWeightRmsNormBf16Test) {
  RunLayernormWeightTBf16Scenario(context_, NormType::RMSNORM, /*with_bias=*/false, /*eps=*/1e-6f, /*seed=*/89);
}

// ═══════════════════════════════════════════════════════════════════════════════
// CopyLayer (kunlun/copy_layer.cpp — new vs master)
//
// The KUNLUN backend copies by launching a copy KERNEL (XpuCopy / XpuCopy2d) instead of
// xpu_memcpy_async, because the DMA engine is not ordered against the kernel-launch queue
// (the EAGLE3 aux/chain hidden races). CopyLayer::Forward picks between two shapes:
//   1-D flat   (dst_row_width == 0): dst receives src's bytes, shape and dtype.
//   2-D strided(dst_row_width  > 0): each src row splices dst_col_offset elements into
//                                    rows of dst_row_width elements (EAGLE3 aux storage).
// The two shapes are mutually exclusive — Forward() picks one with an explicit if/else, so
// a 2-D call never also runs the flat copy. The 2-D branch additionally shape-guards its
// inputs before dispatching (see CopyLayer2DShapeGuardThrowsTest).
//
// These tests are NUMERICAL (read back and compare against the host source), not smoke.
// ═══════════════════════════════════════════════════════════════════════════════

// 1-D flat copy across fp16 / bf16 / fp32: element-exact, and the bytes past
// src's length must be untouched (dst is caller-sized; Forward copies src's bytes only).
TEST_F(KunlunLayerTest, CopyLayerFlat1DTest) {
  constexpr int64_t kLen = 500;
  constexpr int64_t kDstSlack = 64;  // extra elements in dst beyond src, must stay sentinel

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

  std::vector<float> h_src_f(kLen);
  for (auto& v : h_src_f) v = dist(rng);

  // dtype → (byte width, float→bits, bits→float). fp16/bf16 go through the truncating
  // host helpers the kunlun tests already use, so the expected value is the round-tripped
  // one (from_bits(to_bits(x))) and must match the kernel's copy BIT-EXACTLY.
  struct DTypeCase {
    DataType dtype;
    size_t width;
    uint16_t (*to_bits)(float);
    float (*from_bits)(uint16_t);
  };
  const uint16_t kSentinel = 0x3C00;  // finite non-zero bit pattern in both fp16 and bf16

  auto run_case = [&](const DTypeCase& c, const char* tag) {
    Tensor src(MemoryLocation::LOCATION_DEVICE, c.dtype, {static_cast<size_t>(kLen)});
    Tensor dst(MemoryLocation::LOCATION_DEVICE, c.dtype, {static_cast<size_t>(kLen + kDstSlack)});

    // Build host bit vectors (fold the slack sentinel in for dst).
    std::vector<uint16_t> h_src_bits(kLen);
    for (int64_t i = 0; i < kLen; ++i) h_src_bits[i] = c.to_bits(h_src_f[i]);
    std::vector<uint16_t> h_dst_init(kLen + kDstSlack, kSentinel);

    const size_t src_bytes = kLen * c.width;
    const size_t dst_bytes = (kLen + kDstSlack) * c.width;
    MemcpyAsync(src.GetPtr<void>(), h_src_bits.data(), src_bytes, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(dst.GetPtr<void>(), h_dst_init.data(), dst_bytes, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    TestableCopyLayer layer;
    layer.SetupForTest(context_, c.dtype);
    // dst_row_width == 0 → flat 1-D path.
    ASSERT_TRUE(layer.Forward(&src, &dst, /*dst_col_offset=*/0, /*dst_row_width=*/0).OK()) << tag;
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    std::vector<uint16_t> h_out(kLen + kDstSlack);
    Memcpy(h_out.data(), dst.GetPtr<void>(), dst_bytes, MEMCPY_DEVICE_TO_HOST);

    int mismatches = 0;
    for (int64_t i = 0; i < kLen; ++i) {
      if (h_out[i] != h_src_bits[i]) {
        if (mismatches < 5)
          KLLM_LOG_INFO << tag << " flat copy mismatch at [" << i << "]: out=" << h_out[i] << " exp=" << h_src_bits[i];
        ++mismatches;
      }
    }
    EXPECT_EQ(mismatches, 0) << tag << ": flat 1-D copy is not bit-exact";
    // Slack past src must be untouched — Forward copies src's bytes, not the whole dst.
    for (int64_t i = kLen; i < kLen + kDstSlack; ++i) {
      EXPECT_EQ(h_out[i], kSentinel) << tag << ": flat copy wrote past src length at [" << i << "]";
    }
    KLLM_LOG_INFO << tag << ": flat 1-D copy len=" << kLen << " mismatches=" << mismatches;
  };

  run_case({TYPE_FP16, 2, &kunlun_host::Fp32ToHalf<float16>, &kunlun_host::HalfToFp32<float16>}, "fp16");
  run_case({TYPE_BF16, 2, &kunlun_host::Fp32ToHalf<bfloat16>, &kunlun_host::HalfToFp32<bfloat16>}, "bf16");

  // fp32 needs no round-trip: a straight bit copy of the raw floats.
  {
    const size_t src_bytes = kLen * sizeof(float);
    const size_t dst_bytes = (kLen + kDstSlack) * sizeof(float);
    Tensor src(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kLen)});
    Tensor dst(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kLen + kDstSlack)});
    std::vector<float> h_dst_init(kLen + kDstSlack, 12345.0f);
    MemcpyAsync(src.GetPtr<void>(), h_src_f.data(), src_bytes, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(dst.GetPtr<void>(), h_dst_init.data(), dst_bytes, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    TestableCopyLayer layer;
    layer.SetupForTest(context_, TYPE_FP32);
    ASSERT_TRUE(layer.Forward(&src, &dst, 0, 0).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    std::vector<float> h_out(kLen + kDstSlack);
    Memcpy(h_out.data(), dst.GetPtr<void>(), dst_bytes, MEMCPY_DEVICE_TO_HOST);
    int mismatches = 0;
    for (int64_t i = 0; i < kLen; ++i)
      if (h_out[i] != h_src_f[i]) ++mismatches;
    EXPECT_EQ(mismatches, 0) << "fp32: flat 1-D copy is not exact";
    for (int64_t i = kLen; i < kLen + kDstSlack; ++i)
      EXPECT_EQ(h_out[i], 12345.0f) << "fp32: flat copy wrote past src length at [" << i << "]";
  }
}

// 2-D strided splice: src [rows, cols] → each destination row of dst_row_width elements,
// written starting at dst_col_offset. Verifies the copied region AND that dst columns
// outside [dst_col_offset, dst_col_offset+cols) are untouched on every row — this is
// exactly the EAGLE3 aux-hidden splice into [T, slots*H] storage.
TEST_F(KunlunLayerTest, CopyLayer2DStridedTest) {
  constexpr int64_t kRows = 5;
  constexpr int64_t kCols = 12;
  constexpr int64_t kDstRowWidth = 32;
  constexpr int64_t kColOffset = 7;  // kColOffset + kCols = 19 <= 32

  std::mt19937 rng(31337);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  std::vector<float> h_src_f(kRows * kCols);
  for (auto& v : h_src_f) v = dist(rng);
  std::vector<uint16_t> h_src_bits(kRows * kCols);
  for (size_t i = 0; i < h_src_f.size(); ++i) h_src_bits[i] = kunlun_host::Fp32ToHalf<bfloat16>(h_src_f[i]);

  // dst starts as a random field; columns inside the splice window will be overwritten.
  std::vector<uint16_t> h_dst_init(kRows * kDstRowWidth);
  for (auto& v : h_dst_init) v = kunlun_host::Fp32ToHalf<bfloat16>(dist(rng));

  Tensor src(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kCols)});
  Tensor dst(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
             {static_cast<size_t>(kRows), static_cast<size_t>(kDstRowWidth)});
  MemcpyAsync(src.GetPtr<void>(), h_src_bits.data(), h_src_bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(dst.GetPtr<void>(), h_dst_init.data(), h_dst_init.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  TestableCopyLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);
  ASSERT_TRUE(layer.Forward(&src, &dst, static_cast<size_t>(kColOffset), static_cast<size_t>(kDstRowWidth)).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<uint16_t> h_out(kRows * kDstRowWidth);
  Memcpy(h_out.data(), dst.GetPtr<void>(), h_out.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int in_mismatch = 0, out_touched = 0;
  for (int64_t r = 0; r < kRows; ++r) {
    for (int64_t c = 0; c < kDstRowWidth; ++c) {
      const uint16_t got = h_out[r * kDstRowWidth + c];
      if (c >= kColOffset && c < kColOffset + kCols) {
        const uint16_t exp = h_src_bits[r * kCols + (c - kColOffset)];
        if (got != exp) {
          if (in_mismatch < 5)
            KLLM_LOG_INFO << "2-D splice mismatch row=" << r << " col=" << c << ": out=" << got << " exp=" << exp;
          ++in_mismatch;
        }
      } else {
        // Outside the window: must be the original value.
        if (got != h_dst_init[r * kDstRowWidth + c]) {
          if (out_touched < 5)
            KLLM_LOG_INFO << "2-D splice touched col outside window row=" << r << " col=" << c << ": out=" << got
                          << " init=" << h_dst_init[r * kDstRowWidth + c];
          ++out_touched;
        }
      }
    }
  }
  EXPECT_EQ(in_mismatch, 0) << "2-D splice: copied region is not bit-exact";
  EXPECT_EQ(out_touched, 0) << "2-D splice: destination columns outside [offset, offset+cols) were modified";
  KLLM_LOG_INFO << "2-D splice: rows=" << kRows << " cols=" << kCols << " offset=" << kColOffset
                << " dst_row_width=" << kDstRowWidth << " in_mismatch=" << in_mismatch
                << " out_touched=" << out_touched;

  // The same call also proves the two shapes are mutually exclusive: Forward selects the 2-D
  // path with an explicit if/else, so the flat copy is never also issued. Had it been, src's
  // kRows*kCols elements would have been written to dst's start, clobbering row 0 columns
  // [0, kColOffset) — the check above would have caught it.
}

// Overflow guard: dst_col_offset + cols > dst_row_width must throw before touching the device.
TEST_F(KunlunLayerTest, CopyLayer2DOverflowThrowsTest) {
  constexpr int64_t kRows = 2;
  constexpr int64_t kCols = 10;
  constexpr int64_t kDstRowWidth = 16;

  Tensor src(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {static_cast<size_t>(kRows), static_cast<size_t>(kCols)});
  Tensor dst(MemoryLocation::LOCATION_DEVICE, TYPE_FP16,
             {static_cast<size_t>(kRows), static_cast<size_t>(kDstRowWidth)});

  TestableCopyLayer layer;
  layer.SetupForTest(context_, TYPE_FP16);

  // 10 (cols) + 7 (offset) = 17 > 16 (dst_row_width) → KLLM_CHECK_WITH_INFO throws.
  EXPECT_THROW(layer.Forward(&src, &dst, /*dst_col_offset=*/7, /*dst_row_width=*/kDstRowWidth), std::runtime_error);

  // Exact fit (offset 6 + cols 10 == dst_row_width 16) must NOT throw.
  EXPECT_NO_THROW(layer.Forward(&src, &dst, /*dst_col_offset=*/6, /*dst_row_width=*/kDstRowWidth));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
}

// Shape guards added to the 2-D branch (cb5b92b4): Forward reads src.shape[1] and treats dst
// as [rows, dst_row_width] rows, so it validates both ranks before dispatching. The overflow
// check above lives inside Forward2DT and can't run for a malformed tensor, hence these fire
// first. Each case is paired with a well-formed call that must still pass, so the assertion
// pins the guard itself rather than "some throw happened".
TEST_F(KunlunLayerTest, CopyLayer2DShapeGuardThrowsTest) {
  constexpr int64_t kRows = 3;
  constexpr int64_t kCols = 8;
  constexpr int64_t kDstRowWidth = 20;  // cols 8 + offset 5 = 13 <= 20: geometrically fine

  Tensor src2d(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kRows), static_cast<size_t>(kCols)});
  Tensor dst2d(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kRows), static_cast<size_t>(kDstRowWidth)});

  TestableCopyLayer layer;
  layer.SetupForTest(context_, TYPE_BF16);

  // Sanity: the well-formed pair passes both guards.
  EXPECT_NO_THROW(layer.Forward(&src2d, &dst2d, /*dst_col_offset=*/5, /*dst_row_width=*/kDstRowWidth));

  // ── src must be 2-D. A 1-D src has no shape[1]; Forward2DT would read out of range. ──
  // Leave a 1-D view whose total bytes equal the well-formed src's, so a dropped guard would
  // NOT be caught by an incidental length mismatch — it would silently read shape[1].
  Tensor src1d = src2d.GetView({static_cast<size_t>(kRows * kCols)});
  ASSERT_EQ(src1d.shape.size(), 1u);
  EXPECT_THROW(layer.Forward(&src1d, &dst2d, /*dst_col_offset=*/5, /*dst_row_width=*/kDstRowWidth), std::runtime_error);

  // ── dst must be 2-D with shape[1] == dst_row_width. ──
  // (a) 1-D dst: same total bytes, so only the rank check can reject it.
  Tensor dst1d = dst2d.GetView({static_cast<size_t>(kRows * kDstRowWidth)});
  ASSERT_EQ(dst1d.shape.size(), 1u);
  EXPECT_THROW(layer.Forward(&src2d, &dst1d, /*dst_col_offset=*/5, /*dst_row_width=*/kDstRowWidth), std::runtime_error);

  // (b) 2-D dst whose last dim disagrees with the caller's dst_row_width: the copy would use
  // dst_row_width as the destination stride and write past the real row width.
  Tensor dst_narrow(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(kRows), static_cast<size_t>(kDstRowWidth - 4)});
  EXPECT_THROW(layer.Forward(&src2d, &dst_narrow, /*dst_col_offset=*/5, /*dst_row_width=*/kDstRowWidth),
               std::runtime_error);

  // …and the matching well-formed width is accepted, so the rejection above is the width
  // mismatch and not the narrower tensor's size in general.
  Tensor dst_exact(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                   {static_cast<size_t>(kRows), static_cast<size_t>(kDstRowWidth - 4)});
  EXPECT_NO_THROW(layer.Forward(&src2d, &dst_exact, /*dst_col_offset=*/5, /*dst_row_width=*/kDstRowWidth - 4));
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // A 2-D call must reject a malformed tensor rather than silently fall through to the flat
  // copy — the flat branch is else-only and reads no shape[1].
  EXPECT_THROW(layer.Forward(&src1d, &dst1d, /*dst_col_offset=*/0, /*dst_row_width=*/kDstRowWidth), std::runtime_error);
}

// ── MlaOutputGateLayer (Qwen3.5 full-attention attn_output_gate) ──────────────
// out = x * sigmoid(gate)。真实调用点 x 与 output 同址
// （common_attention.cpp: hidden_buffer_0），故两种写法都要验证。
template <typename T>
inline float GateQuantRoundTrip(float v);
template <>
inline float GateQuantRoundTrip<bfloat16>(float v) {
  return kunlun_host::HalfToFp32<bfloat16>(kunlun_host::Fp32ToHalf<bfloat16>(v));
}
template <>
inline float GateQuantRoundTrip<float16>(float v) {
  return kunlun_host::HalfToFp32<float16>(kunlun_host::Fp32ToHalf<float16>(v));
}

template <typename T>
static void RunMlaOutputGateScenario(std::shared_ptr<Context> ctx, DataType dtype, size_t seed) {
  namespace xpukernel = xpytorch::xpu::api;
  constexpr int64_t M = 3, N = 32;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  std::vector<float> h_x(M * N), h_g(M * N);
  for (auto& v : h_x) v = dist(rng);
  for (auto& v : h_g) v = dist(rng);

  void* stream_ptr = ctx->device->GetPrimaryComputeStream().Get();
  auto* xpuctx = static_cast<xpukernel::Context*>(ctx->device->ext->GetXpuKernelContext(stream_ptr));

  Tensor x_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor g_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});
  Tensor x_d(MemoryLocation::LOCATION_DEVICE, dtype, {M, N});
  Tensor g_d(MemoryLocation::LOCATION_DEVICE, dtype, {M, N});
  Tensor out_d(MemoryLocation::LOCATION_DEVICE, dtype, {M, N});
  Tensor out_fp32(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {M, N});

  Stream& mm = ctx->device->GetMemoryManageStream();
  auto upload_inputs = [&]() {
    MemcpyAsync(x_fp32.GetPtr<void>(), h_x.data(), h_x.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE, mm);
    MemcpyAsync(g_fp32.GetPtr<void>(), h_g.data(), h_g.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE, mm);
    StreamSynchronize(mm);
    EXPECT_EQ(0, (XpuCast<float, T>(xpuctx, x_fp32.GetPtr<float>(), x_d.GetPtr<T>(), M * N)));
    EXPECT_EQ(0, (XpuCast<float, T>(xpuctx, g_fp32.GetPtr<float>(), g_d.GetPtr<T>(), M * N)));
    StreamSynchronize(ctx->device->GetPrimaryComputeStream());
  };
  auto fetch_out = [&](Tensor& src) {
    EXPECT_EQ(0, (XpuCast<T, float>(xpuctx, src.GetPtr<T>(), out_fp32.GetPtr<float>(), M * N)));
    StreamSynchronize(ctx->device->GetPrimaryComputeStream());
    std::vector<float> h_out(M * N);
    Memcpy(h_out.data(), out_fp32.GetPtr<void>(), h_out.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
    return h_out;
  };

  // 参考：用 dtype 量化后的输入在 float 下算 x * sigmoid(gate)
  std::vector<float> h_ref(M * N);
  for (int64_t i = 0; i < M * N; ++i) {
    const float xq = GateQuantRoundTrip<T>(h_x[i]);
    const float gq = GateQuantRoundTrip<T>(h_g[i]);
    h_ref[i] = xq / (1.0f + std::exp(-gq));
  }

  TestableMlaOutputGateLayer layer;
  layer.SetupForTest(ctx, dtype);

  // (1) 非别名：output 独立缓冲。
  // 注意每个场景都要重新上传输入：旧实现会原地改写 gate 缓冲，且 x 在别名场景会被结果覆盖，
  // 复用同一份 device 缓冲会让第二个场景拿到"已处理过"的输入（曾因此误判为 kernel 别名 bug）。
  upload_inputs();
  ASSERT_TRUE(layer.Forward(&x_d, &g_d, &out_d).OK());
  {
    const std::vector<float> h_out = fetch_out(out_d);
    float max_diff = 0.0f;
    for (int64_t i = 0; i < M * N; ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
    KLLM_LOG_INFO << "MlaOutputGateLayer::Forward(" << (dtype == TYPE_BF16 ? "bf16" : "fp16")
                  << ") distinct-buffer max_diff=" << max_diff;
    EXPECT_LT(max_diff, 3e-2f);
  }

  // (2) 别名：x == output（真实调用点 common_attention.cpp）。
  upload_inputs();
  ASSERT_TRUE(layer.Forward(&x_d, &g_d, &x_d).OK());
  {
    const std::vector<float> h_out = fetch_out(x_d);
    float max_diff = 0.0f;
    for (int64_t i = 0; i < M * N; ++i) max_diff = std::max(max_diff, std::fabs(h_out[i] - h_ref[i]));
    KLLM_LOG_INFO << "MlaOutputGateLayer::Forward(" << (dtype == TYPE_BF16 ? "bf16" : "fp16")
                  << ") in-place max_diff=" << max_diff;
    EXPECT_LT(max_diff, 3e-2f);
  }
}

TEST_F(KunlunLayerTest, MlaOutputGateBf16Test) { RunMlaOutputGateScenario<bfloat16>(context_, TYPE_BF16, 17); }
TEST_F(KunlunLayerTest, MlaOutputGateFp16Test) { RunMlaOutputGateScenario<float16>(context_, TYPE_FP16, 19); }

TEST_F(KunlunLayerTest, KunlunMoeLayerW8A8EpNonAlignedInterTest) {
  RunMoeEpFunctionalScenario(context_, TYPE_FP16, true, 2, 76, true, /*inter_size=*/384);
}

}  // namespace ksana_llm
