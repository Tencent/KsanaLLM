/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/add_norm.h"

#include <cmath>
#include <vector>

#include "3rdparty/half/include/half.hpp"
#include "configure/context.h"
#include "configure/environment.h"
#include "layers/add_norm_layer.h"
#include "models/base/fake_weight_for_test.h"
#include "tests/test.h"
#include "utils/tensor.h"

using namespace ksana_llm;

namespace {

// Host fp32 reference for the fused add-norm module (FP16 data).
// residual = input + residual; normed = norm(residual) * gamma,
// where norm is mean-subtracting LayerNorm or RMSNorm depending on is_layernorm.
struct AddNormHostRef {
  std::vector<float> residual;
  std::vector<float> normed;
};

AddNormHostRef ComputeAddNormRef(const std::vector<float>& input, const std::vector<float>& residual,
                                 const std::vector<float>& weight, size_t m, size_t n, float eps, bool is_layernorm) {
  AddNormHostRef ref;
  ref.residual.resize(m * n);
  ref.normed.resize(m * n);
  for (size_t r = 0; r < m; ++r) {
    float mean = 0.0f;
    float sq_sum = 0.0f;
    for (size_t c = 0; c < n; ++c) {
      const float sum = input[r * n + c] + residual[r * n + c];
      ref.residual[r * n + c] = sum;
      mean += sum;
      sq_sum += sum * sum;
    }
    mean /= static_cast<float>(n);
    const float ms = sq_sum / static_cast<float>(n);
    const float rstd = is_layernorm ? 1.0f / std::sqrt(ms - mean * mean + eps) : 1.0f / std::sqrt(ms + eps);
    for (size_t c = 0; c < n; ++c) {
      const float centered = is_layernorm ? (ref.residual[r * n + c] - mean) : ref.residual[r * n + c];
      ref.normed[r * n + c] = centered * rstd * weight[c];
    }
  }
  return ref;
}

// Exposes AddNormLayer's protected init state for direct verification of the
// Init parameter parsing (eps + optional norm_type).
class TestableAddNormLayer : public AddNormLayer {
 public:
  NormType GetNormType() const { return norm_type_; }
  float GetEps() const { return rms_norm_eps_; }
};

}  // namespace

class AddNormTest : public testing::Test {
 protected:
  void SetUp() override {
    model_config->hidden_units = 256;
    model_config->layernorm_eps = 1e-6;
    model_config->head_num = 8;
    runtime_config.max_step_token_num = 10;

    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, Singleton<Environment>::GetInstance()));
    context->global->InitDistributedConfig();
    Singleton<Environment>::GetInstance()->SetBaseModelConfig(model_config);

    context->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_KUNLUN
    // Single-card test: mirror production's single-card path (see layer_test_base.h).
    context->device->ext->InitBkcl(context->device->GetDeviceId(), /*world_size=*/1);
#else
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device->ext->InitNcclParam(nccl_uid);
#endif
  }

  void TearDown() override {}

  LayerCreationContext CreateCtx(std::shared_ptr<FakeWeight> fake_weight, DataType dtype) {
    model_config->weight_data_type = dtype;
    runtime_config.inter_data_type = dtype;
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;
    SetDevice(0);
    buffer_mgr.SetRank(0);

    LayerCreationContext ctx;
    ctx.Init(fake_weight, context, 0, pipeline_config, runtime_config, &buffer_mgr);
    return ctx;
  }

  // Fill a device tensor with random fp32 values (cast to dtype) and keep the host values.
  // Callers must pass distinct seeds: identical seeds make input and residual elementwise
  // identical, degrading residual = input + residual into 2 * input and hiding
  // swap / single-side-multiply bugs.
  std::vector<float> FillAndKeepHost(Tensor& tensor, uint32_t seed) {
    size_t num_elements = tensor.GetElementNumber();
    std::vector<float> host_data(num_elements);
    CustomRandomGenerator rng(seed);
    for (size_t i = 0; i < num_elements; i++) {
      host_data[i] = rng.Normal(0.0f, 0.5f);
    }
    Tensor host_tensor(MemoryLocation::LOCATION_HOST, tensor.dtype, tensor.shape);
    CopyVectorToHostTensor(host_tensor, tensor.dtype, host_data);
    // Streamless Memcpy is an async copy on the default stream: unordered with
    // the compute stream, and the pinned host buffer could even be freed before
    // the copy completes. Issue the H2D copy on the compute stream (ordered
    // after pending kernels) and wait for it to finish.
    MemcpyAsync(tensor.GetPtr<void>(), host_tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    return host_data;
  }

  // Fill the fake FP16 norm weight with a deterministic O(1)-magnitude pattern (N(1, 0.25))
  // and return the host values. FakeWeight's default initializer memsets every byte to 0x01,
  // i.e. the FP16 subnormal 0x0101 ≈ 1.53e-5 — with weights that tiny, ref.normed ≈ 1e-5 and
  // the normed assertion tolerance was vacuously true (the layernorm branch was effectively
  // only checked for "does not crash").
  std::vector<float> FillWeightAndKeepHost(FakeWeight& fake_weight, const std::string& weight_name, size_t n) {
    std::vector<float> w(n);
    CustomRandomGenerator rng(7);
    for (size_t i = 0; i < n; ++i) {
      w[i] = rng.Normal(1.0f, 0.25f);
    }
    Tensor weight = fake_weight.GetModelWeights(weight_name);
    Tensor host_w(MemoryLocation::LOCATION_HOST, TYPE_FP16, weight.shape);
    CopyVectorToHostTensor(host_w, TYPE_FP16, w);
    MemcpyAsync(weight.GetPtr<void>(), host_w.GetPtr<void>(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    return w;
  }

  // Download a FP16 device tensor to host as fp32 values.
  std::vector<float> ToHostFloat(const Tensor& tensor) {
    size_t num_elements = tensor.GetElementNumber();
    Tensor host_tensor(MemoryLocation::LOCATION_HOST, tensor.dtype, tensor.shape);
    // Streamless Memcpy is an async copy on the default stream, so the CPU could
    // read partially-copied data from the pinned host buffer. Issue the D2H copy
    // on the compute stream (ordered after pending kernels) and wait for it to
    // finish before reading.
    MemcpyAsync(host_tensor.GetPtr<void>(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    // FP16 data is reinterpreted via the cross-platform half type (IEEE 754 binary16).
    const half_float::half* ptr = reinterpret_cast<const half_float::half*>(host_tensor.GetPtr<void>());
    std::vector<float> host_data(num_elements);
    for (size_t i = 0; i < num_elements; i++) {
      host_data[i] = static_cast<float>(ptr[i]);
    }
    return host_data;
  }

  // Run the AddNorm module in-place and verify against the host fp32 reference.
  void RunAndCheck(AddNorm& add_norm, size_t m, size_t n, const std::vector<float>& weight_f, bool is_layernorm) {
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor residual(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    std::vector<float> input_f = FillAndKeepHost(input, /*seed=*/42);
    std::vector<float> residual_f = FillAndKeepHost(residual, /*seed=*/43);
    // Self-check: if the two fills ever become identical again, residual = input + residual
    // degenerates to 2 * input and the residual assertion loses its discriminating power.
    float max_input_diff = 0.0f;
    for (size_t i = 0; i < m * n; ++i) {
      if (const float d = std::fabs(input_f[i] - residual_f[i]); d > max_input_diff) {
        max_input_diff = d;
      }
    }
    EXPECT_GT(max_input_diff, 0.0f);

    EXPECT_TRUE(add_norm.Forward(&input, &residual, &input).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());

    const std::vector<float> normed_f = ToHostFloat(input);
    const std::vector<float> residual_out_f = ToHostFloat(residual);
    const AddNormHostRef ref =
        ComputeAddNormRef(input_f, residual_f, weight_f, m, n, model_config->layernorm_eps, is_layernorm);

    const float atol_residual = 1e-2f;
    const float rtol_norm = 1e-2f;
    for (size_t i = 0; i < m * n; ++i) {
      EXPECT_NEAR(residual_out_f[i], ref.residual[i], atol_residual) << "residual idx " << i;
      // Relative tolerance: with the O(1)-magnitude weights from FillWeightAndKeepHost,
      // ref.normed is O(1), so a plain fixed atol could mask scale or mean-subtraction errors.
      EXPECT_NEAR(normed_f[i], ref.normed[i], rtol_norm * (1.0f + std::fabs(ref.normed[i]))) << "normed idx " << i;
    }
  }

 protected:
  std::shared_ptr<BaseModelConfig> model_config = std::make_shared<BaseModelConfig>();
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  BufferManager buffer_mgr;
  std::shared_ptr<Context> context;
};

// Default constructor: legacy add+rmsnorm behavior (FP16).
TEST_F(AddNormTest, ForwardRMSNormDefault) {
  const size_t m = 4;
  const size_t n = 256;
  const std::string weight_name = "test.add_norm.weight";

  auto fake_weight = std::make_shared<FakeWeight>(0);
  fake_weight->CreateWeight(weight_name, {n}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
  auto ctx = CreateCtx(fake_weight, TYPE_FP16);
  const std::vector<float> weight_f = FillWeightAndKeepHost(*fake_weight, weight_name, n);

  AddNorm add_norm(weight_name, model_config->layernorm_eps, ctx);
  RunAndCheck(add_norm, m, n, weight_f, /*is_layernorm=*/false);
}

// Explicit "rmsnorm": equivalent to the default (FP16).
TEST_F(AddNormTest, ForwardRMSNormExplicit) {
  const size_t m = 4;
  const size_t n = 256;
  const std::string weight_name = "test.add_norm.weight";

  auto fake_weight = std::make_shared<FakeWeight>(0);
  fake_weight->CreateWeight(weight_name, {n}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
  auto ctx = CreateCtx(fake_weight, TYPE_FP16);
  const std::vector<float> weight_f = FillWeightAndKeepHost(*fake_weight, weight_name, n);

  AddNorm add_norm(weight_name, model_config->layernorm_eps, ctx, "rmsnorm");
  RunAndCheck(add_norm, m, n, weight_f, /*is_layernorm=*/false);
}

// "layernorm": fused mean-subtracting add+layernorm path (FP16).
TEST_F(AddNormTest, ForwardLayerNorm) {
  const size_t m = 4;
  const size_t n = 256;
  const std::string weight_name = "test.add_norm.weight";

  auto fake_weight = std::make_shared<FakeWeight>(0);
  fake_weight->CreateWeight(weight_name, {n}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
  auto ctx = CreateCtx(fake_weight, TYPE_FP16);
  const std::vector<float> weight_f = FillWeightAndKeepHost(*fake_weight, weight_name, n);

  AddNorm add_norm(weight_name, model_config->layernorm_eps, ctx, "layernorm");
  RunAndCheck(add_norm, m, n, weight_f, /*is_layernorm=*/true);
}

// The "layernorm" and "rmsnorm" flavors must produce genuinely different normed outputs on
// the same input: LayerNorm subtracts the row mean, RMSNorm does not. Guards against the
// norm_type parameter being silently ignored.
TEST_F(AddNormTest, LayerNormVsRmsNormDiverge) {
  const size_t m = 4;
  const size_t n = 256;
  const std::string weight_name = "test.add_norm.weight";

  auto fake_weight = std::make_shared<FakeWeight>(0);
  fake_weight->CreateWeight(weight_name, {n}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
  auto ctx = CreateCtx(fake_weight, TYPE_FP16);
  FillWeightAndKeepHost(*fake_weight, weight_name, n);

  AddNorm layernorm_add_norm(weight_name, model_config->layernorm_eps, ctx, "layernorm");
  AddNorm rmsnorm_add_norm(weight_name, model_config->layernorm_eps, ctx, "rmsnorm");

  // Same input data for both flavors; fresh in-place tensors per run.
  std::vector<float> normed_ln;
  std::vector<float> normed_rn;
  for (int use_layernorm = 0; use_layernorm <= 1; ++use_layernorm) {
    AddNorm& add_norm = use_layernorm ? layernorm_add_norm : rmsnorm_add_norm;
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor residual(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    FillAndKeepHost(input, /*seed=*/42);
    FillAndKeepHost(residual, /*seed=*/43);
    EXPECT_TRUE(add_norm.Forward(&input, &residual, &input).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    if (use_layernorm) {
      normed_ln = ToHostFloat(input);
    } else {
      normed_rn = ToHostFloat(input);
    }
  }

  // Per-element gap = |mean * rstd * weight|: with O(1) weights the typical row shift is
  // ~5e-2, far above FP16 noise (~1e-3) — any threshold in between works.
  float max_gap = 0.0f;
  for (size_t i = 0; i < m * n; ++i) {
    if (const float gap = std::fabs(normed_ln[i] - normed_rn[i]); gap > max_gap) {
      max_gap = gap;
    }
  }
  EXPECT_GT(max_gap, 1e-2f) << "layernorm and rmsnorm outputs are identical — norm_type is ignored";
}

// Unsupported norm type must throw at construction.
TEST_F(AddNormTest, ConstructorInvalidNormType) {
  const size_t n = 256;
  const std::string weight_name = "test.add_norm.weight";

  auto fake_weight = std::make_shared<FakeWeight>(0);
  fake_weight->CreateWeight(weight_name, {n}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
  auto ctx = CreateCtx(fake_weight, TYPE_FP16);

  EXPECT_ANY_THROW({ AddNorm add_norm(weight_name, model_config->layernorm_eps, ctx, "invalid_norm_type"); });
}

// Direct AddNormLayer::Init checks: eps parsing and the optional norm_type
// parameter. A single-parameter Init (legacy call sites, e.g. the AddNorm
// module before this feature) must keep the RMSNORM default.
TEST_F(AddNormTest, AddNormLayerInit) {
  const float eps = 1e-5f;
  const int rank = 0;
  runtime_config.inter_data_type = TYPE_FP16;

  // Single-parameter Init: norm_type_ defaults to RMSNORM (backward compatibility).
  {
    TestableAddNormLayer layer;
    EXPECT_TRUE(layer.Init({eps}, runtime_config, context, rank).OK());
    EXPECT_EQ(layer.GetNormType(), NormType::RMSNORM);
    EXPECT_FLOAT_EQ(layer.GetEps(), eps);
  }

  // Two-parameter Init: explicit RMSNORM.
  {
    TestableAddNormLayer layer;
    EXPECT_TRUE(layer.Init({eps, NormType::RMSNORM}, runtime_config, context, rank).OK());
    EXPECT_EQ(layer.GetNormType(), NormType::RMSNORM);
    EXPECT_FLOAT_EQ(layer.GetEps(), eps);
  }

  // Two-parameter Init: explicit LAYERNORM selects the mean-subtracting fused kernel.
  {
    TestableAddNormLayer layer;
    EXPECT_TRUE(layer.Init({eps, NormType::LAYERNORM}, runtime_config, context, rank).OK());
    EXPECT_EQ(layer.GetNormType(), NormType::LAYERNORM);
    EXPECT_FLOAT_EQ(layer.GetEps(), eps);
  }
}
