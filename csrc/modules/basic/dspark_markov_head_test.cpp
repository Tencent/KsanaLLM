/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/dspark_markov_head.h"

#include "configure/context.h"
#include "configure/environment.h"
#include "models/base/fake_weight_for_test.h"
#include "tests/test.h"
#include "utils/random_generator.h"
#include "utils/tensor.h"

namespace ksana_llm {

class ConfidenceTrackingWeight : public FakeWeight {
 public:
  using FakeWeight::FakeWeight;

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weight_name == "confidence_head.proj.weight") ++confidence_lookups;
    return FakeWeight::GetModelWeights(weight_name);
  }

  size_t confidence_lookups = 0;
};

#ifdef ENABLE_KUNLUN
static bfloat16 MarkovTestBf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fff + ((bits >> 16) & 1);
  return static_cast<bfloat16>(bits >> 16);
}
#endif

class DSparkMarkovHeadTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    model_config->hidden_units = 128;
    model_config->vocab_size = 32;
    model_config->layernorm_eps = 1e-6;
    model_config->weight_data_type = TYPE_BF16;
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.max_step_token_num = 16;
    runtime_config.use_fast_bfp16_fc = GetParam();
    runtime_config.parallel_basic_config.tensor_parallel_size = 1;

    Singleton<Environment>::GetInstance()->SetBaseModelConfig(model_config);
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;

    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, Singleton<Environment>::GetInstance()));
    context->global->InitDistributedConfig();

    context->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device->ext->InitNcclParam(nccl_uid);
#endif
  }

  void TearDown() override {}

 protected:
  std::shared_ptr<BaseModelConfig> model_config = std::make_shared<BaseModelConfig>();
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  BufferManager buffer_mgr;
  std::shared_ptr<Context> context;

  void CheckMarkovForward(DataType confidence_dtype, bool enable_adaptive_mtp);

  // Fill a device tensor with values from a host vector<float> using dtype conversion.
  template <typename T>
  void FillDevice(Tensor& tensor, const std::vector<float>& src) {
    Tensor host(MemoryLocation::LOCATION_HOST, tensor.dtype, tensor.shape);
#ifdef ENABLE_KUNLUN
    for (size_t i = 0; i < src.size(); ++i) host.GetPtr<bfloat16>()[i] = MarkovTestBf16(src[i]);
#else
    std::vector<float> src_copy = src;
    CopyVectorToHostTensor(host, tensor.dtype, src_copy);
#endif
    Memcpy(tensor.GetPtr<void>(), host.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  }
};

// Full-path Forward with tp=1 (model_comm_ is null so AllGathers are skipped).
// Verifies embed lookup + w2 matmul + out = cast<float>(bf16 logits) + bias against a CPU reference.
void DSparkMarkovHeadTest::CheckMarkovForward(DataType confidence_dtype, bool enable_adaptive_mtp) {
#ifdef ENABLE_DCU
  GTEST_SKIP() << "DSpark Markov embedding lookup is not implemented on DCU.";
#endif
  SetDevice(0);
  buffer_mgr.SetRank(0);
  runtime_config.enable_adaptive_mtp = enable_adaptive_mtp;
  Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;

  const size_t V = model_config->vocab_size;
  const size_t R = 16;
  const size_t B = 4;
  const std::string w1_name = "markov_head.markov_w1.weight";
  const std::string w2_name = "markov_head.markov_w2.weight";
  const std::string confidence_name = "confidence_head.proj.weight";

  // markov_w1 is [V, R]; markov_w2 keeps [V, R] on Kunlun and is transposed to [R, V] on CUDA.
  auto fake_weight = std::make_shared<ConfidenceTrackingWeight>(0);
  fake_weight->CreateWeight(w1_name, {V, R}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
  if (confidence_dtype != TYPE_INVALID) {
    fake_weight->CreateWeight(confidence_name, {model_config->hidden_units + R, 1}, confidence_dtype,
                              MemoryLocation::LOCATION_DEVICE);
  }
#ifdef ENABLE_KUNLUN
  fake_weight->CreateWeight(w2_name, {V, R}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
#else
  fake_weight->CreateWeight(w2_name, {R, V}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
#endif

  RandomGenerator<float> gen(42);
  std::vector<float> w1_host(V * R), w2_host(V * R);
  for (auto& v : w1_host) v = gen(-0.1f, 0.1f);
  for (auto& v : w2_host) v = gen(-0.1f, 0.1f);
#ifndef ENABLE_KUNLUN
  // Transpose w2_host from logical [V, R] to device [R, V] before filling.
  std::vector<float> w2_host_transposed(V * R);
  for (size_t v = 0; v < V; v++) {
    for (size_t r = 0; r < R; r++) {
      w2_host_transposed[r * V + v] = w2_host[v * R + r];
    }
  }
#endif
  Tensor w1 = fake_weight->GetModelWeights(w1_name);
  Tensor w2 = fake_weight->GetModelWeights(w2_name);
  FillDevice<bfloat16>(w1, w1_host);
#ifdef ENABLE_KUNLUN
  FillDevice<bfloat16>(w2, w2_host);
#else
  FillDevice<bfloat16>(w2, w2_host_transposed);
#endif

  LayerCreationContext creation_ctx;
  creation_ctx.Init(fake_weight, context, 0, pipeline_config, runtime_config, &buffer_mgr);

  if (enable_adaptive_mtp && confidence_dtype != TYPE_BF16) {
    EXPECT_THROW(DSparkMarkovHead(w1_name, w2_name, confidence_name, creation_ctx, DEFAULT_LINEAR_BACKEND),
                 std::runtime_error);
    EXPECT_EQ(fake_weight->confidence_lookups, 1u);
    EXPECT_TRUE(creation_ctx.runtime_config.enable_adaptive_mtp);
    return;
  }
  DSparkMarkovHead head(w1_name, w2_name, confidence_name, creation_ctx, DEFAULT_LINEAR_BACKEND);
  EXPECT_EQ(fake_weight->confidence_lookups, enable_adaptive_mtp ? 1u : 0u);
  EXPECT_EQ(creation_ctx.runtime_config.enable_adaptive_mtp, enable_adaptive_mtp);

  // Inputs.
  Tensor token_ids(MemoryLocation::LOCATION_DEVICE, TYPE_UINT32, {B});
  std::vector<uint32_t> token_ids_host = {0, 3, 7, static_cast<uint32_t>(V - 1)};
  Memcpy(token_ids.GetPtr<void>(), token_ids_host.data(), token_ids.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

  // The kDSpark LmHead path skips the fp32 cast, so the markov head consumes the bf16 row
  // and writes the corrected fp32 row into a separate output tensor. The embed/bias scratch
  // is a single buffer carved up internally (embed [B, R] then bias [B, V]).
  Tensor logits(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {B, V});
  std::vector<float> logits_init(B * V);
  for (size_t i = 0; i < logits_init.size(); i++) logits_init[i] = 0.01f * static_cast<float>(i);
  FillDevice<bfloat16>(logits, logits_init);
  Tensor logits_out(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {B, V});
  Tensor scratch(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {B, R + V});

  EXPECT_TRUE(head.Forward(token_ids.GetPtr<uint32_t>(), B, logits, logits_out, scratch).OK());

  StreamSynchronize(context->device->GetPrimaryComputeStream());

  std::vector<float> out(B * V);
  Memcpy(out.data(), logits_out.GetPtr<void>(), logits_out.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);

  // CPU reference: bias[b, v] = sum_r bf16(w1[tok, r]) * bf16(w2[v, r]);
  // out[b, v] = bf16(logits[b, v]) + bias.
  auto to_bf16 = [](float f) {
#ifdef ENABLE_KUNLUN
    uint32_t bits = static_cast<uint32_t>(MarkovTestBf16(f)) << 16;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#else
#  ifdef ENABLE_DCU
    return hygon_test::ToFloat(hygon_test::FromFloat<bfloat16>(f));
#  else
    return static_cast<float>(static_cast<bfloat16>(f));
#  endif
#endif
  };
  for (size_t b = 0; b < B; b++) {
    uint32_t tok = token_ids_host[b];
    for (size_t v = 0; v < V; v++) {
      float acc = 0.0f;
      for (size_t r = 0; r < R; r++) {
        acc += to_bf16(w1_host[tok * R + r]) * to_bf16(w2_host[v * R + r]);
      }
      float expected = to_bf16(logits_init[b * V + v]) + to_bf16(acc);
      EXPECT_NEAR(expected, out[b * V + v], 5e-3f) << "b=" << b << " v=" << v;
    }
  }
}

TEST_P(DSparkMarkovHeadTest, ForwardBf16Tp1) { CheckMarkovForward(TYPE_INVALID, false); }

TEST_P(DSparkMarkovHeadTest, FixedWidthDoesNotLoadConfidenceWeight) { CheckMarkovForward(TYPE_FP16, false); }

TEST_P(DSparkMarkovHeadTest, RejectsMissingConfidenceWhenAdaptiveEnabled) { CheckMarkovForward(TYPE_INVALID, true); }

TEST_P(DSparkMarkovHeadTest, RejectsNonBf16ConfidenceWhenAdaptiveEnabled) { CheckMarkovForward(TYPE_FP16, true); }

TEST_P(DSparkMarkovHeadTest, AdaptiveBf16ConfidenceStaysEnabled) { CheckMarkovForward(TYPE_BF16, true); }

TEST_P(DSparkMarkovHeadTest, RejectsMismatchedVocabBeforeDeviceAccess) {
  const size_t V = model_config->vocab_size, R = 16;
  auto weights = std::make_shared<FakeWeight>(0);
  weights->CreateWeight("w1", {V, R}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
  weights->CreateWeight("confidence", {model_config->hidden_units + R, 1}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
#ifdef ENABLE_KUNLUN
  weights->CreateWeight("w2", {V - 1, R}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
#else
  weights->CreateWeight("w2", {R, V - 1}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
#endif
  LayerCreationContext creation_ctx;
  creation_ctx.Init(weights, context, 0, pipeline_config, runtime_config, &buffer_mgr);
  DSparkMarkovHead head("w1", "w2", "confidence", creation_ctx, DEFAULT_LINEAR_BACKEND);
  Tensor logits, output, scratch;
  logits.shape = {1, V};
  EXPECT_THROW(head.Forward(nullptr, 1, logits, output, scratch), std::runtime_error);
}

TEST_P(DSparkMarkovHeadTest, RejectsNonBf16ScratchBeforeDeviceAccess) {
  const size_t V = model_config->vocab_size, R = 16;
  auto weights = std::make_shared<FakeWeight>(0);
  weights->CreateWeight("w1", {V, R}, TYPE_BF16, LOCATION_DEVICE);
#ifdef ENABLE_KUNLUN
  weights->CreateWeight("w2", {V, R}, TYPE_BF16, LOCATION_DEVICE);
#else
  weights->CreateWeight("w2", {R, V}, TYPE_BF16, LOCATION_DEVICE);
#endif
  LayerCreationContext creation;
  creation.Init(weights, context, 0, pipeline_config, runtime_config, &buffer_mgr);
  DSparkMarkovHead head("w1", "w2", "confidence", creation, DEFAULT_LINEAR_BACKEND);
  // The embedding view inherits scratch.dtype; sufficient capacity does not make FP16 bytes BF16.
  Tensor logits, output, scratch;
  logits.shape = {1, V};
  scratch.dtype = TYPE_FP16;
  scratch.shape = {1, R + V};
  try {
    head.Forward(nullptr, 1, logits, output, scratch);
    FAIL() << "FP16 embedding scratch must be rejected before device access";
  } catch (const std::runtime_error& error) {
    EXPECT_THAT(error.what(), testing::HasSubstr("require BF16 scratch"));
  }
}

#ifdef ENABLE_KUNLUN
TEST_P(DSparkMarkovHeadTest, ConfidenceUsesPreviousTokenEmbedding) {
  runtime_config.enable_adaptive_mtp = true;
  Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;
  const size_t V = model_config->vocab_size, H = model_config->hidden_units, R = 16, B = 3, K = 5;
  auto weights = std::make_shared<FakeWeight>(0);
  weights->CreateWeight("w1", {V, R}, TYPE_BF16, LOCATION_DEVICE);
  weights->CreateWeight("w2", {V, R}, TYPE_BF16, LOCATION_DEVICE);
  weights->CreateWeight("confidence", {H + R, 1}, TYPE_BF16, LOCATION_DEVICE);
  std::vector<float> w1(V * R), proj(H + R, 0.0625f), hidden(B * H, 0.125f);
  for (size_t i = 0; i < w1.size(); ++i) w1[i] = (static_cast<int>(i / R) - 8) * 0.03125f;
  Tensor w1_tensor = weights->GetModelWeights("w1"), w2_tensor = weights->GetModelWeights("w2");
  Tensor confidence_weight = weights->GetModelWeights("confidence");
  FillDevice<bfloat16>(w1_tensor, w1);
  FillDevice<bfloat16>(w2_tensor, std::vector<float>(V * R, 0.0f));
  FillDevice<bfloat16>(confidence_weight, proj);
  LayerCreationContext creation;
  creation.Init(weights, context, 0, pipeline_config, runtime_config, &buffer_mgr);
  DSparkMarkovHead head("w1", "w2", "confidence", creation, DEFAULT_LINEAR_BACKEND);
  const std::vector<uint32_t> ids = {2, 8, 20};
  Tensor tokens(LOCATION_DEVICE, TYPE_UINT32, {B});
  Memcpy(tokens.GetPtr<void>(), ids.data(), tokens.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  Tensor h(LOCATION_DEVICE, TYPE_BF16, {B, H}), logits(LOCATION_DEVICE, TYPE_BF16, {B, V});
  FillDevice<bfloat16>(h, hidden);
  FillDevice<bfloat16>(logits, std::vector<float>(B * V, 0.0f));
  Tensor out(LOCATION_DEVICE, TYPE_FP32, {B, V}), scratch(LOCATION_DEVICE, TYPE_BF16, {B, V + R});
  Tensor confidence(LOCATION_DEVICE, TYPE_FP32, {B, K});
  auto column = confidence.GetView({B}, 2);
  ASSERT_TRUE(head.Forward(tokens.GetPtr<uint32_t>(), B, logits, out, scratch, h, column, K).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  std::vector<float> result(B * K);
  Memcpy(result.data(), confidence.GetPtr<void>(), confidence.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  for (size_t r = 0; r < B; ++r) {
    const double dot = H * 0.125 * 0.0625 + static_cast<double>(R) * (static_cast<int>(ids[r]) - 8) * 0.03125 * 0.0625;
    EXPECT_NEAR(result[r * K + 2], 1.0 / (1.0 + std::exp(-dot)), 2e-5);
  }
}
#endif

#ifdef ENABLE_KUNLUN
TEST_P(DSparkMarkovHeadTest, AdaptiveConfidencePreservesDownstreamMarkovBias) {
  constexpr size_t H = 5120, R = 256, K = 5;
  model_config->hidden_units = H;
  runtime_config.enable_adaptive_mtp = true;
  runtime_config.max_step_token_num = 1024;
  Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;
  const size_t V = model_config->vocab_size;
  auto weights = std::make_shared<FakeWeight>(0);
  weights->CreateWeight("w1", {V, R}, TYPE_BF16, LOCATION_DEVICE);
  weights->CreateWeight("w2", {V, R}, TYPE_BF16, LOCATION_DEVICE);
  weights->CreateWeight("confidence", {H + R, 1}, TYPE_BF16, LOCATION_DEVICE);
  std::vector<float> w1(V * R), w2(V * R, 0.f), projection(H + R, 0.015625f);
  for (size_t v = 0; v < V; ++v) {
    for (size_t r = 0; r < R; ++r) w1[v * R + r] = (static_cast<int>(v) - 8) * 0.03125f + (r % 7) * 0.015625f;
    w2[v * R + v] = 1.f;
  }
  Tensor w1_tensor = weights->GetModelWeights("w1"), w2_tensor = weights->GetModelWeights("w2");
  Tensor proj_tensor = weights->GetModelWeights("confidence");
  FillDevice<bfloat16>(w1_tensor, w1);
  FillDevice<bfloat16>(w2_tensor, w2);
  FillDevice<bfloat16>(proj_tensor, projection);
  LayerCreationContext creation;
  creation.Init(weights, context, 0, pipeline_config, runtime_config, &buffer_mgr);
  DSparkMarkovHead head("w1", "w2", "confidence", creation, DEFAULT_LINEAR_BACKEND);
  // Include multi-wave execution and batches beyond the original sweep range.
  for (size_t batch : {3u, 193u, 511u, 512u, 769u, 1024u}) {
    SCOPED_TRACE(batch);
    std::vector<uint32_t> ids(batch);
    for (size_t b = 0; b < batch; ++b) ids[b] = b % V;
    Tensor tokens(LOCATION_DEVICE, TYPE_UINT32, {batch});
    Memcpy(tokens.GetPtr<void>(), ids.data(), tokens.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Tensor hidden(LOCATION_DEVICE, TYPE_BF16, {batch, H}), logits(LOCATION_DEVICE, TYPE_BF16, {batch, V});
    FillDevice<bfloat16>(hidden, std::vector<float>(batch * H, 0.125f));
    FillDevice<bfloat16>(logits, std::vector<float>(batch * V, 0.125f));
    Tensor scratch(LOCATION_DEVICE, TYPE_BF16, {batch, R + V}), out(LOCATION_DEVICE, TYPE_FP32, {batch, V});
    Tensor confidence(LOCATION_DEVICE, TYPE_FP32, {batch, K});
    const std::vector<float> guard(batch * K, -7.f);
    Memcpy(confidence.GetPtr<void>(), guard.data(), confidence.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    auto column = confidence.GetView({batch}, 2);
    ASSERT_TRUE(head.Forward(tokens.GetPtr<uint32_t>(), batch, logits, out, scratch, hidden, column, K).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    std::vector<float> actual(batch * V), scores(batch * K);
    Memcpy(actual.data(), out.GetPtr<void>(), out.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(scores.data(), confidence.GetPtr<void>(), confidence.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (size_t b = 0; b < batch; ++b) {
      double dot = H * 0.125 * 0.015625;
      for (size_t r = 0; r < R; ++r) dot += w1[ids[b] * R + r] * 0.015625;
      EXPECT_NEAR(scores[b * K + 2], 1. / (1. + std::exp(-dot)), 2e-5);
      for (size_t k = 0; k < K; ++k) {
        if (k != 2) {
          EXPECT_EQ(scores[b * K + k], -7.f);
        }
      }
      for (size_t v = 0; v < V; ++v) EXPECT_EQ(actual[b * V + v], 0.125f + w1[ids[b] * R + v]);
    }
  }
}

TEST_P(DSparkMarkovHeadTest, RejectsNonBf16EmbeddingWeights) {
  auto weights = std::make_shared<FakeWeight>(0);
  weights->CreateWeight("w1", {32, 16}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
  weights->CreateWeight("w2", {32, 16}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
  weights->CreateWeight("confidence", {model_config->hidden_units + 16, 1}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
  LayerCreationContext creation_ctx;
  creation_ctx.Init(weights, context, 0, pipeline_config, runtime_config, &buffer_mgr);
  EXPECT_THROW(DSparkMarkovHead("w1", "w2", "confidence", creation_ctx, DEFAULT_LINEAR_BACKEND), std::runtime_error);
}

TEST_P(DSparkMarkovHeadTest, EmptyLookupDoesNotDereferencePointers) {
  DSparkLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context, 0).OK());
  EXPECT_TRUE(
      layer.ForwardMarkovEmbedConfidence(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 256, 32, 1).OK());
}
#endif

#ifdef ENABLE_KUNLUN
INSTANTIATE_TEST_SUITE_P(KunlunGemmModes, DSparkMarkovHeadTest, testing::Values(false, true));
#else
INSTANTIATE_TEST_SUITE_P(DefaultGemm, DSparkMarkovHeadTest, testing::Values(false));
#endif

}  // namespace ksana_llm
