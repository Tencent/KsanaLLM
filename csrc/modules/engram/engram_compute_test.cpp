/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_compute.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <device/device_utils.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "layers/engram_layer.h"
#include "layers/nvidia/engram_gate_geometry.h"
#include "modules/engram/engram_kv_workspace.h"
#include "tests/test.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr int kTokens = 3;
constexpr int kHcMult = 4;
constexpr int kHidden = 256;
constexpr float kEps = 1e-20f;

TEST(EngramGateContractTest, RejectsUnsupportedLayoutsAndGridOverflowBeforeLaunching) {
  const EngramKvLayout rank_major{EngramKvLayoutType::kRankMajor, 4};
  EXPECT_TRUE(IsCudaEngramGateGeometryValid(rank_major, 3, 4, 5120));
  EXPECT_TRUE(IsCudaEngramGateGeometryValid(rank_major, 0, 4, 5120));
  EXPECT_FALSE(IsCudaEngramGateGeometryValid(rank_major, -1, 4, 5120));
  EXPECT_FALSE(IsCudaEngramGateGeometryValid(rank_major, 3, 2, 5120));
  EXPECT_FALSE(IsCudaEngramGateGeometryValid({EngramKvLayoutType::kRankMajor, 2}, 3, 4, 5120));
  EXPECT_FALSE(IsCudaEngramGateGeometryValid(rank_major, 3, 4, 64));
  EXPECT_FALSE(IsCudaEngramGateGeometryValid(rank_major, std::numeric_limits<int>::max(), 4, 5120));
  EXPECT_FALSE(SupportsCudaEngramKvLayout({EngramKvLayoutType::kTokenMajor, 1},
                                         std::numeric_limits<int>::max(), 2));
  EXPECT_THROW(LaunchEngramGateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 2, 5120, 1e-6f,
                                         nullptr, nullptr, -1, rank_major), std::runtime_error);
  EXPECT_THROW(LaunchEngramGateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 5120, 1e-6f,
                                         nullptr, nullptr, -1, rank_major), std::runtime_error);
  EXPECT_NO_THROW(LaunchEngramGateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 5120, 1e-6f,
                                            nullptr, nullptr, -1, rank_major));
}

// Mirror of Engram.forward in the model's inference/model.py:350-365, in fp32.
void ReferenceGate(const std::vector<float>& hidden, const std::vector<float>& kv, const std::vector<float>& q_weight,
                   const std::vector<float>& k_weight, std::vector<float>& out) {
  out = hidden;
  for (int token = 0; token < kTokens; ++token) {
    for (int copy = 0; copy < kHcMult; ++copy) {
      const float* key = &kv[(token * (kHcMult + 1) + copy) * kHidden];
      const float* value = &kv[(token * (kHcMult + 1) + kHcMult) * kHidden];
      const float* h_in = &hidden[(token * kHcMult + copy) * kHidden];
      float* h_out = &out[(token * kHcMult + copy) * kHidden];
      const float* w_q = &q_weight[copy * kHidden];
      const float* w_k = &k_weight[copy * kHidden];

      float sum_h2 = 0.0f, sum_key2 = 0.0f, dot = 0.0f;
      for (int i = 0; i < kHidden; ++i) {
        sum_h2 += h_in[i] * h_in[i];
        sum_key2 += key[i] * key[i];
        dot += h_in[i] * w_q[i] * w_k[i] * key[i];
      }
      const float rstd = (1.0f / std::sqrt(sum_h2 / kHidden + kEps)) * (1.0f / std::sqrt(sum_key2 / kHidden + kEps));
      const float score = dot * rstd / std::sqrt(static_cast<float>(kHidden));
      const float magnitude = std::copysign(std::sqrt(std::max(std::fabs(score), 1e-6f)), score);
      const float gate = 1.0f / (1.0f + std::exp(-magnitude));
      for (int i = 0; i < kHidden; ++i) {
        h_out[i] = h_in[i] + gate * value[i];
      }
    }
  }
}

// fp8 e4m3 -> float per the OCP FP8 spec: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
float Fp8E4m3ToFloat(uint8_t byte) {
  const float sign = (byte & 0x80) != 0 ? -1.0f : 1.0f;
  const int exponent = (byte >> 3) & 0x0F;
  const int mantissa = byte & 0x07;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa) / 8.0f, -6);
  }
  // Exponent 15 with all mantissa bits set is NaN; the generator below never produces it.
  return sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
}

std::vector<float> RandomVector(size_t size, unsigned seed) {
  std::mt19937 engine(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> values(size);
  for (size_t i = 0; i < size; ++i) {
    values[i] = dist(engine);
  }
  return values;
}

std::vector<__nv_bfloat16> ToBf16(const std::vector<float>& values) {
  std::vector<__nv_bfloat16> out(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = __float2bfloat16(values[i]);
  }
  return out;
}

}  // namespace

namespace {

class EngramDeviceBuffer {
 public:
  explicit EngramDeviceBuffer(size_t bytes) {
    const auto status = cudaMalloc(&data_, bytes);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
  ~EngramDeviceBuffer() { cudaFree(data_); }
  EngramDeviceBuffer(const EngramDeviceBuffer&) = delete;
  EngramDeviceBuffer& operator=(const EngramDeviceBuffer&) = delete;
  void* Get() const { return data_; }

 private:
  void* data_ = nullptr;
};

std::vector<__nv_bfloat16> EngramPattern(size_t elements, unsigned seed) {
  std::vector<__nv_bfloat16> values(elements);
  for (size_t i = 0; i < elements; ++i) {
    const int value = static_cast<int>((i * 73 + i / 127 + seed * 19) % 257) - 128;
    values[i] = __float2bfloat16(static_cast<float>(value) / 64.0f);
  }
  if (!values.empty()) values[0] = __float2bfloat16(-0.0f);
  return values;
}

class EngramRankMajorGateTest : public ::testing::TestWithParam<std::tuple<int, int>> {};

TEST_P(EngramRankMajorGateTest, BitwiseMatchesTokenMajor) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count == 0) GTEST_SKIP() << "no CUDA device available";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  const int hidden = std::get<0>(GetParam());
  const int tokens = std::get<1>(GetParam());
  constexpr int hc = 4;
  const size_t width = (hc + 1) * hidden;
  const size_t slice = width / 4;
  const size_t residual_values = static_cast<size_t>(tokens) * hc * hidden;
  const size_t residual_bytes = residual_values * sizeof(__nv_bfloat16);
  const auto residual = EngramPattern(residual_values, tokens + 1);
  const auto contiguous = EngramPattern(static_cast<size_t>(tokens) * width, tokens + 2);
  std::vector<__nv_bfloat16> raw(contiguous.size());
  // This is the independent inverse of the existing [P,T,S] -> [T,P,S] permutation.
  for (size_t rank = 0; rank < 4; ++rank) {
    for (int token = 0; token < tokens; ++token) {
      std::memcpy(raw.data() + (rank * tokens + token) * slice,
                  contiguous.data() + static_cast<size_t>(token) * width + rank * slice,
                  slice * sizeof(__nv_bfloat16));
    }
  }
  const auto q = EngramPattern(hc * hidden, 3);
  const auto k = EngramPattern(hc * hidden, 4);
  std::vector<int32_t> ids(tokens, 17);
  for (int token = 0; token < tokens; token += 7) ids[token] = -7;

  EngramDeviceBuffer d_residual(residual_bytes), d_old(residual_bytes), d_new(residual_bytes);
  // Exact live allocations let memcheck catch capacity-stride mistakes even on a small step.
  EngramDeviceBuffer d_raw(raw.size() * sizeof(__nv_bfloat16));
  EngramDeviceBuffer d_contiguous(contiguous.size() * sizeof(__nv_bfloat16));
  EngramDeviceBuffer d_q(q.size() * sizeof(__nv_bfloat16)), d_k(k.size() * sizeof(__nv_bfloat16));
  EngramDeviceBuffer d_ids(ids.size() * sizeof(int32_t));
  ASSERT_EQ(cudaMemcpy(d_residual.Get(), residual.data(), residual_bytes, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_raw.Get(), raw.data(), raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_contiguous.Get(), contiguous.data(), contiguous.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_q.Get(), q.data(), q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_k.Get(), k.data(), k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_ids.Get(), ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
  std::vector<__nv_bfloat16> expected(residual_values), actual(residual_values);
  const EngramKvLayout layout{EngramKvLayoutType::kRankMajor, 4};
  for (float eps : {1e-20f, 1e-6f}) {
    for (bool masked : {false, true}) {
      for (bool inplace : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "H=" << hidden << " T=" << tokens << " eps=" << eps
                                         << " masked=" << masked << " inplace=" << inplace);
        ASSERT_EQ(cudaMemcpy(d_old.Get(), d_residual.Get(), residual_bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_new.Get(), d_residual.Get(), residual_bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
        const auto* input_ids = masked ? static_cast<const int32_t*>(d_ids.Get()) : nullptr;
        LaunchEngramGate(inplace ? d_old.Get() : d_residual.Get(), d_contiguous.Get(), d_q.Get(), d_k.Get(),
                          d_old.Get(), tokens, hc, hidden, eps, nullptr, input_ids, -7);
        LaunchEngramGateWithLayout(inplace ? d_new.Get() : d_residual.Get(), d_raw.Get(), d_q.Get(), d_k.Get(),
                                    d_new.Get(), tokens, hc, hidden, eps, nullptr, input_ids, -7, layout);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(expected.data(), d_old.Get(), residual_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual.data(), d_new.Get(), residual_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(std::memcmp(expected.data(), actual.data(), residual_bytes), 0);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Layouts, EngramRankMajorGateTest,
    ::testing::Combine(::testing::Values(256, 5120),
                       ::testing::Values(1, 3, 31, 32, 33, 127, 128, 129, 511, 512, 513, 8191, 8192, 8193, 9215, 9216)),
    [](const ::testing::TestParamInfo<EngramRankMajorGateTest::ParamType>& info) {
      return "H" + std::to_string(std::get<0>(info.param)) + "T" + std::to_string(std::get<1>(info.param));
    });

TEST(EngramComputeTest, LayoutValidationPrecedesDeviceWork) {
  EngramLayer layer;
  Stream stream;
  const EngramKvLayout raw{EngramKvLayoutType::kRankMajor, 4};
  EXPECT_TRUE(layer.SupportsKvLayout(raw, 4, 5120));
  EXPECT_FALSE(layer.SupportsKvLayout({EngramKvLayoutType::kRankMajor, 2}, 4, 5120));
  EXPECT_FALSE(layer.SupportsKvLayout(raw, 4, 5121));
  EXPECT_FALSE(layer.SupportsKvLayout(raw, 3, 5120));
  EXPECT_FALSE(layer.SupportsKvLayout(raw, 4, 1 << 30));
  EXPECT_FALSE(layer.SupportsKvLayout({static_cast<EngramKvLayoutType>(99), 4}, 4, 5120));
  EXPECT_FALSE(layer.GateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 5120, 1e-6f,
                                     stream, nullptr, -1, raw).OK());
  EXPECT_FALSE(layer.GateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, -1, 4, 5120, 1e-6f,
                                     stream, nullptr, -1, raw).OK());
  EXPECT_FALSE(layer.GateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, std::numeric_limits<int>::max(),
                                     4, 5120, 1e-6f, stream, nullptr, -1, raw).OK());
  EXPECT_TRUE(layer.GateWithLayout(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 5120, 1e-6f,
                                    stream, nullptr, -1, raw).OK());
  stream.Destroy();
}

TEST(EngramComputeTest, SharedReceiveMatchesPrivateGateAcrossStreamOrderedWorkspaceOverwrites) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count == 0) GTEST_SKIP() << "no CUDA device available";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  constexpr size_t hidden = 5120;
  constexpr size_t hc = 4;
  constexpr size_t capacity_tokens = 129;
  constexpr size_t width = (hc + 1) * hidden;
  constexpr size_t capacity_bytes = capacity_tokens * width * sizeof(__nv_bfloat16);
  constexpr size_t guard_bytes = 256;
  const std::vector<int> steps{129, 1, 33, 64, 128, 2, 129};
  auto owner = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                      std::vector<size_t>{capacity_bytes + guard_bytes});
  EngramKvWorkspace workspace;
  ASSERT_TRUE(workspace.Init(capacity_tokens * width, owner).OK());
  ASSERT_TRUE(workspace.Finalize().OK());
  ASSERT_EQ(cudaMemset(owner->GetPtr<void>(), 0xa7, owner->GetTotalBytes()), cudaSuccess);
  const auto q = EngramPattern(hc * hidden, 21);
  const auto k = EngramPattern(hc * hidden, 22);
  EngramDeviceBuffer d_kv(capacity_bytes), d_hidden(capacity_tokens * hc * hidden * sizeof(__nv_bfloat16));
  EngramDeviceBuffer d_private(capacity_tokens * hc * hidden * sizeof(__nv_bfloat16));
  EngramDeviceBuffer d_shared(capacity_tokens * hc * hidden * sizeof(__nv_bfloat16));
  EngramDeviceBuffer d_q(q.size() * sizeof(__nv_bfloat16)), d_k(k.size() * sizeof(__nv_bfloat16));
  ASSERT_EQ(cudaMemcpy(d_q.Get(), q.data(), q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_k.Get(), k.data(), k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);
  struct Streams {
    cudaStream_t compute = nullptr;
    cudaStream_t comm = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t finished = nullptr;
    ~Streams() {
      if (comm) cudaStreamSynchronize(comm);
      if (compute) cudaStreamSynchronize(compute);
      if (ready) cudaEventDestroy(ready);
      if (finished) cudaEventDestroy(finished);
      if (comm) cudaStreamDestroy(comm);
      if (compute) cudaStreamDestroy(compute);
    }
  };
  std::vector<std::vector<__nv_bfloat16>> kv(steps.size()), residual(steps.size());
  std::vector<std::vector<__nv_bfloat16>> expected(steps.size()), actual(steps.size());
  for (size_t i = 0; i < steps.size(); ++i) {
    kv[i] = EngramPattern(steps[i] * width, i + 31);
    residual[i] = EngramPattern(steps[i] * hc * hidden, i + 47);
    expected[i].resize(residual[i].size());
    actual[i].resize(residual[i].size());
  }
  Streams streams;
  ASSERT_EQ(cudaStreamCreateWithFlags(&streams.compute, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&streams.comm, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&streams.ready, cudaEventDisableTiming), cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&streams.finished, cudaEventDisableTiming), cudaSuccess);
  const EngramKvLayout layout{EngramKvLayoutType::kRankMajor, 4};
  for (size_t i = 0; i < steps.size(); ++i) {
    const size_t kv_bytes = kv[i].size() * sizeof(__nv_bfloat16);
    const size_t output_bytes = residual[i].size() * sizeof(__nv_bfloat16);
    ASSERT_EQ(cudaMemcpyAsync(d_kv.Get(), kv[i].data(), kv_bytes, cudaMemcpyHostToDevice, streams.compute),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(d_hidden.Get(), residual[i].data(), output_bytes, cudaMemcpyHostToDevice,
                              streams.compute), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(streams.ready, streams.compute), cudaSuccess);
    ASSERT_EQ(cudaStreamWaitEvent(streams.comm, streams.ready, 0), cudaSuccess);
    // A D2D copy exercises receive-buffer ownership; real TP4 collectives need service validation.
    ASSERT_EQ(cudaMemcpyAsync(workspace.GetTensor().GetPtr<void>(), d_kv.Get(), kv_bytes,
                              cudaMemcpyDeviceToDevice, streams.comm), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(streams.finished, streams.comm), cudaSuccess);
    ASSERT_EQ(cudaStreamWaitEvent(streams.compute, streams.finished, 0), cudaSuccess);
    LaunchEngramGateWithLayout(d_hidden.Get(), d_kv.Get(), d_q.Get(), d_k.Get(), d_private.Get(), steps[i], hc,
                               hidden, 1e-6f, streams.compute, nullptr, -1, layout);
    LaunchEngramGateWithLayout(d_hidden.Get(), workspace.GetTensor().GetPtr<void>(), d_q.Get(), d_k.Get(),
                               d_shared.Get(), steps[i], hc, hidden, 1e-6f, streams.compute, nullptr, -1, layout);
    ASSERT_EQ(cudaMemcpyAsync(expected[i].data(), d_private.Get(), output_bytes, cudaMemcpyDeviceToHost,
                              streams.compute), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(actual[i].data(), d_shared.Get(), output_bytes, cudaMemcpyDeviceToHost,
                              streams.compute), cudaSuccess);
    // The next workspace consumer must run after Gate, before the next receive overwrites the same region.
    ASSERT_EQ(cudaMemsetAsync(owner->GetPtr<void>(), static_cast<int>(i), capacity_bytes, streams.compute),
              cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(streams.compute), cudaSuccess);
  for (size_t i = 0; i < steps.size(); ++i) {
    SCOPED_TRACE(steps[i]);
    EXPECT_EQ(std::memcmp(expected[i].data(), actual[i].data(), actual[i].size() * sizeof(__nv_bfloat16)), 0);
  }
  std::vector<uint8_t> guard(guard_bytes);
  ASSERT_EQ(cudaMemcpy(guard.data(), owner->GetPtr<uint8_t>() + capacity_bytes, guard_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(guard, std::vector<uint8_t>(guard_bytes, 0xa7));
  EXPECT_EQ(owner->dtype, TYPE_UINT8);
  EXPECT_EQ(owner->GetTotalBytes(), capacity_bytes + guard_bytes);
  EXPECT_TRUE(workspace.Validate().OK());
}

}  // namespace

TEST(EngramComputeTest, DequantMatchesReference) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) {
    GTEST_SKIP() << "no CUDA device available";
  }
  SetDevice(0);

  constexpr int64_t kElements = 4096;
  constexpr int kBlock = 32;

  std::mt19937 engine(7);
  std::uniform_int_distribution<int> mantissa_exp(0, 14);  // 15 would mean NaN/Inf
  std::uniform_int_distribution<int> low_bits(0, 7);
  std::uniform_int_distribution<int> scale_bits(120, 135);

  std::vector<uint8_t> data(kElements);
  for (int64_t i = 0; i < kElements; ++i) {
    data[i] = static_cast<uint8_t>((mantissa_exp(engine) << 3) | low_bits(engine));
  }
  std::vector<uint8_t> scale(kElements / kBlock);
  for (size_t i = 0; i < scale.size(); ++i) {
    scale[i] = static_cast<uint8_t>(scale_bits(engine));
  }

  std::vector<float> expected(kElements);
  for (int64_t i = 0; i < kElements; ++i) {
    const float factor = std::ldexp(1.0f, scale[i / kBlock] - 127);
    expected[i] = Fp8E4m3ToFloat(data[i]) * factor;
  }

  void* d_data = nullptr;
  void* d_scale = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_data, data.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_scale, scale.size()), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, kElements * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_data, data.data(), data.size(), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_scale, scale.data(), scale.size(), cudaMemcpyHostToDevice), cudaSuccess);

  LaunchEngramDequant(d_data, d_scale, d_out, kElements, kBlock, nullptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<__nv_bfloat16> actual(kElements);
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

  // bf16 keeps about 8 mantissa bits, so compare relative error instead of exact equality.
  float worst_relative = 0.0f;
  for (int64_t i = 0; i < kElements; ++i) {
    const float got = __bfloat162float(actual[i]);
    const float denom = std::max(std::fabs(expected[i]), 1e-3f);
    worst_relative = std::max(worst_relative, std::fabs(got - expected[i]) / denom);
  }
  EXPECT_LT(worst_relative, 0.01f) << "dequant diverged from 2^(scale-127) * fp8";

  cudaFree(d_data);
  cudaFree(d_scale);
  cudaFree(d_out);
}

TEST(EngramComputeTest, GateMatchesReferenceForward) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) {
    GTEST_SKIP() << "no CUDA device available";
  }
  SetDevice(0);

  const size_t hidden_size = static_cast<size_t>(kTokens) * kHcMult * kHidden;
  const size_t kv_size = static_cast<size_t>(kTokens) * (kHcMult + 1) * kHidden;
  const size_t gate_size = static_cast<size_t>(kHcMult) * kHidden;

  const std::vector<float> hidden = RandomVector(hidden_size, 1);
  const std::vector<float> kv = RandomVector(kv_size, 2);
  const std::vector<float> q_weight = RandomVector(gate_size, 3);
  const std::vector<float> k_weight = RandomVector(gate_size, 4);

  std::vector<float> expected;
  ReferenceGate(hidden, kv, q_weight, k_weight, expected);

  const auto hidden_dev = ToBf16(hidden);
  const auto kv_dev = ToBf16(kv);
  const auto q_dev = ToBf16(q_weight);
  const auto k_dev = ToBf16(k_weight);

  void* d_hidden = nullptr;
  void* d_kv = nullptr;
  void* d_q = nullptr;
  void* d_k = nullptr;
  void* d_out = nullptr;
  ASSERT_EQ(cudaMalloc(&d_hidden, hidden_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_kv, kv_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_q, q_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_k, k_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_out, hidden_dev.size() * sizeof(__nv_bfloat16)), cudaSuccess);

  ASSERT_EQ(cudaMemcpy(d_hidden, hidden_dev.data(), hidden_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_kv, kv_dev.data(), kv_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_q, q_dev.data(), q_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_k, k_dev.data(), k_dev.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), cudaSuccess);

  LaunchEngramGate(d_hidden, d_kv, d_q, d_k, d_out, kTokens, kHcMult, kHidden, kEps, nullptr);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<__nv_bfloat16> actual(hidden_dev.size());
  ASSERT_EQ(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost),
            cudaSuccess);

  // bf16 carries about three decimal digits, so compare with a tolerance rather than exactly.
  float max_error = 0.0f;
  for (size_t i = 0; i < actual.size(); ++i) {
    max_error = std::max(max_error, std::fabs(__bfloat162float(actual[i]) - expected[i]));
  }
  EXPECT_LT(max_error, 0.02) << "gate output diverged from the reference forward";

  cudaFree(d_hidden);
  cudaFree(d_kv);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_out);
}

}  // namespace ksana_llm
