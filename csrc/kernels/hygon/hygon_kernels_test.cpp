/* Copyright 2026 Tencent Inc.  All rights reserved.

C++ gtest covering Hygon DCU kernel_wrapper entry points through CTest.

Each TEST allocates fresh device buffers, copies in deterministic random
inputs, runs the kernel, copies back, computes a host fp32 reference, and
asserts max_abs / max_rel within dtype-specific tolerances.

Run as:
  LD_PRELOAD=/path/to/libpython3.10.so.1.0 ./bin/hygon_kernels_test
==============================================================================*/

#include <ATen/hip/impl/HIPCachingAllocatorMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#include "csrc/kernels/hygon/argmax/argmax.h"
#include "csrc/kernels/hygon/attention/paged_attention.h"

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "csrc/kernels/hygon/attention/dcu_attention_bridge.h"
#include "csrc/kernels/hygon/gemm_wrapper/skinny_gemm.h"
#include "device/hygon/hygon_device.h"
#include "kernels/cast.h"
#include "kernels/hygon/aiter_moe_wrapper.h"
#include "kernels/hygon/attention_kernel_wrapper.h"
#include "kernels/hygon/gdn_snapshot.h"
#include "kernels/hygon/kernel_wrapper.h"
#include "kernels/hygon/qwen_gdn_wrapper.h"
#include "kernels/prompt_score.h"
#include "layers/gated_deltanet_layer.h"
#include "layers/hygon/test_dtype_helpers.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "tests/test.h"
#include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"

namespace ksana_llm {

namespace {

using ksana_llm::hygon_test::AbsTol;
using ksana_llm::hygon_test::AddHost;
using ksana_llm::hygon_test::Bf16BitsToFloat;
using ksana_llm::hygon_test::Compare;
using ksana_llm::hygon_test::DiffStats;
using ksana_llm::hygon_test::FillRandom;
using ksana_llm::hygon_test::FloatToBf16Bits;
using ksana_llm::hygon_test::FloatToHalfBits;
using ksana_llm::hygon_test::FromFloat;
using ksana_llm::hygon_test::HalfBitsToFloat;
using ksana_llm::hygon_test::RelTol;
using ksana_llm::hygon_test::RmsNormHost;
using ksana_llm::hygon_test::SiluMulHost;
using ksana_llm::hygon_test::ToFloat;

constexpr int kDev = DEVICE_TYPE_HYGON;

#define HIP_OK(stmt) ASSERT_EQ((stmt), hipSuccess)

// Skip a test at runtime if no DCU device is visible.
#define SKIP_IF_NO_DCU()                                       \
  do {                                                         \
    int _c = 0;                                                \
    GetDeviceCountT<kDev>(&_c);                                \
    if (_c <= 0) {                                             \
      GTEST_SKIP() << "no HYGON DCU device visible, skipping"; \
    }                                                          \
    SetDeviceT<kDev>(0);                                       \
  } while (0)

TEST(HygonKernelsTest, NumericalComparisonDetectsInvalidAndNearZeroResults) {
  const float expected = 0.0f;
  for (float actual : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1e-6f}) {
    const auto stats = Compare<float>(&actual, &expected, 1);
    EXPECT_FALSE(stats.max_abs <= AbsTol<float>() && stats.max_rel <= RelTol<float>());
  }
}

TEST(HygonKernelsTest, AiterLayerNormFailureReturnsStatus) {
  Status status;
  EXPECT_NO_THROW(status = InvokeLayerNorm<uint16_t>(nullptr, nullptr, nullptr, 1e-6f, 1, 1, nullptr, nullptr));
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_NE(status.GetMessage().find("AITER LayerNorm failed"), std::string::npos);
}

// ---------------------------------------------------------------------------
// host references (fp32 accumulation everywhere)
// ---------------------------------------------------------------------------

// (1, 0, 2) on shape [tp, h, w]: out[h_idx, t, w_off] = in[t, h_idx, w_off].
template <typename T>
void Permute102Host(const T* in, T* out, int tp, int h, int w) {
  for (int t = 0; t < tp; ++t) {
    for (int hi = 0; hi < h; ++hi) {
      for (int wo = 0; wo < w; ++wo) {
        out[(hi * tp + t) * w + wo] = in[(t * h + hi) * w + wo];
      }
    }
  }
}

std::vector<uint16_t> ShuffleAiterFp16WeightHost(const std::vector<uint16_t>& input, int64_t experts, int64_t n_dim,
                                                 int64_t k_dim, int stage) {
  constexpr int64_t n = 16;
  constexpr int64_t k = 8;
  constexpr int64_t inner_n = 64;
  constexpr int64_t inner_k = 32;
  constexpr int64_t block_n = 64;
  const int64_t block_k = stage == 1 ? 128 : 32;
  const std::vector<int64_t> old_shape = {
      experts, n_dim / block_n, block_n / inner_n, inner_n / n, n, k_dim / block_k, block_k / inner_k, inner_k / k, k};
  std::vector<uint16_t> output;
  output.reserve(input.size());

  // AITER asm_shuffle_weight_b8 uses permute(0,1,5,2,6,3,7,4,8).
  for (int64_t a0 = 0; a0 < old_shape[0]; ++a0) {
    for (int64_t a1 = 0; a1 < old_shape[1]; ++a1) {
      for (int64_t a5 = 0; a5 < old_shape[5]; ++a5) {
        for (int64_t a2 = 0; a2 < old_shape[2]; ++a2) {
          for (int64_t a6 = 0; a6 < old_shape[6]; ++a6) {
            for (int64_t a3 = 0; a3 < old_shape[3]; ++a3) {
              for (int64_t a7 = 0; a7 < old_shape[7]; ++a7) {
                for (int64_t a4 = 0; a4 < old_shape[4]; ++a4) {
                  for (int64_t a8 = 0; a8 < old_shape[8]; ++a8) {
                    const int64_t old_indices[] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
                    int64_t old_offset = 0;
                    for (int axis = 0; axis < 9; ++axis) {
                      old_offset = old_offset * old_shape[axis] + old_indices[axis];
                    }
                    output.push_back(input[old_offset]);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return output;
}

}  // namespace

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

template <typename T>
static void TestRmsNorm(int M, int N) {
  std::vector<T> h_x(static_cast<size_t>(M) * N);
  std::vector<T> h_w(N);
  std::vector<T> h_ref(static_cast<size_t>(M) * N);
  std::vector<T> h_out(static_cast<size_t>(M) * N);
  FillRandom<T>(h_x.data(), h_x.size(), -1.0f, 1.0f, 0xC0FFEEu + M * 31 + N);
  FillRandom<T>(h_w.data(), h_w.size(), 0.5f, 1.5f, 0xBADF00Du + N);
  RmsNormHost<T>(h_x.data(), h_w.data(), h_ref.data(), M, N, 1e-6f);

  T* d_x = nullptr;
  T* d_w = nullptr;
  T* d_out = nullptr;
  HIP_OK(hipMalloc(&d_x, h_x.size() * sizeof(T)));
  HIP_OK(hipMalloc(&d_w, h_w.size() * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, h_out.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(T), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::InvokeRMSNorm<T>(d_x, d_w, 1e-6f, M, N, d_out, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(T), hipMemcpyDeviceToHost));

  const auto stats = Compare<T>(h_out.data(), h_ref.data(), h_out.size());
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_x));
  HIP_OK(hipFree(d_w));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, RmsNorm_fp32) {
  SKIP_IF_NO_DCU();
  TestRmsNorm<float>(1, 3584);
  TestRmsNorm<float>(8, 3584);
  TestRmsNorm<float>(2048, 3584);
}
TEST(HygonKernelsTest, RmsNorm_fp16) {
  SKIP_IF_NO_DCU();
  TestRmsNorm<uint16_t>(1, 3584);
  TestRmsNorm<uint16_t>(8, 3584);
  TestRmsNorm<uint16_t>(2048, 3584);
}
TEST(HygonKernelsTest, RmsNorm_bf16) {
  SKIP_IF_NO_DCU();
  TestRmsNorm<hip_bfloat16>(1, 3584);
  TestRmsNorm<hip_bfloat16>(8, 3584);
  TestRmsNorm<hip_bfloat16>(2048, 3584);
}

// ---------------------------------------------------------------------------
// SiluMul (fused [gate|up] -> silu(gate)*up)
// ---------------------------------------------------------------------------

template <typename T>
static void TestSiluMul(int M, int N) {
  const size_t in_n = static_cast<size_t>(M) * 2 * N;
  const size_t out_n = static_cast<size_t>(M) * N;
  std::vector<T> h_in(in_n);
  std::vector<T> h_ref(out_n);
  std::vector<T> h_out(out_n);
  FillRandom<T>(h_in.data(), in_n, -2.0f, 2.0f, 0xBADBEEFu + M + N);
  SiluMulHost<T>(h_in.data(), h_ref.data(), M, N);

  T* d_in = nullptr;
  T* d_out = nullptr;
  HIP_OK(hipMalloc(&d_in, in_n * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, out_n * sizeof(T)));
  HIP_OK(hipMemcpy(d_in, h_in.data(), in_n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  // kernel_wrapper takes input full width 2N and divides internally.
  ksana_llm::InvokeRowBasedGatedActivation<ksana_llm::SiluActivation, T>(d_in, M, 2 * N, d_out, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, out_n * sizeof(T), hipMemcpyDeviceToHost));

  const auto stats = Compare<T>(h_out.data(), h_ref.data(), out_n);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_in));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, SiluMul_fp32) {
  SKIP_IF_NO_DCU();
  TestSiluMul<float>(1, 18944);
  TestSiluMul<float>(8, 18944);
}
TEST(HygonKernelsTest, SiluMul_fp16) {
  SKIP_IF_NO_DCU();
  TestSiluMul<uint16_t>(1, 18944);
  TestSiluMul<uint16_t>(2048, 11008);
}
TEST(HygonKernelsTest, SiluMul_bf16) {
  SKIP_IF_NO_DCU();
  TestSiluMul<hip_bfloat16>(1, 18944);
  TestSiluMul<hip_bfloat16>(2048, 11008);
}

// ---------------------------------------------------------------------------
// AddResidual: out = a + b
// ---------------------------------------------------------------------------

template <typename T>
static void TestAddResidual(int M, int N) {
  const size_t n = static_cast<size_t>(M) * N;
  std::vector<T> h_a(n), h_b(n), h_ref(n), h_out(n);
  FillRandom<T>(h_a.data(), n, -1.0f, 1.0f, 0xDECAFu + M);
  FillRandom<T>(h_b.data(), n, -1.0f, 1.0f, 0xFADEDu + N);
  AddHost<T>(h_a.data(), h_b.data(), h_ref.data(), n);

  T *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
  HIP_OK(hipMalloc(&d_a, n * sizeof(T)));
  HIP_OK(hipMalloc(&d_b, n * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, n * sizeof(T)));
  HIP_OK(hipMemcpy(d_a, h_a.data(), n * sizeof(T), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_b, h_b.data(), n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::InvokeAddBiasResidual<T>(d_a, d_b, /*bias=*/nullptr, M, N, d_out, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, n * sizeof(T), hipMemcpyDeviceToHost));
  const auto stats = Compare<T>(h_out.data(), h_ref.data(), n);
  EXPECT_LE(stats.max_abs, AbsTol<T>()) << "M=" << M << " N=" << N;
  EXPECT_LE(stats.max_rel, RelTol<T>()) << "M=" << M << " N=" << N;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_a));
  HIP_OK(hipFree(d_b));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, AddResidual_fp32) {
  SKIP_IF_NO_DCU();
  TestAddResidual<float>(2048, 3584);
}
TEST(HygonKernelsTest, AddResidual_fp16) {
  SKIP_IF_NO_DCU();
  TestAddResidual<uint16_t>(1, 3584);
  TestAddResidual<uint16_t>(2048, 3584);
}
TEST(HygonKernelsTest, AddResidual_bf16) {
  SKIP_IF_NO_DCU();
  TestAddResidual<hip_bfloat16>(1, 3584);
  TestAddResidual<hip_bfloat16>(2048, 3584);
}

// ---------------------------------------------------------------------------
// Permute (1,0,2): bit-exact shuffle.
// ---------------------------------------------------------------------------

template <typename T>
static void TestPermute102(int tp, int h, int w, DataType dtype) {
  const size_t n = static_cast<size_t>(tp) * h * w;
  std::vector<T> h_in(n), h_ref(n), h_out(n);
  FillRandom<T>(h_in.data(), n, -1.0f, 1.0f, 0xFEEDFACEu + tp * 100 + h + w);
  Permute102Host<T>(h_in.data(), h_ref.data(), tp, h, w);

  T *d_in = nullptr, *d_out = nullptr;
  HIP_OK(hipMalloc(&d_in, n * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, n * sizeof(T)));
  HIP_OK(hipMemcpy(d_in, h_in.data(), n * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::InvokePermute102(d_in, d_out, tp, h, w, dtype, stream);
  HIP_OK(hipStreamSynchronize(stream));

  HIP_OK(hipMemcpy(h_out.data(), d_out, n * sizeof(T), hipMemcpyDeviceToHost));
  // Permute is a pure shuffle — must be bit-exact.
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_ref.data(), n * sizeof(T))) << "tp=" << tp << " h=" << h << " w=" << w;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_in));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, Permute102_fp16) {
  SKIP_IF_NO_DCU();
  TestPermute102<uint16_t>(2, 64, 1792, TYPE_FP16);
  TestPermute102<uint16_t>(2, 2048, 1792, TYPE_FP16);
}
TEST(HygonKernelsTest, Permute102_bf16) {
  SKIP_IF_NO_DCU();
  TestPermute102<hip_bfloat16>(2, 64, 1792, TYPE_BF16);
  TestPermute102<hip_bfloat16>(4, 64, 896, TYPE_BF16);
}

// ---------------------------------------------------------------------------
// EmbeddingLookup: bit-exact gather.
// ---------------------------------------------------------------------------

template <typename T>
static void TestEmbedding(int bs, int hidden, int vocab) {
  std::vector<int32_t> h_ids(bs);
  std::mt19937 rng(0xFADEDu + bs + hidden + vocab);
  std::uniform_int_distribution<int32_t> id_dist(0, vocab - 1);
  for (int i = 0; i < bs; ++i) h_ids[i] = id_dist(rng);

  std::vector<T> h_emb(static_cast<size_t>(vocab) * hidden);
  FillRandom<T>(h_emb.data(), h_emb.size(), -1.0f, 1.0f, 0xFADEEu + vocab);

  std::vector<T> h_ref(static_cast<size_t>(bs) * hidden);
  for (int i = 0; i < bs; ++i) {
    std::memcpy(&h_ref[i * hidden], &h_emb[h_ids[i] * hidden], hidden * sizeof(T));
  }

  int32_t* d_ids = nullptr;
  T* d_emb = nullptr;
  T* d_out = nullptr;
  HIP_OK(hipMalloc(&d_ids, bs * sizeof(int32_t)));
  HIP_OK(hipMalloc(&d_emb, h_emb.size() * sizeof(T)));
  HIP_OK(hipMalloc(&d_out, h_ref.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d_ids, h_ids.data(), bs * sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(T), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ksana_llm::LookupEmbedding<T>(d_ids, /*ids_offsets=*/nullptr, /*prefix_offsets=*/nullptr, d_emb,
                                /*pos=*/nullptr, /*steps=*/nullptr, d_out, /*use_emb_scale=*/false,
                                /*emb_scale=*/1.0f, vocab, hidden, bs, /*vocab_id=*/0, stream);
  HIP_OK(hipStreamSynchronize(stream));

  std::vector<T> h_out(h_ref.size());
  HIP_OK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(T), hipMemcpyDeviceToHost));
  EXPECT_EQ(0, std::memcmp(h_out.data(), h_ref.data(), h_out.size() * sizeof(T)))
      << "bs=" << bs << " hidden=" << hidden << " vocab=" << vocab;

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_ids));
  HIP_OK(hipFree(d_emb));
  HIP_OK(hipFree(d_out));
}

TEST(HygonKernelsTest, Embedding_fp16) {
  SKIP_IF_NO_DCU();
  TestEmbedding<uint16_t>(8, 3584, 4096);
  TestEmbedding<uint16_t>(64, 3584, 152064);
}
TEST(HygonKernelsTest, Embedding_bf16) {
  SKIP_IF_NO_DCU();
  TestEmbedding<hip_bfloat16>(8, 3584, 4096);
  TestEmbedding<hip_bfloat16>(64, 3584, 152064);
}

// ---------------------------------------------------------------------------
// ArgMax over last dim for FP32 and BF16 greedy logits.
// ---------------------------------------------------------------------------

TEST(HygonKernelsTest, CastInplaceUsesPublicSignature) {
  SKIP_IF_NO_DCU();
  Tensor tensor;
  tensor.dtype = TYPE_FP16;
  Stream stream;
  EXPECT_TRUE(CastInplace(tensor, TYPE_FP16, stream).OK());
  EXPECT_TRUE(CastInplace(tensor, TYPE_FP16, stream, nullptr, nullptr).OK());
  EXPECT_THROW(CastInplace(tensor, TYPE_BF16, stream), std::exception);
  stream.Destroy();
}

TEST(HygonDtypeHostTest, HalfSubnormalMidpointsUseTiesToEven) {
  for (uint16_t lower = 0; lower < 1024; ++lower) {
    const float midpoint = std::ldexp(static_cast<float>(lower) + 0.5f, -24);
    const uint16_t even = (lower & 1u) ? lower + 1 : lower;
    for (uint16_t sign : {uint16_t{0}, uint16_t{0x8000}}) {
      const float value = sign ? -midpoint : midpoint;
      EXPECT_EQ(hygon_test::FloatToHalfBits(value), sign | even) << lower;
      const float below = std::nextafter(midpoint, 0.0f);
      const float above = std::nextafter(midpoint, std::numeric_limits<float>::infinity());
      EXPECT_EQ(hygon_test::FloatToHalfBits(sign ? -below : below), sign | lower) << lower;
      EXPECT_EQ(hygon_test::FloatToHalfBits(sign ? -above : above), sign | (lower + 1)) << lower;
    }
  }
}

TEST(HygonDtypeHostTest, BfloatConversionPreservesNanClassification) {
  for (uint32_t bits : {0x7f800001u, 0x7fffffffu, 0xff800001u, 0xffffffffu}) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    const uint16_t converted = hygon_test::FloatToBf16Bits(value);
    EXPECT_EQ(converted & 0x7f80u, 0x7f80u);
    EXPECT_NE(converted & 0x007fu, 0u);
    EXPECT_EQ(converted & 0x8000u, (bits >> 16) & 0x8000u);
  }
}

TEST(HygonKernelsTest, ArgMaxTiesAndNonFiniteRows) {
  SKIP_IF_NO_DCU();
  constexpr int vocab = 1025;
  constexpr int batch = 4;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> input(batch * vocab, -1.0f);
  input[1] = input[1024] = 3.0f;
  std::fill(input.begin() + vocab, input.begin() + 2 * vocab, nan);
  std::fill(input.begin() + 2 * vocab, input.begin() + 3 * vocab, neg_inf);
  input[3 * vocab] = nan;
  input[3 * vocab + 512] = 2.0f;
  float* device_input = nullptr;
  uint32_t* device_output = nullptr;
  hipStream_t stream;
  HIP_OK(hipMalloc(&device_input, input.size() * sizeof(float)));
  HIP_OK(hipMalloc(&device_output, batch * sizeof(uint32_t)));
  HIP_OK(hipStreamCreate(&stream));
  HIP_OK(hipMemcpyAsync(device_input, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice, stream));
  ksana_llm::InvokeArgMax<float>(device_input, batch, vocab, device_output, stream);
  HIP_OK(hipStreamSynchronize(stream));
  std::vector<uint32_t> output(batch);
  HIP_OK(hipMemcpy(output.data(), device_output, batch * sizeof(uint32_t), hipMemcpyDeviceToHost));
  EXPECT_EQ(output, (std::vector<uint32_t>{1, 0, 0, 512}));
  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(device_input));
  HIP_OK(hipFree(device_output));
}

TEST(HygonKernelsTest, ArgMaxMultiblockBf16MatchesFp32IncludingSpecialValues) {
  SKIP_IF_NO_DCU();
  constexpr int batch = 5;
  constexpr int vocab = 248320;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<hip_bfloat16> input(static_cast<size_t>(batch) * vocab, FromFloat<hip_bfloat16>(-inf));
  input[17] = input[200003] = FromFloat<hip_bfloat16>(2.0f);
  input[vocab + 512] = FromFloat<hip_bfloat16>(-3.0f);
  std::fill(input.begin() + 2 * vocab, input.begin() + 3 * vocab, FromFloat<hip_bfloat16>(nan));
  input[4 * vocab + 23] = input[4 * vocab + 200007] = FromFloat<hip_bfloat16>(inf);
  std::vector<float> fp32(input.size());
  std::transform(input.begin(), input.end(), fp32.begin(), [](hip_bfloat16 x) { return ToFloat(x); });
  hip_bfloat16* device_input = nullptr;
  float* device_fp32 = nullptr;
  uint32_t* device_output = nullptr;
  void* workspace = nullptr;
  HIP_OK(hipMalloc(&device_input, input.size() * sizeof(hip_bfloat16)));
  HIP_OK(hipMalloc(&device_fp32, fp32.size() * sizeof(float)));
  HIP_OK(hipMalloc(&device_output, batch * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&workspace, GetArgMaxWorkspaceSize(batch)));
  HIP_OK(hipMemcpy(device_input, input.data(), input.size() * sizeof(hip_bfloat16), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(device_fp32, fp32.data(), fp32.size() * sizeof(float), hipMemcpyHostToDevice));
  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  std::vector<uint32_t> bf16_result(batch), fp32_result(batch);
  llm_kernels::hygon::InvokeArgMax(device_input, batch, vocab, device_output, stream, workspace);
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipMemcpy(bf16_result.data(), device_output, batch * sizeof(uint32_t), hipMemcpyDeviceToHost));
  llm_kernels::hygon::InvokeArgMax(device_fp32, batch, vocab, device_output, stream, workspace);
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipMemcpy(fp32_result.data(), device_output, batch * sizeof(uint32_t), hipMemcpyDeviceToHost));
  EXPECT_EQ(bf16_result, (std::vector<uint32_t>{17, 512, 0, 0, 23}));
  EXPECT_EQ(bf16_result, fp32_result);
  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(workspace));
  HIP_OK(hipFree(device_output));
  HIP_OK(hipFree(device_fp32));
  HIP_OK(hipFree(device_input));
}

TEST(HygonKernelsTest, ArgMax_fp32) {
  SKIP_IF_NO_DCU();
  for (int bs : {1, 8, 64}) {
    const int vocab = 152064;
    std::vector<float> h_x(static_cast<size_t>(bs) * vocab);
    FillRandom<float>(h_x.data(), h_x.size(), -1.0f, 1.0f, 0xCAFEBABEu + bs);

    std::vector<uint32_t> h_ref(bs);
    for (int b = 0; b < bs; ++b) {
      const float* row = h_x.data() + static_cast<size_t>(b) * vocab;
      uint32_t best = 0;
      float best_v = row[0];
      for (int v = 1; v < vocab; ++v) {
        if (row[v] > best_v) {
          best_v = row[v];
          best = static_cast<uint32_t>(v);
        }
      }
      h_ref[b] = best;
    }

    float* d_x = nullptr;
    uint32_t* d_out = nullptr;
    HIP_OK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_out, bs * sizeof(uint32_t)));
    HIP_OK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    hipStream_t stream;
    HIP_OK(hipStreamCreate(&stream));
    ksana_llm::InvokeArgMax<float>(d_x, bs, vocab, d_out, stream);
    HIP_OK(hipStreamSynchronize(stream));

    std::vector<uint32_t> h_out(bs);
    HIP_OK(hipMemcpy(h_out.data(), d_out, bs * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (int b = 0; b < bs; ++b) {
      EXPECT_EQ(h_out[b], h_ref[b]) << "bs=" << bs << " b=" << b;
    }

    HIP_OK(hipStreamDestroy(stream));
    HIP_OK(hipFree(d_x));
    HIP_OK(hipFree(d_out));
  }
}

TEST(HygonKernelsTest, AiterAsmMoeFp16WeightShuffle) {
  SKIP_IF_NO_DCU();
  constexpr int64_t experts = 1;
  constexpr int64_t hidden = 128;
  constexpr int64_t inter = 64;
  const size_t element_num = static_cast<size_t>(experts * hidden * inter);
  std::vector<uint16_t> h_w1(element_num);
  std::vector<uint16_t> h_w2(element_num);
  for (size_t index = 0; index < element_num; ++index) {
    h_w1[index] = static_cast<uint16_t>(index);
    h_w2[index] = static_cast<uint16_t>(element_num - index);
  }
  const auto h_w1_ref = ShuffleAiterFp16WeightHost(h_w1, experts, inter, hidden, /*stage=*/1);
  const auto h_w2_ref = ShuffleAiterFp16WeightHost(h_w2, experts, hidden, inter, /*stage=*/2);

  uint16_t* d_w1 = nullptr;
  uint16_t* d_w2 = nullptr;
  HIP_OK(hipMalloc(&d_w1, element_num * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&d_w2, element_num * sizeof(uint16_t)));
  HIP_OK(hipMemcpy(d_w1, h_w1.data(), element_num * sizeof(uint16_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_w2, h_w2.data(), element_num * sizeof(uint16_t), hipMemcpyHostToDevice));

  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  std::string error;
  ASSERT_TRUE(ShuffleAiterAsmGptMoeWeightsFp16(d_w1, d_w2, hidden, inter, experts, /*device_rank=*/0, stream, &error))
      << error;

  std::vector<uint16_t> h_w1_out(element_num);
  std::vector<uint16_t> h_w2_out(element_num);
  HIP_OK(hipMemcpy(h_w1_out.data(), d_w1, element_num * sizeof(uint16_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(h_w2_out.data(), d_w2, element_num * sizeof(uint16_t), hipMemcpyDeviceToHost));
  EXPECT_EQ(h_w1_out, h_w1_ref);
  EXPECT_EQ(h_w2_out, h_w2_ref);

  HIP_OK(hipStreamDestroy(stream));
  HIP_OK(hipFree(d_w1));
  HIP_OK(hipFree(d_w2));
}

TEST(HygonKernelsTest, QwenBf16FusedSharedMoeSupportsInPlaceOutput) {
  SKIP_IF_NO_DCU();
  constexpr int64_t hidden = 2048, inter = 512, experts = 256, topk = 8;
  const auto options = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kBFloat16);
  const auto w1 = torch::full({experts + 1, 2 * inter, hidden}, 1.0 / 128, options);
  const auto w2 = torch::full({experts + 1, hidden, inter}, 1.0 / 128, options);
  const auto stream = c10::hip::getCurrentHIPStreamMasqueradingAsCUDA().stream();
  for (int64_t tokens : {1, 32}) {
    SCOPED_TRACE(tokens);
    const auto input = torch::arange(tokens * hidden, options.dtype(torch::kFloat))
                           .remainder(17)
                           .mul(1.0 / 16)
                           .add(0.25)
                           .to(torch::kBFloat16)
                           .reshape({tokens, hidden});
    const auto logits = torch::zeros({tokens, experts}, options);
    const auto shared_gate = torch::full({tokens, 1}, 0.5, options);
    auto expected = torch::full_like(input, std::numeric_limits<float>::quiet_NaN());
    auto in_place = input.clone();
    std::string error;
    ASSERT_TRUE(InvokeAiterAsmQwenMoeBf16FusedShared(input.data_ptr(), logits.data_ptr(), shared_gate.data_ptr(),
                                                     w1.data_ptr(), w2.data_ptr(), expected.data_ptr(), tokens, hidden,
                                                     inter, experts, topk, true, 0, stream, &error))
        << error;
    ASSERT_TRUE(InvokeAiterAsmQwenMoeBf16FusedShared(in_place.data_ptr(), logits.data_ptr(), shared_gate.data_ptr(),
                                                     w1.data_ptr(), w2.data_ptr(), in_place.data_ptr(), tokens, hidden,
                                                     inter, experts, topk, true, 0, stream, &error))
        << error;
    HIP_OK(hipStreamSynchronize(stream));
    ASSERT_TRUE(torch::isfinite(expected).all().item<bool>());
    ASSERT_GT(expected.abs().max().item<float>(), 0.0f);
    EXPECT_TRUE(torch::equal(in_place, expected));
  }
}

TEST(HygonKernelsTest, PromptProbabilitiesAndSoftmaxMatchMultiWaveReference) {
  SKIP_IF_NO_DCU();
  constexpr int rows = 8, vocab = 1025, padded_vocab = 1040;
  std::vector<float> logits(rows * vocab), probabilities(rows), expected(rows), softmax(rows * vocab);
  std::vector<uint16_t> half_logits(rows * padded_vocab);
  std::vector<int32_t> targets(rows);
  FillRandom(logits.data(), logits.size(), -7.0f, 7.0f, 501);
  for (int r = 0; r < rows; ++r) {
    targets[r] = r == 0 ? vocab - 1 : r * 31;
    for (int c = 0; c < vocab; ++c) half_logits[r * padded_vocab + c] = FromFloat<uint16_t>(logits[r * vocab + c]);
  }
  float *d_logits = nullptr, *d_probs = nullptr;
  uint16_t* d_half = nullptr;
  int32_t* d_targets = nullptr;
  Stream score_stream;
  hipStream_t stream = score_stream.Get();
  HIP_OK(hipMalloc(&d_logits, logits.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_half, half_logits.size() * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&d_probs, rows * sizeof(float)));
  HIP_OK(hipMalloc(&d_targets, rows * sizeof(int32_t)));
  HIP_OK(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_half, half_logits.data(), half_logits.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_targets, targets.data(), rows * sizeof(int32_t), hipMemcpyHostToDevice));
  for (const bool fp16 : {false, true}) {
    for (int r = 0; r < rows; ++r) {
      auto load = [&](int c) { return fp16 ? ToFloat(half_logits[r * padded_vocab + c]) : logits[r * vocab + c]; };
      float maximum = -std::numeric_limits<float>::infinity();
      for (int c = 0; c < vocab; ++c) maximum = std::max(maximum, load(c));
      double sum = 0;
      for (int c = 0; c < vocab; ++c) sum += std::exp(static_cast<double>(load(c) - maximum));
      expected[r] = static_cast<float>(std::exp(static_cast<double>(load(targets[r]) - maximum)) / sum);
      if (!fp16) {
        for (int c = 0; c < vocab; ++c) {
          softmax[r * vocab + c] = static_cast<float>(std::exp(static_cast<double>(load(c) - maximum)) / sum);
        }
      }
    }
    for (int repeat = 0; repeat < 64; ++repeat) {
      ASSERT_TRUE(PromptScoreProbabilities(fp16 ? static_cast<const void*>(d_half) : d_logits,
                                           fp16 ? TYPE_FP16 : TYPE_FP32, d_targets, rows, vocab,
                                           fp16 ? padded_vocab : vocab, d_probs, score_stream)
                      .OK());
      HIP_OK(hipStreamSynchronize(stream));
      HIP_OK(hipMemcpy(probabilities.data(), d_probs, rows * sizeof(float), hipMemcpyDeviceToHost));
      for (int r = 0; r < rows; ++r) EXPECT_NEAR(probabilities[r], expected[r], 2e-6f);
    }
    if (!fp16) {
      ASSERT_TRUE(InvokeSamplingSoftmax(d_logits, rows, vocab, nullptr, nullptr, stream).OK());
      HIP_OK(hipStreamSynchronize(stream));
      std::vector<float> actual(logits.size());
      HIP_OK(hipMemcpy(actual.data(), d_logits, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (size_t i = 0; i < actual.size(); ++i) EXPECT_NEAR(actual[i], softmax[i], 2e-6f);
    }
  }
  HIP_OK(hipFree(d_logits));
  HIP_OK(hipFree(d_half));
  HIP_OK(hipFree(d_probs));
  HIP_OK(hipFree(d_targets));
  score_stream.Destroy();
}

TEST(HygonKernelsTest, SkinnyGemmValidatesVectorAlignmentBeforeLaunch) {
  SKIP_IF_NO_DCU();
  constexpr int k = 64, n = 16;
  __half *a = nullptr, *b = nullptr, *c = nullptr;
  HIP_OK(hipMalloc(&a, (k + 1) * sizeof(__half)));
  HIP_OK(hipMalloc(&b, (k * n + 1) * sizeof(__half)));
  HIP_OK(hipMalloc(&c, (n + 1) * sizeof(__half)));
  std::vector<__half> ha(k + 1, __float2half(0.25f)), hb(k * n + 1, __float2half(0.125f)), actual(n);
  HIP_OK(hipMemcpy(a, ha.data(), ha.size() * sizeof(__half), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(b, hb.data(), hb.size() * sizeof(__half), hipMemcpyHostToDevice));
  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  ASSERT_TRUE(llm_kernels::hygon::TryInvokeSkinnyGemm(1, n, k, a, b, c, stream));
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipMemcpy(actual.data(), c, n * sizeof(__half), hipMemcpyDeviceToHost));
  for (auto value : actual) EXPECT_EQ(__half2float(value), 2.0f);
  EXPECT_FALSE(llm_kernels::hygon::TryInvokeSkinnyGemm(1, n, k, a + 1, b, c, stream));
  EXPECT_FALSE(llm_kernels::hygon::TryInvokeSkinnyGemm(1, n, k, a, b + 1, c, stream));
  EXPECT_FALSE(llm_kernels::hygon::TryInvokeSkinnyGemm(1, n, k, a, b, c + 1, stream));
  HIP_OK(hipGetLastError());
  HIP_OK(hipFree(a));
  HIP_OK(hipFree(b));
  HIP_OK(hipFree(c));
  HIP_OK(hipStreamDestroy(stream));
}

TEST(HygonKernelsTest, UnsupportedKernelArgumentsThrowInsteadOfAborting) {
  EXPECT_THROW((InvokeGatedActivation<SiluActivation, float>(nullptr, reinterpret_cast<void*>(uintptr_t{16}), nullptr,
                                                             nullptr, 1, 1, nullptr, nullptr)),
               std::runtime_error);
  EXPECT_THROW(InvokeAddBiasResidual<float>(nullptr, nullptr, nullptr, 1, 1, nullptr, nullptr), std::runtime_error);
  EXPECT_THROW(InvokePermute102(nullptr, nullptr, 1, 1, 1, TYPE_INVALID, nullptr), std::runtime_error);
}

TEST(HygonKernelsTest, AttentionInvalidBlockGeometryReportsLaunchErrorWithoutPoisoningStream) {
  SKIP_IF_NO_DCU();
  const auto options = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kFloat32);
  auto qkv = torch::zeros({12}, options);
  auto output = torch::zeros({4}, options);
  auto k_cache = torch::zeros({64, 4}, options);
  auto v_cache = torch::zeros({64, 4}, options);
  auto context_lens = torch::ones({1}, options.dtype(torch::kInt32));
  auto block_table = torch::zeros({1}, options.dtype(torch::kInt32));
  HIP_OK(hipDeviceSynchronize());
  const float values[] = {1.f, 2.f, 3.f, 4.f};
  HIP_OK(hipMemcpy(qkv.data_ptr<float>() + 8, values, sizeof(values), hipMemcpyHostToDevice));
  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  std::optional<llm_kernels::hygon::RotaryEmbeddingHip> rotary_embedding;
  auto run = [&](int head_size) {
    return ksana_llm::InvokePagedAttention<float, float, llm_kernels::utils::KVCacheType::kAuto>(
        output.data_ptr(), qkv.data_ptr(), nullptr, nullptr, context_lens.data_ptr(), 1, stream, nullptr, 1, 1,
        head_size, 1, 12, 64, 1.f, 1.f, 1, nullptr, nullptr, 1, rotary_embedding, nullptr, 1e-6f, false, nullptr,
        nullptr, 0, 0, nullptr, k_cache.data_ptr(), v_cache.data_ptr(), block_table.data_ptr<int32_t>(), 1, 1, true,
        true, false, false);
  };
  // A zero-thread KV-write launch must fail through the production Status wrapper.
  const Status invalid = run(0);
  EXPECT_EQ(invalid.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_NE(invalid.GetMessage().find("WriteDecodeKVCacheKernel launch"), std::string::npos);
  HIP_OK(hipGetLastError());
  HIP_OK(hipStreamSynchronize(stream));
  ASSERT_TRUE(run(4).OK());
  HIP_OK(hipStreamSynchronize(stream));
  float actual[4];
  HIP_OK(hipMemcpy(actual, output.data_ptr(), sizeof(actual), hipMemcpyDeviceToHost));
  for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(actual[i], values[i]);
  HIP_OK(hipStreamDestroy(stream));
}

TEST(HygonKernelsTest, GdnPrefillAndDecodePreserveLargeConvStateStride) {
  SKIP_IF_NO_DCU();
  constexpr int kSlots = 135, kHeads = 16, kValueHeads = 32, kDim = 128;
  constexpr int kValueSize = kValueHeads * kDim, kConvDim = 2 * kHeads * kDim + kValueSize;
  constexpr int kHistory = 3;
  // Cross the 32-bit element-offset boundary with the model's 30-layer slot stride.
  constexpr int kWideStride = 30 * (kConvDim * kHistory + kValueHeads * kDim * kDim * 2);
  constexpr int64_t kConvElements = (kSlots - 1LL) * kWideStride + kConvDim * kHistory;
  const size_t required_bytes =
      kConvElements * sizeof(uint16_t) + 2ULL * kSlots * kValueHeads * kDim * kDim * sizeof(float) + (256ULL << 20);
  size_t free_bytes = 0, total_bytes = 0;
  HIP_OK(hipMemGetInfo(&free_bytes, &total_bytes));
  if (free_bytes < required_bytes) {
    GTEST_SKIP() << "Large-stride regression needs " << required_bytes << " free bytes; available " << free_bytes;
  }
  torch::manual_seed(42);
  const auto bf16 = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kBFloat16);
  const auto fp32 = bf16.dtype(torch::kFloat32);
  const auto i32 = bf16.dtype(torch::kInt32);
  const auto i64 = bf16.dtype(torch::kInt64);
  auto storage = torch::zeros({kConvElements}, bf16);
  auto wide_conv = storage.as_strided({kSlots, kConvDim, kHistory}, {kWideStride, kHistory, 1});
  auto dense_conv = torch::zeros({kSlots, kConvDim, kHistory}, bf16);
  auto dense_rec = torch::zeros({kSlots, kValueHeads, kDim, kDim}, fp32);
  auto wide_rec = torch::zeros_like(dense_rec);
  auto slots = torch::tensor({1, 134}, i32);
  auto selected = slots.to(torch::kLong);
  auto cu = torch::tensor({0, 4, 8}, i32);
  auto chunks = torch::tensor({0, 0, 1, 0}, i64).reshape({2, 2});
  auto offsets = torch::tensor({0, 1, 2}, i64);
  auto initial = torch::zeros({2}, bf16.dtype(torch::kUInt8));
  auto weight = torch::randn({kConvDim, 4}, bf16) * 0.1;
  auto a_log = torch::zeros({kValueHeads}, fp32);
  auto dt_bias = torch::zeros_like(a_log);
  auto norm = torch::ones({kDim}, bf16);
  auto wrap = [](const at::Tensor& tensor, DataType dtype) {
    return Tensor(LOCATION_DEVICE, dtype, std::vector<size_t>(tensor.sizes().begin(), tensor.sizes().end()),
                  tensor.data_ptr());
  };
  Tensor weights = wrap(weight, TYPE_BF16), a = wrap(a_log, TYPE_FP32), dt = wrap(dt_bias, TYPE_FP32);
  Tensor gamma = wrap(norm, TYPE_BF16), slot_meta = wrap(slots, TYPE_INT32), cu_meta = wrap(cu, TYPE_INT32);
  Tensor chunk_meta = wrap(chunks, TYPE_INT64), offset_meta = wrap(offsets, TYPE_INT64);
  Tensor has_initial = wrap(initial, TYPE_UINT8);
  std::string error;
  for (int step = 0; step < 4; ++step) {
    SCOPED_TRACE(step);
    const bool decode = step != 0;
    const int tokens = decode ? 2 : 8;
    auto input = torch::randn({tokens, kConvDim + kValueSize}, bf16) * 0.1;
    auto gates = torch::randn({tokens, 2 * kValueHeads}, bf16) * 0.1;
    auto actual = torch::empty({tokens, kValueSize}, bf16);
    auto expected = torch::empty_like(actual);
    auto run = [&](at::Tensor& conv, at::Tensor& rec, int stride, at::Tensor& output) {
      Tensor x = wrap(input, TYPE_BF16), b = wrap(gates, TYPE_BF16), y = wrap(output, TYPE_BF16);
      return InvokeQwenGdnBf16(x, b, weights, a, dt, gamma, y, conv.data_ptr(), rec.data_ptr(), kSlots, stride,
                               kHistory, kValueHeads * kDim * kDim, slot_meta, decode ? nullptr : &cu_meta,
                               decode ? nullptr : &chunk_meta, decode ? nullptr : &offset_meta,
                               decode ? nullptr : &has_initial, decode ? 1 : 4, kHeads, kValueHeads, kDim, kDim, 4,
                               1e-6f, 0, nullptr, &error);
    };
    ASSERT_TRUE(run(wide_conv, wide_rec, kWideStride, actual)) << error;
    ASSERT_TRUE(run(dense_conv, dense_rec, kConvDim * kHistory, expected)) << error;
    EXPECT_TRUE(torch::allclose(actual, expected, 2e-2, 2e-2));
    EXPECT_TRUE(torch::equal(wide_conv.index_select(0, selected), dense_conv.index_select(0, selected)));
    EXPECT_TRUE(torch::allclose(wide_rec.index_select(0, selected), dense_rec.index_select(0, selected), 1e-5, 1e-6));
    EXPECT_TRUE(wide_conv[0].eq(0).all().item<bool>());
  }
}

TEST(HygonKernelsTest, GdnPrefillSnapshotsRestoreTwoMidpointsWithMtpStrides) {
  SKIP_IF_NO_DCU();
  torch::manual_seed(42);
  constexpr int kSlots = 4, kStateVersions = 4, kStateWidth = 6, kTaps = 3;
  constexpr int kFirstLength = 137, kSecondLength = 73, kTokens = kFirstLength + kSecondLength;
  constexpr float kGuard = -0.375f;
  const auto bf16 = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kBFloat16);
  const auto fp32 = bf16.dtype(torch::kFloat32);
  const auto cpu_i32 = torch::TensorOptions().dtype(torch::kInt32);
  const auto cpu_i64 = torch::TensorOptions().dtype(torch::kInt64);
  for (int key_heads : {8, 16}) {
    SCOPED_TRACE(key_heads);
    const int value_heads = 2 * key_heads;
    const int value_size = value_heads * 128;
    const int conv_dim = 2 * key_heads * 128 + value_size;
    const int conv_stride = conv_dim * kStateWidth + 64;
    const int rec_elements = value_heads * 128 * 128;
    const int rec_stride = rec_elements + 64;
    const size_t conv_bytes = kSlots * conv_stride * sizeof(uint16_t);
    const size_t pool_bytes = conv_bytes + kStateVersions * kSlots * rec_stride * sizeof(float);
    const size_t snapshot_conv_bytes = conv_dim * kStateWidth * sizeof(uint16_t);
    const size_t snapshot_bytes = snapshot_conv_bytes + rec_stride * sizeof(float);
    auto qkvz = torch::randn({kTokens, conv_dim + value_size}, bf16) * 0.1;
    auto ba = torch::randn({kTokens, 2 * value_heads}, bf16) * 0.1;
    auto weight = torch::randn({conv_dim, 4}, bf16) * 0.1;
    auto a_log = torch::zeros({value_heads}, fp32);
    auto dt_bias = torch::zeros_like(a_log);
    auto norm = torch::ones({128}, bf16);
    auto wrap = [](const at::Tensor& tensor, DataType dtype) {
      return Tensor(LOCATION_DEVICE, dtype, std::vector<size_t>(tensor.sizes().begin(), tensor.sizes().end()),
                    tensor.data_ptr());
    };
    Tensor weights = wrap(weight, TYPE_BF16), a = wrap(a_log, TYPE_FP32), dt = wrap(dt_bias, TYPE_FP32);
    Tensor gamma = wrap(norm, TYPE_BF16);
    struct StatePool {
      at::Tensor storage;
      at::Tensor conv;
      at::Tensor recurrent;
    };
    auto conv_history = [&](StatePool& pool, int slot) {
      return pool.conv[slot].narrow(0, 0, conv_dim * kStateWidth).view({conv_dim, kStateWidth}).narrow(1, 0, kTaps);
    };
    auto rec_state = [&](StatePool& pool, int slot) { return pool.recurrent[slot].narrow(0, 0, rec_elements); };
    auto make_pool = [&]() {
      StatePool pool;
      pool.storage = torch::empty({static_cast<int64_t>(pool_bytes)}, bf16.dtype(torch::kUInt8));
      auto* base = pool.storage.data_ptr<uint8_t>();
      pool.conv = torch::from_blob(base, {kSlots, conv_stride}, bf16);
      pool.recurrent = torch::from_blob(base + conv_bytes, {kStateVersions * kSlots, rec_stride}, fp32);
      pool.conv.fill_(kGuard);
      pool.recurrent.fill_(kGuard);
      for (int slot : {1, 3}) {
        conv_history(pool, slot).zero_();
        rec_state(pool, slot).zero_();
      }
      return pool;
    };
    auto run = [&](const at::Tensor& input, const at::Tensor& gates, const std::vector<int32_t>& lengths,
                   const std::vector<int32_t>& slot_ids, bool continuation, StatePool& pool, at::Tensor& output,
                   const GdnPrefillSnapshot* snapshots, size_t snapshot_count) -> ::testing::AssertionResult {
      std::vector<int32_t> host_cu{0};
      std::vector<int64_t> host_chunks;
      std::vector<int64_t> host_offsets{0};
      for (size_t seq = 0; seq < lengths.size(); ++seq) {
        host_cu.push_back(host_cu.back() + lengths[seq]);
        const int chunks = (lengths[seq] + 63) / 64;
        for (int chunk = 0; chunk < chunks; ++chunk)
          host_chunks.insert(host_chunks.end(), {static_cast<int64_t>(seq), chunk});
        host_offsets.push_back(host_offsets.back() + chunks);
      }
      auto cu = torch::tensor(host_cu, cpu_i32).to(torch::Device(torch::kCUDA, 0));
      auto chunks = torch::tensor(host_chunks, cpu_i64)
                        .reshape({static_cast<int64_t>(host_chunks.size() / 2), 2})
                        .to(torch::Device(torch::kCUDA, 0));
      auto offsets = torch::tensor(host_offsets, cpu_i64).to(torch::Device(torch::kCUDA, 0));
      auto slots = torch::tensor(slot_ids, cpu_i32).to(torch::Device(torch::kCUDA, 0));
      auto initial =
          torch::full({static_cast<int64_t>(lengths.size())}, continuation ? 1 : 0, bf16.dtype(torch::kUInt8));
      Tensor x = wrap(input, TYPE_BF16), b = wrap(gates, TYPE_BF16), y = wrap(output, TYPE_BF16);
      Tensor cu_meta = wrap(cu, TYPE_INT32), chunk_meta = wrap(chunks, TYPE_INT64);
      Tensor offset_meta = wrap(offsets, TYPE_INT64), slot_meta = wrap(slots, TYPE_INT32);
      Tensor has_initial = wrap(initial, TYPE_UINT8);
      std::string error;
      if (!InvokeQwenGdnBf16(x, b, weights, a, dt, gamma, y, pool.conv.data_ptr(), pool.recurrent.data_ptr(), kSlots,
                             conv_stride, kStateWidth, rec_stride, slot_meta, &cu_meta, &chunk_meta, &offset_meta,
                             &has_initial, *std::max_element(lengths.begin(), lengths.end()), key_heads, value_heads,
                             128, 128, 4, 1e-6f, 0, nullptr, &error, nullptr, snapshots, snapshot_count,
                             host_cu.data())) {
        return ::testing::AssertionFailure() << error;
      }
      const auto status = hipDeviceSynchronize();
      if (status != hipSuccess) return ::testing::AssertionFailure() << hipGetErrorString(status);
      return ::testing::AssertionSuccess();
    };
    auto snapshot_storage = torch::empty({static_cast<int64_t>(3 * snapshot_bytes)}, bf16.dtype(torch::kUInt8));
    auto* snapshot_base = snapshot_storage.data_ptr<uint8_t>();
    auto snapshot_conv =
        torch::from_blob(snapshot_base, {3, conv_dim, kStateWidth},
                         {static_cast<int64_t>(snapshot_bytes / sizeof(uint16_t)), kStateWidth, 1}, bf16);
    auto snapshot_rec = torch::from_blob(snapshot_base + snapshot_conv_bytes, {3, rec_stride},
                                         {static_cast<int64_t>(snapshot_bytes / sizeof(float)), 1}, fp32);
    snapshot_conv.fill_(kGuard);
    snapshot_rec.fill_(kGuard);
    const GdnPrefillSnapshot snapshots[] = {
        {0, 64, kStateWidth, snapshot_conv[0].data_ptr(), snapshot_rec[0].data_ptr()},
        {0, 128, kStateWidth, snapshot_conv[1].data_ptr(), snapshot_rec[1].data_ptr()},
    };
    auto pool = make_pool();
    auto output = torch::empty({kTokens, value_size}, bf16);
    ASSERT_TRUE(run(qkvz, ba, {kFirstLength, kSecondLength}, {1, 3}, false, pool, output, snapshots, 2));
    auto reference = make_pool();
    auto reference_output = torch::empty_like(output);
    ASSERT_TRUE(run(qkvz, ba, {kFirstLength, kSecondLength}, {1, 3}, false, reference, reference_output, nullptr, 0));
    EXPECT_TRUE(torch::equal(pool.conv, reference.conv));
    EXPECT_TRUE(torch::allclose(pool.recurrent, reference.recurrent, 1e-3, 2e-4));
    EXPECT_TRUE(torch::allclose(output, reference_output, 2e-2, 2e-2));
    // Sequence 1 has no checkpoint and uses a nonadjacent slot. It must retain the ordinary prefill result.
    EXPECT_TRUE(torch::equal(output.narrow(0, kFirstLength, kSecondLength),
                             reference_output.narrow(0, kFirstLength, kSecondLength)));
    EXPECT_TRUE(torch::allclose(rec_state(pool, 3), rec_state(reference, 3), 1e-5, 1e-6));
    EXPECT_TRUE(snapshot_conv[2].eq(kGuard).all().item<bool>());
    EXPECT_TRUE(snapshot_rec[2].eq(kGuard).all().item<bool>());
    for (int checkpoint = 0; checkpoint < 2; ++checkpoint) {
      const int boundary = snapshots[checkpoint].token_count;
      SCOPED_TRACE(boundary);
      auto prefix = make_pool();
      auto prefix_output = torch::empty({boundary, value_size}, bf16);
      ASSERT_TRUE(run(qkvz.narrow(0, 0, boundary), ba.narrow(0, 0, boundary), {boundary}, {1}, false, prefix,
                      prefix_output, nullptr, 0));
      auto saved_conv = snapshot_conv[checkpoint].narrow(1, 0, kTaps).clone();
      auto saved_rec = snapshot_rec[checkpoint].narrow(0, 0, rec_elements).clone();
      EXPECT_TRUE(torch::equal(saved_conv, conv_history(prefix, 1)));
      EXPECT_TRUE(
          torch::equal(saved_conv, qkvz.narrow(0, boundary - kTaps, kTaps).narrow(1, 0, conv_dim).transpose(0, 1)));
      EXPECT_TRUE(torch::allclose(saved_rec, rec_state(prefix, 1), 1e-5, 1e-6));
      // An FP32 tensor obtained by upcasting a BF16 chunk state is not a valid persistent checkpoint.
      EXPECT_FALSE(torch::equal(saved_rec, saved_rec.to(torch::kBFloat16).to(torch::kFloat32)));
      EXPECT_TRUE(snapshot_conv[checkpoint].narrow(1, kTaps, kStateWidth - kTaps).eq(kGuard).all().item<bool>());
      EXPECT_TRUE(
          snapshot_rec[checkpoint].narrow(0, rec_elements, rec_stride - rec_elements).eq(kGuard).all().item<bool>());
      EXPECT_FALSE(torch::equal(saved_conv, conv_history(pool, 1)));
      EXPECT_FALSE(torch::equal(saved_rec, rec_state(pool, 1)));
      auto restored = make_pool();
      auto tasks = torch::tensor({1, checkpoint, 0}, cpu_i32).to(torch::Device(torch::kCUDA, 0));
      GdnSnapshotCopyParams copy;
      copy.work_base = restored.storage.data_ptr<uint8_t>();
      copy.snap_base = snapshot_base;
      copy.tasks = tasks.data_ptr<int32_t>();
      copy.num_tasks = 1;
      copy.num_layers = 1;
      copy.state_versions = kStateVersions;
      copy.num_slots = kSlots;
      copy.conv_dim = conv_dim;
      copy.taps = kTaps;
      copy.work_layer_stride = pool_bytes;
      copy.work_conv_slot_stride = conv_stride * sizeof(uint16_t);
      copy.work_conv_region = conv_bytes;
      copy.work_rec_row = rec_stride * sizeof(float);
      copy.work_conv_pitch = kStateWidth * sizeof(uint16_t);
      copy.snap_block = snapshot_bytes;
      copy.snap_layer_stride = snapshot_bytes;
      copy.snap_conv_pitch = kStateWidth * sizeof(uint16_t);
      copy.snap_rec_offset_in_layer = snapshot_conv_bytes;
      InvokeGdnSnapshotCopy(copy, true, nullptr);
      HIP_OK(hipDeviceSynchronize());
      EXPECT_TRUE(torch::equal(conv_history(restored, 1), saved_conv));
      EXPECT_TRUE(torch::equal(rec_state(restored, 1), saved_rec));
      auto suffix = torch::empty({kFirstLength - boundary, value_size}, bf16);
      ASSERT_TRUE(run(qkvz.narrow(0, boundary, kFirstLength - boundary),
                      ba.narrow(0, boundary, kFirstLength - boundary), {kFirstLength - boundary}, {1}, true, restored,
                      suffix, nullptr, 0));
      EXPECT_TRUE(torch::equal(suffix, output.narrow(0, boundary, kFirstLength - boundary)));
      EXPECT_TRUE(torch::equal(conv_history(restored, 1), conv_history(pool, 1)));
      EXPECT_TRUE(torch::allclose(rec_state(restored, 1), rec_state(pool, 1), 1e-5, 1e-6));
      EXPECT_TRUE(torch::equal(snapshot_conv[checkpoint].narrow(1, 0, kTaps), saved_conv));
      EXPECT_TRUE(torch::equal(snapshot_rec[checkpoint].narrow(0, 0, rec_elements), saved_rec));
    }
    // Null/unused slots, MTP speculative rows, and per-slot padding remain untouched.
    for (int slot : {0, 2}) {
      EXPECT_TRUE(pool.conv[slot].eq(kGuard).all().item<bool>());
      EXPECT_TRUE(pool.recurrent[slot].eq(kGuard).all().item<bool>());
    }
    for (int slot : {1, 3}) {
      EXPECT_TRUE(pool.conv[slot].narrow(0, conv_dim * kStateWidth, 64).eq(kGuard).all().item<bool>());
      EXPECT_TRUE(pool.conv[slot]
                      .narrow(0, 0, conv_dim * kStateWidth)
                      .view({conv_dim, kStateWidth})
                      .narrow(1, kTaps, kStateWidth - kTaps)
                      .eq(kGuard)
                      .all()
                      .item<bool>());
      EXPECT_TRUE(
          pool.recurrent[slot].narrow(0, rec_elements, rec_stride - rec_elements).eq(kGuard).all().item<bool>());
    }
    EXPECT_TRUE(pool.recurrent.narrow(0, kSlots, (kStateVersions - 1) * kSlots).eq(kGuard).all().item<bool>());
  }
}

TEST(HygonKernelsTest, GdnSnapshotCopyPreservesMtpVersionsAndSlotOwnership) {
  SKIP_IF_NO_DCU();
  Qwen35Config config;
  config.num_layer = 2;
  config.gdn_config.num_key_heads = 2;
  config.gdn_config.num_value_heads = 2;
  config.gdn_config.head_k_dim = 8;
  config.gdn_config.head_v_dim = 8;
  config.gdn_config.conv_kernel_dim = 4;
  config.gdn = &config.gdn_config;
  PipelineConfig pipeline;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 1;
  RuntimeConfig runtime;
  runtime.max_batch_size = 2;
  runtime.max_pp_batch_num = 1;
  runtime.parallel_basic_config.attn_tensor_parallel_size = 1;
  runtime.mtp_step_num = 3;
  GdnBlockLayout work(config, pipeline, runtime);
  GdnBlockLayout snapshot(config, pipeline, runtime, true);
  ASSERT_EQ(snapshot.StateVersionNum(), 4);
  ASSERT_EQ(snapshot.ConvStateLen(), 6);
  const auto cpu_bytes = torch::TensorOptions().dtype(torch::kUInt8);
  auto original = torch::arange(static_cast<int64_t>(work.TotalBytes()), torch::kInt64)
                      .remainder(251)
                      .to(torch::kUInt8)
                      .contiguous();
  const auto* src = original.data_ptr<uint8_t>();
  for (int row : {0, 1, 3}) {
    SCOPED_TRACE(row);
    auto working = original.to(torch::Device(torch::kCUDA, 0));
    auto saved =
        torch::full({static_cast<int64_t>(2 * snapshot.GetBlockCacheSize())}, 0x5a, cpu_bytes.device(torch::kCUDA, 0));
    auto tasks =
        torch::tensor({1, 1, row}, torch::TensorOptions().dtype(torch::kInt32)).to(torch::Device(torch::kCUDA, 0));
    GdnSnapshotCopyParams params;
    params.work_base = working.data_ptr<uint8_t>();
    params.snap_base = saved.data_ptr<uint8_t>();
    params.tasks = tasks.data_ptr<int32_t>();
    params.num_tasks = 1;
    params.num_layers = 2;
    params.state_versions = 4;
    params.num_slots = work.GetNumSlots();
    params.conv_dim = 48;
    params.taps = 3;
    params.work_slot_stride = work.SlotStride();
    params.work_layer_stride = work.PerLayerStride();
    params.work_conv_slot_stride = work.ConvSlotBytes();
    params.work_conv_region = work.RecLayerOffset(0);
    params.work_rec_row = work.RecRowStride();
    params.work_conv_pitch = work.ConvStateLen() * 2;
    params.snap_block = snapshot.GetBlockCacheSize();
    params.snap_layer_stride = snapshot.PerLayerStride();
    params.snap_conv_pitch = snapshot.ConvStateLen() * 2;
    params.snap_rec_offset_in_layer = snapshot.RecLayerOffset(0);
    InvokeGdnSnapshotCopy(params, false, nullptr);
    HIP_OK(hipDeviceSynchronize());
    EXPECT_TRUE(torch::equal(working.cpu(), original));
    working.fill_(0xcd);
    InvokeGdnSnapshotCopy(params, true, nullptr);
    HIP_OK(hipDeviceSynchronize());
    auto restored = working.cpu();
    const auto* actual = restored.data_ptr<uint8_t>();
    std::vector<uint8_t> expected(work.TotalBytes(), 0xcd);
    for (int layer = 0; layer < 2; ++layer) {
      const size_t source_rec = work.RecLayerOffset(layer) + (row * work.GetNumSlots() + 1) * work.RecRowStride();
      const size_t target_rec = work.RecLayerOffset(layer) + work.RecRowStride();
      std::copy_n(src + source_rec, work.RecSlotBytes(), expected.data() + target_rec);
      for (int channel = 0; channel < 48; ++channel) {
        const size_t target = work.ConvLayerOffset(layer) + work.ConvSlotStride() + channel * work.ConvStateLen() * 2;
        std::copy_n(src + target + row * 2, 6, expected.data() + target);
      }
    }
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual));
    auto saved_cpu = saved.cpu();
    EXPECT_TRUE(saved_cpu.narrow(0, 0, snapshot.GetBlockCacheSize()).eq(0x5a).all().item<bool>());
  }
}

TEST(HygonKernelsTest, QwenCompactFp8PrefixMatchesFullPrefillForShortSuffix) {
  SKIP_IF_NO_DCU();
  ASSERT_TRUE(HygonFlashAttentionBackend::GetInstance()->Initialize());
  torch::manual_seed(91);
  constexpr int length = 132, blocks = 3, dim = 256;
  auto i32 = torch::TensorOptions().dtype(torch::kInt32);
  auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0);
  auto table = torch::tensor({0, 1, 2}, i32).reshape({1, blocks}).to(torch::kCUDA);
  auto key_lengths = torch::tensor({length}, i32).to(torch::kCUDA);
  for (int kv_heads : {1, 2}) {
    const int heads = kv_heads * 8;
    auto q = torch::randn({length, heads, dim}, bf16) * 0.2;
    auto k = (torch::randn({blocks, 64, kv_heads, dim}) * 0.2).to(at::kFloat8_e5m2).to(torch::kCUDA);
    auto v = (torch::randn({blocks, 64, kv_heads, dim}) * 0.2).to(at::kFloat8_e5m2).to(torch::kCUDA);
    auto full = torch::empty_like(q);
    auto cu = torch::tensor({0, length}, i32).to(torch::kCUDA);
    ASSERT_TRUE(InvokeDasPagedKvContiguousVarlenFwd(
        q.data_ptr(), heads * dim, k.data_ptr(), v.data_ptr(), full.data_ptr(), cu.data_ptr(), key_lengths.data_ptr(),
        table.data_ptr(), 1, length, length, heads, kv_heads, dim, length, length, blocks, 64, blocks, 1.0f / 16, true,
        false, HygonAttnDtype::kBf16, HygonKvCacheDtype::kFp8E5M2, 0, nullptr));
    HIP_OK(hipDeviceSynchronize());
    for (int suffix : {1, 2, 3, 4}) {
      SCOPED_TRACE(suffix);
      auto input = q.narrow(0, length - suffix, suffix);
      auto output = torch::empty_like(input);
      auto offsets = torch::tensor({0, suffix}, i32).to(torch::kCUDA);
      ASSERT_TRUE(InvokeDasPagedKvContiguousVarlenFwd(
          input.data_ptr(), heads * dim, k.data_ptr(), v.data_ptr(), output.data_ptr(), offsets.data_ptr(),
          key_lengths.data_ptr(), table.data_ptr(), 1, suffix, length, heads, kv_heads, dim, suffix, length, blocks, 64,
          blocks, 1.0f / 16, true, false, HygonAttnDtype::kBf16, HygonKvCacheDtype::kFp8E5M2, 0, nullptr));
      HIP_OK(hipDeviceSynchronize());
      EXPECT_TRUE(torch::allclose(output.to(torch::kFloat32),
                                  full.narrow(0, length - suffix, suffix).to(torch::kFloat32), 0.02, 0.002));
    }
  }
}

TEST(HygonKernelsTest, QwenCompactPrefillGrowthReleasesOldScratch) {
  SKIP_IF_NO_DCU();
  ASSERT_TRUE(HygonFlashAttentionBackend::GetInstance()->Initialize());
  // Initialize the allocator before reading its per-device statistics.
  ASSERT_NO_THROW(torch::empty({1}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, 0)));
  auto retained_bytes = [](bool grow) {
    int64_t retained = -1;
    // Each worker owns independent thread-local scratch. Compare growth against a fresh final-size allocation.
    std::thread worker([&]() {
      HIP_OK(hipSetDevice(0));
      const auto allocated_bytes = []() {
        return c10::hip::HIPCachingAllocatorMasqueradingAsCUDA::getDeviceStats(0).allocated_bytes[0].current;
      };
      const int64_t before = allocated_bytes();
      auto run = [](int length, int batch) {
        constexpr int heads = 16, kv_heads = 2, dim = 256;
        const int blocks = (length + 63) / 64;
        auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, 0);
        auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0);
        auto q = torch::zeros({batch, heads, dim}, bf16);
        auto k = torch::zeros({batch * blocks, 64, kv_heads, dim}, bf16).to(at::kFloat8_e5m2);
        auto v = torch::ones_like(k);
        auto table = torch::arange(batch * blocks, i32).reshape({batch, blocks});
        auto lengths = torch::full({batch}, length, i32);
        auto cu = torch::arange(batch + 1, i32);
        auto output = torch::empty_like(q);
        ASSERT_TRUE(InvokeDasPagedKvContiguousVarlenFwd(
            q.data_ptr(), heads * dim, k.data_ptr(), v.data_ptr(), output.data_ptr(), cu.data_ptr(), lengths.data_ptr(),
            table.data_ptr(), batch, batch, static_cast<size_t>(batch) * length, heads, kv_heads, dim, 1, length,
            batch * blocks, 64, blocks, 1.0f / 16, true, false, HygonAttnDtype::kBf16, HygonKvCacheDtype::kFp8E5M2, 0,
            nullptr));
        HIP_OK(hipDeviceSynchronize());
        EXPECT_TRUE(output.eq(1).all().item<bool>());
      };
      if (grow) run(64, 1);
      run(257, 2);  // Grow both K/V capacity and batch metadata.
      HIP_OK(hipDeviceSynchronize());
      // Allocated bytes exclude the allocator's reusable cache after local input/output tensors are released.
      retained = allocated_bytes() - before;
    });
    worker.join();
    return retained;
  };
  const int64_t grown = retained_bytes(true);
  const int64_t fresh = retained_bytes(false);
  ASSERT_GT(fresh, 0);
  EXPECT_EQ(grown, fresh);
}

TEST(DcuAttentionKernelTest, QkRmsNormRepeatable) {
  ASSERT_EQ(hipSetDevice(0), hipSuccess);
  torch::manual_seed(42);
  constexpr int kTokens = 65;
  constexpr int kHeads = 8;
  constexpr int kKvHeads = 1;
  constexpr int kDim = 256;
  auto source = torch::randn({kTokens, kHeads + 2 * kKvHeads, kDim}).to(torch::kBFloat16);
  auto weight = torch::randn({kDim}).to(torch::kBFloat16);
  auto input = source.to(torch::kCUDA);
  auto gamma = weight.to(torch::kCUDA);
  const auto stream = c10::hip::getCurrentHIPStreamMasqueradingAsCUDA().stream();
  torch::Tensor first;
  int changed = 0;
  for (int iteration = 0; iteration < 100; ++iteration) {
    input.copy_(source);
    InvokeQKRmsNorm<hip_bfloat16>(input.data_ptr(), gamma.data_ptr(), gamma.data_ptr(), 1e-6f, kTokens, kHeads,
                                  kKvHeads, kDim, nullptr, stream);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    auto actual = input.cpu();
    if (iteration == 0) {
      first = actual.clone();
    } else if (!torch::equal(first, actual)) {
      ++changed;
    }
  }
  EXPECT_EQ(changed, 0);
  auto qk = source.narrow(1, 0, kHeads + kKvHeads).to(torch::kFloat);
  auto reference = qk * torch::rsqrt(qk.square().mean(-1, true) + 1e-6f) * weight.to(torch::kFloat);
  auto actual = first.narrow(1, 0, kHeads + kKvHeads).to(torch::kFloat);
  EXPECT_TRUE(torch::isfinite(actual).all().item<bool>());
  EXPECT_TRUE(((actual - reference).abs() <= 0.002f + 0.01f * reference.abs()).all().item<bool>());
  EXPECT_TRUE(torch::equal(first.select(1, kHeads + kKvHeads), source.select(1, kHeads + kKvHeads)));
}

}  // namespace ksana_llm
