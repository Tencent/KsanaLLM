/* Copyright 2026 Tencent Inc.  All rights reserved.

C++ gtest covering Hygon DCU kernel_wrapper entry points through CTest.

Each TEST allocates fresh device buffers, copies in deterministic random
inputs, runs the kernel, copies back, computes a host fp32 reference, and
asserts max_abs / max_rel within dtype-specific tolerances.

Run as:
  LD_PRELOAD=/path/to/libpython3.10.so.1.0 ./bin/hygon_kernels_test
==============================================================================*/

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>
#include "csrc/kernels/hygon/attention/paged_attention.h"

#include "csrc/kernels/hygon/gemm_wrapper/skinny_gemm.h"
#include "device/hygon/hygon_device.h"
#include "kernels/cast.h"
#include "kernels/hygon/aiter_moe_wrapper.h"
#include "kernels/hygon/attention_kernel_wrapper.h"
#include "kernels/hygon/kernel_wrapper.h"
#include "kernels/prompt_score.h"
#include "layers/hygon/test_dtype_helpers.h"
#include "test.h"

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
// ArgMax over last dim (fp32 path is what the sampler actually uses).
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
  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));
  // head_size=0 creates a zero-thread block: HIP rejects the launch before any pointer can be read.
  try {
    InvokeQKRmsNorm<float>(nullptr, reinterpret_cast<void*>(uintptr_t{16}), nullptr, 1e-6f, 1, 1, 1, 0, nullptr,
                           stream);
    FAIL() << "zero-thread launch should fail";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("launch"), std::string::npos);
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipStreamSynchronize(stream));
  HIP_OK(hipStreamDestroy(stream));
}

}  // namespace ksana_llm
