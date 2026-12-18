/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "test.h"

#include "csrc/kernels/nvidia/mhc/mhc_kernel.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/mhc_kernel_wrapper.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

// Matches the AOT artifact matrix: hidden sizes of the mHC models
// and the eps / coefficient constants baked into the generated kernels.
constexpr int kHcMult = 4;
constexpr int kHcMult3 = kHcMult * (kHcMult + 2);
constexpr float kRmsEps = 1e-6f;
constexpr float kPreEps = 1e-6f;
constexpr float kSinkhornEps = 1e-6f;
constexpr float kPostMult = 2.0f;
constexpr int kSinkhornRepeat = 20;
constexpr int kNumSplits = 16;
constexpr size_t kBf16Bytes = 2;

// Deterministic input: a small LCG keeps the reference reproducible across
// platforms without depending on torch RNG.
float LcgStep(uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return static_cast<float>(static_cast<int32_t>(state >> 9) & 0xFFFF) / 32768.0f - 1.0f;
}

__nv_bfloat16 Fp32ToBf16Rn(float v) { return __float2bfloat16_rn(v); }

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
    CUDA_CHECK(cudaMalloc(&data_, bytes_));
    CUDA_CHECK(cudaMemset(data_, 0, bytes_));
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) cudaFree(data_);
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* data() const { return data_; }

  template <typename T>
  T* As() const {
    return static_cast<T*>(data_);
  }

  template <typename T>
  void Upload(const std::vector<T>& host) {
    ASSERT_LE(host.size() * sizeof(T), bytes_);
    CUDA_CHECK(cudaMemcpy(data_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }

  template <typename T>
  std::vector<T> Download(size_t count) const {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), data_, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  void* data_{nullptr};
  size_t bytes_{0};
};

// CPU reference of the mHC coefficient path shared by the shifted (stage 1)
// and non-shifted kernels: reduce split-K partials, RMS-scale, then
// sigmoid / sinkhorn.
struct MixRefs {
  std::vector<float> pre;   // [t, hc]
  std::vector<float> post;  // [t, hc]
  std::vector<float> comb;  // [t, hc*hc]
};

MixRefs ComputeMixRefs(const std::vector<float>& gemm_mul, const std::vector<float>& gemm_sqrsum,
                       const std::vector<float>& scale, const std::vector<float>& base, int num_tokens,
                       int hidden_size) {
  MixRefs refs;
  refs.pre.resize(num_tokens * kHcMult);
  refs.post.resize(num_tokens * kHcMult);
  refs.comb.resize(num_tokens * kHcMult * kHcMult);

  for (int t = 0; t < num_tokens; ++t) {
    float sqr_sum = 0.f;
    for (int s = 0; s < kNumSplits; ++s) {
      sqr_sum += gemm_sqrsum[s * num_tokens + t];
    }
    const float rsqrt = 1.f / sqrtf(sqr_sum / (kHcMult * static_cast<float>(hidden_size)) + kRmsEps);

    float mixes[kHcMult3];
    for (int j = 0; j < kHcMult3; ++j) {
      float acc = 0.f;
      for (int s = 0; s < kNumSplits; ++s) {
        acc += gemm_mul[(s * num_tokens + t) * kHcMult3 + j];
      }
      mixes[j] = acc * rsqrt;
    }

    for (int j = 0; j < kHcMult; ++j) {
      refs.pre[t * kHcMult + j] = 1.f / (1.f + expf(-mixes[j] * scale[0] - base[j])) + kPreEps;
      refs.post[t * kHcMult + j] = 1.f / (1.f + expf(-mixes[j + kHcMult] * scale[1] - base[j + kHcMult])) * kPostMult;
    }

    float cm[kHcMult][kHcMult];
    for (int j = 0; j < kHcMult; ++j) {
      for (int k = 0; k < kHcMult; ++k) {
        cm[j][k] = mixes[j * kHcMult + k + 2 * kHcMult] * scale[2] + base[j * kHcMult + k + 2 * kHcMult];
      }
    }
    // softmax(-1) + eps
    for (int j = 0; j < kHcMult; ++j) {
      float row_max = cm[j][0];
      for (int k = 1; k < kHcMult; ++k) row_max = fmaxf(row_max, cm[j][k]);
      float row_sum = 0.f;
      for (int k = 0; k < kHcMult; ++k) {
        cm[j][k] = expf(cm[j][k] - row_max);
        row_sum += cm[j][k];
      }
      for (int k = 0; k < kHcMult; ++k) {
        cm[j][k] = cm[j][k] / row_sum + kSinkhornEps;
      }
    }
    // Column normalize, then (repeat - 1) x (row normalize, column normalize).
    for (int iter = 0; iter < kSinkhornRepeat; ++iter) {
      if (iter > 0) {
        for (int j = 0; j < kHcMult; ++j) {
          float row_sum = 0.f;
          for (int k = 0; k < kHcMult; ++k) row_sum += cm[j][k];
          for (int k = 0; k < kHcMult; ++k) cm[j][k] = cm[j][k] / (row_sum + kSinkhornEps);
        }
      }
      for (int k = 0; k < kHcMult; ++k) {
        float col_sum = 0.f;
        for (int j = 0; j < kHcMult; ++j) col_sum += cm[j][k];
        for (int j = 0; j < kHcMult; ++j) cm[j][k] = cm[j][k] / (col_sum + kSinkhornEps);
      }
    }
    for (int j = 0; j < kHcMult; ++j) {
      for (int k = 0; k < kHcMult; ++k) {
        refs.comb[t * kHcMult * kHcMult + j * kHcMult + k] = cm[j][k];
      }
    }
  }
  return refs;
}

}  // namespace

class MhcKernelWrapperTest : public testing::Test {
 protected:
  void SetUp() override {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    int device = 0;
    int major = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9) {
      GTEST_SKIP() << "mHC AOT cubins target SM90; skipping on compute capability " << major;
    }
    const std::string dir = Singleton<TritonWrapper>::GetInstance()->GetKernelsDir();
    const std::string canary = dir + "/mhc/mhc_apply_pre_with_norm_kernel_hidden_size_5120_norm_eps_1e-06_mhc_mult_4";
    if (!std::filesystem::exists(canary + ".json") || !std::filesystem::exists(canary + ".cubin")) {
      GTEST_SKIP() << "mHC shifted AOT artifacts not found under " << dir;
    }
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      cudaStreamSynchronize(stream_);
      cudaStreamDestroy(stream_);
    }
  }

  void ExpectLaunchOk(const std::function<void()>& launch) {
    launch();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }

  cudaStream_t stream_{nullptr};
};

class MhcPostPreNormTest : public MhcKernelWrapperTest, public testing::WithParamInterface<int> {
 protected:
  static constexpr int kHidden = 5120;
  struct Result {
    std::vector<__nv_bfloat16> residual;
    std::vector<__nv_bfloat16> output;
  };

  Result Run(int tokens, bool fused, bool alias_hidden, bool clusters = false) {
    // Separate seeds keep the same token prefix identical across launch-plan boundaries.
    auto bf16 = [](size_t count, uint32_t seed, float bias) {
      std::vector<__nv_bfloat16> values(count);
      for (auto& value : values) value = Fp32ToBf16Rn(bias + LcgStep(seed));
      return values;
    };
    auto fp32 = [](size_t count, uint32_t seed, float bias, float scale) {
      std::vector<float> values(count);
      for (auto& value : values) value = bias + scale * LcgStep(seed);
      return values;
    };
    const size_t rows = static_cast<size_t>(tokens) * kHidden;
    DeviceBuffer hidden(rows * kBf16Bytes), residual(rows * kHcMult * kBf16Bytes);
    DeviceBuffer updated(rows * kHcMult * kBf16Bytes), output(rows * kBf16Bytes);
    DeviceBuffer pre(tokens * kHcMult * sizeof(float)), post(tokens * kHcMult * sizeof(float));
    DeviceBuffer comb(tokens * kHcMult * kHcMult * sizeof(float)), weight(kHidden * kBf16Bytes);
    hidden.Upload(bf16(rows, 11, 0.f));
    residual.Upload(bf16(rows * kHcMult, 23, 0.f));
    weight.Upload(bf16(kHidden, 37, 1.f));
    pre.Upload(fp32(tokens * kHcMult, 41, 0.5f, 0.25f));
    post.Upload(fp32(tokens * kHcMult, 53, 1.f, 0.5f));
    comb.Upload(fp32(tokens * kHcMult * kHcMult, 67, 0.25f, 0.125f));
    void* out = alias_hidden ? hidden.data() : output.data();
    if (fused) {
      ExpectLaunchOk([&] {
        EXPECT_EQ(llm_kernels::nvidia::mhc_post_pre_norm(hidden.data(), residual.data(), pre.As<float>(),
                                                         post.As<float>(), comb.As<float>(), weight.data(), out, tokens,
                                                         kRmsEps, clusters, stream_),
                  cudaSuccess);
      });
    } else {
      // The old two-stage path stores BF16 post residuals before pre-collapse + RMSNorm.
      ExpectLaunchOk([&] {
        llm_kernels::nvidia::mhc_post(updated.data(), hidden.data(), residual.data(), post.As<float>(),
                                      comb.As<float>(), tokens, kHidden, stream_);
        InvokeMhcApplyPreWithNorm(pre.data(), updated.data(), weight.data(), out, tokens, kHidden, kRmsEps, kHcMult,
                                  stream_);
      });
    }
    return {(fused ? residual : updated).Download<__nv_bfloat16>(rows * kHcMult),
            (alias_hidden ? hidden : output).Download<__nv_bfloat16>(rows)};
  }

  void ExpectClose(const std::vector<__nv_bfloat16>& actual, const std::vector<__nv_bfloat16>& expected, int ulps) {
    ASSERT_EQ(actual.size(), expected.size());
    size_t mismatches = 0, first = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      const float got = __bfloat162float(actual[i]), ref = __bfloat162float(expected[i]);
      // Residual stores should match exactly; RMS reductions may differ by up to two BF16 ULPs.
      const float tolerance =
          ulps == 0 ? 0.f : std::fmax(1e-6f, ulps * std::ldexp(1.f, std::ilogb(std::fmax(std::fabs(ref), 1e-6f)) - 7));
      if (!std::isfinite(got) || !std::isfinite(ref) || std::fabs(got - ref) > tolerance) {
        if (mismatches++ == 0) first = i;
      }
    }
    EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first << ": " << __bfloat162float(actual[first]) << " vs "
                              << __bfloat162float(expected[first]);
  }
};

TEST_P(MhcPostPreNormTest, MatchesSeparateStagesAndHiddenAlias) {
  const int tokens = GetParam();
  const auto expected = Run(tokens, false, false);
  for (bool alias_hidden : {false, true}) {
    SCOPED_TRACE(alias_hidden);
    const auto actual = Run(tokens, true, alias_hidden);
    ExpectClose(actual.residual, expected.residual, 0);
    ExpectClose(actual.output, expected.output, 2);
  }
}

// All 12 tuned plan endpoints and their successors, plus the cluster/early-sync boundaries.
INSTANTIATE_TEST_SUITE_P(LaunchPlans, MhcPostPreNormTest,
                         testing::Values(1, 12, 13, 15, 16, 78, 79, 156, 157, 192, 193, 234, 235, 312, 313, 390, 391,
                                         468, 469, 780, 781, 943, 944, 1170, 1171, 1411, 1412, 1560, 1561));

TEST_F(MhcPostPreNormTest, PackedAndNonPackedAgreeOnSameTokenPrefix) {
  const auto packed = Run(312, true, false);
  auto unpacked = Run(313, true, false);
  unpacked.residual.resize(packed.residual.size());
  unpacked.output.resize(packed.output.size());
  ExpectClose(packed.residual, unpacked.residual, 0);
  ExpectClose(packed.output, unpacked.output, 2);
}

TEST_F(MhcPostPreNormTest, ClusterReductionAndEarlySyncMatchSeparateStages) {
  int device = 0, cluster_launch = 0, sm_count = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
  if (!cluster_launch || sm_count < 8) GTEST_SKIP() << "Requires support for an eight-CTA cluster";
  for (int tokens : {1, 12, 13, 15}) {
    SCOPED_TRACE(tokens);
    const auto expected = Run(tokens, false, false);
    const auto actual = Run(tokens, true, true, true);
    ExpectClose(actual.residual, expected.residual, 0);
    ExpectClose(actual.output, expected.output, 2);
  }
}

// End-to-end mHC pipeline over all hidden sizes of the AOT matrix:
// GEMM partials -> coefficients -> pre-weighted collapse,
// with and without fused RMSNorm. Verifies against a CPU reference
// with bf16 rounding on the collapse outputs and a small fp32 tolerance on the
// fp32 coefficient outputs.
TEST_F(MhcKernelWrapperTest, ShiftedPipelineMatchesReference) {
  for (const int hidden_size : {4096, 5120, 7168}) {
    const int num_tokens = 33;  // Non-power-of-two to catch masking errors.

    uint32_t rng = 20260910u + hidden_size;
    std::vector<float> gemm_mul(kNumSplits * num_tokens * kHcMult3);
    std::vector<float> gemm_sqrsum(kNumSplits * num_tokens);
    for (auto& v : gemm_mul) v = LcgStep(rng) * 0.1f;
    for (auto& v : gemm_sqrsum) v = std::fabs(LcgStep(rng)) * 10.f;
    std::vector<float> scale = {0.1f, 0.2f, 0.3f};
    std::vector<float> base(kHcMult3);
    for (auto& v : base) v = LcgStep(rng) * 0.1f;
    std::vector<__nv_bfloat16> residual(num_tokens * kHcMult * hidden_size);
    for (auto& v : residual) v = Fp32ToBf16Rn(LcgStep(rng));
    std::vector<__nv_bfloat16> norm_weight(hidden_size);
    for (auto& v : norm_weight) v = Fp32ToBf16Rn(1.f + LcgStep(rng) * 0.1f);

    DeviceBuffer d_gemm_mul(gemm_mul.size() * sizeof(float));
    DeviceBuffer d_gemm_sqrsum(gemm_sqrsum.size() * sizeof(float));
    DeviceBuffer d_scale(scale.size() * sizeof(float));
    DeviceBuffer d_base(base.size() * sizeof(float));
    DeviceBuffer d_residual(residual.size() * kBf16Bytes);
    DeviceBuffer d_norm_weight(norm_weight.size() * kBf16Bytes);
    d_gemm_mul.Upload(gemm_mul);
    d_gemm_sqrsum.Upload(gemm_sqrsum);
    d_scale.Upload(scale);
    d_base.Upload(base);
    d_residual.Upload(residual);
    d_norm_weight.Upload(norm_weight);

    DeviceBuffer d_pre(num_tokens * kHcMult * sizeof(float));
    DeviceBuffer d_post(num_tokens * kHcMult * sizeof(float));
    DeviceBuffer d_comb(num_tokens * kHcMult * kHcMult * sizeof(float));
    DeviceBuffer d_layer(num_tokens * hidden_size * kBf16Bytes);
    DeviceBuffer d_layer_norm(num_tokens * hidden_size * kBf16Bytes);

    ExpectLaunchOk([&] {
      InvokeMhcReduceSinkhorn(d_gemm_mul.data(), d_gemm_sqrsum.data(), d_scale.data(), d_base.data(), d_pre.data(),
                              d_post.data(), d_comb.data(), num_tokens, hidden_size, kRmsEps, kPreEps, kSinkhornEps,
                              kPostMult, kSinkhornRepeat, kNumSplits, kHcMult, stream_);
    });
    ExpectLaunchOk([&] {
      InvokeMhcApplyPre(d_pre.data(), d_residual.data(), d_layer.data(), num_tokens, hidden_size, kHcMult, stream_);
    });
    ExpectLaunchOk([&] {
      InvokeMhcApplyPreWithNorm(d_pre.data(), d_residual.data(), d_norm_weight.data(), d_layer_norm.data(), num_tokens,
                                hidden_size, kRmsEps, kHcMult, stream_);
    });

    const MixRefs refs = ComputeMixRefs(gemm_mul, gemm_sqrsum, scale, base, num_tokens, hidden_size);
    const auto pre = d_pre.Download<float>(num_tokens * kHcMult);
    const auto post = d_post.Download<float>(num_tokens * kHcMult);
    const auto comb = d_comb.Download<float>(num_tokens * kHcMult * kHcMult);
    const auto layer = d_layer.Download<__nv_bfloat16>(num_tokens * hidden_size);
    const auto layer_norm = d_layer_norm.Download<__nv_bfloat16>(num_tokens * hidden_size);

    // bf16 has 8 mantissa bits; allow 2 ulp for host/GPU FMA-contraction
    // differences on the collapse path and 4 ulp on the normalized path,
    // where the kernel's fast rsqrt adds a transcendental rounding delta.
    auto bf16_close = [](float got, float ref, int ulp) {
      const float magnitude = std::fmax(std::fabs(got), std::fabs(ref));
      const float tol = static_cast<float>(ulp) * ldexpf(magnitude, -8);
      EXPECT_NEAR(got, ref, std::fmax(tol, 1e-6f));
    };

    for (int t = 0; t < num_tokens; ++t) {
      for (int j = 0; j < kHcMult; ++j) {
        EXPECT_NEAR(pre[t * kHcMult + j], refs.pre[t * kHcMult + j], 1e-5f) << "pre H=" << hidden_size << " t=" << t;
        EXPECT_NEAR(post[t * kHcMult + j], refs.post[t * kHcMult + j], 1e-5f) << "post H=" << hidden_size << " t=" << t;
      }
      for (int idx = 0; idx < kHcMult * kHcMult; ++idx) {
        EXPECT_NEAR(comb[t * kHcMult * kHcMult + idx], refs.comb[t * kHcMult * kHcMult + idx], 1e-5f)
            << "comb H=" << hidden_size << " t=" << t;
      }

      // Pass 1: collapse with the pre coefficients; the kernel rounds to bf16
      // before both the store and the sum-of-squares accumulation.
      std::vector<float> collapsed(hidden_size);
      float sqr_sum = 0.f;
      for (int h = 0; h < hidden_size; ++h) {
        float acc = 0.f;
        for (int r = 0; r < kHcMult; ++r) {
          acc += refs.pre[t * kHcMult + r] * __bfloat162float(residual[(t * kHcMult + r) * hidden_size + h]);
        }
        collapsed[h] = __bfloat162float(Fp32ToBf16Rn(acc));
        sqr_sum += collapsed[h] * collapsed[h];
        bf16_close(__bfloat162float(layer[t * hidden_size + h]), collapsed[h], 2);
      }

      // Pass 2: RMSNorm over the full sum of squares.
      const float rsqrt = 1.f / sqrtf(sqr_sum / hidden_size + kRmsEps);
      for (int h = 0; h < hidden_size; ++h) {
        const float normed = collapsed[h] * rsqrt * __bfloat162float(norm_weight[h]);
        bf16_close(__bfloat162float(layer_norm[t * hidden_size + h]), __bfloat162float(Fp32ToBf16Rn(normed)), 4);
      }
    }
  }
}

// Launch-only smoke test for the non-shifted kernels, mirroring the kda test's
// approach of exercising every entry point of the wrapper.
TEST_F(MhcKernelWrapperTest, NonShiftedKernelsLaunch) {
  constexpr int kHidden = 5120;
  constexpr int kNumTokens = 5;

  DeviceBuffer d_gemm_mul(kNumSplits * kNumTokens * kHcMult3 * sizeof(float));
  DeviceBuffer d_gemm_sqrsum(kNumSplits * kNumTokens * sizeof(float));
  DeviceBuffer d_gemm_head_mul(kNumSplits * kNumTokens * 2 * kHcMult * sizeof(float));
  DeviceBuffer d_scale(3 * sizeof(float));
  DeviceBuffer d_scale_head(1 * sizeof(float));
  DeviceBuffer d_base(kHcMult3 * sizeof(float));
  DeviceBuffer d_base_head(kHcMult * sizeof(float));
  DeviceBuffer d_residual(kNumTokens * kHcMult * kHidden * kBf16Bytes);
  DeviceBuffer d_norm_weight(kHidden * kBf16Bytes);
  DeviceBuffer d_post(kNumTokens * kHcMult * sizeof(float));
  DeviceBuffer d_comb(kNumTokens * kHcMult * kHcMult * sizeof(float));
  DeviceBuffer d_layer(kNumTokens * kHidden * kBf16Bytes);

  ExpectLaunchOk([&] {
    InvokeMhcPreBigFuse(d_gemm_mul.data(), d_gemm_sqrsum.data(), d_scale.data(), d_base.data(), d_residual.data(),
                        d_post.data(), d_comb.data(), d_layer.data(), kNumTokens, kHidden, kRmsEps, kPreEps,
                        kSinkhornEps, kPostMult, kSinkhornRepeat, kNumSplits, kHcMult, stream_);
  });
  ExpectLaunchOk([&] {
    InvokeMhcPreBigFuseWithNorm(d_gemm_mul.data(), d_gemm_sqrsum.data(), d_scale.data(), d_base.data(),
                                d_residual.data(), d_norm_weight.data(), d_post.data(), d_comb.data(), d_layer.data(),
                                kNumTokens, kHidden, kRmsEps, kPreEps, kSinkhornEps, kPostMult, kSinkhornRepeat,
                                kNumSplits, kHcMult, stream_);
  });

  // The head kernel's GEMM produces 2 * hc_mult outputs; only the first
  // hc_mult (pre) channels are consumed by the fused reduce.
  constexpr int kHeadHidden = kHidden;
  DeviceBuffer d_head_residual(kNumTokens * kHcMult * kHeadHidden * kBf16Bytes);
  DeviceBuffer d_head_layer(kNumTokens * kHeadHidden * kBf16Bytes);
  ExpectLaunchOk([&] {
    InvokeMhcHeadBigFuse(d_gemm_head_mul.data(), d_gemm_sqrsum.data(), d_scale_head.data(), d_base_head.data(),
                         d_head_residual.data(), d_head_layer.data(), kNumTokens, kHeadHidden, kRmsEps, kPreEps,
                         kNumSplits, kHcMult, stream_);
  });
}

}  // namespace ksana_llm
