/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v41/c1.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp8.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

static constexpr int64_t kHeadDim = 512;
static constexpr int64_t kRopeDim = 64;

// ─────────────────────────────────────────────────────────────────────────────
// CPU reference (double precision) for one row: RMSNorm over the bf16 input,
// RoPE tail at the token's own position, fp8_e4m3 quantization of the whole
// row. The rope consumes the bf16-rounded latent while the kernel keeps fp32,
// so the fp8 compare below tolerates one ulp.
// ─────────────────────────────────────────────────────────────────────────────
namespace {

void Reference(const std::vector<__nv_bfloat16>& input, const std::vector<__nv_bfloat16>& norm_weight, float eps,
               const std::vector<int32_t>& positions, const std::vector<__nv_bfloat16>& freqs, int32_t loc,
               std::vector<__nv_bfloat16>* latent, std::vector<uint8_t>* cache_row) {
  const uint32_t T = static_cast<uint32_t>(positions.size());

  // RMSNorm in double over the widened bf16 values.
  latent->assign(input.size(), __ushort_as_bfloat16(0xCDCDu));
  cache_row->assign(static_cast<size_t>(T) * kHeadDim, 0xA5);
  for (uint32_t i = 0; i < T; ++i) {
    double sqrsum = 0.0;
    float data[kHeadDim];
    for (int64_t e = 0; e < kHeadDim; ++e) {
      data[e] = __bfloat162float(input[static_cast<size_t>(i) * kHeadDim + e]);
      sqrsum += static_cast<double>(data[e]) * data[e];
    }
    const double norm_factor = 1.0 / std::sqrt(sqrsum / static_cast<double>(kHeadDim) + static_cast<double>(eps));
    for (int64_t e = 0; e < kHeadDim; ++e) {
      const double v =
          static_cast<double>(data[e]) * norm_factor * static_cast<double>(__bfloat162float(norm_weight[e]));
      data[e] = __bfloat162float(__float2bfloat16(static_cast<float>(v)));
      (*latent)[static_cast<size_t>(i) * kHeadDim + e] = __float2bfloat16(data[e]);
    }
    if (loc < 0) continue;

    // RoPE tail at the token's own position, then fp8 quantization.
    const int64_t fbase = positions[i] * kRopeDim;
    for (int64_t j = 0; j < kRopeDim / 2; ++j) {
      const float f_cos = __bfloat162float(freqs[fbase + j]);
      const float f_sin = __bfloat162float(freqs[fbase + kRopeDim / 2 + j]);
      const float xr = data[kHeadDim - kRopeDim + 2 * j];
      const float xi = data[kHeadDim - kRopeDim + 2 * j + 1];
      const float re = static_cast<float>(static_cast<double>(xr) * f_cos - static_cast<double>(xi) * f_sin);
      const float im = static_cast<float>(static_cast<double>(xr) * f_sin + static_cast<double>(xi) * f_cos);
      data[kHeadDim - kRopeDim + 2 * j] = __bfloat162float(__float2bfloat16(re));
      data[kHeadDim - kRopeDim + 2 * j + 1] = __bfloat162float(__float2bfloat16(im));
    }
    for (int64_t e = 0; e < kHeadDim; ++e) {
      (*cache_row)[static_cast<size_t>(i) * kHeadDim + e] =
          static_cast<uint8_t>(__nv_cvt_float_to_fp8(data[e], __NV_SATFINITE, __NV_E4M3));
    }
  }
}
// Manual e4m3 decode (see c2_test.cu for why not the constructor).
const auto fp8_to_float = [](uint8_t b) -> float {
  const bool sign = (b & 0x80) != 0;
  const uint32_t exp = (b >> 3) & 0xF;
  const uint32_t man = b & 0x7;
  float value;
  if (exp == 0) {
    value = std::ldexp(static_cast<float>(man), -9);
  } else if (exp == 0xF && man == 0x7) {
    value = std::numeric_limits<float>::quiet_NaN();
  } else {
    value = std::ldexp(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
  }
  return sign ? -value : value;
};

class C1CompressTest : public NvidiaTestSuitBase {
 public:
  using NvidiaTestSuitBase::stream;

  // The kernel always publishes the latent (verified against the reference).
  void RunChunk(uint32_t T, uint32_t page_bits, int32_t shared_loc, bool skip_one) {
    ASSERT_GT(T, 0u);

    std::vector<__nv_bfloat16> input(static_cast<size_t>(T) * kHeadDim);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : input) v = __float2bfloat16(dist(rng_));

    std::vector<int32_t> positions(T);
    for (uint32_t i = 0; i < T; ++i) positions[i] = 100 + static_cast<int32_t>(i);

    const int64_t page_stride = kHeadDim << page_bits;
    // Per-row slots offset from shared_loc, so each row owns a distinct
    // cache row and the per-row replay is well-defined.
    std::vector<int32_t> out_loc_host(T);
    for (uint32_t i = 0; i < T; ++i) out_loc_host[i] = shared_loc + static_cast<int32_t>(i);
    if (skip_one) out_loc_host[0] = -1;  // exercise the < 0 guard
    int32_t max_slot = -1;
    for (auto v : out_loc_host) max_slot = std::max(max_slot, v);
    const uint32_t npages = static_cast<uint32_t>(max_slot >= 0 ? (max_slot >> page_bits) + 1 : 0);

    const int64_t max_pos = positions.back() + 1;
    std::vector<__nv_bfloat16> freqs_host(max_pos * kRopeDim);
    for (int64_t p = 0; p < max_pos; ++p) {
      for (int64_t j = 0; j < kRopeDim / 2; ++j) {
        freqs_host[p * kRopeDim + j] = __float2bfloat16(0.9f * std::cos(0.7f * j + 0.31f * p));
        freqs_host[p * kRopeDim + kRopeDim / 2 + j] = __float2bfloat16(0.9f * std::sin(0.7f * j + 0.31f * p));
      }
    }

    // CPU model (recomputes per-row loc from out_loc_host). The latent is
    // computed for every row (the kernel publishes it regardless of out_loc).
    std::vector<__nv_bfloat16> ref_latent(static_cast<size_t>(T) * kHeadDim, __ushort_as_bfloat16(0xCDCDu));
    std::vector<uint8_t> ref_cache_rows(static_cast<size_t>(T) * kHeadDim, 0xA5);
    for (uint32_t i = 0; i < T; ++i) {
      std::vector<__nv_bfloat16> row_latent;
      std::vector<uint8_t> row_cache;
      std::vector<int32_t> one_pos{positions[i]};
      std::vector<__nv_bfloat16> one_in(input.begin() + static_cast<int64_t>(i) * kHeadDim,
                                        input.begin() + static_cast<int64_t>(i + 1) * kHeadDim);
      Reference(one_in, norm_weight_, eps_, one_pos, freqs_host, out_loc_host[i], &row_latent, &row_cache);
      std::copy(row_latent.begin(), row_latent.end(), ref_latent.begin() + static_cast<int64_t>(i) * kHeadDim);
      if (out_loc_host[i] >= 0) {
        std::copy(row_cache.begin(), row_cache.end(), ref_cache_rows.begin() + static_cast<int64_t>(i) * kHeadDim);
      }
    }

    __nv_bfloat16 *d_input, *d_latent, *d_norm_weight, *d_freqs;
    int32_t *d_positions, *d_out_loc;
    uint8_t* d_cache = nullptr;
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_input, input.size() * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_norm_weight, kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_positions, T * sizeof(int32_t)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_freqs, freqs_host.size() * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_out_loc, T * sizeof(int32_t)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_latent, input.size() * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemset(d_latent, 0xCD, input.size() * sizeof(__nv_bfloat16)));
    if (npages > 0) {
      CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_cache, static_cast<size_t>(npages) * page_stride));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemset(d_cache, 0xA5, static_cast<size_t>(npages) * page_stride));
    }
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_input, input.data(), input.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_norm_weight, norm_weight_.data(), kHeadDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_positions, positions.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_freqs, freqs_host.data(), freqs_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_out_loc, out_loc_host.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    flash_c1_norm_rope_store(d_input, d_latent, d_norm_weight, eps_, d_positions, d_freqs, d_cache, d_out_loc,
                             page_stride, page_bits, T, stream);

    // latent: allow a bf16 ulp on rsqrt-order ties, bulk bitwise.
    {
      std::vector<__nv_bfloat16> h_latent(input.size());
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
      CHECK_NVIDIA_CUDA_ERROR(
          cudaMemcpy(h_latent.data(), d_latent, h_latent.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      size_t exact = 0;
      for (size_t k = 0; k < h_latent.size(); ++k) {
        const uint16_t a = *reinterpret_cast<const uint16_t*>(&h_latent[k]);
        const uint16_t b = *reinterpret_cast<const uint16_t*>(&ref_latent[k]);
        if (a == b) {
          ++exact;
        } else {
          const float fa = __bfloat162float(h_latent[k]);
          const float fb = __bfloat162float(ref_latent[k]);
          ASSERT_LE(std::fabs(fa - fb), std::fabs(fb) * 0.02f + 1e-37f) << "elem " << k;
        }
      }
      ASSERT_GE(static_cast<double>(exact) / h_latent.size(), 0.98)
          << "exact ratio " << exact << "/" << h_latent.size();
    }

    // cache: the kernel ropes the unrounded fp32 latent while the reference
    // rounds to bf16 first, and the fp32/fp64 norm differs by ulps -- one
    // fp8 ulp.
    if (npages > 0) {
      std::vector<uint8_t> h_cache(static_cast<size_t>(npages) * page_stride);
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_cache.data(), d_cache, h_cache.size(), cudaMemcpyDeviceToHost));
      for (uint32_t i = 0; i < T; ++i) {
        const int32_t loc = out_loc_host[i];
        if (loc < 0) continue;
        const size_t off = static_cast<size_t>(loc >> page_bits) * page_stride +
                           static_cast<size_t>(loc & ((1 << page_bits) - 1)) * kHeadDim;
        for (int64_t e = 0; e < kHeadDim; ++e) {
          const uint8_t want = ref_cache_rows[static_cast<size_t>(i) * kHeadDim + e];
          const float got = fp8_to_float(h_cache[off + e]);
          const float wantv = fp8_to_float(want);
          ASSERT_LE(std::fabs(got - wantv), 0.13f * std::fmax(std::fabs(got), std::fabs(wantv)) + 4e-3f)
              << "row " << i << " elem " << e << " got " << static_cast<int>(h_cache[off + e]) << " want "
              << static_cast<int>(want);
        }
      }
      // The skipped row's slot keeps the sentinel.
      if (skip_one && out_loc_host[0] < 0) {
        const size_t off = static_cast<size_t>(shared_loc >> page_bits) * page_stride +
                           static_cast<size_t>(shared_loc & ((1 << page_bits) - 1)) * kHeadDim;
        ASSERT_EQ(0xA5, h_cache[off]) << "sentinel broken at skipped row's slot";
      }
    }

    cudaFree(d_input);
    cudaFree(d_latent);
    cudaFree(d_norm_weight);
    cudaFree(d_positions);
    cudaFree(d_freqs);
    cudaFree(d_out_loc);
    if (d_cache) cudaFree(d_cache);
  }

  void InitWorld(uint64_t seed) {
    rng_.seed(seed);
    norm_weight_.resize(kHeadDim);
    std::uniform_real_distribution<float> dist(0.8f, 1.2f);
    for (auto& v : norm_weight_) v = __float2bfloat16(dist(rng_));
  }

  std::mt19937 rng_;
  std::vector<__nv_bfloat16> norm_weight_;
  static constexpr float eps_ = 1e-6f;
};

// Independently decode the packed page and compare with unquantized CPU
// RMSNorm/RoPE. Holes, page padding, and both sides of a page boundary stay guarded.
#if defined(HAS_SM120) || defined(HAS_SM120A)
TEST_F(C1CompressTest, PackedC1AndC2Pages) {
  int device = 0;
  cudaDeviceProp properties;
  CHECK_NVIDIA_CUDA_ERROR(cudaGetDevice(&device));
  CHECK_NVIDIA_CUDA_ERROR(cudaGetDeviceProperties(&properties, device));
  if (properties.major * 10 + properties.minor != 120) GTEST_SKIP() << "Packed C1/C2 pages require SM120";
  InitWorld(138);
  constexpr int T = 65;
  for (bool normalize : {false, true}) {
    for (int page_bits : {7, 8}) {
      SCOPED_TRACE(::testing::Message() << "normalize=" << normalize << " page_bits=" << page_bits);
      const int page_size = 1 << page_bits;
      const int64_t page_stride = page_size * 584 + 128;  // also exercise a padded page stride
      std::vector<__nv_bfloat16> input(T * kHeadDim), freqs((2 * T + 2) * kRopeDim);
      std::vector<int32_t> positions(T), slots(T);
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      for (size_t e = 0; e < input.size(); ++e) {
        input[e] = __float2bfloat16(std::ldexp(dist(rng_), static_cast<int>((e % kHeadDim) / 64) - 3));
      }
      for (int t = 0; t < T; ++t) {
        positions[t] = 2 * t + 1;
        slots[t] = t % 11 == 0 ? -1 : page_size - 4 + 2 * t;
      }
      for (size_t p = 0; p < freqs.size() / kRopeDim; ++p) {
        for (int j = 0; j < kRopeDim / 2; ++j) {
          freqs[p * kRopeDim + j] = __float2bfloat16(std::cos(0.17f * p + 0.3f * j));
          freqs[p * kRopeDim + 32 + j] = __float2bfloat16(std::sin(0.17f * p + 0.3f * j));
        }
      }
      std::vector<void*> allocations;
      auto upload = [&](const auto& values) {
        void* ptr = nullptr;
        const size_t bytes = values.size() * sizeof(values[0]);
        CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&ptr, bytes));
        allocations.push_back(ptr);
        CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(ptr, values.data(), bytes, cudaMemcpyHostToDevice));
        return ptr;
      };
      auto* d_input = upload(input);
      auto* d_norm = upload(norm_weight_);
      auto* d_freqs = upload(freqs);
      auto* d_positions = static_cast<int32_t*>(upload(positions));
      auto* d_slots = static_cast<int32_t*>(upload(slots));
      std::vector<__nv_bfloat16> latent(input.size(), __ushort_as_bfloat16(0xCDCD));
      auto* d_latent = upload(latent);
      std::vector<uint8_t> cache(3 * page_stride, 0xA5);
      auto* d_cache = upload(cache);
      flash_c1_norm_rope_store(d_input, normalize ? d_latent : nullptr, normalize ? d_norm : nullptr, eps_,
                              d_positions, d_freqs, d_cache, d_slots, page_stride, page_bits, T, stream,
                              llm_kernels::utils::KVCacheType::kFp8DsMla);
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(cache.data(), d_cache, cache.size(), cudaMemcpyDeviceToHost));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(latent.data(), d_latent, latent.size() * sizeof(latent[0]), cudaMemcpyDeviceToHost));
      for (void* ptr : allocations) CHECK_NVIDIA_CUDA_ERROR(cudaFree(ptr));

      std::vector<bool> written(cache.size(), false);
      for (int t = 0; t < T; ++t) {
        float data[kHeadDim];
        double sum = 0;
        for (int e = 0; e < kHeadDim; ++e) {
          data[e] = __bfloat162float(input[t * kHeadDim + e]);
          sum += static_cast<double>(data[e]) * data[e];
        }
        if (normalize) {
          const double factor = 1.0 / std::sqrt(sum / kHeadDim + eps_);
          for (int e = 0; e < kHeadDim; ++e) {
            data[e] = static_cast<float>(data[e] * factor * __bfloat162float(norm_weight_[e]));
            const float expected = __bfloat162float(__float2bfloat16(data[e]));
            EXPECT_NEAR(__bfloat162float(latent[t * kHeadDim + e]), expected, std::abs(expected) * 0.008f + 1e-6f);
          }
        }
        if (slots[t] < 0) continue;
        const int pos = positions[t] - (normalize ? 0 : 1);
        for (int j = 0; j < 32; ++j) {
          const float c = __bfloat162float(freqs[pos * kRopeDim + j]);
          const float s = __bfloat162float(freqs[pos * kRopeDim + 32 + j]);
          const float x = data[448 + 2 * j], y = data[449 + 2 * j];
          data[448 + 2 * j] = __bfloat162float(__float2bfloat16(x * c - y * s));
          data[449 + 2 * j] = __bfloat162float(__float2bfloat16(x * s + y * c));
        }
        const size_t page = (slots[t] / page_size) * page_stride;
        const size_t row = slots[t] % page_size;
        const size_t values = page + row * 576;
        const size_t scales = page + page_size * 576 + row * 8;
        for (int g = 0; g < 7; ++g) {
          float amax = 1e-4f;
          for (int e = 0; e < 64; ++e) amax = std::max(amax, std::abs(data[g * 64 + e]));
          const int exponent = static_cast<int>(std::ceil(std::log2(amax / 448.0f)));
          EXPECT_EQ(cache[scales + g], exponent + 127);
          const float scale = std::ldexp(1.0f, exponent);
          for (int e = 0; e < 64; ++e) {
            const float want = data[g * 64 + e];
            const float got = fp8_to_float(cache[values + g * 64 + e]) * scale;
            EXPECT_NEAR(got, want, std::abs(want) * 0.063f + scale / 512.0f);
          }
        }
        EXPECT_EQ(cache[scales + 7], 0);
        for (int e = 0; e < 64; ++e) {
          __nv_bfloat16 stored;
          std::memcpy(&stored, cache.data() + values + 448 + 2 * e, 2);
          EXPECT_NEAR(__bfloat162float(stored), data[448 + e], std::abs(data[448 + e]) * 0.008f + 1e-5f);
        }
        std::fill(written.begin() + values, written.begin() + values + 576, true);
        std::fill(written.begin() + scales, written.begin() + scales + 8, true);
      }
      for (size_t i = 0; i < cache.size(); ++i) {
        if (!written[i]) ASSERT_EQ(cache[i], 0xA5) << "unwritten byte " << i;
      }
    }
  }
}
#endif

TEST_F(C1CompressTest, NormRopeStorePage6) {
  InitWorld(21);
  RunChunk(33, /*page_bits=*/6, /*shared_loc=*/0, /*skip_one=*/false);
  RunChunk(33, 6, 128, true);
}

TEST_F(C1CompressTest, NormRopeStorePage1) {
  InitWorld(22);
  RunChunk(17, /*page_bits=*/1, /*shared_loc=*/0, /*skip_one=*/true);
  RunChunk(1, 1, 5, false);
}

// ─────────────────────────────────────────────────────────────────────────────
// C2 store tail: flash_c1_norm_rope_store with norm_weight = nullptr
// (no norm, rope at pos - 1)
// ─────────────────────────────────────────────────────────────────────────────

TEST_F(C1CompressTest, RopeStoreC2Tail) {
  InitWorld(31);
  const uint32_t T = 24;
  const uint32_t page_bits = 6;

  // Stand-in for the c2-published latent (post-norm pre-RoPE). The positions
  // are the pooled rows' odd positions; the kernel rotates at pos - 1.
  std::vector<__nv_bfloat16> input(static_cast<size_t>(T) * kHeadDim);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  for (auto& v : input) v = __float2bfloat16(dist(rng_));

  std::vector<int32_t> positions(T);
  std::vector<int32_t> out_loc_host(T);
  for (uint32_t i = 0; i < T; ++i) {
    positions[i] = 2 * static_cast<int32_t>(i) + 1;
    out_loc_host[i] = 2 * static_cast<int32_t>(i);  // gaps keep sentinel slots
  }
  out_loc_host[3] = -1;  // one row exercises the skip
  const int32_t max_slot = 2 * static_cast<int32_t>(T - 1);
  const uint32_t npages = static_cast<uint32_t>((max_slot >> page_bits) + 1);

  const int64_t max_pos = positions.back() + 1;
  std::vector<__nv_bfloat16> freqs_host(max_pos * kRopeDim);
  for (int64_t p = 0; p < max_pos; ++p) {
    for (int64_t j = 0; j < kRopeDim / 2; ++j) {
      freqs_host[p * kRopeDim + j] = __float2bfloat16(0.9f * std::cos(0.7f * j + 0.31f * p));
      freqs_host[p * kRopeDim + kRopeDim / 2 + j] = __float2bfloat16(0.9f * std::sin(0.7f * j + 0.31f * p));
    }
  }

  const int64_t page_stride = kHeadDim << page_bits;
  __nv_bfloat16 *d_input, *d_freqs;
  int32_t *d_positions, *d_out_loc;
  uint8_t* d_cache;
  CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_input, input.size() * sizeof(__nv_bfloat16)));
  CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_positions, T * sizeof(int32_t)));
  CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_freqs, freqs_host.size() * sizeof(__nv_bfloat16)));
  CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_out_loc, T * sizeof(int32_t)));
  CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_cache, static_cast<size_t>(npages) * page_stride));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemset(d_cache, 0xA5, static_cast<size_t>(npages) * page_stride));
  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(d_input, input.data(), input.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_positions, positions.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_NVIDIA_CUDA_ERROR(
      cudaMemcpy(d_freqs, freqs_host.data(), freqs_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_out_loc, out_loc_host.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

  flash_c1_norm_rope_store(d_input, /*kv_compressed_output=*/nullptr, /*norm_weight=*/nullptr, eps_, d_positions,
                           d_freqs, d_cache, d_out_loc, page_stride, page_bits, T, stream);

  std::vector<uint8_t> h_cache(static_cast<size_t>(npages) * page_stride);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
  CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_cache.data(), d_cache, h_cache.size(), cudaMemcpyDeviceToHost));

  // Replay: RoPE at positions[i] - 1 + fp8 on the kernel's own input (one
  // fp8 ulp, like the main-path check).
  for (uint32_t i = 0; i < T; ++i) {
    const int32_t loc = out_loc_host[i];
    if (loc < 0) continue;
    float data[kHeadDim];
    for (int64_t e = 0; e < kHeadDim; ++e) {
      data[e] = __bfloat162float(input[static_cast<size_t>(i) * kHeadDim + e]);
    }
    const int64_t fbase = (positions[i] - 1) * kRopeDim;
    for (int64_t j = 0; j < kRopeDim / 2; ++j) {
      const float f_cos = __bfloat162float(freqs_host[fbase + j]);
      const float f_sin = __bfloat162float(freqs_host[fbase + kRopeDim / 2 + j]);
      const float xr = data[kHeadDim - kRopeDim + 2 * j];
      const float xi = data[kHeadDim - kRopeDim + 2 * j + 1];
      const float re = static_cast<float>(static_cast<double>(xr) * f_cos - static_cast<double>(xi) * f_sin);
      const float im = static_cast<float>(static_cast<double>(xr) * f_sin + static_cast<double>(xi) * f_cos);
      data[kHeadDim - kRopeDim + 2 * j] = __bfloat162float(__float2bfloat16(re));
      data[kHeadDim - kRopeDim + 2 * j + 1] = __bfloat162float(__float2bfloat16(im));
    }
    const size_t off = static_cast<size_t>(loc >> page_bits) * page_stride +
                       static_cast<size_t>(loc & ((1 << page_bits) - 1)) * kHeadDim;
    for (int64_t e = 0; e < kHeadDim; ++e) {
      const uint8_t want = static_cast<uint8_t>(__nv_cvt_float_to_fp8(data[e], __NV_SATFINITE, __NV_E4M3));
      const float got = fp8_to_float(h_cache[off + e]);
      const float wantv = fp8_to_float(want);
      ASSERT_LE(std::fabs(got - wantv), 0.13f * std::fmax(std::fabs(got), std::fabs(wantv)) + 4e-3f)
          << "row " << i << " elem " << e << " got " << static_cast<int>(h_cache[off + e]) << " want "
          << static_cast<int>(want);
    }
  }
  // The skipped row's slot and the odd gapped slots keep the sentinel.
  for (int32_t loc = 1; loc <= max_slot; loc += 2) {
    const size_t off = static_cast<size_t>(loc >> page_bits) * page_stride +
                       static_cast<size_t>(loc & ((1 << page_bits) - 1)) * kHeadDim;
    ASSERT_EQ(0xA5, h_cache[off]) << "sentinel broken at slot " << loc;
  }
  {
    const int32_t loc = 2 * 3;
    const size_t off = static_cast<size_t>(loc >> page_bits) * page_stride +
                       static_cast<size_t>(loc & ((1 << page_bits) - 1)) * kHeadDim;
    ASSERT_EQ(0xA5, h_cache[off]) << "sentinel broken at skipped row's slot";
  }

  cudaFree(d_input);
  cudaFree(d_positions);
  cudaFree(d_freqs);
  cudaFree(d_out_loc);
  cudaFree(d_cache);
}

// ─────────────────────────────────────────────────────────────────────────────
// Indexer store: flash_c1_indexer_norm_rope_store (head_dim 128, abs-max
// scale region like fused_store_indexer_cache)
// ─────────────────────────────────────────────────────────────────────────────

namespace {

// CPU reference for one 128-dim row: RMSNorm (double), RoPE at the token's
// own position, one abs-max fp8 group (scale = max(1e-4, abs_max) / 448).
void IndexerReference(const std::vector<__nv_bfloat16>& input, const std::vector<__nv_bfloat16>& norm_weight, float eps,
                      const std::vector<__nv_bfloat16>& freqs, int32_t pos, uint8_t* expected, float* scale_out) {
  constexpr int64_t kDim = 128;
  float data[kDim];
  double sqrsum = 0.0;
  for (int64_t e = 0; e < kDim; ++e) {
    data[e] = __bfloat162float(input[e]);
    sqrsum += static_cast<double>(data[e]) * data[e];
  }
  const double norm_factor = 1.0 / std::sqrt(sqrsum / static_cast<double>(kDim) + static_cast<double>(eps));
  for (int64_t e = 0; e < kDim; ++e) {
    const double v = static_cast<double>(data[e]) * norm_factor * __bfloat162float(norm_weight[e]);
    data[e] = static_cast<float>(v);
  }
  const int64_t fbase = static_cast<int64_t>(pos) * kRopeDim;
  for (int64_t j = 0; j < kRopeDim / 2; ++j) {
    const float f_cos = __bfloat162float(freqs[fbase + j]);
    const float f_sin = __bfloat162float(freqs[fbase + kRopeDim / 2 + j]);
    const float xr = data[kDim - kRopeDim + 2 * j];
    const float xi = data[kDim - kRopeDim + 2 * j + 1];
    const float re = static_cast<float>(static_cast<double>(xr) * f_cos - static_cast<double>(xi) * f_sin);
    const float im = static_cast<float>(static_cast<double>(xr) * f_sin + static_cast<double>(xi) * f_cos);
    data[kDim - kRopeDim + 2 * j] = __bfloat162float(__float2bfloat16(re));
    data[kDim - kRopeDim + 2 * j + 1] = __bfloat162float(__float2bfloat16(im));
  }
  float abs_max = 0.0f;
  for (int64_t e = 0; e < kDim; ++e) abs_max = std::fmax(abs_max, std::fabs(data[e]));
  const float scale = std::fmax(1e-4f, abs_max) / 448.0f;
  const float inv_scale = 1.0f / scale;
  for (int64_t e = 0; e < kDim; ++e) {
    expected[e] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(data[e] * inv_scale, __NV_SATFINITE, __NV_E4M3));
  }
  *scale_out = scale;
}

}  // namespace

class C1IndexerStoreTest : public NvidiaTestSuitBase {
 public:
  using NvidiaTestSuitBase::stream;

  void RunIndexerChunk(uint32_t T, uint32_t page_bits, uint32_t compress_ratio) {
    ASSERT_GT(T, 0u);
    constexpr int64_t kDim = 128;

    std::vector<__nv_bfloat16> input(static_cast<size_t>(T) * kDim);
    std::vector<__nv_bfloat16> norm_weight(kDim);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : input) v = __float2bfloat16(dist(rng_));
    for (auto& v : norm_weight) v = __float2bfloat16(0.8f + 0.4f * dist(rng_));

    std::vector<int32_t> positions(T);
    std::vector<int32_t> out_loc_host(T);
    for (uint32_t i = 0; i < T; ++i) {
      positions[i] = 100 + static_cast<int32_t>(i);
      out_loc_host[i] = 2 * static_cast<int32_t>(i);  // gaps keep sentinel slots
    }
    // Ratio 2: only odd positions complete a pair and store (c2_out_loc).
    if (compress_ratio == 2) {
      for (uint32_t i = 0; i < T; ++i) {
        if ((positions[i] & 1) == 0) out_loc_host[i] = -1;
      }
    }
    out_loc_host[0] = -1;  // one row exercises the skip
    const int32_t max_slot = 2 * static_cast<int32_t>(T - 1);
    const uint32_t npages = static_cast<uint32_t>((max_slot >> page_bits) + 1);

    const int64_t max_pos = positions.back() + 1;
    std::vector<__nv_bfloat16> freqs_host(max_pos * kRopeDim);
    for (int64_t p = 0; p < max_pos; ++p) {
      for (int64_t j = 0; j < kRopeDim / 2; ++j) {
        freqs_host[p * kRopeDim + j] = __float2bfloat16(0.9f * std::cos(0.7f * j + 0.31f * p));
        freqs_host[p * kRopeDim + kRopeDim / 2 + j] = __float2bfloat16(0.9f * std::sin(0.7f * j + 0.31f * p));
      }
    }

    // Per-page [value: 128B * page_size][scale: 4B * page_size].
    const int64_t page_stride = 132 << page_bits;
    __nv_bfloat16 *d_input, *d_norm_weight, *d_freqs;
    int32_t *d_positions, *d_out_loc;
    uint8_t* d_cache;
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_input, input.size() * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_norm_weight, norm_weight.size() * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_positions, T * sizeof(int32_t)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_freqs, freqs_host.size() * sizeof(__nv_bfloat16)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_out_loc, T * sizeof(int32_t)));
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&d_cache, static_cast<size_t>(npages) * page_stride));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemset(d_cache, 0xA5, static_cast<size_t>(npages) * page_stride));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_input, input.data(), input.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_norm_weight, norm_weight.data(), norm_weight.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_positions, positions.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(
        cudaMemcpy(d_freqs, freqs_host.data(), freqs_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(d_out_loc, out_loc_host.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    flash_c1_indexer_norm_rope_store(d_input, d_norm_weight, eps_, d_positions, d_freqs, d_cache, d_out_loc,
                                     page_stride, page_bits, compress_ratio, T, stream);

    std::vector<uint8_t> h_cache(static_cast<size_t>(npages) * page_stride);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(h_cache.data(), d_cache, h_cache.size(), cudaMemcpyDeviceToHost));

    for (uint32_t i = 0; i < T; ++i) {
      const int32_t loc = out_loc_host[i];
      if (loc < 0) continue;
      uint8_t expected[kDim];
      float ref_scale = 0.0f;
      // The stored row stands for the [pos + 1 - ratio, pos] group.
      IndexerReference(std::vector<__nv_bfloat16>(input.begin() + static_cast<int64_t>(i) * kDim,
                                                  input.begin() + static_cast<int64_t>(i + 1) * kDim),
                       norm_weight, eps_, freqs_host, positions[i] + 1 - static_cast<int32_t>(compress_ratio), expected,
                       &ref_scale);

      const size_t page_off = static_cast<size_t>(loc >> page_bits) * page_stride;
      const size_t row = static_cast<size_t>(loc & ((1 << page_bits) - 1));
      const uint8_t* value = h_cache.data() + page_off + row * kDim;
      const float got_scale =
          *reinterpret_cast<const float*>(h_cache.data() + page_off + (kDim << page_bits) + row * 4);
      // The kernel's fp32 norm/rope differs from the double reference by
      // ulps, so the scale is near-equal and the fp8 codes within one ulp.
      ASSERT_LE(std::fabs(got_scale - ref_scale), ref_scale * 1e-3f + 1e-9f) << "scale of row " << i;
      for (int64_t e = 0; e < kDim; ++e) {
        const float got = fp8_to_float(value[e]);
        const float want = fp8_to_float(expected[e]);
        ASSERT_LE(std::fabs(got - want), 0.13f * std::fmax(std::fabs(got), std::fabs(want)) + 4e-3f)
            << "row " << i << " elem " << e << " got " << static_cast<int>(value[e]) << " want "
            << static_cast<int>(expected[e]);
      }
    }
    // The skipped row's slot and the odd gapped slots keep the sentinel
    // (both value byte 0 and the scale slot).
    for (int32_t loc = 1; loc <= max_slot; loc += 2) {
      const size_t page_off = static_cast<size_t>(loc >> page_bits) * page_stride;
      const size_t row = static_cast<size_t>(loc & ((1 << page_bits) - 1));
      ASSERT_EQ(0xA5, h_cache[page_off + row * kDim]) << "value sentinel broken at slot " << loc;
      ASSERT_EQ(0xA5, h_cache[page_off + (kDim << page_bits) + row * 4]) << "scale sentinel broken at slot " << loc;
    }
    {
      const int32_t loc = 0;  // the skipped row's own slot
      const size_t page_off = static_cast<size_t>(loc >> page_bits) * page_stride;
      ASSERT_EQ(0xA5, h_cache[page_off]) << "sentinel broken at skipped row's slot";
    }

    cudaFree(d_input);
    cudaFree(d_norm_weight);
    cudaFree(d_positions);
    cudaFree(d_freqs);
    cudaFree(d_out_loc);
    cudaFree(d_cache);
  }

  std::mt19937 rng_;
  static constexpr float eps_ = 1e-6f;
};

TEST_F(C1IndexerStoreTest, NormRopeStorePage6) {
  rng_.seed(41);
  RunIndexerChunk(33, /*page_bits=*/6, /*compress_ratio=*/1);
}

TEST_F(C1IndexerStoreTest, NormRopeStorePage1) {
  rng_.seed(42);
  RunIndexerChunk(17, /*page_bits=*/1, /*compress_ratio=*/1);
  RunIndexerChunk(1, 1, 1);
}

// C2 pair rows: only odd positions store, roped at the pair's even base
// (positions[i] + 1 - 2).
TEST_F(C1IndexerStoreTest, NormRopeStoreC2Pair) {
  rng_.seed(43);
  RunIndexerChunk(33, /*page_bits=*/6, /*compress_ratio=*/2);
}

}  // namespace
}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
