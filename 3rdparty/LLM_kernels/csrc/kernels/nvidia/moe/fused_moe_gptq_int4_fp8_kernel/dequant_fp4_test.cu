/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <thread>
#include <vector>

#include <torch/torch.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

#include "dequant_fp4.h"

using namespace llm_kernels::nvidia;

namespace llm_kernels {
namespace nvidia {
namespace test {

class NvidiaDequantFp4TestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;
  const size_t warmup = 100;
  const size_t iters = 1000;

  static float Fp4ToFloat(uint8_t nibble) {
    static const float lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return lut[nibble & 0xF];
  }

  // exp2f(exponent) for the biased 8-bit exponents of this test. exp2f of an integer is exact, so the
  // table is bit-identical to calling exp2f in the loops below while costing one load per lookup.
  static float Pow2FromExponent(int exponent) {
    static const std::array<float, 256> lut = [] {
      std::array<float, 256> table{};
      for (int i = 0; i < 256; ++i) {
        table[i] = exp2f(static_cast<float>(i - 127));
      }
      return table;
    }();
    return lut[static_cast<uint8_t>(exponent + 127)];
  }

  // Exact e4m3fn decode, identical to torch's float8_e4m3fn -> float32 cast. A table keeps the
  // verification loops free of per-element exponent handling.
  static float Fp8ToFloat(uint8_t byte) {
    static const std::array<float, 256> lut = [] {
      std::array<float, 256> table{};
      for (int b = 0; b < 256; ++b) {
        const int exponent = (b >> 3) & 0xF;
        const int mantissa = b & 0x7;
        float magnitude;
        if (exponent == 0xF && mantissa == 0x7) {
          magnitude = std::numeric_limits<float>::quiet_NaN();
        } else if (exponent == 0) {
          magnitude = static_cast<float>(mantissa) / 512.0f;  // subnormal: m / 8 * 2^-6
        } else {
          magnitude = (1.0f + static_cast<float>(mantissa) / 8.0f) * std::exp2(static_cast<float>(exponent - 7));
        }
        table[b] = (b & 0x80) ? -magnitude : magnitude;
      }
      return table;
    }();
    return lut[byte];
  }

  // The verification below touches billions of nibbles on the host; split the range over a few
  // threads and sum the per-thread mismatch counts instead of pinning the test to one core.
  template <typename Body>
  static size_t ParallelMismatchCount(size_t n, const Body& body) {
    const size_t num_threads = std::min<size_t>(8, std::max(1u, std::thread::hardware_concurrency()));
    const size_t chunk = (n + num_threads - 1) / num_threads;
    std::vector<size_t> counts(num_threads, 0);
    std::vector<std::thread> workers;
    workers.reserve(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
      workers.emplace_back([&, t] {
        const size_t end = std::min(n, (t + 1) * chunk);
        size_t count = 0;
        for (size_t i = t * chunk; i < end; ++i) {
          count += body(i);
        }
        counts[t] = count;
      });
    }
    for (auto& worker : workers) {
      worker.join();
    }
    size_t total = 0;
    for (size_t count : counts) {
      total += count;
    }
    return total;
  }

  void RunPrecision(size_t num_experts, size_t n, size_t k) {
    const size_t total_elements = num_experts * n * k;
    const size_t num_groups_128 = total_elements / 128;

    // Generate on the GPU: the same uniform bytes over CPU randint cost ~4.7 s for 1 GB versus ~1.8 s
    // here, and the host copy is needed anyway for the reference loop.
    torch::Tensor d_weight = torch::randint(0, 256, {static_cast<int64_t>(total_elements / 2)},
                                            torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
    torch::Tensor d_scale = torch::randint(119, 123, {static_cast<int64_t>(total_elements / 32)},
                                           torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
    torch::Tensor h_weight = d_weight.cpu();
    torch::Tensor h_scale = d_scale.cpu();
    torch::Tensor d_output_fp8 = torch::empty({static_cast<int64_t>(total_elements)},
                                              torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat8_e4m3fn));
    torch::Tensor d_output_scale = torch::empty({static_cast<int64_t>(num_groups_128)},
                                                torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16));

    dequant::dequant_fp4_fp8_launcher(stream, d_output_fp8.data_ptr(), d_output_scale.data_ptr(), d_weight.data_ptr(),
                                      d_scale.data_ptr(), num_groups_128);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    auto weight_ptr = h_weight.data_ptr<uint8_t>();
    auto scale_ptr = h_scale.data_ptr<uint8_t>();

    // Copy the fp8 output back as raw bytes and decode on the host; letting torch cast to float32
    // first would move four times as much data (8.4 GB instead of 2.1 GB for the largest shape).
    torch::Tensor h_fp8 = d_output_fp8.cpu();
    const uint8_t* fp8_ptr = reinterpret_cast<const uint8_t*>(h_fp8.data_ptr());
    torch::Tensor gpu_scale = d_output_scale.to(torch::kFloat32).cpu();
    auto gpu_scale_ptr = gpu_scale.data_ptr<float>();

    size_t scale_mismatch = ParallelMismatchCount(num_groups_128, [&](size_t g) {
      const uint8_t max_exp =
          std::max({scale_ptr[g * 4 + 0], scale_ptr[g * 4 + 1], scale_ptr[g * 4 + 2], scale_ptr[g * 4 + 3]});
      const float expected_scale = Pow2FromExponent(static_cast<int>(max_exp) - 127);
      return std::abs(gpu_scale_ptr[g] - expected_scale) > 1e-6f ? size_t{1} : size_t{0};
    });

    size_t fp8_mismatch = ParallelMismatchCount(num_groups_128, [&](size_t g) {
      uint8_t e0 = scale_ptr[g * 4 + 0];
      uint8_t e1 = scale_ptr[g * 4 + 1];
      uint8_t e2 = scale_ptr[g * 4 + 2];
      uint8_t e3 = scale_ptr[g * 4 + 3];
      uint8_t max_exp = std::max({e0, e1, e2, e3});

      float rescale[4] = {Pow2FromExponent(static_cast<int>(e0) - static_cast<int>(max_exp)),
                          Pow2FromExponent(static_cast<int>(e1) - static_cast<int>(max_exp)),
                          Pow2FromExponent(static_cast<int>(e2) - static_cast<int>(max_exp)),
                          Pow2FromExponent(static_cast<int>(e3) - static_cast<int>(max_exp))};

      size_t group_mismatch = 0;
      for (size_t i = 0; i < 64; ++i) {
        uint8_t packed = weight_ptr[g * 64 + i];
        // k_pos_lo = 2 * i is even, so both nibbles always share the 32-element group i / 16.
        const float rescale_seg = rescale[i / 16];
        float exp_lo = Fp4ToFloat(packed & 0xF) * rescale_seg;
        float exp_hi = Fp4ToFloat((packed >> 4) & 0xF) * rescale_seg;

        if (std::abs(Fp8ToFloat(fp8_ptr[g * 128 + i * 2]) - exp_lo) > 1e-6f) ++group_mismatch;
        if (std::abs(Fp8ToFloat(fp8_ptr[g * 128 + i * 2 + 1]) - exp_hi) > 1e-6f) ++group_mismatch;
      }
      return group_mismatch;
    });

    EXPECT_EQ(fp8_mismatch, 0);
    EXPECT_EQ(scale_mismatch, 0);
    printf("  Precision [E=%zu, N=%zu, K=%zu]: %zu fp8 + %zu scales OK\n", num_experts, n, k, total_elements,
           num_groups_128);
  }

  void RunEndToEnd(size_t num_experts, size_t n, size_t k) {
    const size_t total_elements = num_experts * n * k;
    const size_t num_groups_128 = total_elements / 128;

    torch::Tensor d_weight = torch::randint(0, 256, {static_cast<int64_t>(total_elements / 2)},
                                            torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
    torch::Tensor d_scale = torch::randint(118, 124, {static_cast<int64_t>(total_elements / 32)},
                                           torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
    torch::Tensor h_weight = d_weight.cpu();
    torch::Tensor h_scale = d_scale.cpu();
    torch::Tensor d_output_fp8 = torch::empty({static_cast<int64_t>(total_elements)},
                                              torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat8_e4m3fn));
    torch::Tensor d_output_merged = torch::empty({static_cast<int64_t>(num_groups_128)},
                                                 torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16));

    dequant::dequant_fp4_fp8_launcher(stream, d_output_fp8.data_ptr(), d_output_merged.data_ptr(), d_weight.data_ptr(),
                                      d_scale.data_ptr(), num_groups_128);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    auto weight_ptr = h_weight.data_ptr<uint8_t>();
    auto scale_ptr = h_scale.data_ptr<uint8_t>();

    torch::Tensor h_fp8 = d_output_fp8.cpu();
    const uint8_t* fp8_ptr = reinterpret_cast<const uint8_t*>(h_fp8.data_ptr());
    torch::Tensor gpu_merged = d_output_merged.to(torch::kFloat32).cpu();
    auto merged_ptr = gpu_merged.data_ptr<float>();

    size_t mismatch = ParallelMismatchCount(total_elements / 2, [&](size_t i) {
      uint8_t packed = weight_ptr[i];
      size_t elem_lo = i * 2, elem_hi = i * 2 + 1;

      // elem_lo = 2 * i is even, so elem_lo and elem_hi always share the scale group i / 16.
      float scale = Pow2FromExponent(static_cast<int>(scale_ptr[i / 16]) - 127);

      float true_lo = Fp4ToFloat(packed & 0xF) * scale;
      float true_hi = Fp4ToFloat((packed >> 4) & 0xF) * scale;

      float recon_lo = Fp8ToFloat(fp8_ptr[elem_lo]) * merged_ptr[elem_lo / 128];
      float recon_hi = Fp8ToFloat(fp8_ptr[elem_hi]) * merged_ptr[elem_hi / 128];

      size_t element_mismatch = 0;
      if (std::abs(recon_lo - true_lo) > 1e-6f) ++element_mismatch;
      if (std::abs(recon_hi - true_hi) > 1e-6f) ++element_mismatch;
      return element_mismatch;
    });

    EXPECT_EQ(mismatch, 0);
    printf("  End-to-end [E=%zu, N=%zu, K=%zu]: mismatches=%zu/%zu\n", num_experts, n, k, mismatch, total_elements);
  }

  void RunPerformance(size_t num_experts, size_t n, size_t k) {
    const size_t total_elements = num_experts * n * k;
    const size_t num_groups_128 = total_elements / 128;

    BufferMeta input_weight = CreateBuffer<uint8_t>(MemoryType::MEMORY_GPU, {num_experts, n, k / 2}, true);
    BufferMeta input_scale = CreateBuffer<uint8_t>(MemoryType::MEMORY_GPU, {num_experts, n, k / 32}, true);
    BufferMeta output_fp8 = CreateBuffer<char>(MemoryType::MEMORY_GPU, {num_experts, n, k}, false);
    BufferMeta output_scale = CreateBuffer<uint16_t>(MemoryType::MEMORY_GPU, {num_experts, n, k / 128}, false);

    auto cuda_run = [&]() {
      dequant::dequant_fp4_fp8_launcher(stream, output_fp8.data_ptr, output_scale.data_ptr, input_weight.data_ptr,
                                        input_scale.data_ptr, num_groups_128);
    };
    float time = MeasureCudaExecutionTime(cuda_run, stream, warmup, iters);

    size_t total_bytes = total_elements / 2 + total_elements / 32 + total_elements + num_groups_128 * 2;
    double bandwidth_gb_s = static_cast<double>(total_bytes) / (time * 1e-3) / (1024.0 * 1024.0 * 1024.0);

    printf("  Performance [E=%zu, N=%zu, K=%zu]: %.4f ms, %.2f GB/s\n", num_experts, n, k, time, bandwidth_gb_s);
  }
};

TEST_F(NvidiaDequantFp4TestSuit, Fp4DequantPrecision) {
#if defined(ENABLE_FUSED_MOE_GPTQ_INT4_FP8)
  RunPrecision(48, 6144, 7168);
  RunPrecision(48, 7168, 3072);
#else
  std::cerr << "SM version is lower than 90. skipping dequant_fp4 kernel." << std::endl;
#endif
}

TEST_F(NvidiaDequantFp4TestSuit, Fp4DequantEndToEnd) {
#if defined(ENABLE_FUSED_MOE_GPTQ_INT4_FP8)
  RunEndToEnd(48, 6144, 7168);
  RunEndToEnd(48, 7168, 3072);
#else
  std::cerr << "SM version is lower than 90. skipping dequant_fp4 kernel." << std::endl;
#endif
}

TEST_F(NvidiaDequantFp4TestSuit, Fp4DequantPerformance) {
#if defined(ENABLE_FUSED_MOE_GPTQ_INT4_FP8)
  RunPerformance(48, 6144, 7168);
  RunPerformance(48, 7168, 3072);
#else
  std::cerr << "SM version is lower than 90. skipping dequant_fp4 kernel." << std::endl;
#endif
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
