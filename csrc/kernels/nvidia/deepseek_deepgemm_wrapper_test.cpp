/*
 * Copyright 2025 Tencent Inc.  All rights reserved.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>
#include <cuda.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "device/nvidia/deepseek_deepgemm_bridge.h"
#include "kernels/nvidia/deepseek_deepgemm_wrapper.h"

namespace ksana_llm {
namespace nvidia {
namespace test {

#if ENABLE_DEEPSEEK_DEEPGEMM

// Helper function to cast tensor to FP8 with per-row scaling
std::pair<torch::Tensor, torch::Tensor> CastToFp8PerRow(const torch::Tensor& x) {
  auto x_f = x.to(torch::kFloat32);
  auto x_amax = x_f.abs().amax(-1, true).clamp_min(1e-4);
  auto sf = x_amax / 448.0f;
  auto x_scaled = (x_f / sf).to(torch::kFloat8_e4m3fn);
  return {x_scaled, sf.squeeze(-1)};
}

// Helper function to create fused KV cache (FP8 data + scale) matching DeepGEMM format
// Input: kv [num_blocks, block_size, 1, head_dim] in bfloat16
// Output: [num_blocks, block_size, 1, head_dim + sizeof(float)] in uint8
torch::Tensor CreateFusedKvCache(const torch::Tensor& kv) {
  auto kv_f = kv.to(torch::kCPU).to(torch::kFloat32);
  const int num_blocks = kv.size(0);
  const int block_size = kv.size(1);
  const int num_heads = kv.size(2);  // Should be 1
  const int head_dim = kv.size(3);

  // Compute per-row scale (amax along head_dim)
  auto x_amax = kv_f.abs().amax(3, true).clamp_min(1e-4);  // [num_blocks, block_size, 1, 1]
  auto sf = x_amax / 448.0f;

  // Quantize to FP8
  auto x_scaled = (kv_f / sf).to(torch::kFloat8_e4m3fn);  // [num_blocks, block_size, 1, head_dim]

  // Create output tensor
  auto fused_cache = torch::empty({num_blocks, block_size * (head_dim + 4)}, torch::kUInt8);

  // Copy FP8 data
  auto fp8_data = x_scaled.view({num_blocks, block_size * head_dim}).view(torch::kUInt8);
  fused_cache.narrow(1, 0, block_size * head_dim).copy_(fp8_data);

  // Copy scales
  auto scale_data = sf.view({num_blocks, block_size}).view(torch::kUInt8);
  fused_cache.narrow(1, block_size * head_dim, block_size * 4).copy_(scale_data);

  return fused_cache.view({num_blocks, block_size, num_heads, head_dim + 4});
}

// Match the alignment logic in Fp8MqaLogits kernel:
//   aligned_seq_len = RoundUp(seq_len, block_q)   where block_q = kBlockQH / num_heads
//   stride_logits   = RoundUp(max_seqlen_k, kBlockKV)
constexpr int kBlockQH = 128;
constexpr int kBlockKV = 256;

inline int GetFp8MqaLogitsAlignedSeqLen(int seq_len, int num_heads) {
  int block_q = kBlockQH / num_heads;
  return ((seq_len + block_q - 1) / block_q) * block_q;
}

inline int GetFp8MqaLogitsStrideLogits(int max_seqlen_k) {
  return ((max_seqlen_k + kBlockKV - 1) / kBlockKV) * kBlockKV;
}

class DeepSeekDeepGEMMWrapperTest : public ::testing::Test {
 protected:
  DeepSeekDeepGEMMWrapperTest() : device_(torch::kCPU) {}

  ~DeepSeekDeepGEMMWrapperTest() {}

  void SetUp() override {
    if (!torch::cuda::is_available()) {
      GTEST_SKIP() << "CUDA device unavailable for DeepSeekDeepGEMMWrapper tests.";
    }
    device_ = torch::Device(torch::kCUDA, 0);
    torch::manual_seed(42);
  }

  torch::Device device_;
};

// V4.1 dense projections and the TP8 shared expert (K=2304/8=288).
// Scales vary in both axes, so treating 32x32 weights as 128x128 cannot pass.
TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8Block32V41Shapes) {
  const int devices = std::min<int>(2, torch::cuda::device_count());
  for (int device = 0; device < devices; ++device) {
    c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getStreamFromPool(false, device);
    c10::cuda::CUDAStreamGuard stream_guard(stream);
    const auto options = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kFloat32);
    for (const auto& shape : std::vector<std::pair<int, int>>{{5120, 288}, {4096, 1280}, {5120, 2304}, {1792, 5120}}) {
      const auto [n, k] = shape;
      for (int m : {4, 16, 64, 68}) {
        SCOPED_TRACE(::testing::Message() << "device=" << device << " M/N/K=" << m << "/" << n << "/" << k);
        auto a = torch::randn({m, k}, options).to(torch::kFloat8_e4m3fn);
        auto b = torch::randn({n, k}, options).to(torch::kFloat8_e4m3fn);
        auto sa = torch::exp2(torch::randint(-4, 2, {m, k / 32}, options)).t().contiguous().t();
        auto sb = torch::exp2(torch::randint(-4, 2, {(n + 31) / 32, k / 32}, options));
        auto out = torch::empty({m, n}, options.dtype(torch::kBFloat16));
        DeepSeekDeepGEMMWrapper::GetInstance()->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(),
                                                            out.data_ptr(), m, n, k, stream.stream(), 32);
        auto ref_a = a.to(torch::kFloat32) * sa.repeat_interleave(32, 1);
        auto ref_b = b.to(torch::kFloat32) * sb.repeat_interleave(32, 0).narrow(0, 0, n).repeat_interleave(32, 1);
        auto reference = torch::matmul(ref_a, ref_b.t());
        auto diff = (out.to(torch::kFloat32) - reference).abs();
        EXPECT_TRUE(torch::isfinite(out).all().item<bool>());
        EXPECT_LT(diff.norm().item<float>() / reference.norm().item<float>(), 0.008f);
        EXPECT_LT(diff.max().item<float>() / reference.abs().max().item<float>(), 0.015f);
        stream.synchronize();
      }
    }
  }
}

// A decode-TP wo_b is a zero-copy column shard of a wider checkpoint tensor: the GEMM keeps reading
// `k` columns per row while the rows themselves are `ld_b` elements apart. The shard must produce the
// same result as a materialized contiguous copy, for the weight and for its 2-D scales.
TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8Block32StridedWeightMatchesContiguousSlice) {
  if (llm_kernels::utils::GetSMVersion() != 90) GTEST_SKIP() << "The strided weight path is the SM90 bridge";
  c10::cuda::CUDAGuard device_guard(0);
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  const auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  // V4.1 wo_b: [n, 8192] split over cp4 into [5120, 2048] shards, scales [160, 256] into [160, 64].
  const int n = 5120, k = 2048, ld_b = 8192, block = 32;
  const int k_groups = k / block, ld_sfb = ld_b / block, n_groups = n / block;
  auto b_full = torch::randn({n, ld_b}, options).to(torch::kFloat8_e4m3fn);
  auto sb_full = torch::exp2(torch::randint(-4, 2, {n_groups, ld_sfb}, options));
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  for (int m : {4, 64, 68}) {
    // a_s must be column-major [k / block, m], i.e. stride (1, m) on the [m, k / block] tensor.
    auto a = torch::randn({m, k}, options).to(torch::kFloat8_e4m3fn);
    auto sa = torch::exp2(torch::randint(-4, 2, {m, k_groups}, options)).t().contiguous().t();
    for (int rank = 0; rank < 4; ++rank) {
      SCOPED_TRACE(::testing::Message() << "M=" << m << " rank=" << rank);
      auto b = b_full.narrow(1, rank * k, k).contiguous();
      auto sb = sb_full.narrow(1, rank * k_groups, k_groups).contiguous();
      auto expected = torch::empty({m, n}, options.dtype(torch::kBFloat16));
      auto actual = torch::empty({m, n}, options.dtype(torch::kBFloat16));
      wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), expected.data_ptr(), m, n, k,
                            stream.stream(), block);
      wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(),
                            static_cast<uint8_t*>(b_full.data_ptr()) + static_cast<size_t>(rank) * k,
                            sb_full.data_ptr<float>() + static_cast<size_t>(rank) * k_groups, actual.data_ptr(),
                            m, n, k,
                            stream.stream(), block, nullptr, ld_b, ld_sfb);
      stream.synchronize();
      ASSERT_TRUE(torch::isfinite(actual).all().item<bool>());
      // Same bytes, same pitch-independent kernel: the shard must reproduce the copy exactly.
      EXPECT_TRUE(torch::equal(actual, expected));

      auto ref_b = b.to(torch::kFloat32) *
                   sb.repeat_interleave(block, 0).narrow(0, 0, n).repeat_interleave(block, 1);
      auto reference = torch::matmul(a.to(torch::kFloat32) * sa.repeat_interleave(block, 1), ref_b.t());
      auto diff = (actual.to(torch::kFloat32) - reference).abs();
      EXPECT_LT(diff.norm().item<float>() / reference.norm().item<float>(), 0.008f);
      EXPECT_LT(diff.max().item<float>() / reference.abs().max().item<float>(), 0.015f);
    }
  }
}

// A pitched D view lets the grouped Bmm write one group column of [T, G, N] in place: only the
// `m` real rows may be stored, and the activation scales may keep the align(m, 4) pitch.
TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8Block32PitchedOutputStoresOnlyRealRows) {
  if (llm_kernels::utils::GetSMVersion() != 90) GTEST_SKIP() << "The pitched output path is the SM90 bridge";
  c10::cuda::CUDAGuard device_guard(0);
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  const auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  const int n = 256, k = 4096, block = 32;
  const int k_groups = k / block;
  const auto fp8 = torch::TensorOptions().device(device_).dtype(torch::kFloat8_e4m3fn);
  const auto bf16 = torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  auto a = torch::randn({8, k}, options).to(torch::kFloat8_e4m3fn);
  auto b = torch::randn({n, k}, options).to(torch::kFloat8_e4m3fn);
  auto sb = torch::exp2(torch::randint(-4, 2, {n / block, k_groups}, options));
  for (int m : {1, 3, 5, 7}) {
    SCOPED_TRACE(::testing::Message() << "M=" << m);
    const int aligned_m = ((m + 3) / 4) * 4;
    // Column-major scales whose pitch is exactly align(m, 4); the merged tensor keeps it.
    auto sa = torch::exp2(torch::randint(-4, 2, {aligned_m, k_groups}, options)).t().contiguous().t();
    // Tight reference: the same 8-row activation buffer, every aligned row stored.
    auto ref = torch::zeros({aligned_m, n}, bf16);
    wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), ref.data_ptr(), aligned_m, n, k,
                          stream.stream(), block);
    // Pitched: two interleaved group columns, only `m` rows each.
    auto pitched = torch::full({aligned_m + 1, 2 * n}, -1024.0, bf16);
    auto* d0 = static_cast<uint8_t*>(pitched.data_ptr());
    wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), d0, m, n, k, stream.stream(), block,
                          nullptr, 0, 0, 2 * n, aligned_m);
    wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(),
                          d0 + static_cast<size_t>(n) * sizeof(__nv_bfloat16), m, n, k, stream.stream(), block, nullptr,
                          0, 0, 2 * n, aligned_m);
    stream.synchronize();
    auto got = pitched.narrow(1, 0, n);
    // Same activation and weight, so the real rows must reproduce the tight run byte for byte.
    EXPECT_TRUE(torch::equal(got.narrow(0, 0, m), ref.narrow(0, 0, m)));
    EXPECT_TRUE(torch::equal(pitched.narrow(1, n, n).narrow(0, 0, m), ref.narrow(0, 0, m)));
    // The padded rows and the row after them must stay untouched: a store there would either
    // clobber the next group column or run past the caller's buffer.
    EXPECT_TRUE((got.narrow(0, m, aligned_m - m) == -1024.0).all().item<bool>());
    EXPECT_TRUE((pitched.narrow(0, aligned_m, 1) == -1024.0).all().item<bool>());
  }

  // A pitch the TMA descriptor cannot encode, or a scale pitch that is not align(M, 4), must be
  // rejected rather than silently reading or writing a neighbouring column.
  auto out = torch::zeros({8, 2 * n}, bf16);
  auto sa7 = torch::exp2(torch::randint(-4, 2, {8, k_groups}, options)).t().contiguous().t();
  const auto pitched_call = [&](int d_outer_stride, int a_s_pitch) {
    wrapper->Fp8BlockGemm(a.data_ptr(), sa7.data_ptr(), b.data_ptr(), sb.data_ptr(), out.data_ptr(), 7, n, k,
                          stream.stream(), block, nullptr, 0, 0, d_outer_stride, a_s_pitch);
  };
  EXPECT_THROW(pitched_call(n - 8, 8), std::runtime_error);
  EXPECT_THROW(pitched_call(n + 4, 8), std::runtime_error);
  EXPECT_THROW(pitched_call(2 * n, 16), std::runtime_error);
  EXPECT_THROW(pitched_call(2 * n, 0), std::runtime_error);
}

// A pitch the TMA descriptor cannot express, or one that would alias outside the shard, must be
// rejected instead of silently reading neighbouring columns.
TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8Block32RejectsInvalidWeightPitch) {
  if (llm_kernels::utils::GetSMVersion() != 90) GTEST_SKIP() << "The strided weight path is the SM90 bridge";
  c10::cuda::CUDAGuard device_guard(0);
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  const auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  const int m = 4, n = 64, k = 2048, block = 32;
  const int k_groups = k / block;
  auto a = torch::zeros({m, k}, options).to(torch::kFloat8_e4m3fn);
  auto sa = torch::ones({m, k_groups}, options).t().contiguous().t();
  auto b = torch::zeros({n, k}, options).to(torch::kFloat8_e4m3fn);
  auto sb = torch::ones({n / block, k_groups}, options);
  auto out = torch::zeros({m, n}, options.dtype(torch::kBFloat16));
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  const auto call = [&](int b_outer_stride, int b_s_outer_stride) {
    wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), out.data_ptr(), m, n, k,
                          stream.stream(), block, nullptr, b_outer_stride, b_s_outer_stride);
  };
  // A pitch smaller than K would let the TMA read the previous row's tail.
  EXPECT_THROW(call(k - 32, 0), std::runtime_error);
  // A pitch that is not a 16-byte multiple cannot be encoded as a TMA global stride.
  EXPECT_THROW(call(k + 8, 0), std::runtime_error);
  // Scale pitches must still cover every K block of this GEMM.
  EXPECT_THROW(call(0, k_groups - 1), std::runtime_error);
}

// Invalid packed metadata must fail before a CUDA launch or a current-stream change.
// The masked M-grouped entry produces every group of a block32 weight in one launch, so it has
// to match a dequantized FP32 reference per group and leave the padded rows of each group zeroed
// (the grouped store writes whole BLOCK_M tiles inside the group's own row range).
TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8Block32GroupedMaskedMatchesPerGroupGemm) {
  if (llm_kernels::utils::GetSMVersion() != 90) GTEST_SKIP() << "The masked grouped path is the SM90 bridge";
  c10::cuda::CUDAGuard device_guard(0);
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  const auto f32 = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  const auto fp8 = torch::TensorOptions().device(device_).dtype(torch::kFloat8_e4m3fn);
  const auto bf16 = torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  const auto i32 = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  // The real decode-TP wo_a: G=2, N=1024, K=4096, block 32. M is the decode row count of one step.
  const int groups = 2, n = 1024, k = 4096, block = 32;
  const int k_groups = k / block, n_groups = n / block;
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  auto b = (torch::randn({groups, n, k}, f32) * 0.05f).to(torch::kFloat8_e4m3fn);
  auto sb = torch::rand({groups, n_groups, k_groups}, f32) * 0.02f + 0.01f;

  for (int m : {1, 3, 4, 5, 8, 10, 16, 32, 48, 64, 96, 128, 192}) {
    SCOPED_TRACE(::testing::Message() << "M=" << m);
    const int m_pad = (m + 127) / 128 * 128;
    // A is [G, m_pad, K] with data on the live rows only; the pre-quant zeroes the rest.
    auto a = torch::zeros({groups, m_pad, k}, fp8);
    a.narrow(1, 0, m).copy_((torch::randn({groups, m, k}, f32) * 0.5f).to(torch::kFloat8_e4m3fn));
    // MN-major activation scales: [G, K / 32, m_pad] with the live rows filled.
    auto sa = torch::zeros({groups, k_groups, m_pad}, f32);
    sa.narrow(2, 0, m).copy_(torch::rand({groups, k_groups, m}, f32) * 0.02f + 0.01f);
    auto masked_m = torch::full({groups}, m, i32);
    // Pre-fill so that a missing store (or one that ran into the next group) is visible.
    auto d = torch::full({groups, m_pad, n}, 1.0f, bf16);

    wrapper->Fp8BlockGroupedGemmMasked(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), d.data_ptr(),
                                       masked_m.data_ptr(), groups, m, m_pad, n, k, stream.stream(), block);
    stream.synchronize();
    ASSERT_TRUE(torch::isfinite(d).all().item<bool>());

    for (int g = 0; g < groups; ++g) {
      auto a_g = a[g].narrow(0, 0, m).to(torch::kFloat32) *
                 sa[g].narrow(1, 0, m).t().repeat_interleave(block, 1);
      auto b_g = b[g].to(torch::kFloat32) *
                 sb[g].repeat_interleave(block, 0).narrow(0, 0, n).repeat_interleave(block, 1);
      auto reference = torch::matmul(a_g, b_g.t());
      auto actual = d[g].narrow(0, 0, m).to(torch::kFloat32);
      auto diff = (actual - reference).abs();
      EXPECT_LT(diff.norm().item<float>() / reference.norm().item<float>(), 0.008f) << "group " << g;
      EXPECT_LT(diff.max().item<float>() / reference.abs().max().item<float>(), 0.015f) << "group " << g;
      // The masked kernel stores whole M tiles of this group only: every row past the last tile
      // must still hold the pre-fill (nothing may spill into the next group's row range), and the
      // tile padding itself may only be the zero-fill the pre-quant leaves there.
      const int tile_end = (m + 127) / 128 * 128;
      if (m_pad > tile_end) {
        EXPECT_TRUE((d[g].narrow(0, tile_end, m_pad - tile_end) == 1.0f).all().item<bool>())
            << "group " << g << " wrote past its own M tiles";
      }
      if (tile_end > m) {
        const auto tail = d[g].narrow(0, m, tile_end - m);
        EXPECT_TRUE(((tail == 0.0f) | (tail == 1.0f)).all().item<bool>())
            << "group " << g << " padded rows hold something other than the zero-fill";
      }
    }
  }
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120PrepackedScalesRejectInvalidMetadata) {
  if (llm_kernels::utils::GetSMVersion() != 120) GTEST_SKIP() << "SM120 prepacked scales only";
  c10::cuda::CUDAGuard device_guard(0);
  const auto producer = c10::cuda::getStreamFromPool(false, 0);
  const auto consumer = c10::cuda::getStreamFromPool(false, 0);
  c10::cuda::CUDAStreamGuard producer_guard(producer);
  constexpr int m = 8, n = 64, k = 288;
  const auto options = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kInt);
  const auto fp8 = options.dtype(torch::kFloat8_e4m3fn);
  auto a = torch::empty({m, k}, fp8);
  auto sa = torch::empty_strided({m, k / 32}, {1, m}, options.dtype(torch::kFloat32));
  auto b = torch::empty({n, k}, fp8);
  auto out = torch::empty({m, n}, options.dtype(torch::kBFloat16));
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  const auto reject = [&](const torch::Tensor& invalid) {
    EXPECT_ANY_THROW(wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), nullptr, out.data_ptr(), m, n, k,
                                           consumer.stream(), 32, &invalid));
    EXPECT_EQ(at::cuda::getCurrentCUDAStream(), producer);
  };
  {
    SCOPED_TRACE("undefined tensor");
    reject(torch::Tensor());
  }
  {
    SCOPED_TRACE("CPU tensor");
    reject(torch::empty_strided({n, (k + 127) / 128}, {1, n}, options.device(torch::kCPU)));
  }
  {
    SCOPED_TRACE("FP32 tensor");
    reject(torch::empty_strided({n, (k + 127) / 128}, {1, n}, options.dtype(torch::kFloat32)));
  }
  {
    SCOPED_TRACE("wrong N");
    reject(torch::empty_strided({n - 8, (k + 127) / 128}, {1, n - 8}, options));
  }
  {
    SCOPED_TRACE("wrong packed K");
    reject(torch::empty_strided({n, (k + 127) / 128 + 1}, {1, n}, options));
  }
  {
    SCOPED_TRACE("wrong TMA strides");
    reject(torch::empty({n, (k + 127) / 128}, options));
  }
  if (torch::cuda::device_count() > 1) {
    SCOPED_TRACE("another CUDA device");
    reject(torch::empty_strided({n, (k + 127) / 128}, {1, n}, options.device(torch::kCUDA, 1)));
  }
  {
    SCOPED_TRACE("valid packed metadata, invalid M after the stream guard");
    auto packed = torch::empty_strided({n, (k + 127) / 128}, {1, n}, options);
    EXPECT_ANY_THROW(wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), nullptr, out.data_ptr(), 2, n, k,
                                           consumer.stream(), 32, &packed));
    EXPECT_EQ(at::cuda::getCurrentCUDAStream(), producer);
  }
  producer.synchronize();
  consumer.synchronize();
}

// Static scale preparation must preserve output bits and resolve JIT functions
// for each current CUDA context, including a non-default consumer stream.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120PrepackedBlock32ScalesMatchRaw) {
  if (llm_kernels::utils::GetSMVersion() != 120) GTEST_SKIP() << "SM120 prepacked scales only";
  const int devices = std::min<int>(2, torch::cuda::device_count());
  for (int device = 0; device < devices; ++device) {
    c10::cuda::CUDAGuard device_guard(device);
    const auto producer = c10::cuda::getStreamFromPool(false, device);
    const auto consumer = c10::cuda::getStreamFromPool(false, device);
    const auto options = torch::TensorOptions().device(torch::kCUDA, device).dtype(torch::kFloat32);
    auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
    for (const auto& shape : std::vector<std::pair<int, int>>{{5120, 288}, {4096, 1280}, {5120, 2304}, {1792, 5120}}) {
      const auto [n, k] = shape;
      c10::cuda::CUDAStreamGuard producer_guard(producer);
      auto b = torch::randn({n, k}, options).to(torch::kFloat8_e4m3fn);
      auto sb = torch::exp2(torch::randint(-4, 2, {(n + 31) / 32, k / 32}, options));
      auto packed = wrapper->PrepareSm120Fp8BlockWeightScales(sb.data_ptr(), n, k, 32, producer.stream());
      ASSERT_TRUE(packed.defined());
      ASSERT_EQ(packed.scalar_type(), torch::kInt);
      c10::cuda::CUDAStreamGuard consumer_guard(consumer);
      for (int m : {4, 8, 12, 16, 32, 64, 68, 128}) {
        SCOPED_TRACE(::testing::Message() << "device=" << device << " M/N/K=" << m << "/" << n << "/" << k);
        auto a = torch::randn({m, k}, options).to(torch::kFloat8_e4m3fn);
        auto sa = torch::exp2(torch::randint(-4, 2, {m, k / 32}, options)).t().contiguous().t();
        auto raw = torch::empty({m, n}, options.dtype(torch::kBFloat16));
        auto out = torch::empty_like(raw);
        for (int iteration = 0; iteration < 2; ++iteration) {
          if (iteration) a.copy_(torch::randn({m, k}, options).to(torch::kFloat8_e4m3fn));
          wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), raw.data_ptr(), m, n, k,
                                consumer.stream(), 32);
          wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), nullptr, out.data_ptr(), m, n, k,
                                consumer.stream(), 32, &packed);
          auto ref_a = a.to(torch::kFloat32) * sa.repeat_interleave(32, 1);
          auto ref_b = b.to(torch::kFloat32) * sb.repeat_interleave(32, 0).narrow(0, 0, n).repeat_interleave(32, 1);
          auto reference = torch::matmul(ref_a, ref_b.t());
          EXPECT_TRUE(torch::equal(out, raw));
          EXPECT_LT(((out.to(torch::kFloat32) - reference).norm() / reference.norm()).item<float>(), 0.008f);
          consumer.synchronize();
        }
      }
    }
  }
}

// Audit the vendor's two normal-GEMM temporaries through the actual bridge.
// Block32 prepacking B isolates the A-scale pack and optional FP32 split-K
// partial. Block128 keeps the layer's raw B-scale path and also accounts for
// its index vector, broadcast and pack. Requested-byte counters retain allocations freed before return;
// device-allocation counters distinguish pool reuse from another cudaMalloc.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120BlockGemmTemporaryAllocationContract) {
  if (llm_kernels::utils::GetSMVersion() != 120) GTEST_SKIP() << "SM120 temporary-allocation contract only";
  ASSERT_EQ(c10::cuda::CUDACachingAllocator::name(), "native");
  constexpr auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  c10::cuda::CUDAGuard device_guard(0);
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  const auto options = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kFloat32);
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  for (const auto& shape : std::vector<std::tuple<int, int, int>>{
           {32, 5120, 288}, {32, 1792, 5120}, {32, 4096, 1280},
           {128, 1024, 4096}, {128, 4096, 1024}, {128, 512, 4096}}) {
    const auto [block_size, n, k] = shape;
    auto b = torch::randn({n, k}, options).to(torch::kFloat8_e4m3fn);
    auto sb = torch::exp2(torch::randint(-4, 2, {(n + block_size - 1) / block_size, k / block_size}, options));
    auto packed_b = block_size == 32
                        ? wrapper->PrepareSm120Fp8BlockWeightScales(sb.data_ptr(), n, k, block_size, stream.stream())
                        : torch::Tensor();
    for (int m : {4, 16, 64, 68, 128, 12288}) {
      SCOPED_TRACE(::testing::Message() << "block=" << block_size << " M/N/K=" << m << "/" << n << "/" << k);
      auto a = torch::randn({m, k}, options).to(torch::kFloat8_e4m3fn);
      auto sa = torch::exp2(torch::randint(-4, 2, {m, k / block_size}, options)).t().contiguous().t();
      auto out = torch::empty({m, n}, options.dtype(torch::kBFloat16));
      stream.synchronize();
      const auto invoke = [&] {
        wrapper->Fp8BlockGemm(a.data_ptr(), sa.data_ptr(), b.data_ptr(), sb.data_ptr(), out.data_ptr(), m, n, k,
                             stream.stream(), block_size, packed_b.defined() ? &packed_b : nullptr);
      };
      const int packed_k = (k / block_size + 3) / 4;
      const int64_t a_pack_bytes = static_cast<int64_t>(m) * packed_k * sizeof(int32_t);
      // The raw block128 SFB transform creates arange(N) INT64, a broadcasted
      // [N, K / 128] FP32 tensor and its packed INT32 result. The index vector
      // is freed before packing, so cumulative requested bytes catch all three.
      const int64_t b_transform_bytes = block_size == 128
                                            ? static_cast<int64_t>(n) * (sizeof(int64_t) +
                                                (k / block_size) * sizeof(float) + packed_k * sizeof(int32_t))
                                            : 0;
      const int64_t transform_allocations = block_size == 128 ? 4 : 1;
      const int64_t partial_slice_bytes = static_cast<int64_t>(m) * n * sizeof(float);
      const std::string key = "b" + std::to_string(block_size) + "_m" + std::to_string(m) + "_n" +
                              std::to_string(n) + "_k" + std::to_string(k);
      c10::cuda::CUDACachingAllocator::resetPeakStats(0);
      const auto cold_before = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
      invoke();
      stream.synchronize();
      const auto cold_after = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
      RecordProperty(key + "_cold_device_allocations", cold_after.num_device_alloc - cold_before.num_device_alloc);
      RecordProperty(key + "_peak_allocated_extra_bytes",
                     cold_after.allocated_bytes[aggregate].peak - cold_before.allocated_bytes[aggregate].current);
      const auto before = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
      cudaEvent_t start, end;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&end), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(start, stream.stream()), cudaSuccess);
      constexpr int repetitions = 3;
      for (int iteration = 0; iteration < repetitions; ++iteration) invoke();
      ASSERT_EQ(cudaEventRecord(end, stream.stream()), cudaSuccess);
      stream.synchronize();
      float elapsed_ms = 0.0f;
      ASSERT_EQ(cudaEventElapsedTime(&elapsed_ms, start, end), cudaSuccess);
      ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
      ASSERT_EQ(cudaEventDestroy(end), cudaSuccess);
      const auto after = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
      const int64_t allocation_count = (after.allocation[aggregate].allocated - before.allocation[aggregate].allocated);
      const int64_t requested_bytes =
          after.requested_bytes[aggregate].allocated - before.requested_bytes[aggregate].allocated;
      ASSERT_EQ(allocation_count % repetitions, 0);
      ASSERT_EQ(requested_bytes % repetitions, 0);
      const int64_t per_call_allocations = allocation_count / repetitions;
      const int64_t partial_bytes = requested_bytes / repetitions - a_pack_bytes - b_transform_bytes;
      ASSERT_TRUE(per_call_allocations == transform_allocations || per_call_allocations == transform_allocations + 1);
      ASSERT_GE(partial_bytes, 0);
      EXPECT_LE(partial_bytes, 32 * 1024 * 1024);
      ASSERT_EQ(partial_bytes % partial_slice_bytes, 0);
      const int64_t split_k = partial_bytes == 0 ? 1 : partial_bytes / partial_slice_bytes;
      EXPECT_EQ(per_call_allocations, split_k == 1 ? transform_allocations : transform_allocations + 1);
      EXPECT_EQ(after.allocated_bytes[aggregate].current, before.allocated_bytes[aggregate].current);
      EXPECT_EQ(after.num_device_alloc, before.num_device_alloc)
          << "Warmed temporaries should reuse the native CUDA pool";
      EXPECT_EQ(after.num_device_free, before.num_device_free);
      RecordProperty(key + "_a_pack_bytes", a_pack_bytes);
      RecordProperty(key + "_b_transform_bytes", b_transform_bytes);
      RecordProperty(key + "_partial_bytes", partial_bytes);
      RecordProperty(key + "_split_k", split_k);
      RecordProperty(key + "_warm_device_allocations", after.num_device_alloc - before.num_device_alloc);
      RecordProperty(key + "_latency_us", std::to_string(elapsed_ms * 1000.0f / repetitions));

      // Compare the quantized inputs and exact power-of-two scales with FP32
      // math, including the large-M route used at max_step_token_num.
      auto ref_a = a.to(torch::kFloat32) * sa.repeat_interleave(block_size, 1);
      auto ref_b = b.to(torch::kFloat32) *
                   sb.repeat_interleave(block_size, 0).narrow(0, 0, n).repeat_interleave(block_size, 1);
      auto reference = torch::matmul(ref_a, ref_b.t());
      const float relative_l2 = ((out.to(torch::kFloat32) - reference).norm() / reference.norm()).item<float>();
      EXPECT_TRUE(torch::isfinite(out).all().item<bool>());
      EXPECT_LT(relative_l2, 0.008f);
      RecordProperty(key + "_relative_l2", std::to_string(relative_l2));
      stream.synchronize();
    }
  }
}

// ============================================================================
// Computation Tests - Verify kernels can execute without errors
// Using parameters that match DeepGEMM constraints:
// - num_heads must be multiple of 8
// - head_dim = 128
// - seq_len must be large enough (2048, 4096)
// - block_kv = 64 for paged attention
// ============================================================================

TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8MqaLogitsCanCompute) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  // Use parameters matching DeepGEMM test: num_heads=64, head_dim=128, seq_len=1024
  constexpr int seq_len = 1024;
  constexpr int seq_len_kv = 1024;
  constexpr int num_heads = 64;
  constexpr int head_dim = 128;

  // Generate random input data
  auto q_bf16 = torch::randn({seq_len, num_heads, head_dim}, torch::kBFloat16).to(device_);
  auto kv_bf16 = torch::randn({seq_len_kv, head_dim}, torch::kBFloat16).to(device_);
  auto weights = torch::randn({seq_len, num_heads}, torch::kFloat32).to(device_);

  // Create sequence length boundaries (disable CP mode like DeepGEMM test)
  auto cu_seq_len_k_start = torch::zeros({seq_len}, torch::kInt32).to(device_);
  auto cu_seq_len_k_end = torch::arange(seq_len, dtype(torch::kInt32)).to(device_) + (seq_len_kv - seq_len);

  // Convert to FP8
  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);
  auto [kv_fp8, kv_scales] = CastToFp8PerRow(kv_bf16);
  kv_fp8 = kv_fp8.to(device_);
  kv_scales = kv_scales.to(device_);

  // Allocate output tensor with proper alignment matching Fp8MqaLogits kernel
  const int max_seqlen_k = seq_len_kv;  // single request, max_seqlen_k = seq_len_kv
  const int stride_logits = GetFp8MqaLogitsStrideLogits(max_seqlen_k);
  const int aligned_seq_len = GetFp8MqaLogitsAlignedSeqLen(seq_len, num_heads);
  auto logits = torch::zeros({aligned_seq_len, stride_logits}, torch::kFloat32).to(device_);

  // Run the kernel - should not throw
  EXPECT_NO_THROW(wrapper->Fp8MqaLogits(q_fp8, {kv_fp8, kv_scales}, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                                        logits, max_seqlen_k, at::cuda::getCurrentCUDAStream().stream()));
  cudaDeviceSynchronize();

  // Verify output contains finite values in valid region
  auto logits_cpu = logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k).to(torch::kCPU);
  bool has_finite = false;
  for (int i = 0; i < std::min(seq_len, 100) && !has_finite; ++i) {
    int start = 0;
    int end = std::min(i + (seq_len_kv - seq_len), seq_len_kv);
    for (int j = start; j < end && !has_finite; ++j) {
      if (std::isfinite(logits_cpu[i][j].item<float>())) {
        has_finite = true;
      }
    }
  }
  EXPECT_TRUE(has_finite) << "Fp8MqaLogits should produce finite values in valid region";
}

// Numerical semantics check: kernel must compute sum_h relu(q·k) * weights (relu BEFORE the
// signed per-head weight, matching the reference indexer), NOT relu(sum_h q·k * weights).
// A sign/magnitude failure here silently corrupts the sparse-attention top-k selection.
TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8MqaLogitsMatchesReluThenWeightSemantics) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  constexpr int seq_len = 256;
  constexpr int seq_len_kv = 256;
  constexpr int num_heads = 32;
  constexpr int head_dim = 128;

  auto q_bf16 = (torch::randn({seq_len, num_heads, head_dim}) * 0.5).to(torch::kBFloat16).to(device_);
  auto kv_bf16 = (torch::randn({seq_len_kv, head_dim}) * 0.5).to(torch::kBFloat16).to(device_);
  // Signed, realistically-scaled weights (weights_proj output * 1/sqrt(hd) * 1/sqrt(heads)).
  auto weights = (torch::randn({seq_len, num_heads}) * 0.05).to(torch::kFloat32).to(device_);

  auto cu_start = torch::zeros({seq_len}, torch::kInt32).to(device_);
  auto cu_end = torch::arange(1, seq_len + 1, torch::kInt32).to(device_);  // token t sees [0, t+1)

  auto [kv_fp8, kv_scales] = CastToFp8PerRow(kv_bf16);
  kv_fp8 = kv_fp8.to(device_);
  kv_scales = kv_scales.to(device_);
  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);  // q kept in fp8 range by the *0.5 scaling

  const int max_seqlen_k = seq_len_kv;
  const int stride_logits = GetFp8MqaLogitsStrideLogits(max_seqlen_k);
  const int aligned_seq_len = GetFp8MqaLogitsAlignedSeqLen(seq_len, num_heads);
  auto logits = torch::full({aligned_seq_len, stride_logits}, NAN, torch::kFloat32).to(device_);

  wrapper->Fp8MqaLogits(q_fp8, {kv_fp8, kv_scales}, weights, cu_start, cu_end, logits, max_seqlen_k,
                       at::cuda::getCurrentCUDAStream().stream());
  cudaDeviceSynchronize();

  auto out = logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k).to(torch::kCPU).to(torch::kFloat32);
  auto q_cpu = q_bf16.to(torch::kCPU).to(torch::kFloat32);
  auto kv_cpu = (kv_fp8.to(torch::kFloat32).to(torch::kCPU) * kv_scales.to(torch::kCPU).unsqueeze(-1));
  auto w_cpu = weights.to(torch::kCPU);

  for (int t : {1, 7, 63, 255}) {
    for (int g : {0, t / 2, t}) {
      if (g > t) continue;
      auto qk = torch::matmul(q_cpu.select(0, t), kv_cpu.select(0, g));  // [h]
      // reference semantics: relu per head, THEN signed weight, THEN sum
      auto expect = (torch::relu(qk) * w_cpu.select(0, t)).sum().item<float>();
      // wrong semantics (relu after weighted sum) for contrast
      auto wrong = std::max(torch::dot(qk, w_cpu.select(0, t)).item<float>(), 0.0f);
      auto got = out.select(0, t).select(0, g).item<float>();
      EXPECT_NEAR(got, expect, 2e-2 + 0.05 * std::abs(expect)) << "t=" << t << " g=" << g;
      // if the kernel implemented the wrong order, most rows would differ; assert the
      // contrast exists at least once so this test can actually catch the bug
      if (t == 255 && g == 128) {
        EXPECT_NE(wrong, expect);  // sanity: the two semantics differ on this input
      }
    }
  }
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8MqaLogitsWithContextParallelism) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  // Use parameters matching DeepGEMM test
  constexpr int seq_len = 2048;
  constexpr int seq_len_kv = 4096;
  constexpr int num_heads = 64;
  constexpr int head_dim = 128;

  auto q_bf16 = torch::randn({seq_len, num_heads, head_dim}, torch::kBFloat16).to(device_);
  auto kv_bf16 = torch::randn({seq_len_kv, head_dim}, torch::kBFloat16).to(device_);
  auto weights = torch::randn({seq_len, num_heads}, torch::kFloat32).to(device_);

  // Generate CP test data similar to DeepGEMM test
  // seq_len_kv % seq_len == 0 and seq_len % 2 == 0
  const int chunk_size = seq_len / 2;
  const int cp_size = seq_len_kv / seq_len;
  const int cp_id = cp_size / 3;

  auto cu_seq_len_k_start = torch::zeros({seq_len}, torch::kInt32);
  auto cu_seq_len_k_end = torch::zeros({seq_len}, torch::kInt32);
  for (int i = 0; i < chunk_size; ++i) {
    cu_seq_len_k_end[i] = cp_id * chunk_size + i;
    cu_seq_len_k_end[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size + i;
  }
  cu_seq_len_k_start = cu_seq_len_k_start.to(device_);
  cu_seq_len_k_end = cu_seq_len_k_end.to(device_);

  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);
  auto [kv_fp8, kv_scales] = CastToFp8PerRow(kv_bf16);
  kv_fp8 = kv_fp8.to(device_);
  kv_scales = kv_scales.to(device_);

  const int max_seqlen_k = seq_len_kv;  // upper bound for any token's visible KV range
  const int stride_logits = GetFp8MqaLogitsStrideLogits(max_seqlen_k);
  const int aligned_seq_len = GetFp8MqaLogitsAlignedSeqLen(seq_len, num_heads);
  auto logits = torch::zeros({aligned_seq_len, stride_logits}, torch::kFloat32).to(device_);

  EXPECT_NO_THROW(wrapper->Fp8MqaLogits(q_fp8, {kv_fp8, kv_scales}, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                                        logits, max_seqlen_k, at::cuda::getCurrentCUDAStream().stream()));
  cudaDeviceSynchronize();

  // Verify output is produced
  auto logits_cpu = logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k).to(torch::kCPU);
  EXPECT_GT(logits_cpu.numel(), 0) << "Fp8MqaLogits with CP should produce output";
}

// Cumulative allocator counters also catch an intermediate allocation that is
// freed before the entry returns, unlike checking only live or reserved bytes.
template <typename Fn>
void ExpectNoCudaAllocation(int device, Fn&& invoke) {
  ASSERT_EQ(c10::cuda::CUDACachingAllocator::name(), "native")
      << "Cumulative allocation checks require the native CUDA allocator";
  constexpr auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  const auto before = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
  invoke();
  const auto after = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
  EXPECT_EQ(after.allocation[aggregate].allocated, before.allocation[aggregate].allocated);
  EXPECT_EQ(after.allocated_bytes[aggregate].allocated, before.allocated_bytes[aggregate].allocated);
}

TEST_F(DeepSeekDeepGEMMWrapperTest, PagedMqaLogitsMetadataGeneration) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  constexpr int batch_size = 64;
  constexpr int block_kv = 64;
  const int num_sms = llm_kernels::utils::GetSMCount();

  // Create context lengths similar to DeepGEMM test
  auto context_lens = torch::randint(5734, 10649, {batch_size}, torch::kInt32).to(device_);
  auto context_lens_2d = context_lens.unsqueeze(1);  // Non-owning view of the same lengths.

  // Allocate schedule metadata
  auto schedule_meta = torch::zeros({num_sms + 1, 2}, torch::kInt32).to(device_);
  auto schedule_meta_2d = torch::zeros_like(schedule_meta);

  auto invoke = [&] {
    wrapper->PagedMqaLogitsMetadata(context_lens, schedule_meta, batch_size, block_kv,
                                    at::cuda::getCurrentCUDAStream().stream());
    wrapper->PagedMqaLogitsMetadata(context_lens_2d, schedule_meta_2d, batch_size, block_kv,
                                    at::cuda::getCurrentCUDAStream().stream());
  };
  bool check_no_allocation = false;
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_.index()), cudaSuccess);
  check_no_allocation = properties.major == 12;
#  endif
  if (check_no_allocation) {
    RecordProperty("cuda_allocator", c10::cuda::CUDACachingAllocator::name());
    RecordProperty("allocation_checks", 1);
    RecordProperty("context_length_layouts", "rank1 and rank2 with next_n=1");
    EXPECT_NO_THROW(ExpectNoCudaAllocation(device_.index(), invoke));
  } else {
    EXPECT_NO_THROW(invoke());
  }
  cudaDeviceSynchronize();

  // Verify the metadata is populated
  auto schedule_meta_cpu = schedule_meta.to(torch::kCPU);
  EXPECT_TRUE(torch::equal(schedule_meta_cpu, schedule_meta_2d.to(torch::kCPU)))
      << "Rank-1 lengths must schedule the same work as rank-2 lengths with one query";
  EXPECT_GE(schedule_meta_cpu.sum().item<int>(), 0) << "Schedule metadata should be populated";
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8PagedMqaLogitsCanCompute) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  // Use parameters matching DeepGEMM test: batch_size=4, next_n=1, heads=64, head_dim=128, blocksize=64
  constexpr int batch_size = 4;
  constexpr int next_n = 1;
  constexpr int num_heads = 64;
  constexpr int head_dim = 128;
  constexpr int block_kv = 64;
  constexpr int max_model_len = 2222;
  constexpr int avg_kv = 2048;

  const int num_sms = llm_kernels::utils::GetSMCount();
  const int num_kv_blocks = max_model_len * 3;

  // Generate random query
  auto q_bf16 = torch::randn({batch_size, next_n, num_heads, head_dim}, torch::kBFloat16).to(device_);
  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);

  // Generate random KV cache data in DeepGEMM format
  auto kv_cache_bf16 = torch::randn({num_kv_blocks, block_kv, 1, head_dim}, torch::kBFloat16).to(device_);
  auto fused_kv_cache = CreateFusedKvCache(kv_cache_bf16).to(device_);

  // Generate weights
  auto weights = torch::randn({batch_size * next_n, num_heads}, torch::kFloat32).to(device_);

  // Create context lengths (random between 0.7*avg_kv and 1.3*avg_kv)
  // NOTE: context_lens must be 2D [batch_size, next_n] for Fp8PagedMqaLogits
  auto context_lens = torch::randint(static_cast<int>(0.7 * avg_kv), static_cast<int>(1.3 * avg_kv),
                                     {batch_size, next_n}, torch::kInt32)
                          .to(device_);
  auto context_lens_cpu = context_lens.to(torch::kCPU);

  // Create block tables
  int max_context = context_lens_cpu.max().item<int>();
  int max_blocks_per_seq = (max_context + block_kv - 1) / block_kv;
  auto block_table = torch::zeros({batch_size, max_blocks_per_seq}, torch::kInt32);

  // Assign random block indices
  auto block_idx_pool = torch::randperm(num_kv_blocks, torch::kInt32);
  int counter = 0;
  for (int i = 0; i < batch_size; ++i) {
    int ctx_len = context_lens_cpu[i].item<int>();
    int num_blocks_needed = (ctx_len + block_kv - 1) / block_kv;
    for (int b = 0; b < num_blocks_needed; ++b) {
      block_table[i][b] = block_idx_pool[counter % num_kv_blocks].item<int>();
      counter++;
    }
  }
  block_table = block_table.to(device_);

  // Generate schedule metadata
  auto schedule_meta = torch::zeros({num_sms + 1, 2}, torch::kInt32).to(device_);
  wrapper->PagedMqaLogitsMetadata(context_lens, schedule_meta, batch_size, block_kv,
                                  at::cuda::getCurrentCUDAStream().stream());

  // Allocate output logits with proper alignment
  const int aligned_max_model_len = GetFp8MqaLogitsStrideLogits(max_model_len);
  auto logits = torch::zeros({batch_size * next_n, aligned_max_model_len}, torch::kFloat32).to(device_);

  // Run the kernel - should not throw
  EXPECT_NO_THROW(wrapper->Fp8PagedMqaLogits(q_fp8, fused_kv_cache, weights, context_lens, block_table, schedule_meta,
                                             logits, max_model_len, at::cuda::getCurrentCUDAStream().stream()));
  cudaDeviceSynchronize();

  // Verify output contains finite values within context length
  auto logits_cpu = logits.narrow(1, 0, max_model_len).to(torch::kCPU);
  int checked = 0;
  int finite_count = 0;
  for (int i = 0; i < std::min(batch_size * next_n, 10); ++i) {
    int ctx_len = context_lens_cpu[i / next_n].item<int>();
    for (int j = 0; j < std::min(ctx_len, 10); ++j) {
      float val = logits_cpu[i][j].item<float>();
      if (std::isfinite(val)) {
        finite_count++;
      }
      checked++;
    }
  }
  EXPECT_GT(finite_count, 0) << "Fp8PagedMqaLogits should produce some finite values";
}

// C1/C2 use physical pages of 256/128 rows while SM120 computes 64 rows per tile.
// Noncontiguous page IDs and a padded byte stride expose incorrect tile/page addressing.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120PagedV41MatchesReference) {
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_.index()), cudaSuccess);
  if (properties.major != 12) {
    GTEST_SKIP() << "SM120 physical-page adaptation";
  }
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  const auto stream = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  const int num_sms = properties.multiProcessorCount;
  constexpr int batch = 3, heads = 32, dim = 128, pages = 11;
  for (int page : {64, 128, 256}) {
    auto kv = torch::randn({pages, page, 1, dim}, torch::kFloat32);
    auto [fp8, scale] = CastToFp8PerRow(kv);
    auto dequantized = (fp8.to(torch::kFloat32) * scale.unsqueeze(-1)).squeeze(2);
    auto packed = CreateFusedKvCache(kv).view({pages, page * (dim + 4)}).to(device_);
    const int stride = page * (dim + 4) + 128;
    auto storage = torch::zeros({pages, stride}, packed.options());
    storage.narrow(1, 0, packed.size(1)).copy_(packed);
    auto cache = storage.as_strided({pages, page, 1, dim + 4}, {stride, dim + 4, dim + 4, 1});
    auto table_cpu = torch::tensor({{3, 1, 7}, {8, 2, 5}, {4, 9, 6}}, torch::kInt32);
    auto table = table_cpu.to(device_);
    for (int next_n : {1, 2, 7, 8, 9}) {
      SCOPED_TRACE(::testing::Message() << "page=" << page << " next_n=" << next_n);
      auto q = torch::randn({batch, next_n, heads, dim}, torch::kFloat32).to(torch::kFloat8_e4m3fn);
      auto weights = torch::randn({batch * next_n, heads}, torch::kFloat32);
      auto lens_cpu = torch::zeros({batch, next_n}, torch::kInt32);
      for (int b = 1; b < batch; ++b) {
        for (int i = 0; i < next_n; ++i) lens_cpu[b][i] = b * page + 3 + i;
      }
      auto lens = lens_cpu.to(device_);
      auto meta = torch::zeros({num_sms + 1, 2}, lens.options());
      wrapper->PagedMqaLogitsMetadata(lens, meta, batch, page, stream.stream());
      const int width = GetFp8MqaLogitsStrideLogits(3 * page);
      auto logits = torch::empty({batch * next_n, width}, weights.options().device(device_));
      wrapper->Fp8PagedMqaLogits(q.to(device_), cache, weights.to(device_), lens, table, meta, logits, width,
                                stream.stream());
      auto actual = logits.cpu();
      for (int b = 1; b < batch; ++b) {
        auto keys = dequantized.index_select(0, table_cpu[b].to(torch::kInt64)).reshape({3 * page, dim});
        for (int i = 0; i < next_n; ++i) {
          const int length = lens_cpu[b][i].item<int>();
          auto dot = torch::matmul(q[b][i].to(torch::kFloat32), keys.narrow(0, 0, length).t());
          auto expected = (torch::relu(dot) * weights[b * next_n + i].unsqueeze(1)).sum(0);
          auto got = actual[b * next_n + i].narrow(0, 0, length);
          EXPECT_TRUE(torch::isfinite(got).all().item<bool>());
          EXPECT_LT((got - expected).norm().item<float>() / expected.norm().item<float>(), 0.003f);
        }
      }
      stream.synchronize();
    }
  }
}

// Independent CPU matmul verifies the direct-output path. Optional timings
// follow JIT warmup and report its steady-state bridge overhead.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120DirectIndexerOutputsMatchReferenceAndBenchmark) {
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_.index()), cudaSuccess);
  if (properties.major != 12) GTEST_SKIP() << "SM120 direct-output test";
  DeepSeekDeepGEMMWrapper::GetInstance();  // initialize DeepGEMM runtime
  const auto stream = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  constexpr int heads = 32, dim = 128, batch = 3, pages = 11;
  constexpr float sentinel = -777.0f;
  const auto f32_device = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  int repeats = 0;
  if (const char* value = std::getenv("KLLM_INDEXER_BENCH_ITERS")) repeats = std::max(0, std::atoi(value));
  auto measure = [&](const char* mode, int page, int tokens, int width,
                     const std::function<void()>& invoke) {
    if (repeats == 0) return;
    for (int i = 0; i < 5; ++i) invoke();
    stream.synchronize();
    cudaEvent_t begin, end;
    ASSERT_EQ(cudaEventCreate(&begin), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&end), cudaSuccess);
    const auto host_begin = std::chrono::steady_clock::now();
    ASSERT_EQ(cudaEventRecord(begin, stream.stream()), cudaSuccess);
    for (int i = 0; i < repeats; ++i) invoke();
    ASSERT_EQ(cudaEventRecord(end, stream.stream()), cudaSuccess);
    const auto host_end = std::chrono::steady_clock::now();
    ASSERT_EQ(cudaEventSynchronize(end), cudaSuccess);
    float elapsed_ms = 0;
    ASSERT_EQ(cudaEventElapsedTime(&elapsed_ms, begin, end), cudaSuccess);
    const double host_us = std::chrono::duration<double, std::micro>(host_end - host_begin).count() / repeats;
    std::fprintf(stderr,
                 "[M2_BENCH] mode=%s page=%d tokens=%d width=%d gpu_us=%.3f host_us=%.3f\n",
                 mode, page, tokens, width, elapsed_ms * 1000 / repeats, host_us);
    ASSERT_EQ(cudaEventDestroy(begin), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(end), cudaSuccess);
  };

  // Odd MTP5/7, zero contexts, non-contiguous physical pages, padded cache and
  // output stride. C1 page256 and C2 page128 must use the existing page kernel.
  for (int page : {64, 128, 256}) {
    auto kv = torch::randn({pages, page, 1, dim}, torch::kFloat32) * 0.5;
    auto quantized = CastToFp8PerRow(kv);
    auto keys_cpu = (quantized.first.to(torch::kFloat32) * quantized.second.unsqueeze(-1)).squeeze(2);
    auto packed = CreateFusedKvCache(kv).view({pages, page * (dim + 4)}).to(device_);
    const int cache_stride = page * (dim + 4) + 128;
    auto storage = torch::zeros({pages, cache_stride}, packed.options());
    storage.narrow(1, 0, packed.size(1)).copy_(packed);
    auto cache = storage.as_strided({pages, page, 1, dim + 4}, {cache_stride, dim + 4, dim + 4, 1});
    auto scales =
        torch::from_blob(storage.data_ptr<uint8_t>() + page * dim, {pages, page}, {cache_stride / 4, 1}, f32_device);
    auto table_cpu = torch::tensor({{3, 1, 7}, {8, 2, 5}, {4, 9, 6}}, torch::kInt32);
    auto table_storage = torch::zeros({batch, 5}, table_cpu.options().device(device_));
    table_storage.narrow(1, 0, 3).copy_(table_cpu.to(device_));
    auto table = table_storage.narrow(1, 0, 3);  // table stride > logical page count
    for (int next_n : {1, 2, 5, 7, 8, 9}) {
      SCOPED_TRACE(::testing::Message() << "page=" << page << " next_n=" << next_n);
      auto q_cpu = (torch::randn({batch, next_n, heads, dim}, torch::kFloat32) * 0.5).to(torch::kFloat8_e4m3fn);
      auto q = q_cpu.to(device_);
      auto weights_cpu = torch::randn({batch * next_n, heads}, torch::kFloat32) * 0.05;
      auto weights = weights_cpu.to(device_);
      auto lens_cpu = torch::zeros({batch, next_n}, torch::kInt32);
      for (int b = 1; b < batch; ++b) {
        for (int i = 0; i < next_n; ++i) lens_cpu[b][i] = b * page - 1 + i;
      }
      auto lens = lens_cpu.to(device_);
      auto meta_direct = torch::zeros({properties.multiProcessorCount + 1, 2}, lens.options());
      const int width = GetFp8MqaLogitsStrideLogits(3 * page);
      const int output_stride = width + 256;
      auto direct = torch::full({batch * next_n + 1, output_stride}, sentinel, f32_device);
      auto direct_view = direct.narrow(0, 0, batch * next_n).narrow(1, 0, width);
      auto invoke = [&] {
        deepseek::SmxxPagedMqaLogitsMetadata(lens, meta_direct, batch, next_n, page,
                                           properties.multiProcessorCount, true);
        deepseek::SmxxFp8PagedMqaLogits(q, cache, scales, weights, lens, direct_view, table, meta_direct, batch,
                                      next_n, heads, dim, pages, page, true, width,
                                      static_cast<int>(table.stride(0)), properties.multiProcessorCount, 256);
      };
      ExpectNoCudaAllocation(device_.index(), invoke);
      stream.synchronize();
      auto direct_cpu = direct.cpu();
      for (int b = 1; b < batch; ++b) {
        auto keys = keys_cpu.index_select(0, table_cpu[b].to(torch::kInt64)).reshape({3 * page, dim});
        for (int i = 0; i < next_n; ++i) {
          const int length = lens_cpu[b][i].item<int>();
          auto dot = torch::matmul(q_cpu[b][i].to(torch::kFloat32), keys.narrow(0, 0, length).t());
          auto expected = (torch::relu(dot) * weights_cpu[b * next_n + i].unsqueeze(1)).sum(0);
          auto got = direct_cpu[b * next_n + i].narrow(0, 0, length);
          EXPECT_LT((got - expected).norm().item<float>() / expected.norm().item<float>(), 0.003f);
        }
      }
      EXPECT_TRUE((direct_cpu.select(0, batch * next_n) == sentinel).all().item<bool>());
      EXPECT_TRUE((direct_cpu.narrow(1, width, 256) == sentinel).all().item<bool>());
      measure("paged", page, next_n, width, invoke);
    }
  }

  for (int tokens : {1, 5, 65, 128}) {
    SCOPED_TRACE(::testing::Message() << "prefill tokens=" << tokens);
    constexpr int length = 1025;
    const int width = GetFp8MqaLogitsStrideLogits(length), stride = width + 256;
    const int aligned_rows = GetFp8MqaLogitsAlignedSeqLen(tokens, heads);
    auto q_cpu = (torch::randn({tokens, heads, dim}, torch::kFloat32) * 0.5).to(torch::kFloat8_e4m3fn);
    auto q = q_cpu.to(device_);
    auto kv_quant = CastToFp8PerRow(torch::randn({length, dim}, torch::kFloat32) * 0.5);
    auto keys_cpu = kv_quant.first.to(torch::kFloat32) * kv_quant.second.unsqueeze(-1);
    auto kv = kv_quant.first.to(device_), scales = kv_quant.second.to(device_);
    auto weights_cpu = torch::randn({tokens, heads}, torch::kFloat32) * 0.05;
    auto weights = weights_cpu.to(device_);
    auto starts = torch::zeros({tokens}, torch::TensorOptions().dtype(torch::kInt32).device(device_));
    auto ends = torch::full({tokens}, length, starts.options());
    auto direct = torch::full({aligned_rows + 1, stride}, sentinel, f32_device);
    auto direct_view = direct.narrow(0, 0, tokens).narrow(1, 0, length);
    auto invoke = [&] {
      deepseek::SmxxFp8MqaLogits(q, kv, scales, weights, starts, ends, direct_view, tokens, length, length, width,
                              heads, dim, 128 / heads, 256);
    };
    ExpectNoCudaAllocation(device_.index(), invoke);
    stream.synchronize();
    auto direct_cpu = direct.cpu();
    for (int token : {0, tokens - 1}) {
      auto dot = torch::matmul(q_cpu[token].to(torch::kFloat32), keys_cpu.t());
      auto expected = (torch::relu(dot) * weights_cpu[token].unsqueeze(1)).sum(0);
      auto got = direct_cpu[token].narrow(0, 0, length);
      EXPECT_LT((got - expected).norm().item<float>() / expected.norm().item<float>(), 0.003f);
    }
    EXPECT_TRUE((direct_cpu.select(0, aligned_rows) == sentinel).all().item<bool>());
    EXPECT_TRUE((direct_cpu.narrow(1, width, 256) == sentinel).all().item<bool>());
    measure("prefill", 0, tokens, length, invoke);
  }
#  else
  GTEST_SKIP() << "PRO5000 build required";
#  endif
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8MqaLogitsCompressedLogits) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  // Use parameters matching DeepGEMM constraints
  constexpr int seq_len = 2048;
  constexpr int seq_len_kv = 4096;
  constexpr int num_heads = 64;
  constexpr int head_dim = 128;

  auto q_bf16 = torch::randn({seq_len, num_heads, head_dim}, torch::kBFloat16).to(device_);
  auto kv_bf16 = torch::randn({seq_len_kv, head_dim}, torch::kBFloat16).to(device_);
  auto weights = torch::randn({seq_len, num_heads}, torch::kFloat32).to(device_);

  // Set up boundaries: start=0, end=seq_len_kv/2 (compressed/relative format)
  auto cu_seq_len_k_start = torch::zeros({seq_len}, torch::kInt32).to(device_);
  auto cu_seq_len_k_end = torch::full({seq_len}, seq_len_kv / 2, torch::kInt32).to(device_);

  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);
  auto [kv_fp8, kv_scales] = CastToFp8PerRow(kv_bf16);
  kv_fp8 = kv_fp8.to(device_);
  kv_scales = kv_scales.to(device_);

  const int max_seqlen_k = seq_len_kv / 2;  // compressed: max visible range
  const int stride_logits = GetFp8MqaLogitsStrideLogits(max_seqlen_k);
  const int aligned_seq_len = GetFp8MqaLogitsAlignedSeqLen(seq_len, num_heads);

  // Test compressed logits mode
  auto logits = torch::full({aligned_seq_len, stride_logits}, 999.0f, torch::kFloat32).to(device_);
  EXPECT_NO_THROW(wrapper->Fp8MqaLogits(q_fp8, {kv_fp8, kv_scales}, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                                        logits, max_seqlen_k, at::cuda::getCurrentCUDAStream().stream()));
  cudaDeviceSynchronize();

  // Verify logits are written in compressed format [0, max_seqlen_k)
  auto logits_cpu = logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k).to(torch::kCPU);
  bool has_finite = false;
  for (int i = 0; i < std::min(seq_len, 100) && !has_finite; ++i) {
    for (int j = 0; j < max_seqlen_k && !has_finite; ++j) {
      if (std::isfinite(logits_cpu[i][j].item<float>())) {
        has_finite = true;
      }
    }
  }
  EXPECT_TRUE(has_finite) << "Compressed logits should produce finite values in [0, max_seqlen_k) range";
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8MqaLogitsEmptyKv) {
  // Edge case: kv_fp8 has zero length (seq_len_kv == 0).
  // All cu_seq_len_k_start/end entries are 0, so every query token has an empty
  // visible KV range.
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  constexpr int seq_len = 1024;
  constexpr int seq_len_kv = 0;  // <-- zero-length KV
  constexpr int num_heads = 64;
  constexpr int head_dim = 128;

  auto q_bf16 = torch::randn({seq_len, num_heads, head_dim}, torch::kBFloat16).to(device_);
  auto weights = torch::randn({seq_len, num_heads}, torch::kFloat32).to(device_);

  // Empty KV tensors. kv_fp8 is [0, head_dim], scales is [0].
  auto kv_fp8 = torch::empty({seq_len_kv, head_dim}, torch::kFloat8_e4m3fn).to(device_);
  auto kv_scales = torch::empty({seq_len_kv}, torch::kFloat32).to(device_);

  // Both boundaries are zero -> no token attends to anything.
  auto cu_seq_len_k_start = torch::zeros({seq_len}, torch::kInt32).to(device_);
  auto cu_seq_len_k_end = torch::zeros({seq_len}, torch::kInt32).to(device_);

  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);

  // max_seqlen_k must stay > 0 (kernel asserts this), so allocate a small
  // logits buffer aligned to block_kv = 256.
  const int max_seqlen_k = 1;
  const int stride_logits = GetFp8MqaLogitsStrideLogits(max_seqlen_k);
  const int aligned_seq_len = GetFp8MqaLogitsAlignedSeqLen(seq_len, num_heads);

  // Pre-fill with a sentinel so we can detect any writes.
  constexpr float kSentinel = -12345.0f;
  auto logits = torch::full({aligned_seq_len, stride_logits}, kSentinel, torch::kFloat32).to(device_);

  EXPECT_NO_THROW(wrapper->Fp8MqaLogits(q_fp8, {kv_fp8, kv_scales}, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                                        logits, max_seqlen_k, at::cuda::getCurrentCUDAStream().stream()));
  cudaDeviceSynchronize();
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Fp8MqaLogitsLargeScale) {
  auto wrapper = DeepSeekDeepGEMMWrapper::GetInstance();

  // Test with larger dimensions similar to real model usage
  constexpr int seq_len = 4096;
  constexpr int seq_len_kv = 8192;
  constexpr int num_heads = 64;
  constexpr int head_dim = 128;

  auto q_bf16 = torch::randn({seq_len, num_heads, head_dim}, torch::kBFloat16).to(device_);
  auto kv_bf16 = torch::randn({seq_len_kv, head_dim}, torch::kBFloat16).to(device_);
  auto weights = torch::randn({seq_len, num_heads}, torch::kFloat32).to(device_);

  auto cu_seq_len_k_start = torch::zeros({seq_len}, torch::kInt32).to(device_);
  auto cu_seq_len_k_end = torch::arange(seq_len, dtype(torch::kInt32)).to(device_) + (seq_len_kv - seq_len);

  auto q_fp8 = q_bf16.to(torch::kFloat8_e4m3fn);
  auto [kv_fp8, kv_scales] = CastToFp8PerRow(kv_bf16);
  kv_fp8 = kv_fp8.to(device_);
  kv_scales = kv_scales.to(device_);

  const int max_seqlen_k = seq_len_kv;  // single request, max_seqlen_k = seq_len_kv
  const int stride_logits = GetFp8MqaLogitsStrideLogits(max_seqlen_k);
  const int aligned_seq_len = GetFp8MqaLogitsAlignedSeqLen(seq_len, num_heads);
  auto logits = torch::zeros({aligned_seq_len, stride_logits}, torch::kFloat32).to(device_);

  EXPECT_NO_THROW(wrapper->Fp8MqaLogits(q_fp8, {kv_fp8, kv_scales}, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                                        logits, max_seqlen_k, at::cuda::getCurrentCUDAStream().stream()));
  cudaDeviceSynchronize();

  // Verify computation completed
  auto logits_cpu = logits.narrow(0, 0, seq_len).narrow(1, 0, max_seqlen_k).to(torch::kCPU);
  EXPECT_GT(logits_cpu.numel(), 0) << "Large scale Fp8MqaLogits should produce output";
}

// Accepted direct-output paths execute without any feature environment variable.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120DirectIndexerPrefillVariableBoundsAndWrapper) {
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_.index()), cudaSuccess);
  if (properties.major != 12) GTEST_SKIP() << "SM120 direct-output test";
  RecordProperty("cuda_allocator", c10::cuda::CUDACachingAllocator::name());
  RecordProperty("allocation_checks", 8);
  RecordProperty("allocation_counters", "cumulative allocation count and allocated bytes");
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  const auto stream = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  constexpr int tokens = 9, dim = 128, length = 899, maximum_visible = 513;
  constexpr float sentinel = -777.0f;
  // Three packed requests have lengths129/257/513. Rows include their first
  // and last positions, plus empty ranges; KV offsets are chunk-relative.
  const auto starts_cpu = torch::tensor({0, 0, 129, 129, 386, 386, 0, 129, 386}, torch::kInt32);
  const auto ends_cpu = torch::tensor({1, 129, 130, 386, 387, 899, 0, 129, 386}, torch::kInt32);
  auto starts = starts_cpu.to(device_), ends = ends_cpu.to(device_);
  for (int heads : {32, 64}) {
    SCOPED_TRACE(::testing::Message() << "heads=" << heads);
    const int aligned_rows = GetFp8MqaLogitsAlignedSeqLen(tokens, heads);
    auto q_cpu = (torch::randn({tokens, heads, dim}, torch::kFloat32) * 0.5).to(torch::kFloat8_e4m3fn);
    auto kv_quant = CastToFp8PerRow(torch::randn({length, dim}, torch::kFloat32) * 0.5);
    auto keys_cpu = kv_quant.first.to(torch::kFloat32) * kv_quant.second.unsqueeze(-1);
    auto weights_cpu = torch::randn({tokens, heads}, torch::kFloat32) * 0.05;
    auto q = q_cpu.to(device_), kv = kv_quant.first.to(device_), scales = kv_quant.second.to(device_);
    auto weights = weights_cpu.to(device_);
    // Match the service's minimal stride and also exercise padding independently
    // of the visible width. Q itself has exactly9 rows, with no padded row view.
    for (auto dtype : {torch::kFloat32, torch::kBFloat16}) {
      SCOPED_TRACE(::testing::Message() << "dtype=" << dtype);
      const int alignment = dtype == torch::kFloat32 ? 256 : 512;
      const int width = ((GetFp8MqaLogitsStrideLogits(maximum_visible) + alignment - 1) / alignment) * alignment;
      for (int extra_columns : {0, alignment}) {
        SCOPED_TRACE(::testing::Message() << "extra_columns=" << extra_columns);
        const int stride = width + extra_columns;
        const auto options = torch::TensorOptions().dtype(dtype).device(device_);
        auto direct = torch::full({aligned_rows + 1, stride}, sentinel, options);
        auto wrapped = torch::full_like(direct, sentinel);
        auto direct_view = direct.narrow(0, 0, tokens).narrow(1, 0, width);
        auto wrapped_view = wrapped.narrow(0, 0, aligned_rows).narrow(1, 0, width);
        void* const direct_pointer = direct_view.data_ptr();
        void* const wrapped_pointer = wrapped_view.data_ptr();
        ExpectNoCudaAllocation(device_.index(), [&] {
          deepseek::SmxxFp8MqaLogits(q, kv, scales, weights, starts, ends, direct_view, tokens, length, width, width,
                                    heads, dim, 128 / heads, 256);
          wrapper->Fp8MqaLogits(q, {kv, scales}, weights, starts, ends, wrapped_view, width, stream.stream());
        });
        EXPECT_EQ(direct_view.data_ptr(), direct_pointer);
        EXPECT_EQ(wrapped_view.data_ptr(), wrapped_pointer);
        EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), stream);
        stream.synchronize();
        auto direct_cpu = direct.cpu(), wrapped_cpu = wrapped.cpu();
        for (int row = 0; row < tokens; ++row) {
          const int begin = starts_cpu[row].item<int>();
          const int visible = ends_cpu[row].item<int>() - begin;
          if (visible == 0) continue;  // clean_logits=false leaves this region undefined
          auto dot = torch::matmul(q_cpu[row].to(torch::kFloat32), keys_cpu.narrow(0, begin, visible).t());
          auto expected = (torch::relu(dot) * weights_cpu[row].unsqueeze(1)).sum(0);
          auto got = direct_cpu[row].narrow(0, 0, visible);
          EXPECT_TRUE(torch::equal(got, wrapped_cpu[row].narrow(0, 0, visible)));
          EXPECT_TRUE(torch::isfinite(got).all().item<bool>());
          EXPECT_LT((got.to(torch::kFloat32) - expected).norm().item<float>() /
                        std::max(expected.norm().item<float>(), 1e-6f),
                    dtype == torch::kFloat32 ? 0.003f : 0.01f);
        }
        EXPECT_TRUE((direct_cpu.select(0, aligned_rows) == sentinel).all().item<bool>());
        EXPECT_TRUE((wrapped_cpu.select(0, aligned_rows) == sentinel).all().item<bool>());
        if (extra_columns != 0) {
          EXPECT_TRUE((direct_cpu.narrow(1, width, extra_columns) == sentinel).all().item<bool>());
          EXPECT_TRUE((wrapped_cpu.narrow(1, width, extra_columns) == sentinel).all().item<bool>());
        }
      }
    }
  }
#  else
  GTEST_SKIP() << "PRO5000 build required";
#  endif
}

TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120DirectIndexerPagedHeadsAndWrapper) {
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_.index()), cudaSuccess);
  if (properties.major != 12) GTEST_SKIP() << "SM120 direct-output test";
  RecordProperty("cuda_allocator", c10::cuda::CUDACachingAllocator::name());
  RecordProperty("allocation_checks", 36);
  RecordProperty("allocation_counters", "cumulative allocation count and allocated bytes");
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  const auto stream = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard stream_guard(stream);
  constexpr int batch = 2, pages = 7, dim = 128;
  constexpr float sentinel = -777.0f;
  const auto table_cpu = torch::tensor({{3, 1, 6}, {4, 2, 5}}, torch::kInt32);
  auto table = table_cpu.to(device_);
  const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  for (int heads : {32, 64}) {
    for (int page : {64, 128, 256}) {
      auto kv_cpu = torch::randn({pages, page, 1, dim}, torch::kFloat32) * 0.5;
      auto kv_quant = CastToFp8PerRow(kv_cpu);
      auto keys_cpu = (kv_quant.first.to(torch::kFloat32) * kv_quant.second.unsqueeze(-1)).squeeze(2);
      auto cache = CreateFusedKvCache(kv_cpu).to(device_);
      const auto cache_bytes = cache.stride(0);
      auto scales =
          torch::from_blob(cache.data_ptr<uint8_t>() + page * dim, {pages, page}, {cache_bytes / 4, 1}, options);
      // This is the service's dynamic width (4 * physical page), including
      // V4.1 C1 page256 where the width is1024 rather than the old test's768.
      for (auto dtype : {torch::kFloat32, torch::kBFloat16}) {
        SCOPED_TRACE(::testing::Message() << "dtype=" << dtype);
        const int alignment = dtype == torch::kFloat32 ? 256 : 512;
        const int width = ((4 * page + alignment - 1) / alignment) * alignment;
        for (int next_n : {1, 5, 7}) {
          SCOPED_TRACE(::testing::Message() << "heads=" << heads << " page=" << page << " next_n=" << next_n);
          auto q_cpu = (torch::randn({batch, next_n, heads, dim}, torch::kFloat32) * 0.5).to(torch::kFloat8_e4m3fn);
          auto weights_cpu = torch::randn({batch * next_n, heads}, torch::kFloat32) * 0.05;
          auto q = q_cpu.to(device_), weights = weights_cpu.to(device_);
          auto lengths_cpu = torch::zeros({batch, next_n}, torch::kInt32);
          for (int i = 0; i < next_n; ++i) lengths_cpu[1][i] = page + 1 + i;
          auto lengths = lengths_cpu.to(device_);
          auto meta_direct = torch::zeros({properties.multiProcessorCount + 1, 2}, options.dtype(torch::kInt32));
          auto meta_wrapped = torch::zeros_like(meta_direct);
          auto direct = torch::full({batch * next_n + 1, width}, sentinel, options.dtype(dtype));
          auto wrapped = torch::full_like(direct, sentinel);
          auto direct_view = direct.narrow(0, 0, batch * next_n);
          auto wrapped_view = wrapped.narrow(0, 0, batch * next_n);
          void* const direct_pointer = direct_view.data_ptr();
          void* const wrapped_pointer = wrapped_view.data_ptr();
          void* const metadata_pointer = meta_wrapped.data_ptr();
          ExpectNoCudaAllocation(device_.index(), [&] {
            deepseek::SmxxPagedMqaLogitsMetadata(lengths, meta_direct, batch, next_n, page,
                                                properties.multiProcessorCount, true);
            deepseek::SmxxFp8PagedMqaLogits(q, cache, scales, weights, lengths, direct_view, table, meta_direct,
                                           batch, next_n, heads, dim, pages, page, true, width, 3,
                                           properties.multiProcessorCount, 256);
            wrapper->PagedMqaLogitsMetadata(lengths, meta_wrapped, batch, page, stream.stream());
            wrapper->Fp8PagedMqaLogits(q, cache, weights, lengths, table, meta_wrapped, wrapped_view, width,
                                      stream.stream());
          });
          EXPECT_EQ(direct_view.data_ptr(), direct_pointer);
          EXPECT_EQ(wrapped_view.data_ptr(), wrapped_pointer);
          EXPECT_EQ(meta_wrapped.data_ptr(), metadata_pointer);
          EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), stream);
          stream.synchronize();
          EXPECT_TRUE(torch::equal(meta_direct, meta_wrapped));
          auto direct_cpu = direct.cpu(), wrapped_cpu = wrapped.cpu();
          auto keys = keys_cpu.index_select(0, table_cpu[1].to(torch::kInt64)).reshape({3 * page, dim});
          for (int i = 0; i < next_n; ++i) {
            const int visible = lengths_cpu[1][i].item<int>();
            auto dot = torch::matmul(q_cpu[1][i].to(torch::kFloat32), keys.narrow(0, 0, visible).t());
            auto expected = (torch::relu(dot) * weights_cpu[next_n + i].unsqueeze(1)).sum(0);
            auto got = direct_cpu[next_n + i].narrow(0, 0, visible);
            EXPECT_TRUE(torch::equal(got, wrapped_cpu[next_n + i].narrow(0, 0, visible)));
            EXPECT_TRUE(torch::isfinite(got).all().item<bool>());
            EXPECT_LT((got.to(torch::kFloat32) - expected).norm().item<float>() /
                          std::max(expected.norm().item<float>(), 1e-6f),
                      dtype == torch::kFloat32 ? 0.003f : 0.01f);
          }
          EXPECT_TRUE((direct_cpu.select(0, batch * next_n) == sentinel).all().item<bool>());
          EXPECT_TRUE((wrapped_cpu.select(0, batch * next_n) == sentinel).all().item<bool>());
        }
      }
    }
  }
#  else
  GTEST_SKIP() << "PRO5000 build required";
#  endif
}

// Invalid direct-output layouts throw after the external stream has been
// installed. All three MQA wrappers must restore the caller's thread-local
// stream while unwinding, and a following valid call must remain usable.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120MqaWrappersRestoreStreamAfterExceptions) {
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, device_.index()), cudaSuccess);
  if (properties.major != 12) GTEST_SKIP() << "SM120 wrapper exception boundaries";
  auto* wrapper = DeepSeekDeepGEMMWrapper::GetInstance();
  const auto caller_stream = c10::cuda::getStreamFromPool();
  const auto work_stream = c10::cuda::getStreamFromPool();
  ASSERT_NE(caller_stream, work_stream);
  c10::cuda::CUDAStreamGuard caller_guard(caller_stream);
  const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  const auto i32 = f32.dtype(torch::kInt32);
  constexpr int heads = 32, dim = 128, page = 128, batch = 2, next_n = 5;
  auto q = torch::ones({1, heads, dim}, f32).to(torch::kFloat8_e4m3fn);
  auto kv = torch::ones({page, dim}, f32).to(torch::kFloat8_e4m3fn);
  auto scales = torch::ones({page}, f32), weights = torch::ones({1, heads}, f32);
  auto starts = torch::zeros({1}, i32), ends = torch::full({1}, page, i32);
  // Column capacity passes wrapper validation, but row stride257 is rejected
  // by the direct bridge's 1024-byte alignment check.
  auto bad_prefill_storage = torch::zeros({4, 257}, f32);
  auto bad_prefill = bad_prefill_storage.narrow(1, 0, 256);
  auto good_prefill = torch::zeros({4, 256}, f32);
  // BF16 still writes directly and needs 512 elements per 1024-byte row.
  // A 256-element row must throw rather than allocating a float32 fallback.
  auto bad_prefill_bf16 = torch::zeros({4, 256}, f32.dtype(torch::kBFloat16));
  auto good_prefill_bf16 = torch::zeros({4, 512}, f32.dtype(torch::kBFloat16));
  auto packed = CreateFusedKvCache(torch::ones({3, page, 1, dim}, torch::kFloat32)).to(device_);
  auto paged_q = torch::ones({batch, next_n, heads, dim}, f32).to(torch::kFloat8_e4m3fn);
  auto paged_weights = torch::ones({batch * next_n, heads}, f32);
  auto lens = torch::full({batch, next_n}, page, i32);
  auto table = torch::tensor({{0}, {1}}, torch::kInt32).to(device_);
  auto metadata = torch::zeros({properties.multiProcessorCount + 1, 2}, i32);
  auto bad_paged_storage = torch::zeros({batch * next_n, 257}, f32);
  auto bad_paged = bad_paged_storage.narrow(1, 0, 256);
  auto good_paged = torch::zeros({batch * next_n, 256}, f32);
  auto bad_paged_bf16 = torch::zeros({batch * next_n, 256}, f32.dtype(torch::kBFloat16));
  auto good_paged_bf16 = torch::zeros({batch * next_n, 512}, f32.dtype(torch::kBFloat16));
  auto bad_metadata_storage = torch::zeros({properties.multiProcessorCount + 1, 3}, i32);
  auto bad_metadata = bad_metadata_storage.narrow(1, 0, 2);  // Shape is valid; rows are non-contiguous.
  caller_stream.synchronize();                      // Inputs must be ready on the distinct work stream.

  EXPECT_THROW(wrapper->Fp8MqaLogits(q, {kv, scales}, weights, starts, ends, bad_prefill, 256, work_stream.stream()),
               c10::Error);
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);

  EXPECT_THROW(wrapper->Fp8MqaLogits(q, {kv, scales}, weights, starts, ends, bad_prefill_bf16, 256,
                                    work_stream.stream()),
               c10::Error);
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  EXPECT_NO_THROW(wrapper->Fp8MqaLogits(q, {kv, scales}, weights, starts, ends, good_prefill_bf16, 256,
                                       work_stream.stream()));
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  EXPECT_NO_THROW(
      wrapper->Fp8MqaLogits(q, {kv, scales}, weights, starts, ends, good_prefill, 256, work_stream.stream()));
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);

  EXPECT_THROW(wrapper->PagedMqaLogitsMetadata(lens, bad_metadata, batch, page, work_stream.stream()), c10::Error);
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  EXPECT_NO_THROW(wrapper->PagedMqaLogitsMetadata(lens, metadata, batch, page, work_stream.stream()));
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);

  EXPECT_THROW(wrapper->Fp8PagedMqaLogits(paged_q, packed, paged_weights, lens, table, metadata, bad_paged, 256,
                                          work_stream.stream()),
               c10::Error);
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  EXPECT_NO_THROW(wrapper->Fp8PagedMqaLogits(paged_q, packed, paged_weights, lens, table, metadata, good_paged, 256,
                                             work_stream.stream()));
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  EXPECT_THROW(wrapper->Fp8PagedMqaLogits(paged_q, packed, paged_weights, lens, table, metadata, bad_paged_bf16, 256,
                                         work_stream.stream()),
               c10::Error);
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  EXPECT_NO_THROW(wrapper->Fp8PagedMqaLogits(paged_q, packed, paged_weights, lens, table, metadata,
                                          good_paged_bf16, 256, work_stream.stream()));
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(), caller_stream);
  work_stream.synchronize();
  EXPECT_TRUE(torch::isfinite(good_prefill[0].narrow(0, 0, page).cpu()).all().item<bool>());
  EXPECT_TRUE(torch::isfinite(good_paged.narrow(1, 0, page).cpu()).all().item<bool>());
  EXPECT_TRUE(torch::isfinite(good_prefill_bf16[0].narrow(0, 0, page).cpu()).all().item<bool>());
  EXPECT_TRUE(torch::isfinite(good_paged_bf16.narrow(1, 0, page).cpu()).all().item<bool>());
#  else
  GTEST_SKIP() << "PRO5000 build required";
#  endif
}

// Direct bridge calls under two independent CUDA contexts on the same device.
// All CUDA storage and streams are driver-owned in their own context. PyTorch
// only creates non-owning metadata views; its CUDA allocator is never used here.
TEST_F(DeepSeekDeepGEMMWrapperTest, Sm120DirectIndexerTwoContextsABA) {
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
  ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
  if (properties.major != 12) GTEST_SKIP() << "SM120 direct-output context test";
  DeepSeekDeepGEMMWrapper::GetInstance();
  const auto saved_stream = c10::cuda::getCurrentCUDAStream();
  CUcontext saved_context{};
  ASSERT_EQ(cuCtxGetCurrent(&saved_context), CUDA_SUCCESS);
  struct RestoreContext {
    CUcontext context;
    c10::cuda::CUDAStream stream;
    ~RestoreContext() {
      cuCtxSetCurrent(context);
      c10::cuda::setCurrentCUDAStream(stream);
    }
  } restore{saved_context, saved_stream};
  auto check_driver = [](CUresult status) {
    if (status != CUDA_SUCCESS) {
      const char* name = nullptr;
      cuGetErrorName(status, &name);
      throw std::runtime_error(name == nullptr ? "CUDA driver failure" : name);
    }
  };
  struct ContextStorage {
    CUcontext context{};
    CUstream stream{};
    std::vector<CUdeviceptr> allocations;
    ~ContextStorage() {
      if (context == nullptr) return;
      CUcontext previous{};
      cuCtxGetCurrent(&previous);
      cuCtxSetCurrent(context);
      if (stream != nullptr) cuStreamSynchronize(stream);
      for (auto pointer : allocations) cuMemFree(pointer);
      if (stream != nullptr) cuStreamDestroy(stream);
      cuCtxDestroy(context);
      cuCtxSetCurrent(previous == context ? nullptr : previous);
    }
  } a, b;
  CUdevice device{};
  ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);
  for (auto* storage : {&a, &b}) {
    // CUDA 13 adds an optional context-creation parameter to the public API.
#    if CUDA_VERSION >= 13000
    ASSERT_EQ(cuCtxCreate(&storage->context, nullptr, CU_CTX_SCHED_AUTO, device), CUDA_SUCCESS);
#    else
    ASSERT_EQ(cuCtxCreate(&storage->context, CU_CTX_SCHED_AUTO, device), CUDA_SUCCESS);
#    endif
    ASSERT_EQ(cuStreamCreate(&storage->stream, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
  }
  ASSERT_NE(a.context, b.context);
  constexpr int heads = 32, dim = 128, query_rows = 5, kv_rows = 129;
  constexpr int batch = 2, next_n = 7, page = 128, pages = 7;
  constexpr int output_stride = 512;
  constexpr float sentinel = -777.0f;
  const auto options = torch::TensorOptions().device(torch::kCUDA, 0);
  std::vector<int32_t> first_metadata;
  for (auto* storage : {&a, &b, &a}) {
    check_driver(cuCtxSetCurrent(storage->context));
    c10::cuda::setCurrentCUDAStream(
        c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(storage->stream), 0));
    CUcontext current{};
    check_driver(cuCtxGetCurrent(&current));
    ASSERT_EQ(current, storage->context);
    auto upload = [&](const void* source, size_t bytes) -> void* {
      CUdeviceptr pointer{};
      check_driver(cuMemAlloc(&pointer, bytes));
      storage->allocations.push_back(pointer);
      check_driver(cuMemcpyHtoD(pointer, source, bytes));
      return reinterpret_cast<void*>(pointer);
    };
    auto fp8_signs = [](int rows) {
      std::vector<uint8_t> values(static_cast<size_t>(rows) * heads * dim);
      for (int row = 0; row < rows; ++row) {
        for (int head = 0; head < heads; ++head) {
          std::fill_n(values.data() + (static_cast<size_t>(row) * heads + head) * dim, dim,
                      head % 2 == 0 ? 0x38 : 0xb8);  // FP8 +1/-1
        }
      }
      return values;
    };
    auto signed_weights = [](int rows) {
      std::vector<float> values(static_cast<size_t>(rows) * heads);
      constexpr float pattern[]{1.0f, 0.25f, -0.5f, -0.75f};
      for (size_t i = 0; i < values.size(); ++i) values[i] = pattern[i % 4];
      return values;
    };
    auto q_data = fp8_signs(query_rows);
    std::vector<uint8_t> kv_data(kv_rows * dim);
    for (int row = 0; row < kv_rows; ++row) {
      std::fill_n(kv_data.data() + row * dim, dim, row % 2 == 0 ? 0x38 : 0xb8);
    }
    auto weights_data = signed_weights(query_rows);
    std::vector<float> scales_data(132, 1.0f);  // TMA scale descriptor alignment
    std::vector<int32_t> starts_data(query_rows, 0), ends_data(query_rows, kv_rows);
    std::vector<float> initial_logits((query_rows + 4) * output_stride, sentinel);
    auto q = torch::from_blob(upload(q_data.data(), q_data.size()), {query_rows, heads, dim},
                              options.dtype(torch::kFloat8_e4m3fn));
    auto kv =
        torch::from_blob(upload(kv_data.data(), kv_data.size()), {kv_rows, dim}, options.dtype(torch::kFloat8_e4m3fn));
    auto scales = torch::from_blob(upload(scales_data.data(), scales_data.size() * sizeof(float)), {kv_rows},
                                   options.dtype(torch::kFloat32));
    auto weights = torch::from_blob(upload(weights_data.data(), weights_data.size() * sizeof(float)),
                                    {query_rows, heads}, options.dtype(torch::kFloat32));
    auto starts = torch::from_blob(upload(starts_data.data(), starts_data.size() * sizeof(int32_t)), {query_rows},
                                   options.dtype(torch::kInt32));
    auto ends = torch::from_blob(upload(ends_data.data(), ends_data.size() * sizeof(int32_t)), {query_rows},
                                 options.dtype(torch::kInt32));
    void* logits_pointer = upload(initial_logits.data(), initial_logits.size() * sizeof(float));
    auto logits =
        torch::from_blob(logits_pointer, {query_rows, kv_rows}, {output_stride, 1}, options.dtype(torch::kFloat32));
    deepseek::SmxxFp8MqaLogits(q, kv, scales, weights, starts, ends, logits, query_rows, kv_rows, kv_rows, 256, heads,
                               dim, 128 / heads, 256);
    check_driver(cuStreamSynchronize(storage->stream));
    std::vector<float> actual(initial_logits.size());
    check_driver(
        cuMemcpyDtoH(actual.data(), reinterpret_cast<CUdeviceptr>(logits_pointer), actual.size() * sizeof(float)));
    // ReLU must happen before reduction with signed weights. Positive keys
    // activate even heads (sum 4), negative keys odd heads (sum -4).
    for (int row = 0; row < query_rows; ++row) {
      for (int column = 0; column < kv_rows; ++column) {
        EXPECT_EQ(actual[row * output_stride + column], column % 2 == 0 ? 512.0f : -512.0f);
      }
      for (int column = 256; column < output_stride; ++column) {
        EXPECT_EQ(actual[row * output_stride + column], sentinel);
      }
    }
    EXPECT_TRUE(
        std::all_of(actual.begin() + 8 * output_stride, actual.end(), [](float value) { return value == sentinel; }));

    q_data = fp8_signs(batch * next_n);
    weights_data = signed_weights(batch * next_n);
    constexpr int cache_stride = page * (dim + sizeof(float)) + 128;
    std::vector<uint8_t> cache_data(pages * cache_stride, 0);
    for (int physical_page = 0; physical_page < pages; ++physical_page) {
      for (int row = 0; row < page; ++row) {
        std::fill_n(cache_data.data() + physical_page * cache_stride + row * dim, dim, row % 2 == 0 ? 0x38 : 0xb8);
        const float scale = 1.0f;
        std::memcpy(cache_data.data() + physical_page * cache_stride + page * dim + row * sizeof(float), &scale,
                    sizeof(float));
      }
    }
    const std::vector<int32_t> table_data{3, 1, 6, 4, 2, 5};
    std::vector<int32_t> lengths_data(batch * next_n);
    for (int row = 0; row < batch * next_n; ++row) lengths_data[row] = row < next_n ? 0 : page + 3 + row % next_n;
    std::vector<int32_t> metadata_data(2 * (properties.multiProcessorCount + 1), 0);
    initial_logits.assign((batch * next_n + 1) * output_stride, sentinel);
    auto paged_q = torch::from_blob(upload(q_data.data(), q_data.size()), {batch, next_n, heads, dim},
                                    options.dtype(torch::kFloat8_e4m3fn));
    auto cache = torch::from_blob(upload(cache_data.data(), cache_data.size()), {pages, page, 1, dim + 4},
                                  {cache_stride, dim + 4, dim + 4, 1}, options.dtype(torch::kUInt8));
    auto cache_scales = torch::from_blob(static_cast<uint8_t*>(cache.data_ptr()) + page * dim, {pages, page},
                                         {cache_stride / 4, 1}, options.dtype(torch::kFloat32));
    auto paged_weights = torch::from_blob(upload(weights_data.data(), weights_data.size() * sizeof(float)),
                                          {batch * next_n, heads}, options.dtype(torch::kFloat32));
    auto lengths = torch::from_blob(upload(lengths_data.data(), lengths_data.size() * sizeof(int32_t)), {batch, next_n},
                                    options.dtype(torch::kInt32));
    auto table = torch::from_blob(upload(table_data.data(), table_data.size() * sizeof(int32_t)), {batch, 3},
                                  options.dtype(torch::kInt32));
    void* metadata_pointer = upload(metadata_data.data(), metadata_data.size() * sizeof(int32_t));
    auto metadata =
        torch::from_blob(metadata_pointer, {properties.multiProcessorCount + 1, 2}, options.dtype(torch::kInt32));
    logits_pointer = upload(initial_logits.data(), initial_logits.size() * sizeof(float));
    auto paged_logits =
        torch::from_blob(logits_pointer, {batch * next_n, 256}, {output_stride, 1}, options.dtype(torch::kFloat32));
    deepseek::SmxxPagedMqaLogitsMetadata(lengths, metadata, batch, next_n, page, properties.multiProcessorCount, true);
    deepseek::SmxxFp8PagedMqaLogits(paged_q, cache, cache_scales, paged_weights, lengths, paged_logits, table, metadata,
                                    batch, next_n, heads, dim, pages, page, true, 256, 3,
                                    properties.multiProcessorCount, 256);
    check_driver(cuStreamSynchronize(storage->stream));
    actual.resize(initial_logits.size());
    check_driver(
        cuMemcpyDtoH(actual.data(), reinterpret_cast<CUdeviceptr>(logits_pointer), actual.size() * sizeof(float)));
    check_driver(cuMemcpyDtoH(metadata_data.data(), reinterpret_cast<CUdeviceptr>(metadata_pointer),
                              metadata_data.size() * sizeof(int32_t)));
    if (first_metadata.empty())
      first_metadata = metadata_data;
    else
      EXPECT_EQ(metadata_data, first_metadata);
    for (int row = next_n; row < batch * next_n; ++row) {
      for (int column = 0; column < lengths_data[row]; ++column) {
        EXPECT_EQ(actual[row * output_stride + column], column % 2 == 0 ? 512.0f : -512.0f);
      }
      for (int column = 256; column < output_stride; ++column) {
        EXPECT_EQ(actual[row * output_stride + column], sentinel);
      }
    }
    EXPECT_TRUE(std::all_of(actual.begin() + batch * next_n * output_stride, actual.end(),
                            [](float value) { return value == sentinel; }));
    check_driver(cuCtxGetCurrent(&current));
    ASSERT_EQ(current, storage->context) << "a runtime call changed the active CUDA context";
  }
#  else
  GTEST_SKIP() << "PRO5000 build required";
#  endif
}

#endif  // ENABLE_DEEPSEEK_DEEPGEMM

}  // namespace test
}  // namespace nvidia
}  // namespace ksana_llm
