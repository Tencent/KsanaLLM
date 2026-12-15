/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */
#include "csrc/kernels/nvidia/dspark/dspark.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "csrc/utils/nvidia/cuda_utils.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

using llm_kernels::utils::CheckNvidiaCUDAError;

namespace {

template <typename T>
T FromFloat(float f);
template <>
__half FromFloat<__half>(float f) {
  return __float2half(f);
}
template <>
__nv_bfloat16 FromFloat<__nv_bfloat16>(float f) {
  return __float2bfloat16(f);
}

template <typename T>
float ToFloat(T v);
template <>
float ToFloat<__half>(__half v) {
  return __half2float(v);
}
template <>
float ToFloat<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t count) {
    CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&data_, std::max(count, size_t{1}) * sizeof(T)));
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return data_; }

 private:
  T* data_ = nullptr;
};

// A stream producer for the fused lookup.
__global__ void SetMarkovTokenIds(uint32_t* ids, int count, int vocab) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) ids[i] = i % 3 == 0 ? 0 : (i % 3 == 1 ? vocab - 1 : (i * 37) % vocab);
}

}  // namespace

class DSparkKernelTest : public testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess); }
  void TearDown() override { ASSERT_EQ(cudaStreamDestroy(stream_), cudaSuccess); }

  cudaStream_t stream_;
  void CheckFusedConfidence(int batch, int hidden_dim, int rank, int hidden_stride, int out_stride, bool misaligned);
};

void DSparkKernelTest::CheckFusedConfidence(int batch, int hidden_dim, int rank, int hidden_stride, int out_stride,
                                            bool misaligned) {
  constexpr int kVocab = 128, kColumn = 2;
  constexpr float kGuard = -7.f;
  const int offset = misaligned ? 1 : 0;
  std::vector<__nv_bfloat16> hidden(static_cast<size_t>(batch) * hidden_stride * hidden_dim + offset);
  std::vector<__nv_bfloat16> table(kVocab * rank + offset), weight(hidden_dim + rank + offset);
  for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = FromFloat<__nv_bfloat16>(std::sin(i * 0.31) * 0.2f);
  for (size_t i = 0; i < table.size(); ++i) table[i] = FromFloat<__nv_bfloat16>(std::cos(i * 0.17) * 0.3f);
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = FromFloat<__nv_bfloat16>(std::sin(i * 0.11) * 0.1f);
  const size_t embed_size = static_cast<size_t>(batch) * rank + offset;
  const size_t out_size = static_cast<size_t>(batch) * out_stride + kColumn;
  DeviceBuffer<__nv_bfloat16> d_hidden(hidden.size()), d_table(table.size()), d_weight(weight.size());
  DeviceBuffer<__nv_bfloat16> fused_embed(embed_size), baseline_embed(embed_size);
  DeviceBuffer<uint32_t> ids(batch);
  DeviceBuffer<float> fused_out(out_size);
  const std::vector<float> guard(out_size, kGuard);
  ASSERT_EQ(cudaMemcpy(d_hidden.get(), hidden.data(), hidden.size() * sizeof(hidden[0]), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_table.get(), table.data(), table.size() * sizeof(table[0]), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(d_weight.get(), weight.data(), weight.size() * sizeof(weight[0]), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(fused_out.get(), guard.data(), out_size * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
  SetMarkovTokenIds<<<(batch + 255) / 256, 256, 0, stream_>>>(ids.get(), batch, kVocab);
  InvokeDSparkMarkovEmbedConfidence(fused_embed.get() + offset, fused_out.get() + kColumn, ids.get(),
                                    d_hidden.get() + offset, d_table.get() + offset, d_weight.get() + offset, batch,
                                    hidden_dim, rank, hidden_stride, out_stride, stream_);
  InvokeDSparkMarkovEmbedLookup<__nv_bfloat16>(baseline_embed.get() + offset, ids.get(), d_table.get() + offset, batch,
                                               rank, stream_);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  std::vector<__nv_bfloat16> actual_embed(embed_size), expected_embed(embed_size);
  std::vector<float> actual(out_size);
  ASSERT_EQ(
      cudaMemcpy(actual_embed.data(), fused_embed.get(), embed_size * sizeof(actual_embed[0]), cudaMemcpyDeviceToHost),
      cudaSuccess);
  ASSERT_EQ(cudaMemcpy(expected_embed.data(), baseline_embed.get(), embed_size * sizeof(expected_embed[0]),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(actual.data(), fused_out.get(), out_size * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
  for (int b = 0; b < batch; ++b) {
    const int token = b % 3 == 0 ? 0 : (b % 3 == 1 ? kVocab - 1 : (b * 37) % kVocab);
    double dot = 0.;
    for (int h = 0; h < hidden_dim; ++h) {
      dot += static_cast<double>(ToFloat(hidden[offset + static_cast<size_t>(b) * hidden_stride * hidden_dim + h])) *
             ToFloat(weight[offset + h]);
    }
    for (int r = 0; r < rank; ++r) {
      const size_t index = offset + static_cast<size_t>(b) * rank + r;
      EXPECT_EQ(ToFloat(actual_embed[index]), ToFloat(expected_embed[index]));
      EXPECT_EQ(ToFloat(actual_embed[index]), ToFloat(table[offset + token * rank + r]));
      dot += static_cast<double>(ToFloat(table[offset + token * rank + r])) * ToFloat(weight[offset + hidden_dim + r]);
    }
    EXPECT_NEAR(actual[kColumn + b * out_stride], 1. / (1. + std::exp(-dot)), 2e-6);
  }
  for (size_t i = 0; i < out_size; ++i) {
    if (i < kColumn || (i - kColumn) % out_stride != 0) EXPECT_EQ(actual[i], kGuard);
  }
}

TEST_F(DSparkKernelTest, MarkovEmbedConfidenceBf16) {
  for (int batch : {1, 3, 32, 193, 512, 1024}) {
    SCOPED_TRACE(batch);
    CheckFusedConfidence(batch, 5120, 256, 1, 5, false);
  }
}

TEST_F(DSparkKernelTest, MarkovEmbedConfidenceUnalignedAndStrided) {
  CheckFusedConfidence(7, 127, 31, 3, 5, true);
  CheckFusedConfidence(3, 257, 513, 2, 5, true);
  CheckFusedConfidence(1, 8192, 256, 1, 1, false);
}

TEST_F(DSparkKernelTest, MarkovEmbedConfidenceEmptyBatch) {
  InvokeDSparkMarkovEmbedConfidence(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 5120, 256, 1, 5, stream_);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

// ---- InvokeDSparkCaptureMeanReduce ----------------------------------------

TEST_F(DSparkKernelTest, CaptureMeanReduceBf16) {
  constexpr int kNumTokens = 4;
  constexpr int kHcMult = 3;
  constexpr int kHiddenDim = 128;
  constexpr int kDstStrideElems = 256;  // dst pitch bigger than hidden_dim to test scatter into wider buffer.
  const int64_t dst_pitch_bytes = kDstStrideElems * sizeof(__nv_bfloat16);

  std::vector<__nv_bfloat16> host_src(kNumTokens * kHcMult * kHiddenDim);
  for (int t = 0; t < kNumTokens; ++t) {
    for (int m = 0; m < kHcMult; ++m) {
      for (int h = 0; h < kHiddenDim; ++h) {
        host_src[(t * kHcMult + m) * kHiddenDim + h] = FromFloat<__nv_bfloat16>(0.01f * (t + 1) * (m + 1) + 0.001f * h);
      }
    }
  }

  void *dev_src = nullptr, *dev_dst = nullptr;
  const size_t dst_bytes = kNumTokens * kDstStrideElems * sizeof(__nv_bfloat16);
  ASSERT_EQ(cudaMalloc(&dev_src, host_src.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_dst, dst_bytes), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_src, host_src.data(), host_src.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(dev_dst, 0, dst_bytes), cudaSuccess);

  InvokeDSparkCaptureMeanReduce<__nv_bfloat16>(dev_dst, dev_src, kNumTokens, kHcMult, kHiddenDim, dst_pitch_bytes,
                                               stream_);

  std::vector<__nv_bfloat16> host_dst(kNumTokens * kDstStrideElems);
  ASSERT_EQ(cudaMemcpyAsync(host_dst.data(), dev_dst, dst_bytes, cudaMemcpyDeviceToHost, stream_), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

  const float inv_hc = 1.0f / static_cast<float>(kHcMult);
  for (int t = 0; t < kNumTokens; ++t) {
    for (int h = 0; h < kHiddenDim; ++h) {
      float acc = 0.0f;
      for (int m = 0; m < kHcMult; ++m) {
        acc += ToFloat(host_src[(t * kHcMult + m) * kHiddenDim + h]);
      }
      float expected = acc * inv_hc;
      float got = ToFloat(host_dst[t * kDstStrideElems + h]);
      EXPECT_NEAR(expected, got, 5e-3f) << "t=" << t << " h=" << h;
    }
    // Tail region beyond hidden_dim inside pitch must remain zero (not written).
    for (int h = kHiddenDim; h < kDstStrideElems; ++h) {
      EXPECT_EQ(ToFloat(host_dst[t * kDstStrideElems + h]), 0.0f) << "t=" << t << " tail h=" << h;
    }
  }

  cudaFree(dev_src);
  cudaFree(dev_dst);
}

// ---- InvokeDSparkMarkovEmbedLookup ----------------------------------------

TEST_F(DSparkKernelTest, MarkovEmbedLookupBf16Vec8) {
  constexpr int kVocab = 32;
  constexpr int kHidden = 64;
  constexpr int kBatch = 5;

  std::vector<__nv_bfloat16> host_table(kVocab * kHidden);
  for (int v = 0; v < kVocab; ++v) {
    for (int h = 0; h < kHidden; ++h) {
      host_table[v * kHidden + h] = FromFloat<__nv_bfloat16>(0.01f * v + 0.0001f * h);
    }
  }
  std::vector<uint32_t> host_tokens = {0, 3, 7, kVocab - 1, 5};

  void *dev_table = nullptr, *dev_out = nullptr;
  uint32_t* dev_tokens = nullptr;
  const size_t table_bytes = host_table.size() * sizeof(__nv_bfloat16);
  const size_t out_bytes = kBatch * kHidden * sizeof(__nv_bfloat16);
  ASSERT_EQ(cudaMalloc(&dev_table, table_bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_out, out_bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_tokens, kBatch * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_table, host_table.data(), table_bytes, cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_tokens, host_tokens.data(), kBatch * sizeof(uint32_t), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemset(dev_out, 0xAB, out_bytes), cudaSuccess);

  InvokeDSparkMarkovEmbedLookup<__nv_bfloat16>(dev_out, dev_tokens, dev_table, kBatch, kHidden, stream_);

  std::vector<__nv_bfloat16> host_out(kBatch * kHidden);
  ASSERT_EQ(cudaMemcpyAsync(host_out.data(), dev_out, out_bytes, cudaMemcpyDeviceToHost, stream_), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

  for (int b = 0; b < kBatch; ++b) {
    const uint32_t tok = host_tokens[b];
    for (int h = 0; h < kHidden; ++h) {
      EXPECT_FLOAT_EQ(ToFloat(host_out[b * kHidden + h]), ToFloat(host_table[tok * kHidden + h]))
          << "b=" << b << " h=" << h;
    }
  }

  cudaFree(dev_table);
  cudaFree(dev_out);
  cudaFree(dev_tokens);
}

TEST_F(DSparkKernelTest, MarkovEmbedLookupBf16ScalarFallback) {
  constexpr int kVocab = 8;
  constexpr int kHidden = 17;  // Not vec-aligned -> scalar fallback path.
  constexpr int kBatch = 3;

  std::vector<__nv_bfloat16> host_table(kVocab * kHidden);
  for (int v = 0; v < kVocab; ++v) {
    for (int h = 0; h < kHidden; ++h) {
      host_table[v * kHidden + h] = FromFloat<__nv_bfloat16>(v * 100.0f + h);
    }
  }
  std::vector<uint32_t> host_tokens = {2, 5, 0};

  void *dev_table = nullptr, *dev_out = nullptr;
  uint32_t* dev_tokens = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_table, host_table.size() * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_out, kBatch * kHidden * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_tokens, kBatch * sizeof(uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_table, host_table.data(), host_table.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_tokens, host_tokens.data(), kBatch * sizeof(uint32_t), cudaMemcpyHostToDevice), cudaSuccess);

  InvokeDSparkMarkovEmbedLookup<__nv_bfloat16>(dev_out, dev_tokens, dev_table, kBatch, kHidden, stream_);

  std::vector<__nv_bfloat16> host_out(kBatch * kHidden);
  ASSERT_EQ(cudaMemcpyAsync(host_out.data(), dev_out, host_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                            stream_),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

  for (int b = 0; b < kBatch; ++b) {
    for (int h = 0; h < kHidden; ++h) {
      EXPECT_FLOAT_EQ(ToFloat(host_out[b * kHidden + h]), ToFloat(host_table[host_tokens[b] * kHidden + h]));
    }
  }

  cudaFree(dev_table);
  cudaFree(dev_out);
  cudaFree(dev_tokens);
}

// ---- InvokeDSparkLogitsAdd ------------------------------------------------

namespace {

// Runs the out-of-place add and checks the fp32 corrected row:
// out = cast<float>(bf16 logits) + cast<float>(bias).
template <typename BiasT>
void RunLogitsAddAndCheck(const std::vector<__nv_bfloat16>& host_logits, const std::vector<BiasT>& host_bias,
                          int batch_size, int vocab_size, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(batch_size) * vocab_size;
  std::vector<float> host_expected(total);
  for (size_t i = 0; i < total; ++i) {
    host_expected[i] = ToFloat(host_logits[i]) + ToFloat(host_bias[i]);
  }

  void* dev_logits = nullptr;
  void* dev_bias = nullptr;
  float* dev_out = nullptr;
  ASSERT_EQ(cudaMalloc(&dev_logits, total * sizeof(__nv_bfloat16)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_bias, total * sizeof(BiasT)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&dev_out, total * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_logits, host_logits.data(), total * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dev_bias, host_bias.data(), total * sizeof(BiasT), cudaMemcpyHostToDevice), cudaSuccess);

  InvokeDSparkLogitsAdd<BiasT>(dev_logits, dev_bias, dev_out, batch_size, vocab_size, stream);

  std::vector<float> host_out(total);
  ASSERT_EQ(cudaMemcpyAsync(host_out.data(), dev_out, total * sizeof(float), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  for (size_t i = 0; i < total; ++i) {
    EXPECT_NEAR(host_expected[i], host_out[i], 1e-3f) << "i=" << i;
  }

  cudaFree(dev_logits);
  cudaFree(dev_bias);
  cudaFree(dev_out);
}

}  // namespace

TEST_F(DSparkKernelTest, LogitsAddBf16Vec4) {
  constexpr int kBatch = 3;
  constexpr int kVocab = 128;  // divisible by 4 -> vec4 path.

  std::vector<__nv_bfloat16> host_logits(kBatch * kVocab);
  std::vector<__nv_bfloat16> host_bias(kBatch * kVocab);
  for (int b = 0; b < kBatch; ++b) {
    for (int v = 0; v < kVocab; ++v) {
      host_logits[b * kVocab + v] = FromFloat<__nv_bfloat16>(0.1f * (b + 1) * v);
      host_bias[b * kVocab + v] = FromFloat<__nv_bfloat16>(-0.05f * v + 0.01f * b);
    }
  }

  RunLogitsAddAndCheck(host_logits, host_bias, kBatch, kVocab, stream_);
}

TEST_F(DSparkKernelTest, LogitsAddFp16Vec2) {
  constexpr int kBatch = 2;
  constexpr int kVocab = 130;  // divisible by 2, not by 4 -> vec2 path.

  std::vector<__nv_bfloat16> host_logits(kBatch * kVocab);
  std::vector<__half> host_bias(kBatch * kVocab);
  for (int b = 0; b < kBatch; ++b) {
    for (int v = 0; v < kVocab; ++v) {
      host_logits[b * kVocab + v] = FromFloat<__nv_bfloat16>(0.01f * v - 1.0f);
      host_bias[b * kVocab + v] = FromFloat<__half>(0.02f * (v - kVocab / 2));
    }
  }

  RunLogitsAddAndCheck(host_logits, host_bias, kBatch, kVocab, stream_);
}

TEST_F(DSparkKernelTest, LogitsAddFp16Scalar) {
  constexpr int kBatch = 2;
  constexpr int kVocab = 127;  // odd -> scalar path.

  std::vector<__nv_bfloat16> host_logits(kBatch * kVocab);
  std::vector<__half> host_bias(kBatch * kVocab);
  for (int b = 0; b < kBatch; ++b) {
    for (int v = 0; v < kVocab; ++v) {
      host_logits[b * kVocab + v] = FromFloat<__nv_bfloat16>(0.001f * v - 0.5f);
      host_bias[b * kVocab + v] = FromFloat<__half>(0.02f * (v - kVocab / 2));
    }
  }

  RunLogitsAddAndCheck(host_logits, host_bias, kBatch, kVocab, stream_);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
