/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/attention_kernel_wrapper.h"

#include <cuda_runtime.h>
#include <xpu/refactor/impl_public/xdnn_pointer.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "device/device_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "test.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace {

constexpr int kBatch = 2, kHeads = 16, kHeadDim = 512;
constexpr int kCacheRows = 8, kWindow = 4, kTopk = 2;

enum class MetadataSource { kDevice, kHostQuery, kHost };

struct GraphGuard {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~GraphGuard() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  }
};

template <typename T>
class AttentionKernelWrapperTest : public testing::Test {
 protected:
  void SetUp() override { device_ = std::make_unique<DeviceContext>(1); }

  template <typename Value>
  Tensor Upload(const std::vector<Value>& values, DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(Value), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  Tensor UploadInput(const std::vector<float>& values, const std::vector<size_t>& shape) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      // Inputs are exactly representable in both formats; XBF16 uses the FP16 bit layout.
      if constexpr (std::is_same_v<T, bfloat16>) {
        bits[i] = kunlun_host::Fp32ToBf16Rounded(values[i]);
      } else {
        bits[i] = kunlun_host::Fp32ToHalf<float16>(values[i]);
      }
    }
    return Upload(bits, TYPE_BF16, shape);
  }

  void CheckHybrid(bool compressed, int topk = kTopk, MetadataSource metadata = MetadataSource::kDevice,
                   bool capture_graph = false, bool ragged_qlod = false, int repeats = 1) {
    const int query_rows = ragged_qlod ? 3 : kBatch;
    const int cache_rows = std::max(kCacheRows, 2 * topk);
    std::vector<float> query(query_rows * kHeads * kHeadDim);
    std::vector<float> window(cache_rows * kHeadDim), compact(window.size()), sinks(kHeads);
    for (size_t i = 0; i < query.size(); ++i) query[i] = (static_cast<int>(i % 13) - 6) / 16.0f;
    for (size_t i = 0; i < window.size(); ++i) {
      window[i] = (static_cast<int>(i % 17) - 8) / 16.0f;
      compact[i] = (static_cast<int>(i % 11) - 5) / 8.0f;
    }
    // Distinct key components make the result sensitive to Q and the selected cache rows.
    for (int t = 0; t < query_rows; ++t) {
      for (int h = 0; h < kHeads; ++h) query[(t * kHeads + h) * kHeadDim] = (t == 0 ? 0.5f : -0.5f) * (h + 1);
    }
    for (int r = 0; r < cache_rows; ++r) {
      window[r * kHeadDim] = (r % kCacheRows - 3) * 0.25f;
      compact[r * kHeadDim] = (3 - r % kCacheRows) * 0.125f;
    }
    for (int h = 0; h < kHeads; ++h) sinks[h] = -0.5f + h / 16.0f;
    std::vector<int32_t> win_indices = {6, 1, 4, 0, 3, 7, 2, 5};
    std::vector<int32_t> com_indices = {3, 0, 6, 2};
    std::vector<int32_t> kv_lens = {4, 6};
    if (ragged_qlod) {
      win_indices.insert(win_indices.end(), {6, 2, 7, 0});
      com_indices.insert(com_indices.end(), {5, 1});
    }
    if (topk != kTopk) {
      com_indices.resize(query_rows * topk);
      for (size_t i = 0; i < com_indices.size(); ++i) com_indices[i] = (i * 11 + 5) % cache_rows;
      kv_lens.assign(kBatch, cache_rows);
    }
    const std::vector<int32_t> qlod = ragged_qlod ? std::vector<int32_t>{0, 1, 3} : std::vector<int32_t>{0, 1, 2};
    const int max_seq_kv = *std::max_element(kv_lens.begin(), kv_lens.end());
    Tensor q = UploadInput(query, {size_t(query_rows), kHeads, kHeadDim});
    Tensor win_cache = UploadInput(window, {size_t(cache_rows), kHeadDim});
    Tensor com_cache = UploadInput(compact, {size_t(cache_rows), kHeadDim});
    Tensor win_ids = Upload(win_indices, TYPE_INT32, {size_t(query_rows), kWindow});
    Tensor com_ids = Upload(com_indices, TYPE_INT32, {size_t(query_rows), size_t(topk)});
    Tensor q_lod = Upload(qlod, TYPE_INT32, {qlod.size()});
    Tensor lengths = Upload(kv_lens, TYPE_INT32, {kv_lens.size()});
    Tensor sink = Upload(sinks, TYPE_FP32, {kHeads});
    Tensor output =
        Upload(std::vector<uint16_t>(query.size(), 0x7fc0), TYPE_BF16, {size_t(query_rows), kHeads, kHeadDim});
    const std::vector<uint16_t> poisoned_output(query.size(), 0x7fc0);

    Stream& stream = device_->GetPrimaryComputeStream();
    const bool dual_launch = IsXpuHybridAttentionDualLaunchEnabled() && compressed && std::is_same_v<T, xbfloat16_t>;
    auto* ctx = static_cast<xdnn::Context*>(dual_launch ? device_->ext->GetHybridAttentionContext()
                                                        : device_->ext->GetXdnnContext(stream.Get()));
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    auto attend = [&] {
      return XpuHybridAttention<T, int32_t>(
          ctx, q.GetPtr<T>(), win_cache.GetPtr<T>(), win_ids.GetPtr<int32_t>(),
          compressed ? com_cache.GetPtr<T>() : nullptr, compressed ? com_ids.GetPtr<int32_t>() : nullptr,
          output.GetPtr<bfloat16>(), /*max_logits=*/nullptr, /*lse=*/nullptr, kBatch,
          /*max_seq_q=*/ragged_qlod ? 2 : 1, max_seq_kv, compressed ? topk : 0, kHeads, kHeadDim, qlod.data(),
          qlod.size(), metadata == MetadataSource::kDevice ? q_lod.GetPtr<int32_t>() : nullptr, kv_lens.data(),
          kv_lens.size(), metadata == MetadataSource::kHost ? nullptr : lengths.GetPtr<int32_t>(), scale,
          /*is_causal=*/true, kWindow,
          /*compress_ratio=*/2, compressed ? topk : 0, sink.GetPtr<float>(), cache_rows, compressed ? cache_rows : -1,
          dual_launch ? device_->ext->GetHybridAttentionWorkspace() : nullptr);
    };
    for (int i = 0; i < repeats; ++i) {
      if (i > 0) {
        MemcpyAsync(output.GetPtr<void>(), poisoned_output.data(), output.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                    stream);
      }
      ASSERT_EQ(attend(), 0);
    }
    GraphGuard graph;
    if (capture_graph) {
      StreamSynchronize(stream);
      auto caller = static_cast<cudaStream_t>(stream.Get());
      const auto capture_ret = cudaStreamBeginCapture(caller, cudaStreamCaptureModeThreadLocal);
      if (capture_ret == cudaErrorNotSupported) GTEST_SKIP() << "SDK does not support CUDA graph capture";
      ASSERT_EQ(capture_ret, cudaSuccess);
      ASSERT_EQ(attend(), 0);
      ASSERT_EQ(cudaStreamEndCapture(caller, &graph.graph), cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0), cudaSuccess);
      for (int i = 0; i < repeats; ++i) {
        // Poison each result so a replay that does no work cannot pass.
        MemcpyAsync(output.GetPtr<void>(), poisoned_output.data(), output.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                    stream);
        ASSERT_EQ(cudaGraphLaunch(graph.exec, caller), cudaSuccess);
      }
    }

    // Queue the read on the primary stream to check that both kernels finish before the read.
    std::vector<uint16_t> actual(query.size());
    MemcpyAsync(actual.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
    StreamSynchronize(stream);
    if (dual_launch) {
      auto* workspace = device_->ext->GetHybridAttentionWorkspace();
      std::vector<int32_t> signals(workspace->signal_elems, -1);
      Memcpy(signals.data(), workspace->signals, signals.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
      EXPECT_TRUE(std::all_of(signals.begin(), signals.end(), [](int32_t signal) { return signal == 0; }));
    }
    for (int t = 0; t < query_rows; ++t) {
      std::vector<const float*> rows;
      for (int i = 0; i < kWindow; ++i) rows.push_back(window.data() + win_indices[t * kWindow + i] * kHeadDim);
      if (compressed) {
        for (int i = 0; i < topk; ++i) rows.push_back(compact.data() + com_indices[t * topk + i] * kHeadDim);
      }
      for (int h = 0; h < kHeads; ++h) {
        const size_t offset = (t * kHeads + h) * kHeadDim;
        std::vector<double> weights(rows.size());
        double max_logit = sinks[h];
        for (size_t i = 0; i < rows.size(); ++i) {
          double dot = 0.0;
          for (int d = 0; d < kHeadDim; ++d) dot += query[offset + d] * rows[i][d];
          weights[i] = dot * scale;
          max_logit = std::max(max_logit, weights[i]);
        }
        // The sink contributes once to the joint softmax denominator and has zero value.
        double denominator = std::exp(sinks[h] - max_logit);
        for (double& weight : weights) {
          weight = std::exp(weight - max_logit);
          denominator += weight;
        }
        for (int d = 0; d < kHeadDim; ++d) {
          double expected = 0.0;
          for (size_t i = 0; i < rows.size(); ++i) expected += weights[i] * rows[i][d] / denominator;
          EXPECT_NEAR(kunlun_host::HalfToFp32<bfloat16>(actual[offset + d]), expected, 5e-3f)
              << "token " << t << " head " << h << " dim " << d;
        }
      }
    }
  }

  std::unique_ptr<DeviceContext> device_;
};

using HybridInputTypes = testing::Types<bfloat16, xbfloat16_t>;
TYPED_TEST_SUITE(AttentionKernelWrapperTest, HybridInputTypes);

TYPED_TEST(AttentionKernelWrapperTest, HybridWindowOnlyMatchesReference) { this->CheckHybrid(false); }

TYPED_TEST(AttentionKernelWrapperTest, HybridWindowAndCompressedCacheMatchReference) { this->CheckHybrid(true); }

TYPED_TEST(AttentionKernelWrapperTest, HybridCompressedTilesAccumulate) { this->CheckHybrid(true, 1024); }

TYPED_TEST(AttentionKernelWrapperTest, HybridHostOnlyQueryOffsetsMatchReference) {
  this->CheckHybrid(true, kTopk, MetadataSource::kHostQuery);
}

TYPED_TEST(AttentionKernelWrapperTest, HybridRaggedHostOnlyQueryOffsetsMatchReference) {
  this->CheckHybrid(true, kTopk, MetadataSource::kHostQuery, false, true);
}

TYPED_TEST(AttentionKernelWrapperTest, HybridHostOnlyMetadataMatchesReference) {
  this->CheckHybrid(true, kTopk, MetadataSource::kHost);
}

TYPED_TEST(AttentionKernelWrapperTest, HybridDualLaunchFallsBackWhenL3IsFull) {
  if constexpr (!std::is_same_v<TypeParam, xbfloat16_t>) {
    GTEST_SKIP() << "Dual launch uses XB input";
  }
  if (!IsXpuHybridAttentionDualLaunchEnabled()) GTEST_SKIP() << "Dual launch is disabled";
  void* allocation = nullptr;
  ASSERT_EQ(xpu_malloc(&allocation, 60 * 1024 * 1024, XPU_MEM_L3), 0);
  std::unique_ptr<void, decltype(&xpu_free)> l3_pressure(allocation, xpu_free);
  this->CheckHybrid(true);
  EXPECT_EQ(xdnn::pointer_type(xdnn::kXPU3, this->device_->ext->GetHybridAttentionWorkspace()->gathered), xdnn::kGM);
}

TYPED_TEST(AttentionKernelWrapperTest, HybridDualLaunchGraphMatchesReference) {
  if constexpr (!std::is_same_v<TypeParam, xbfloat16_t>) {
    GTEST_SKIP() << "Dual launch uses XB input";
  }
  if (!IsXpuHybridAttentionDualLaunchEnabled()) GTEST_SKIP() << "Dual launch is disabled";
  this->CheckHybrid(true, kTopk, MetadataSource::kHostQuery, true, false, 3);
}

TYPED_TEST(AttentionKernelWrapperTest, HybridDualLaunchReusesSignalsAcrossRingSizes) {
  if constexpr (!std::is_same_v<TypeParam, xbfloat16_t>) {
    GTEST_SKIP() << "Dual launch uses XB input";
  }
  if (!IsXpuHybridAttentionDualLaunchEnabled()) GTEST_SKIP() << "Dual launch is disabled";
  this->CheckHybrid(true, kTopk, MetadataSource::kDevice, false, false, 3);
  this->CheckHybrid(true, 1024, MetadataSource::kDevice, false, false, 3);
  this->CheckHybrid(true, kTopk, MetadataSource::kHostQuery, false, false, 3);
}

}  // namespace
}  // namespace ksana_llm
