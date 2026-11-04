/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Test the actual sparse MLA prefill layer, not just its SDK/kernel wrappers.
// Synthetic BF16 tensors need no model weights or serving process. Q=0 makes
// softmax uniform over active columns, giving an independent CPU reference.

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr int kHeads = 16, kDim = 512, kIndexCols = 2052, kBlockTokens = 64;
constexpr int kLayer = 1, kLayers = 2, kBlockBytes = 813824;
constexpr int kBlockElems = kBlockBytes / sizeof(uint16_t);
constexpr int kLayerOffset = kBlockTokens * kDim + 128;
constexpr uint16_t kPoison = 0x7fc1;

class KunlunSparseMlaAttentionLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 8, nullptr);
    runtime_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime_.inter_data_type = TYPE_BF16;
    runtime_.max_step_token_num = 4096;
    runtime_.max_batch_size = 8;
    runtime_.max_seq_len = 8192;
    runtime_.attn_backend_config.block_token_num = kBlockTokens;
    runtime_.attn_backend_config.block_size = kBlockBytes;
    const std::vector<std::any> parameters{QUANT_NONE,
                                           1e-5f,
                                           false,
                                           kLayer,
                                           kLayers,
                                           8192,
                                           kHeads,
                                           1,
                                           uint32_t{kDim},
                                           kHeads * kDim,
                                           size_t{1},
                                           TYPE_BF16,
                                           1.f,
                                           1.f,
                                           uint32_t{0},
                                           10000.f,
                                           uint32_t{0},
                                           uint32_t{kDim},
                                           uint32_t{64},
                                           uint32_t{kDim},
                                           uint32_t{kDim},
                                           false,
                                           NO_ROPE,
                                           static_cast<void*>(nullptr),
                                           RoPEScalingFactor{},
                                           size_t{8},
                                           size_t{0},
                                           1.f / std::sqrt(static_cast<float>(kDim)),
                                           size_t{0}};
    const Status status = layer_.Init(parameters, runtime_, context_, 0);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    EXPECT_EQ(layer_.GetWorkspaceSize(), 0u);
  }

  void TearDown() override {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetH2DStream());
  }

  template <typename T>
  Tensor Upload(DataType dtype, const std::vector<T>& values, const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  static float Value(int request, int position, int column = 0) {
    return 0.5f + 2.f * request + (position % 13) / 16.f + (column % 5) / 32.f;
  }

  void CheckPrefill(const std::vector<int32_t>& query_lengths, const std::vector<int32_t>& prefixes,
                    bool reverse_pages) {
    ASSERT_EQ(query_lengths.size(), prefixes.size());
    const size_t batch = query_lengths.size();
    std::vector<int32_t> qlod{0}, prefix_lod{0}, pages_per_request;
    int total_pages = 0;
    for (size_t request = 0; request < batch; ++request) {
      qlod.push_back(qlod.back() + query_lengths[request]);
      prefix_lod.push_back(prefix_lod.back() + prefixes[request]);
      const int pages = (prefixes[request] + query_lengths[request] + kBlockTokens - 1) / kBlockTokens;
      pages_per_request.push_back(pages);
      total_pages += pages;
    }
    const int table_cols = *std::max_element(pages_per_request.begin(), pages_per_request.end());
    const int blocks = 2 * total_pages + 5;
    const size_t tokens = static_cast<size_t>(qlod.back());
    std::vector<int32_t> table(batch * table_cols, -1), indices(tokens * kIndexCols, -1);
    std::vector<uint16_t> cache(static_cast<size_t>(blocks) * kBlockElems, kPoison);
    std::vector<uint16_t> expected_cache = cache;
    std::vector<uint16_t> query(tokens * kHeads * kDim, 0), packed(tokens * kDim);
    int physical_page = 0;
    for (size_t request = 0; request < batch; ++request) {
      for (int page = 0; page < pages_per_request[request]; ++page, ++physical_page) {
        table[request * table_cols + page] = reverse_pages ? blocks - 1 - 2 * physical_page : 1 + 2 * physical_page;
      }
      const int length = prefixes[request] + query_lengths[request];
      for (int position = 0; position < length; ++position) {
        const int block = table[request * table_cols + position / kBlockTokens];
        const size_t offset =
            static_cast<size_t>(block) * kBlockElems + kLayerOffset + (position % kBlockTokens) * kDim;
        for (int col = 0; col < kDim; ++col) {
          const uint16_t bits = kunlun_host::Fp32ToBf16Rounded(Value(request, position, col));
          expected_cache[offset + col] = bits;
          if (position < prefixes[request]) {
            cache[offset + col] = bits;
          } else {
            packed[(qlod[request] + position - prefixes[request]) * kDim + col] = bits;
          }
        }
      }
      for (int token = 0; token < query_lengths[request]; ++token) {
        const size_t row = static_cast<size_t>(qlod[request] + token);
        const int causal_length = prefixes[request] + token + 1;
        for (int col = 0; col < std::min(causal_length, 2048); ++col) indices[row * kIndexCols + col] = col;
        if (causal_length > 2048) {
          for (int tail = 0; tail < causal_length % 4; ++tail) {
            indices[row * kIndexCols + 2048 + tail] = causal_length - causal_length % 4 + tail;
          }
        }
      }
    }

    Tensor query_device = Upload(TYPE_BF16, query, {tokens, kHeads * kDim});
    Tensor packed_device = Upload(TYPE_BF16, packed, {tokens, kDim});
    Tensor indices_device = Upload(TYPE_INT32, indices, {tokens, kIndexCols});
    Tensor table_device = Upload(TYPE_INT32, table, {batch, static_cast<size_t>(table_cols)});
    Tensor cache_device = Upload(TYPE_BF16, cache, {static_cast<size_t>(blocks), kBlockElems});
    Tensor qlod_device = Upload(TYPE_INT32, qlod, {qlod.size()});
    std::vector<uint64_t> prefix64(prefix_lod.begin(), prefix_lod.end());
    Tensor prefix_device = Upload(TYPE_UINT64, prefix64, {prefix64.size()});
    Tensor qlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {qlod.size()});
    Tensor prefix_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {prefix_lod.size()});
    std::copy(qlod.begin(), qlod.end(), qlod_host.GetPtr<int32_t>());
    std::copy(prefix_lod.begin(), prefix_lod.end(), prefix_host.GetPtr<int32_t>());
    Tensor cache_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1 + 2 * kLayers});
    std::fill_n(cache_ptrs.GetPtr<int64_t>(), cache_ptrs.GetElementNumber(), int64_t{0});
    cache_ptrs.GetPtr<int64_t>()[0] = blocks;
    cache_ptrs.GetPtr<int64_t>()[1 + 2 * kLayer] =
        reinterpret_cast<int64_t>(cache_device.GetPtr<uint16_t>() + kLayerOffset);
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, kHeads * kDim});
    MemsetAsync(output.GetPtr<void>(), 0x7f, output.GetTotalBytes(), context_->device->GetPrimaryComputeStream());

    FlashSparseMlaAttentionInputs inputs{};
    inputs.q_nope = &query_device;
    inputs.compressed_kv = &packed_device;
    inputs.indices = &indices_device;
    inputs.layer_kv_cache = &cache_ptrs;
    inputs.block_table = &table_device;
    inputs.block_table_host = table.data();
    inputs.block_table_host_count = table.size();
    inputs.qlod_host = &qlod_host;
    inputs.qlod_device = &qlod_device;
    inputs.prefix_host = &prefix_host;
    inputs.prefix_offsets = &prefix_device;
    const Status status = layer_.Forward(inputs, &output);
    ASSERT_TRUE(status.OK()) << status.GetMessage();
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    std::vector<uint16_t> actual_cache(cache.size()), actual_output(query.size());
    Memcpy(actual_cache.data(), cache_device.GetPtr<void>(), cache_device.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(actual_output.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    // New latents start as NaNs in cache, while prefixes, other layers and gaps
    // must remain untouched. A full bitwise comparison checks all those regions.
    EXPECT_EQ(actual_cache, expected_cache);
    std::vector<int32_t> unchanged(indices.size());
    Memcpy(unchanged.data(), indices_device.GetPtr<void>(), indices_device.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(unchanged, indices);
    for (size_t request = 0; request < batch; ++request) {
      for (int token = 0; token < query_lengths[request]; ++token) {
        const size_t row = static_cast<size_t>(qlod[request] + token);
        const int causal_length = prefixes[request] + token + 1;
        const int active = std::min(causal_length, kIndexCols);
        double sum = 0.;
        int valid = 0;
        for (int lane = 0; lane < active; ++lane) {
          const int pos = indices[row * kIndexCols + lane];
          if (pos >= 0 && pos < causal_length) {
            sum += Value(request, pos);
            ++valid;
          }
        }
        bool finite = true;
        double max_ulps = 0.;
        for (int col = 0; col < kDim; ++col) {
          const double expected = (sum + valid * (col % 5) / 32.) / active;
          int exponent = 0;
          std::frexp(expected, &exponent);
          const double ulp = std::ldexp(1., exponent - 8);
          for (int head = 0; head < kHeads; ++head) {
            const float actual = kunlun_host::HalfToFp32<bfloat16>(actual_output[(row * kHeads + head) * kDim + col]);
            finite = finite && std::isfinite(actual);
            max_ulps = std::max(max_ulps, std::abs(static_cast<double>(actual) - expected) / ulp);
          }
        }
        ASSERT_TRUE(finite) << "request=" << request << " token=" << token;
        // One BF16 storage step, not a blanket relative tolerance.
        EXPECT_LE(max_ulps, 1.) << "request=" << request << " token=" << token;
      }
    }
  }

  std::shared_ptr<Context> context_;
  RuntimeConfig runtime_{};
  FlashSparseMlaAttentionLayer layer_;
};

TEST_F(KunlunSparseMlaAttentionLayerTest, PrefixFreeRaggedPrefillStoresAndAttends) {
  CheckPrefill({65, 3}, {0, 0}, false);
  ASSERT_FALSE(HasFatalFailure());
  CheckPrefill({129, 17}, {0, 0}, true);
}

TEST_F(KunlunSparseMlaAttentionLayerTest, ContinuationCrossesPagesAndReadsPrefix) {
  CheckPrefill({5, 3}, {63, 128}, true);
  ASSERT_FALSE(HasFatalFailure());
  CheckPrefill({7, 5}, {65, 129}, false);
}

TEST_F(KunlunSparseMlaAttentionLayerTest, MixedPrefixesKeepRequestsSeparate) {
  CheckPrefill({4, 5, 3}, {0, 1, 64}, true);
}

TEST_F(KunlunSparseMlaAttentionLayerTest, LongPrefillCoversSideStreamAndZeroPadding) {
  CheckPrefill({2112}, {0}, true);
}

}  // namespace
}  // namespace ksana_llm
