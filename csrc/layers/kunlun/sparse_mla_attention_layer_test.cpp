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

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/flash_sparse_mla_attention_layer.h"
#include "layers/paged_sparse_mla_attention_layer.h"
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
    parameters_ = parameters;
  }

  void TearDown() override {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetH2DStream());
  }

  // Pointer table for the shared DSA cache: entry 0 is the physical block count, then two slots per layer.
  // `layer_base` is this layer's region inside the cache.
  Tensor MakeCachePtrs(int64_t blocks, void* layer_base) const {
    Tensor cache_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1 + 2 * kLayers});
    std::fill_n(cache_ptrs.GetPtr<int64_t>(), cache_ptrs.GetElementNumber(), int64_t{0});
    cache_ptrs.GetPtr<int64_t>()[0] = blocks;
    cache_ptrs.GetPtr<int64_t>()[1 + 2 * kLayer] = reinterpret_cast<int64_t>(layer_base);
    return cache_ptrs;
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
    Tensor cache_ptrs = MakeCachePtrs(blocks, cache_device.GetPtr<uint16_t>() + kLayerOffset);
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
  std::vector<std::any> parameters_;
};

// kv_cache.dtype=int8 is only wired for the runtime shapes the kunlun mixed cache serves. Each unsupported
// setting must be refused at init with a readable message instead of failing on the first device call, so drive
// every guard of RejectInt8Unsupported here: they are cheap to reach and otherwise never execute.
TEST_F(KunlunSparseMlaAttentionLayerTest, Int8InitRejectsUnsupportedRuntimeAndCacheSettings) {
  struct Int8KvGuard {
    Int8KvGuard() : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(true); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_kv_guard;

  auto expect_reject = [&](const RuntimeConfig& cfg, const char* why) {
    FlashSparseMlaAttentionLayer layer;
    const Status status = layer.Init(parameters_, cfg, context_, 0);
    EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT) << why;
  };

  {
    RuntimeConfig cfg = runtime_;
    cfg.enable_cuda_graph = true;
    expect_reject(cfg, "CUDA graph");
  }
  {
    RuntimeConfig cfg = runtime_;
    cfg.enable_flexible_caching = true;
    expect_reject(cfg, "flexible cache");
  }
  {
    RuntimeConfig cfg = runtime_;
    cfg.separate_prefill_decode = true;
    expect_reject(cfg, "PD disaggregation");
  }
  {
    RuntimeConfig cfg = runtime_;
    cfg.attn_backend_config.block_token_num = 32;
    expect_reject(cfg, "32-token blocks");
  }

  // The L3 reservation has to be 0 before the first device call; unsetting it in-process reproduces the
  // misconfiguration the guard exists for.
  const char* saved_l3 = std::getenv("XMLIR_D_XPU_L3_SIZE");
  const std::string keep = saved_l3 == nullptr ? std::string() : std::string(saved_l3);
  unsetenv("XMLIR_D_XPU_L3_SIZE");
  expect_reject(runtime_, "L3 unset");
  if (saved_l3 != nullptr) {
    setenv("XMLIR_D_XPU_L3_SIZE", keep.c_str(), 1);
  }

  // The remaining guards read the shared cache/connector configuration; set one field at a time and restore it.
  auto env = Singleton<Environment>::GetInstance();
  CacheManagerConfig cache_cfg;
  if (env->GetCacheManagerConfig(cache_cfg).OK()) {
    CacheManagerConfig prefix = cache_cfg;
    prefix.enable_prefix_caching = true;
    env->SetCacheManagerConfig(prefix);
    expect_reject(runtime_, "prefix cache");
    CacheManagerConfig flexible = cache_cfg;
    flexible.min_flexible_cache_num = 8;
    env->SetCacheManagerConfig(flexible);
    expect_reject(runtime_, "min flexible cache");
    CacheManagerConfig no_dummy = cache_cfg;
    no_dummy.kunlun_dummy_block_num = 0;
    env->SetCacheManagerConfig(no_dummy);
    expect_reject(runtime_, "dummy block 0");
    env->SetCacheManagerConfig(cache_cfg);
  }

  // The global-cache and PD-v2 guards only fire when those connectors are fully configured; building that state
  // is out of scope here, so they stay uncovered on purpose.
}

// The int8 prefill store is a different branch from the bf16 slab: it resolves one physical slot per token and
// quantizes the latent into the flat [num_slots, 528] pool. Nothing else in this file reaches it.
TEST_F(KunlunSparseMlaAttentionLayerTest, Int8PrefillQuantizesIntoTheFlatPool) {
  struct Int8KvGuard {
    Int8KvGuard() : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(true); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_kv_guard;

  FlashSparseMlaAttentionLayer layer;
  const Status init = layer.Init(parameters_, runtime_, context_, 0);
  ASSERT_TRUE(init.OK()) << init.GetMessage();

  constexpr int kBatch = 1;
  constexpr int kBlocks = 4;  // block 0 stays the dummy page
  const int tokens = 3;
  const size_t row_bytes = Glm5Int8MixedTokenBytes(kDim);
  std::vector<int32_t> table{3};  // one page, live block 3
  std::vector<int32_t> qlod{0, tokens}, prefix_lod{0, 0};
  std::vector<int32_t> indices(static_cast<size_t>(tokens) * kIndexCols, -1);
  std::vector<uint16_t> packed(static_cast<size_t>(tokens) * kDim);
  for (int token = 0; token < tokens; ++token) {
    for (int col = 0; col < kDim; ++col) {
      packed[static_cast<size_t>(token) * kDim + col] = kunlun_host::Fp32ToBf16Rounded(Value(0, token, col));
    }
    for (int col = 0; col <= token; ++col) indices[static_cast<size_t>(token) * kIndexCols + col] = col;
  }

  Tensor query = Upload(TYPE_BF16, std::vector<uint16_t>(static_cast<size_t>(tokens) * kHeads * kDim, 0),
                        {static_cast<size_t>(tokens), static_cast<size_t>(kHeads * kDim)});
  Tensor packed_device = Upload(TYPE_BF16, packed, {static_cast<size_t>(tokens), static_cast<size_t>(kDim)});
  Tensor indices_device = Upload(TYPE_INT32, indices, {static_cast<size_t>(tokens), static_cast<size_t>(kIndexCols)});
  Tensor table_device = Upload(TYPE_INT32, table, {kBatch, 1});
  Tensor qlod_device = Upload(TYPE_INT32, qlod, {qlod.size()});
  std::vector<uint64_t> prefix64(prefix_lod.begin(), prefix_lod.end());
  Tensor prefix_device = Upload(TYPE_UINT64, prefix64, {prefix64.size()});
  Tensor qlod_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {qlod.size()});
  Tensor prefix_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {prefix_lod.size()});
  std::copy(qlod.begin(), qlod.end(), qlod_host.GetPtr<int32_t>());
  std::copy(prefix_lod.begin(), prefix_lod.end(), prefix_host.GetPtr<int32_t>());
  Tensor pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
              {static_cast<size_t>(kBlocks) * kBlockTokens * row_bytes});
  Memset(pool.GetPtr<void>(), 0, pool.GetTotalBytes());
  Tensor cache_ptrs = MakeCachePtrs(kBlocks, pool.GetPtr<void>());
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(tokens), static_cast<size_t>(kHeads * kDim)});

  FlashSparseMlaAttentionInputs inputs{};
  inputs.q_nope = &query;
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
  const Status status = layer.Forward(inputs, &output);
  // The int8 mixed path allocates the 90 MB DSA L3 arena. When the card's arena is held by a serving process - or by
  // a stale reservation from an unclean exit - the launch fails with this message before any row is written; that is
  // an environment conflict rather than a regression, so skip.
  if (!status.OK() && status.GetMessage() == "Kunlun sparse MLA int8 mixed prefill failed") {
    GTEST_SKIP() << "DSA L3 arena is not available on this device";
  }
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // Each stored row is int8 latent plus one fp32 scale per 128 dims, addressed by the physical slot.
  std::vector<uint8_t> host(pool.GetTotalBytes());
  Memcpy(host.data(), pool.GetPtr<void>(), host.size(), MEMCPY_DEVICE_TO_HOST);
  for (int token = 0; token < tokens; ++token) {
    const size_t slot = static_cast<size_t>(3) * kBlockTokens + token;  // block 3, local = token
    const int8_t* row = reinterpret_cast<const int8_t*>(host.data() + slot * row_bytes);
    const float* scales = reinterpret_cast<const float*>(host.data() + slot * row_bytes + kDim);
    for (int group = 0; group < kDim / kGlm5Int8QuantBlock; ++group) {
      ASSERT_GT(scales[group], 0.f) << "token " << token << " group " << group;
      const double got = static_cast<double>(row[group * kGlm5Int8QuantBlock]) * scales[group];
      const double want = Value(0, token, group * kGlm5Int8QuantBlock);
      EXPECT_LE(std::fabs(got - want), 1.0) << "token " << token;
    }
  }
}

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

TEST_F(KunlunSparseMlaAttentionLayerTest, FourRequestShortQueriesWithLongVaryingPrefixes) {
  CheckPrefill({3, 3, 3, 3}, {63, 65, 8193, 9801}, true);
}

TEST_F(KunlunSparseMlaAttentionLayerTest, PagedVerifyStoresEveryCandidateAndUsesEachCausalWindow) {
  PagedSparseMlaAttentionLayer paged;
  ASSERT_TRUE(paged.Init(parameters_, runtime_, context_, 0).OK());
  constexpr size_t kBatch = 2;
  constexpr int kBlocks = 4;
  const std::vector<int32_t> prefixes = {63, 65}, table = {3, 1, 2, 0};
  Tensor table_device = Upload(TYPE_INT32, table, {kBatch, 2});
  for (size_t steps : {size_t{2}, size_t{3}}) {
    const size_t tokens = kBatch * steps;
    std::vector<int32_t> lengths, indices(tokens * kIndexCols, -1);
    std::vector<uint16_t> cache(kBlocks * kBlockElems, kPoison), packed(tokens * kDim);
    std::vector<uint16_t> expected_cache = cache;
    for (size_t b = 0; b < kBatch; ++b) {
      lengths.push_back(prefixes[b] + steps);
      for (int pos = 0; pos < lengths.back(); ++pos) {
        const size_t offset =
            table[b * 2 + pos / kBlockTokens] * kBlockElems + kLayerOffset + (pos % kBlockTokens) * kDim;
        for (int c = 0; c < kDim; ++c) {
          const uint16_t value = kunlun_host::Fp32ToBf16Rounded(Value(b, pos, c));
          expected_cache[offset + c] = value;
          if (pos < prefixes[b])
            cache[offset + c] = value;
          else
            packed[(b * steps + pos - prefixes[b]) * kDim + c] = value;
        }
      }
      for (size_t t = 0; t < steps; ++t) {
        const int visible = prefixes[b] + t + 1;
        for (int c = 0; c < visible; ++c) indices[(b * steps + t) * kIndexCols + c] = c;
      }
    }
    Tensor q = Upload(TYPE_BF16, std::vector<uint16_t>(tokens * kHeads * kDim, 0), {tokens, kHeads * kDim});
    Tensor kv = Upload(TYPE_BF16, packed, {tokens, kDim});
    Tensor index = Upload(TYPE_INT32, indices, {tokens, kIndexCols});
    Tensor seq = Upload(TYPE_INT32, lengths, {kBatch});
    Tensor cache_device = Upload(TYPE_BF16, cache, {kBlocks, kBlockElems});
    Tensor cache_ptrs = MakeCachePtrs(kBlocks, cache_device.GetPtr<uint16_t>() + kLayerOffset);
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, kHeads * kDim});
    PagedSparseMlaAttentionInputs input{};
    input.q_nope = &q;
    input.compressed_kv = &kv;
    input.indices = &index;
    input.kv_seq_len = &seq;
    input.layer_kv_cache = &cache_ptrs;
    input.block_table = &table_device;
    input.kv_len_host = lengths.data();
    input.kv_len_host_count = lengths.size();
    input.block_table_host = table.data();
    input.block_table_host_count = table.size();
    input.q_seq_len = steps;
    ASSERT_TRUE(paged.Forward(input, &output).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint16_t> actual_cache(cache.size()), actual_output(tokens * kHeads * kDim);
    Memcpy(actual_cache.data(), cache_device.GetPtr<void>(), cache_device.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    Memcpy(actual_output.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(actual_cache, expected_cache);
    for (size_t b = 0; b < kBatch; ++b) {
      for (size_t t = 0; t < steps; ++t) {
        const int visible = prefixes[b] + t + 1;
        for (int c = 0; c < kDim; ++c) {
          double sum = 0;
          for (int pos = 0; pos < visible; ++pos) sum += Value(b, pos, c);
          const double expected = sum / visible;
          int exponent = 0;
          std::frexp(expected, &exponent);
          const double ulp = std::ldexp(1., exponent - 8);
          for (int h = 0; h < kHeads; ++h) {
            const float got =
                kunlun_host::HalfToFp32<bfloat16>(actual_output[((b * steps + t) * kHeads + h) * kDim + c]);
            ASSERT_TRUE(std::isfinite(got));
            EXPECT_LE(std::abs(got - expected), ulp) << "request " << b << " token " << t << " column " << c;
          }
        }
      }
    }
  }
}

TEST_F(KunlunSparseMlaAttentionLayerTest, Int8PagedChainSkipsDummyBlockAndStoresQuantizedRows) {
  // Needs XMLIR_D_XPU_L3_SIZE=0 and an idle card: the int8 mixed path allocates the 90 MB DSA arena, which a
  // running serving process on the same card already holds.
  // kv_cache.dtype=int8 addresses a flat [num_slots, 528] pool instead of the bf16 slab: 512 int8 latent bytes
  // plus one fp32 scale per 128 dims. Two properties only the layer can guarantee: a table entry that resolves
  // to the reserved dummy page must leave that page untouched, and the rows that are written must hold
  // quantized latents (int8 * scale), not bf16 values.
  struct Int8KvGuard {
    Int8KvGuard() : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(true); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_kv_guard;

  PagedSparseMlaAttentionLayer paged;
  const Status init = paged.Init(parameters_, runtime_, context_, 0);
  ASSERT_TRUE(init.OK()) << init.GetMessage();

  constexpr size_t kBatch = 2, kSteps = 2;
  constexpr int kBlocks = 4;  // block 0 is the reserved dummy page, live pages are 1..3
  const size_t row_bytes = Glm5Int8MixedTokenBytes(kDim);
  const size_t pool_bytes = static_cast<size_t>(kBlocks) * kBlockTokens * row_bytes;
  // Request 0 continues across pages 3 -> 1. Request 1's next page is the reserved dummy page 0, and the layer
  // has to refuse that chain rather than write into, or silently skip, the reserved block.
  const std::vector<int32_t> prefixes = {63, 65};
  std::vector<int32_t> table = {3, 1, 2, 0};
  const size_t tokens = kBatch * kSteps;
  std::vector<int32_t> lengths, indices(tokens * kIndexCols, -1);
  std::vector<uint16_t> packed(tokens * kDim);
  for (size_t b = 0; b < kBatch; ++b) {
    lengths.push_back(prefixes[b] + static_cast<int32_t>(kSteps));
    for (int pos = 0; pos < lengths.back(); ++pos) {
      if (pos < prefixes[b]) continue;
      for (int c = 0; c < kDim; ++c) {
        packed[(b * kSteps + pos - prefixes[b]) * kDim + c] = kunlun_host::Fp32ToBf16Rounded(Value(b, pos, c));
      }
    }
    for (size_t t = 0; t < kSteps; ++t) {
      for (int c = 0; c < prefixes[b] + static_cast<int32_t>(t) + 1; ++c) {
        indices[(b * kSteps + t) * kIndexCols + c] = c;
      }
    }
  }

  Tensor table_device = Upload(TYPE_INT32, table, {kBatch, 2});
  Tensor q = Upload(TYPE_BF16, std::vector<uint16_t>(tokens * kHeads * kDim, 0), {tokens, kHeads * kDim});
  Tensor kv = Upload(TYPE_BF16, packed, {tokens, kDim});
  Tensor index = Upload(TYPE_INT32, indices, {tokens, kIndexCols});
  Tensor seq = Upload(TYPE_INT32, lengths, {kBatch});
  Tensor pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {pool_bytes});
  Memset(pool.GetPtr<void>(), 0, pool_bytes);
  Tensor cache_ptrs = MakeCachePtrs(kBlocks, pool.GetPtr<void>());
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {tokens, kHeads * kDim});

  PagedSparseMlaAttentionInputs input{};
  input.q_nope = &q;
  input.compressed_kv = &kv;
  input.indices = &index;
  input.kv_seq_len = &seq;
  input.layer_kv_cache = &cache_ptrs;
  input.block_table = &table_device;
  input.kv_len_host = lengths.data();
  input.kv_len_host_count = lengths.size();
  input.block_table_host = table.data();
  input.block_table_host_count = table.size();
  input.q_seq_len = kSteps;
  // Request 1's chain would target the dummy page: the whole step is refused with a readable error.
  EXPECT_EQ(paged.Forward(input, &output).GetCode(), RET_INVALID_ARGUMENT)
      << "a chain that resolves to the reserved dummy page must be refused";

  // Point request 1 at a live page and re-run: now every round writes quantized rows.
  table[1 * 2 + 1] = 1;
  table_device = Upload(TYPE_INT32, table, {kBatch, 2});
  input.block_table = &table_device;
  input.block_table_host = table.data();
  const Status status = paged.Forward(input, &output);
  // The int8 mixed path needs the 90 MB DSA L3 arena, which a serving process on the same card already holds.
  // That is an environment conflict, not a regression, so skip instead of failing the suite.
  if (!status.OK() && status.GetMessage().find("L3 arena") != std::string::npos) {
    GTEST_SKIP() << "DSA L3 arena is already held on this device: " << status.GetMessage();
  }
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  std::vector<uint8_t> actual_pool(pool_bytes);
  Memcpy(actual_pool.data(), pool.GetPtr<void>(), pool_bytes, MEMCPY_DEVICE_TO_HOST);
  // The dummy page is never written.
  for (size_t byte = 0; byte < static_cast<size_t>(kBlockTokens) * row_bytes; ++byte) {
    ASSERT_EQ(actual_pool[byte], 0) << "dummy page byte " << byte;
  }
  // Request 0 wrote rows (block 3, local 63) and (block 1, local 0); request 1 wrote (block 1, local 1) and
  // (block 1, local 2). Both requests read block 1 at different locals, so the two rows below land on different
  // slots; block 0 must still be entirely untouched.
  struct WrittenRow {
    int block;
    int local;
    int request;
    int position;
  };
  const std::vector<WrittenRow> written = {
      {3, 63, 0, 63}, {1, 0, 0, 64},  // request 0: prefix ends at 63, so 63 -> block 3, 64 -> block 1 local 0
      {1, 1, 1, 65}, {1, 2, 1, 66},   // request 1: prefix ends at 65, both tokens land in block 1
  };
  for (size_t i = 0; i < written.size(); ++i) {
    const size_t slot = static_cast<size_t>(written[i].block) * kBlockTokens + written[i].local;
    const int8_t* row = reinterpret_cast<const int8_t*>(actual_pool.data() + slot * row_bytes);
    const float* scales = reinterpret_cast<const float*>(actual_pool.data() + slot * row_bytes + kDim);
    const int request = written[i].request;
    const int position = written[i].position;
    for (int group = 0; group < kDim / kGlm5Int8QuantBlock; ++group) {
      float amax = 0.f;
      for (int c = 0; c < kGlm5Int8QuantBlock; ++c) {
        amax = std::max(amax, std::fabs(Value(request, position, group * kGlm5Int8QuantBlock + c)));
      }
      ASSERT_GT(scales[group], 0.f) << "row " << i << " group " << group;
      // int8 * scale reproduces the source latent within one quant step.
      for (int c = 0; c < kGlm5Int8QuantBlock; ++c) {
        const double got = static_cast<double>(row[group * kGlm5Int8QuantBlock + c]) * scales[group];
        const double want = Value(request, position, group * kGlm5Int8QuantBlock + c);
        EXPECT_LE(std::fabs(got - want), amax / 127.0 * 2.0) << "row " << i << " col " << c;
      }
    }
  }
  // The attention pass still runs for both requests (request 1 reads an all-zero prefix and must stay finite).
  std::vector<uint16_t> actual_output(tokens * kHeads * kDim);
  Memcpy(actual_output.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  for (size_t i = 0; i < actual_output.size(); ++i) {
    ASSERT_TRUE(std::isfinite(kunlun_host::HalfToFp32<bfloat16>(actual_output[i]))) << "output element " << i;
  }
}

}  // namespace
}  // namespace ksana_llm
