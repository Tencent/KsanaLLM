/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
#  include "csrc/kernels/nvidia/attention_meta/prepare_dsv4_mqa_meta.h"
#  include "csrc/kernels/nvidia/dsv4_sparse_idx/dsv4_sparse_idx.h"
#endif
#include <memory>
#include <stdexcept>
#include <vector>

#include "configure/env_setup.h"
#include "gtest/gtest.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_builder.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_mqa_builder.h"
#include "runtime/forward_request.h"

namespace ksana_llm {

TEST(Sm120SwaMetadataReuseTest, ProductionPagedBuilderReusesEveryVerifyRow) {
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
  SetupDefaultRuntimeEnv();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  auto context = std::make_shared<Context>();
  context->device = std::make_shared<DeviceContext>(1);
  if (context->device->ext->GetComputeCapacity() != 120) GTEST_SKIP() << "Requires SM120";
  const auto stream = context->device->GetH2DStream().Get();
  BaseModelConfig model;
  DsparkConfig draft;
  draft.dspark_block_size = 5;
  model.dspark = &draft;
  RuntimeConfig runtime;
  std::vector<std::string> types;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> offsets;
  Event event;
  AttentionBuilderConfig config{.model_config = model,
                                .runtime_config = runtime,
                                .kv_cache_types = types,
                                .kv_cache_layer_offsets = offsets,
                                .context = context,
                                .kvcache_offset_event = event,
                                .rotary_embedding_event = event};
  auto allocate = [](std::vector<size_t> shape, DataType dtype = TYPE_INT32) {
    return Tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  };
  MqaSharedAttentionMeta shared;
  shared.block_token_num = 256;
  shared.swa_block_size = 584 * 256;
  shared.per_layer_swa_block_size = shared.swa_block_size;
  shared.swa_buffer_num_blocks = 8;
  shared.swa_cache_buffer = allocate({8ul * shared.swa_block_size}, TYPE_UINT8);
  shared.raw_out_loc_tensor = allocate({16});
  shared.swa_block_indices_tensor = allocate({16 * 192});
  shared.c128_block_indices_tensor = allocate({16 * 64});
  shared.c128_topk_lengths_tensor = allocate({16});
  shared.sm120_swa_indices_tensor = allocate({16 * 192});
  shared.sm120_swa_lengths_tensor = allocate({16});
  shared.reuse_sm120_swa_metadata = true;
  shared.cu_extend_lens_tensor = allocate({2});
  shared.cu_prefix_lens_tensor = allocate({2});
  shared.swa_prefix_tail_block_indices_tensor = allocate({128});
  shared.swa_pre_copy_src_tensor = allocate({8}, TYPE_INT64);
  shared.swa_pre_copy_dst_tensor = allocate({8}, TYPE_INT64);
  shared.swa_post_copy_src_tensor = allocate({8}, TYPE_INT64);
  shared.swa_post_copy_dst_tensor = allocate({8}, TYPE_INT64);
  shared.c4_num_splits_tensor = allocate({32});
  shared.c128_num_splits_tensor = allocate({32});
  for (size_t q_seq_len = 1; q_seq_len <= 6; ++q_seq_len) {
    shared.c4_tile_scheduler_metadatas.push_back(allocate({1, 1, 1}));
    shared.c128_tile_scheduler_metadatas.push_back(allocate({1, 1, 1}));
  }
  shared.layer_num_on_node = 1;
  shared.layer_swa_kv_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  shared.layer_tail_attn_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
  shared.layer_tail_indexer_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
  shared.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[2] = 0;
  shared.layer_tail_attn_cache_ptr_tensor.GetPtr<int64_t>()[1] = 0;
  shared.layer_tail_indexer_cache_ptr_tensor.GetPtr<int64_t>()[1] = 0;
  Tensor pool = allocate({2ul * shared.swa_block_size}, TYPE_UINT8);
  ASSERT_TRUE(shared.ResolveSwaBasePointers(pool.GetPtr<void>(), 2).OK());
  auto* prepared_base = shared.sm120_swa_indices_tensor.GetPtr<int32_t>();
  auto* length_base = shared.sm120_swa_lengths_tensor.GetPtr<int32_t>();
  for (bool noncausal : {false, true}) {
    shared.ResetCursor();
    config.run_mode = noncausal ? RunMode::kDSpark : RunMode::kMain;
    size_t row_cursor = 0, index_cursor = 0;
    std::array<ForwardRequest, 2> requests;
    for (size_t group = 0; group < 2; ++group) {
      SCOPED_TRACE(::testing::Message() << "noncausal=" << noncausal << " group=" << group);
      const size_t rows = group == 0 ? 3 : 5, width = noncausal ? 192 : 128;
      auto& req = requests[group];
      req.forwarding_tokens = std::make_shared<std::vector<int>>(5 + rows);
      req.kv_cached_token_num = 5;
      // Contiguous requests address the pool directly; give each group its own physical block.
      req.swa_kv_cache_blocks = {static_cast<int>(group)};
      req.swa_kv_cache_block_idx_offsets = {0};
      req.swa_block_base_addr = pool.GetPtr<void>();
      PagedAttentionMeta paged;
      paged.dp_reqs = {&req};
      paged.q_seq_len = rows;
      paged.total_dp_input_ids_len = rows;
      paged.block_table = allocate({1, 1});
      const int32_t block_id = static_cast<int32_t>(group);
      ASSERT_EQ(cudaMemcpyAsync(paged.block_table.GetPtr<void>(), &block_id, sizeof(block_id), cudaMemcpyHostToDevice,
                                stream),
                cudaSuccess);
      MqaAttentionMeta meta;
      PrepareMqaPaged(meta, shared, paged, config);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      ASSERT_EQ(meta.sm120_swa_indices_tensor.shape, (std::vector<size_t>{rows, width}));
      ASSERT_EQ(meta.sm120_swa_lengths_tensor.shape, (std::vector<size_t>{rows}));
      for (size_t split = 0; split < rows; ++split) {
        const auto indices_view = meta.sm120_swa_indices_tensor.GetView({1, width}, split * width);
        const auto length_view = meta.sm120_swa_lengths_tensor.GetView({1}, split);
        EXPECT_EQ(indices_view.GetPtr<int32_t>(), prepared_base + index_cursor + split * width);
        EXPECT_EQ(length_view.GetPtr<int32_t>(), length_base + row_cursor + split);
        const size_t valid = noncausal ? 5 + rows : 6 + split;
        std::vector<int32_t> indices(width);
        int32_t length = -1;
        ASSERT_EQ(
            cudaMemcpy(indices.data(), indices_view.GetPtr<void>(), width * sizeof(int32_t), cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&length, length_view.GetPtr<void>(), sizeof(length), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(length, valid);
        for (size_t i = 0; i < width; ++i)
          EXPECT_EQ(indices[i], i < valid ? static_cast<int32_t>(group * 256 + i) : -1);
        EXPECT_EQ(shared.raw_out_loc_tensor.shape[0], row_cursor + rows);
        EXPECT_EQ(shared.swa_block_indices_tensor.shape[0], index_cursor + rows * width);
      }
      row_cursor += rows;
      index_cursor += rows * width;
    }
  }
#else
  GTEST_SKIP() << "Requires SM120";
#endif
}

// Actual preparation + D2D + compaction primitives; no mock GPU kernel.
TEST(Sm120SwaMetadataReuseTest, MixedGroupsKeepSourceAndMatchWindowReference) {
#if (defined(HAS_SM120) || defined(HAS_SM120A)) && defined(ENABLE_CUDA)
  int count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count == 0) GTEST_SKIP() << "CUDA unavailable";
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
  if (properties.major != 12) GTEST_SKIP() << "SM120 metadata candidate";
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  constexpr int kSwa = 128, sentinel = -777;
  int repeats = 0;
  if (const char* value = std::getenv("KLLM_SWA_BENCH_ITERS")) repeats = std::max(0, std::atoi(value));
  struct Group {
    std::vector<int> lens, prefix;
    bool flash, noncausal;
    int width, rows, max_extend;
    size_t row_offset, index_offset;
    Tensor cu_extend, cu_prefix, table, raw, tail;
    MqaAttentionMeta meta;
    std::vector<int32_t> expected_source, expected_compacted, expected_lengths;
  };
  // Reuse one allocation through changed group order and width128/192 generations.
  constexpr size_t max_rows = 9000, max_indices = max_rows * 192;
  Tensor source_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_indices + 2});
  MqaSharedAttentionMeta shared;
  shared.sm120_swa_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_indices + 2});
  shared.sm120_swa_lengths_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_rows + 2});
  auto upload = [&](const std::vector<int32_t>& values) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {values.size()});
    EXPECT_EQ(cudaMemcpy(tensor.GetPtr<void>(), values.data(), values.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    return tensor;
  };
  for (int page : {128, 256}) {
    for (int generation : {0, 1}) {
      for (int flash_rows : {72, 8192}) {
        SCOPED_TRACE(::testing::Message()
                     << "page=" << page << " generation=" << generation << " flash=" << flash_rows);
        std::vector<Group> groups;
        groups.push_back(Group{{flash_rows - 7, 7}, {0, 257 + generation}, true, false});
        for (int next_n : {7, 5, 2, 1}) {
          groups.push_back(Group{{next_n, next_n}, {127 + generation, 511 - generation}, false, generation == 1});
        }
        if (generation == 1) std::reverse(groups.begin(), groups.end());
        size_t row_cursor = 0, index_cursor = 0;
        std::vector<int32_t> expected_all_source;
        for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
          auto& group = groups[group_index];
          group.width = group.noncausal ? 192 : kSwa;
          group.rows = group.lens[0] + group.lens[1];
          group.max_extend = std::max(group.lens[0], group.lens[1]);
          group.row_offset = row_cursor;
          group.index_offset = index_cursor;
          std::vector<int32_t> extend{0, group.lens[0], group.rows};
          std::vector<int32_t> prefix{0, group.prefix[0], group.prefix[0] + group.prefix[1]};
          std::vector<int32_t> table(2 * 80, -1), raw(group.rows), tail(2 * kSwa, -1);
          auto position = [&](int request, int logical) {
            if (logical < 0) return -1;
            const int logical_page = logical / page;
            // Non-contiguous IDs and an interior invalid slot in historical prefix data.
            const int physical_page = 3 + logical_page * 5 + request * 97 + static_cast<int>(group_index) * 197;
            return physical_page * page + logical % page;
          };
          for (int request = 0; request < 2; ++request) {
            for (int block = 0; block < 80; ++block)
              table[request * 80 + block] = position(request, block * page) / page;
            for (int i = 0; i < group.lens[request]; ++i)
              raw[extend[request] + i] = position(request, group.prefix[request] + i);
            for (int i = 0; i < 127; ++i) {
              const int logical = group.prefix[request] - 127 + i;
              tail[request * kSwa + i] = logical >= 0 && logical % 31 != 0 ? position(request, logical) : -1;
            }
            for (int local = 0; local < group.lens[request]; ++local) {
              std::vector<int32_t> window;
              // Independent sequence definition: historical tail followed by this suffix.
              if (group.noncausal) {
                window.insert(window.end(), tail.begin() + request * kSwa, tail.begin() + request * kSwa + 127);
                window.insert(window.end(), raw.begin() + extend[request], raw.begin() + extend[request + 1]);
                window.resize(group.width, -1);
              } else {
                const int first = std::max(0, local - 127);
                if (local < 127) {
                  window.insert(window.end(), tail.begin() + request * kSwa + local,
                                tail.begin() + request * kSwa + 127);
                }
                window.insert(window.end(), raw.begin() + extend[request] + first,
                              raw.begin() + extend[request] + local + 1);
              }
              ASSERT_EQ(window.size(), static_cast<size_t>(group.width));
              group.expected_source.insert(group.expected_source.end(), window.begin(), window.end());
              std::vector<int32_t> compacted;
              std::copy_if(window.begin(), window.end(), std::back_inserter(compacted),
                           [](int32_t v) { return v >= 0; });
              group.expected_lengths.push_back(compacted.size());
              compacted.resize(group.width, -1);
              group.expected_compacted.insert(group.expected_compacted.end(), compacted.begin(), compacted.end());
            }
          }
          group.cu_extend = upload(extend);
          group.cu_prefix = upload(prefix);
          group.table = upload(table);
          group.raw = upload(raw);
          group.tail = upload(tail);
          group.meta.swa_block_indices_tensor =
              source_indices.GetView({static_cast<size_t>(group.rows), static_cast<size_t>(group.width)}, index_cursor);
          group.meta.sm120_swa_indices_tensor =
              shared.sm120_swa_indices_tensor.GetView(group.meta.swa_block_indices_tensor.shape, index_cursor);
          group.meta.sm120_swa_lengths_tensor =
              shared.sm120_swa_lengths_tensor.GetView({static_cast<size_t>(group.rows)}, row_cursor);
          row_cursor += group.rows;
          index_cursor += group.rows * group.width;
          ASSERT_LE(row_cursor, max_rows);
          ASSERT_LE(index_cursor, max_indices);
          expected_all_source.insert(expected_all_source.end(), group.expected_source.begin(),
                                     group.expected_source.end());
        }
        auto run_chain = [&](bool reuse, int layers) {
          // Preparation is always once per group; only the per-layer adapter is eliminated.
          for (auto& group : groups) {
            llm_kernels::nvidia::InvokePrepareDsv4MqaMeta(
                group.cu_extend.GetPtr<int32_t>(), group.cu_prefix.GetPtr<int32_t>(), group.table.GetPtr<int32_t>(),
                group.raw.GetPtr<int32_t>(), group.tail.GetPtr<int32_t>(), 2, page, 80, group.max_extend,
                group.meta.swa_block_indices_tensor.GetPtr<int32_t>(), nullptr, nullptr, nullptr, group.width, 0,
                group.flash, group.noncausal, 1, stream);
          }
          for (int layer = 0; layer < (reuse ? 1 : layers); ++layer) {
            for (auto& group : groups) {
              EXPECT_EQ(
                  cudaMemcpyAsync(group.meta.sm120_swa_indices_tensor.GetPtr<void>(),
                                  group.meta.swa_block_indices_tensor.GetPtr<void>(),
                                  group.expected_source.size() * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream),
                  cudaSuccess);
              llm_kernels::nvidia::ConvertSwaIndicesToPrefixValid(
                  group.meta.sm120_swa_indices_tensor.GetPtr<int32_t>(), group.rows, group.width,
                  group.meta.sm120_swa_lengths_tensor.GetPtr<int32_t>(), stream);
            }
          }
        };
        std::vector<int32_t> initial_indices(max_indices + 2, sentinel), initial_lengths(max_rows + 2, sentinel);
        ASSERT_EQ(cudaMemcpy(shared.sm120_swa_indices_tensor.GetPtr<void>(), initial_indices.data(),
                             initial_indices.size() * 4, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(shared.sm120_swa_lengths_tensor.GetPtr<void>(), initial_lengths.data(),
                             initial_lengths.size() * 4, cudaMemcpyHostToDevice),
                  cudaSuccess);
        run_chain(true, 48);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<int32_t> actual_indices(max_indices + 2), actual_lengths(max_rows + 2), actual_source(index_cursor);
        ASSERT_EQ(cudaMemcpy(actual_indices.data(), shared.sm120_swa_indices_tensor.GetPtr<void>(),
                             actual_indices.size() * 4, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual_lengths.data(), shared.sm120_swa_lengths_tensor.GetPtr<void>(),
                             actual_lengths.size() * 4, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual_source.data(), source_indices.GetPtr<void>(), actual_source.size() * 4,
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(actual_source, expected_all_source);
        for (const auto& group : groups) {
          EXPECT_TRUE(std::equal(group.expected_compacted.begin(), group.expected_compacted.end(),
                                 actual_indices.begin() + group.index_offset));
          EXPECT_TRUE(std::equal(group.expected_lengths.begin(), group.expected_lengths.end(),
                                 actual_lengths.begin() + group.row_offset));
        }
        EXPECT_TRUE(std::all_of(actual_indices.begin() + index_cursor, actual_indices.end(),
                                [](int32_t v) { return v == sentinel; }));
        EXPECT_TRUE(std::all_of(actual_lengths.begin() + row_cursor, actual_lengths.end(),
                                [](int32_t v) { return v == sentinel; }));
        const auto reused_indices = actual_indices, reused_lengths = actual_lengths;
        run_chain(false, 48);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual_indices.data(), shared.sm120_swa_indices_tensor.GetPtr<void>(),
                             actual_indices.size() * 4, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual_lengths.data(), shared.sm120_swa_lengths_tensor.GetPtr<void>(),
                             actual_lengths.size() * 4, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(actual_indices, reused_indices);
        EXPECT_EQ(actual_lengths, reused_lengths);
        if (repeats > 0) {
          for (int layers : {1, 8, 48}) {
            for (bool reuse : {false, true}) {
              for (int i = 0; i < 5; ++i) run_chain(reuse, layers);
              ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
              cudaEvent_t begin, end;
              ASSERT_EQ(cudaEventCreate(&begin), cudaSuccess);
              ASSERT_EQ(cudaEventCreate(&end), cudaSuccess);
              const auto host_begin = std::chrono::steady_clock::now();
              ASSERT_EQ(cudaEventRecord(begin, stream), cudaSuccess);
              for (int i = 0; i < repeats; ++i) run_chain(reuse, layers);
              ASSERT_EQ(cudaEventRecord(end, stream), cudaSuccess);
              const auto host_end = std::chrono::steady_clock::now();
              ASSERT_EQ(cudaEventSynchronize(end), cudaSuccess);
              float elapsed = 0;
              ASSERT_EQ(cudaEventElapsedTime(&elapsed, begin, end), cudaSuccess);
              const double host_us = std::chrono::duration<double, std::micro>(host_end - host_begin).count() / repeats;
              std::fprintf(stderr,
                           "[M1_BENCH] page=%d generation=%d rows=%zu layers=%d reuse=%d gpu_us=%.3f host_us=%.3f "
                           "compact_calls=%zu\n",
                           page, generation, row_cursor, layers, reuse, elapsed * 1000 / repeats, host_us,
                           groups.size() * (reuse ? 1 : layers));
              ASSERT_EQ(cudaEventDestroy(begin), cudaSuccess);
              ASSERT_EQ(cudaEventDestroy(end), cudaSuccess);
            }
          }
        }
      }
    }
  }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
#else
  GTEST_SKIP() << "SM120 CUDA build required";
#endif
}

// Unit tests for MqaSharedAttentionMeta::ResolveSwaBasePointers.
// The meta struct is constructed bare (Init() is not called): the three pointer tables are
// HOST INT64 tensors pre-filled with fake per-layer offsets, mirroring exactly what Init()
// writes before the SWA device pool exists.
class MqaSharedAttentionMetaTest : public testing::Test {
 protected:
  static constexpr int kLayers = 3;
  static constexpr int64_t kSwaBlockSize = 6971392;
  static constexpr int64_t kPoolBlockNum = 4308;

  MqaSharedAttentionMeta meta_;

  void SetUp() override {
    meta_.layer_num_on_node = kLayers;
    meta_.swa_block_size = kSwaBlockSize;

    meta_.layer_swa_kv_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2ul + kLayers});
    meta_.layer_tail_attn_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + kLayers});
    meta_.layer_tail_indexer_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1ul + kLayers});

    // Slot 1 holds swa_block_size (written by Init; Resolve must leave it unchanged).
    *(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>() + 1) = kSwaBlockSize;

    // Fake per-layer offsets, distinct across the three tables so a table mix-up fails loudly.
    for (int i = 0; i < kLayers; ++i) {
      *(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<size_t>() + 2 + i) = 1000 * (i + 1);
      *(meta_.layer_tail_attn_cache_ptr_tensor.GetPtr<size_t>() + 1 + i) = 100 * (i + 1);
      *(meta_.layer_tail_indexer_cache_ptr_tensor.GetPtr<size_t>() + 1 + i) = 10 * (i + 1);
    }
  }
};

TEST_F(MqaSharedAttentionMetaTest, ConvertsOffsetsToAbsolutePointers) {
  const auto pool_base = reinterpret_cast<void*>(static_cast<uintptr_t>(0x7000000000));
  EXPECT_TRUE(meta_.ResolveSwaBasePointers(pool_base, kPoolBlockNum).OK());
  EXPECT_TRUE(meta_.layer_kv_cache_ptr_initialized);

  // Slot 0 of all three tables = pool_block_num; swa slot 1 (block size) untouched.
  EXPECT_EQ(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[0], kPoolBlockNum);
  EXPECT_EQ(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<int64_t>()[1], kSwaBlockSize);
  EXPECT_EQ(meta_.layer_tail_attn_cache_ptr_tensor.GetPtr<int64_t>()[0], kPoolBlockNum);
  EXPECT_EQ(meta_.layer_tail_indexer_cache_ptr_tensor.GetPtr<int64_t>()[0], kPoolBlockNum);

  const auto base = static_cast<const uint8_t*>(pool_base);
  for (int i = 0; i < kLayers; ++i) {
    EXPECT_EQ(meta_.layer_swa_kv_cache_ptr_tensor.GetPtr<void*>()[2 + i], base + 1000 * (i + 1));
    EXPECT_EQ(meta_.layer_tail_attn_cache_ptr_tensor.GetPtr<void*>()[1 + i], base + 100 * (i + 1));
    EXPECT_EQ(meta_.layer_tail_indexer_cache_ptr_tensor.GetPtr<void*>()[1 + i], base + 10 * (i + 1));
  }
}

TEST_F(MqaSharedAttentionMetaTest, NoMqaLayersIsNoOp) {
  MqaSharedAttentionMeta empty_meta;  // layer_num_on_node == 0
  EXPECT_TRUE(empty_meta.ResolveSwaBasePointers(nullptr, 0).OK());
  EXPECT_FALSE(empty_meta.layer_kv_cache_ptr_initialized);
}

TEST_F(MqaSharedAttentionMetaTest, NullPoolBaseThrows) {
  EXPECT_THROW(meta_.ResolveSwaBasePointers(nullptr, kPoolBlockNum), std::runtime_error);
  EXPECT_FALSE(meta_.layer_kv_cache_ptr_initialized);
}

TEST_F(MqaSharedAttentionMetaTest, InvalidPoolBlockNumThrows) {
  const auto pool_base = reinterpret_cast<void*>(static_cast<uintptr_t>(0x7000000000));
  EXPECT_THROW(meta_.ResolveSwaBasePointers(pool_base, 0), std::runtime_error);
  EXPECT_THROW(meta_.ResolveSwaBasePointers(pool_base, -1), std::runtime_error);
  EXPECT_FALSE(meta_.layer_kv_cache_ptr_initialized);
}

// T04：c4 overlap 短 suffix 时 start_write_pos 会落到已缓存 FA 末 4 token；host write_plan 必须丢掉。
TEST(CompressorPrefillPlanTest, C4ShortSuffixWritePlanSkipsFaCached) {
  constexpr int kC4Ratio = 4;
  constexpr int kSeqLen = 1027;
  constexpr int kSkip = 768;
  constexpr int kFaCached = 1024;

  auto tokens = std::make_shared<std::vector<int>>(kSeqLen, 1);
  ForwardRequest req;
  req.forwarding_tokens = tokens;
  req.kv_cached_token_num = kSkip;
  req.prefix_cache_len = kSkip;
  req.fa_cached_token_num = kFaCached;

  EXPECT_EQ(req.GetInputIdsLength(), static_cast<size_t>(kSeqLen - kSkip));
  EXPECT_TRUE(ShouldSkipCompressorTailRead(req));

  std::vector<const ForwardRequest*> dp_reqs = {&req};
  std::vector<llm_kernels::nvidia::PrefillPlan> compress_plans;
  std::vector<llm_kernels::nvidia::PrefillPlan> write_plans;
  AppendPrefillPlans(dp_reqs, kC4Ratio, /*is_overlap=*/true, &compress_plans, &write_plans);

  ASSERT_FALSE(write_plans.empty());
  for (const auto& plan : write_plans) {
    EXPECT_GE(plan.position, static_cast<uint32_t>(kFaCached));
  }
  bool compress_covers_replay_window = false;
  for (const auto& plan : compress_plans) {
    if (plan.position >= static_cast<uint32_t>(kSkip) && plan.position < static_cast<uint32_t>(kFaCached)) {
      compress_covers_replay_window = true;
      break;
    }
  }
  EXPECT_TRUE(compress_covers_replay_window);

  req.fa_cached_token_num = 0;
  EXPECT_FALSE(ShouldSkipCompressorTailRead(req));
  compress_plans.clear();
  write_plans.clear();
  AppendPrefillPlans(dp_reqs, kC4Ratio, /*is_overlap=*/true, &compress_plans, &write_plans);
  bool wrote_cached_fa_tail = false;
  for (const auto& plan : write_plans) {
    if (plan.position < static_cast<uint32_t>(kFaCached)) {
      wrote_cached_fa_tail = true;
      break;
    }
  }
  EXPECT_TRUE(wrote_cached_fa_tail);
}

// 混批：fa_cached>0 会切整批 host plan；fa_cached==0 请求的条目必须与单独建 plan 一致。
TEST(CompressorPrefillPlanTest, MixedBatchFaCachedZeroMatchesSoloHostPlan) {
  constexpr int kC4Ratio = 4;
  constexpr int kSeqLen = 1027;
  constexpr int kSkip = 768;
  constexpr int kFaCached = 1024;

  auto replay_tokens = std::make_shared<std::vector<int>>(kSeqLen, 1);
  ForwardRequest replay_req;
  replay_req.forwarding_tokens = replay_tokens;
  replay_req.kv_cached_token_num = kSkip;
  replay_req.prefix_cache_len = kSkip;
  replay_req.fa_cached_token_num = kFaCached;

  auto normal_tokens = std::make_shared<std::vector<int>>(kSeqLen, 2);
  ForwardRequest normal_req;
  normal_req.forwarding_tokens = normal_tokens;
  normal_req.kv_cached_token_num = kSkip;
  normal_req.prefix_cache_len = kSkip;
  normal_req.fa_cached_token_num = 0;

  std::vector<llm_kernels::nvidia::PrefillPlan> solo_compress;
  std::vector<llm_kernels::nvidia::PrefillPlan> solo_write;
  AppendPrefillPlans({&normal_req}, kC4Ratio, /*is_overlap=*/true, &solo_compress, &solo_write);

  std::vector<llm_kernels::nvidia::PrefillPlan> mixed_compress;
  std::vector<llm_kernels::nvidia::PrefillPlan> mixed_write;
  AppendPrefillPlans({&replay_req, &normal_req}, kC4Ratio, /*is_overlap=*/true, &mixed_compress, &mixed_write);

  std::vector<uint32_t> mixed_normal_write_pos;
  for (const auto& plan : mixed_write) {
    if (plan.batch_id == 1) {
      mixed_normal_write_pos.push_back(plan.position);
    }
  }
  std::vector<uint32_t> solo_write_pos;
  for (const auto& plan : solo_write) {
    EXPECT_EQ(plan.batch_id, 0u);
    solo_write_pos.push_back(plan.position);
  }
  EXPECT_EQ(mixed_normal_write_pos, solo_write_pos);

  std::vector<uint32_t> mixed_normal_compress_pos;
  for (const auto& plan : mixed_compress) {
    if (plan.batch_id == 1) {
      mixed_normal_compress_pos.push_back(plan.position);
    }
  }
  std::vector<uint32_t> solo_compress_pos;
  for (const auto& plan : solo_compress) {
    solo_compress_pos.push_back(plan.position);
  }
  EXPECT_EQ(mixed_normal_compress_pos, solo_compress_pos);
}

}  // namespace ksana_llm
