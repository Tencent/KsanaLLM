/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/nvidia/dsv4_indexer_meta.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

#include "device/device_context.h"
#include "kernels/nvidia/deepseek_deepgemm_wrapper.h"
#include "layers/paged_sparse_mla_indexer_layer.h"
#include "layers/position_encoding.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "tests/batch_meta_test_helper.h"

namespace ksana_llm {
namespace {

using testing_utils::HostValues;

template <typename T>
std::vector<T> DeviceValues(const Tensor& tensor) {
  std::vector<T> result(tensor.GetElementNumber());
  if (!result.empty()) Memcpy(result.data(), tensor.GetPtr<void>(), result.size() * sizeof(T), MEMCPY_DEVICE_TO_HOST);
  return result;
}

class IndexerLogitsLayer : public PagedSparseMlaIndexerLayer {
 public:
  Tensor Logits(size_t rows) const {
    return Tensor(LOCATION_DEVICE, TYPE_FP32, {rows, static_cast<size_t>(ws_.dynamic_aligned_max_seq_len)},
                  ws_.logits_ptr);
  }
};

class NvidiaIndexerMetaTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    runtime_.max_step_token_num = 128;
    runtime_.max_batch_size = 8;
    runtime_.max_seq_len = 4096;
    runtime_.max_chunked_kv_tokens = 100;
    runtime_.attn_backend_config.block_token_num = 16;
    runtime_.parallel_basic_config.attn_tensor_parallel_size = 1;
    attention_.candidate_source_layer_id = 0;
    attention_.candidate_block_size = 8;
    attention_.candidate_topk_blocks = 4;
    model_.dsv41_attn = &attention_;
    EventCreateWithFlags(&event_, EVENT_DISABLE_TIMING);
    runtime_.enable_speculative_decoding = true;
    runtime_.mtp_step_num = 4;
    Singleton<Environment>::GetInstance()->SetRuntimeConfig(runtime_);
    owner_.Init(runtime_, model_, 2, 2048, 0);
  }
  void TearDown() override {
    StreamSynchronize(context_->device->GetH2DStream());
    EventDestroy(event_);
  }
  std::vector<ForwardRequest*> Requests(const std::vector<int>& extends, const std::vector<int>& prefixes) {
    requests_.clear();
    requests_.resize(extends.size());
    std::vector<ForwardRequest*> result;
    for (size_t r = 0; r < requests_.size(); ++r) {
      auto& request = requests_[r];
      const size_t seq = extends[r] + prefixes[r];
      request.forwarding_tokens = std::make_shared<std::vector<int>>(seq, 233);
      request.kv_cached_token_num = prefixes[r];
      request.atb_kv_cache_base_blk_ids.resize(DivRoundUp(seq, runtime_.attn_backend_config.block_token_num));
      std::iota(request.atb_kv_cache_base_blk_ids.begin(), request.atb_kv_cache_base_blk_ids.end(), 17 + 8 * r);
      result.push_back(&request);
    }
    return result;
  }
  AttentionBuilderConfig Config() {
    return AttentionBuilderConfig{model_,    runtime_,    false, false, 0,        2,      0,
                                  kv_types_, kv_offsets_, 0,     0,     context_, event_, event_};
  }
  Stream& UploadStream() { return context_->device->GetH2DStream(); }
  RuntimeConfig runtime_{};
  BaseModelConfig model_{};
  Dsv41AttnConfig attention_{};
  Dsv4IndexerMeta owner_;
  std::shared_ptr<Context> context_;
  std::vector<ForwardRequest> requests_;
  std::vector<std::string> kv_types_;
  std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_offsets_;
  Event event_;
};

TEST_F(NvidiaIndexerMetaTest, PartitionReusesStorageAndClearsThePreviousBuckets) {
  Requests({3, 2, 1}, {0, 7, 9});
  requests_[0].force_flash_attention = true;
  requests_[1].kv_from_remote = true;
  requests_[2].attn_dp_group_id = 1;
  auto& prefill = owner_.prefill;
  auto& decode = owner_.decode;
  owner_.Partition(requests_, 0);
  ASSERT_EQ(prefill.requests, (std::vector<ForwardRequest*>{&requests_[0]}));
  ASSERT_EQ(decode.requests, (std::vector<ForwardRequest*>{&requests_[1]}));
  const auto* storage = prefill.positions_tensor.GetPtr<void>();
  const auto* cache = prefill.layer_kv_cache_ptr_tensor.GetPtr<void>();
  owner_.Prepare(prefill, UploadStream());
  owner_.Prepare(decode, UploadStream());
  StreamSynchronize(UploadStream());
  EXPECT_EQ(DeviceValues<int64_t>(prefill.positions_tensor), (std::vector<int64_t>{0, 1, 2}));
  EXPECT_EQ(DeviceValues<int64_t>(decode.positions_tensor), (std::vector<int64_t>{7, 8}));
  decode.ratio_metas[0].sched_meta_initialized = true;

  requests_ = {requests_[1]};
  owner_.Partition(requests_, 0);
  EXPECT_TRUE(prefill.requests.empty());
  EXPECT_FALSE(prefill.prepared);
  EXPECT_FALSE(decode.prepared);
  EXPECT_FALSE(decode.ratio_metas[0].sched_meta_initialized);
  EXPECT_EQ(decode.positions_tensor.GetPtr<void>(), storage);
  owner_.Prepare(decode, UploadStream());
  StreamSynchronize(UploadStream());
  EXPECT_EQ(DeviceValues<int64_t>(decode.positions_tensor), (std::vector<int64_t>{7, 8}));

  owner_.Partition({}, 0);
  EXPECT_TRUE(prefill.requests.empty());
  EXPECT_TRUE(decode.requests.empty());
  EXPECT_EQ(prefill.token_num, 0u);
  EXPECT_EQ(decode.token_num, 0u);
  EXPECT_EQ(prefill.layer_kv_cache_ptr_tensor.GetPtr<void>(), cache);
  EXPECT_EQ(decode.layer_kv_cache_ptr_tensor.GetPtr<void>(), cache);
}

TEST_F(NvidiaIndexerMetaTest, PrefillC1C2MatchLegacyChunksAndCausalRows) {
  auto requests = Requests({33, 17, 5, 1}, {1, 50, 80, 99});
  Dsv4IndexerBatchMeta meta;
  owner_.BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  owner_.Prepare(meta, UploadStream());
  StreamSynchronize(UploadStream());
  FlashAttentionMeta flash;
  flash.dp_reqs = requests;
  flash.total_dp_input_ids_len = meta.token_num;
  for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
    IndexerSharedAttentionMeta shared;
    shared.InitCore(runtime_, 0, i + 1);
    shared.ResetCursor();
    IndexerAttentionMeta legacy;
    PrepareFlashIndexer(legacy, shared, flash, Config());
    StreamSynchronize(UploadStream());
    const auto& ratio = meta.ratio_metas[i];
    EXPECT_EQ(DeviceValues<int32_t>(ratio.seq_lens_tensor), legacy.cu_seq_len_end_host);
    EXPECT_EQ(DeviceValues<int32_t>(ratio.cu_seq_len_k_start_tensor), legacy.cu_seq_len_k_start_host);
    EXPECT_EQ(DeviceValues<int32_t>(ratio.cu_seq_len_k_end_tensor), legacy.cu_seq_len_k_end_host);
    EXPECT_EQ(DeviceValues<int32_t>(ratio.cu_seq_len_blocks_tensor), legacy.cu_seq_len_blocks_host);
    EXPECT_EQ(DeviceValues<uint64_t>(ratio.compressed_seq_len_offset_tensor), legacy.compressed_seq_len_offset_host);
    EXPECT_EQ(DeviceValues<int32_t>(meta.batch_indices_tensor), legacy.batch_indices_host);
    EXPECT_EQ(HostValues<int32_t>(ratio.chunk_token_starts_host), HostValues<int32_t>(shared.chunk_token_starts_host));
    EXPECT_EQ(HostValues<int32_t>(ratio.chunk_kv_token_ranges_host),
              HostValues<int32_t>(shared.chunk_kv_token_ranges_host));
    EXPECT_EQ(HostValues<int32_t>(ratio.chunk_max_compressed_kv_lens_host),
              HostValues<int32_t>(shared.chunk_max_compressed_kv_lens_host));
    EXPECT_EQ(ratio.max_seq_kv, legacy.max_compressed_seq_len);
  }
}

TEST_F(NvidiaIndexerMetaTest, UploadsBothRatiosInOneCopyAndPreparesOnce) {
  Dsv4IndexerBatchMeta meta;
  owner_.BindBatchViews(Requests({3, 5}, {11, 21}), Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  testing_utils::ExpectOneH2DCopy(UploadStream(), [&] {
    owner_.Prepare(meta, UploadStream());
    owner_.Prepare(meta, UploadStream());
  });
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(DeviceValues<int64_t>(meta.positions_tensor), (std::vector<int64_t>{11, 12, 13, 21, 22, 23, 24, 25}));
  for (const auto& ratio : meta.ratio_metas) {
    EXPECT_EQ(reinterpret_cast<uintptr_t>(ratio.compressed_seq_len_offset_tensor.GetPtr<void>()) % sizeof(uint64_t),
              0u);
  }
}

TEST_F(NvidiaIndexerMetaTest, CpUsesFullGatheredQueryRowsAndAbsolutePositions) {
  runtime_.parallel_basic_config.attn_cp_size = 2;
  Dsv4IndexerMeta owner;
  owner.Init(runtime_, model_, 2, 2048, 0);
  Dsv4IndexerBatchMeta meta;
  owner.BindBatchViews(Requests({6, 4}, {11, 20}), Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  owner.Prepare(meta, UploadStream());
  StreamSynchronize(UploadStream());
  // NV projects/scores the complete CP-gathered Q, although the model's rotary
  // tensor and attention Q have been narrowed to zigzag-local rows.
  EXPECT_EQ(meta.token_num, 10u);
  EXPECT_EQ(DeviceValues<int64_t>(meta.positions_tensor),
            (std::vector<int64_t>{11, 12, 13, 14, 15, 16, 20, 21, 22, 23}));
  EXPECT_EQ(DeviceValues<uint64_t>(meta.ratio_metas[1].compressed_seq_len_offset_tensor),
            (std::vector<uint64_t>{0, 8, 20}));
}

TEST_F(NvidiaIndexerMetaTest, DecodeMergesWidthsWithPerQueryTablesAndRatioSchedulerIsolation) {
  // Cover the single-query path and ragged decode in one batch.
  for (const auto& lengths : std::vector<std::vector<int>>{{1}, {5, 3, 2, 1}}) {
    SCOPED_TRACE(testing::PrintToString(lengths));
    owner_.ResetCursor();
    Dsv4IndexerBatchMeta meta;
    std::vector<int> prefixes;
    for (size_t r = 0; r < lengths.size(); ++r) prefixes.push_back(29 + 17 * r);
    const auto requests = Requests(lengths, prefixes);
    owner_.BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kDecode, meta);
    owner_.Prepare(meta, UploadStream());
    StreamSynchronize(UploadStream());
    EXPECT_NE(meta.ratio_metas[0].schedule_meta_tensor.GetPtr<void>(),
              meta.ratio_metas[1].schedule_meta_tensor.GetPtr<void>());
    EXPECT_FALSE(meta.ratio_metas[0].sched_meta_initialized);
    for (size_t r = 0, row = 0; r < meta.requests.size(); ++r) {
      const auto* request = meta.requests[r];
      const size_t q = request->GetInputIdsLength();
      for (size_t t = 0; t < q; ++t, ++row) {
        const int64_t position = request->forwarding_tokens->size() - q + t;
        EXPECT_EQ(HostValues<int64_t>(meta.positions_host)[row], position);
        EXPECT_EQ(HostValues<int32_t>(meta.store_out_loc_host)[row],
                  request->atb_kv_cache_base_blk_ids[position / 16] * 16 + position % 16);
        EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[1].seq_lens_host)[row], (position + 1) / 2);
        const size_t pages = meta.block_table_tensor.shape[1];
        const auto* table = meta.block_table_host.GetPtr<int32_t>() + row * pages;
        for (size_t page = 0; page < pages; ++page) {
          EXPECT_EQ(table[page],
                    page < request->atb_kv_cache_base_blk_ids.size() ? request->atb_kv_cache_base_blk_ids[page] : -1);
        }
      }
    }
    EXPECT_EQ(meta.block_table_tensor.shape[0], meta.token_num);
    EXPECT_EQ(DeviceValues<int32_t>(meta.block_table_tensor), HostValues<int32_t>(meta.block_table_host));
    meta.ratio_metas[0].sched_meta_initialized = true;
    void* scheduler = meta.ratio_metas[0].schedule_meta_tensor.GetPtr<void>();
    owner_.ResetCursor();
    owner_.BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kDecode, meta);
    EXPECT_FALSE(meta.ratio_metas[0].sched_meta_initialized);
    EXPECT_EQ(meta.ratio_metas[0].schedule_meta_tensor.GetPtr<void>(), scheduler);
  }
}

TEST_F(NvidiaIndexerMetaTest, MergedDecodeLogitsAndTopkMatchRoutedRequests) {
  int major = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
  if (major != 9) {
    GTEST_SKIP() << "Numerical reference requires SM90 DeepGEMM";
  }
  context_->global = std::make_shared<GlobalContext>(1, 1, 1, Singleton<Environment>::GetInstance());
  constexpr size_t heads = 32, dim = 128, rows = 11, blocks = 160;
  for (uint32_t ratio : {1u, 2u}) {
    SCOPED_TRACE(ratio);
    RuntimeConfig runtime = runtime_;
    runtime.inter_data_type = TYPE_BF16;
    runtime.max_batch_size = 4;
    runtime.max_seq_len = 2048;
    runtime.attn_backend_config.block_token_num = 64 * ratio;
    runtime.attn_backend_config.block_size = runtime.attn_backend_config.block_token_num * (dim + sizeof(float));
    Dsv4IndexerMeta owner;
    owner.Init(runtime, model_, 1, 128, 0);
    std::vector<ForwardRequest> requests(4);
    const std::vector<size_t> lengths{5, 3, 2, 1}, prefixes{1533, 1279, 1022, 129};
    std::vector<ForwardRequest*> pointers;
    for (size_t r = 0; r < requests.size(); ++r) {
      auto& req = requests[r];
      req.forwarding_tokens = std::make_shared<std::vector<int>>(prefixes[r] + lengths[r], 233);
      req.kv_cached_token_num = prefixes[r];
      req.atb_kv_cache_base_blk_ids.resize(
          DivRoundUp(req.forwarding_tokens->size(), runtime.attn_backend_config.block_token_num));
      std::iota(req.atb_kv_cache_base_blk_ids.begin(), req.atb_kv_cache_base_blk_ids.end(), 3 + 32 * r);
      pointers.push_back(&req);
    }
    auto& meta = owner.decode;
    owner.BindBatchViews(pointers, Dsv4IndexerBatchMeta::Type::kDecode, meta);
    owner.Prepare(meta, UploadStream());
    StreamSynchronize(UploadStream());
    Tensor cache(LOCATION_DEVICE, TYPE_UINT8, {blocks, runtime.attn_backend_config.block_size});
    std::vector<uint8_t> cache_host(cache.GetTotalBytes(), 0);
    std::mt19937 rng(17);
    const float scale = 1.f;
    for (size_t block = 0; block < blocks; ++block) {
      for (size_t token = 0; token < 64; ++token) {
        auto* data = cache_host.data() + block * runtime.attn_backend_config.block_size + token * (dim + sizeof(float));
        for (size_t d = 0; d < dim; ++d) {
          const __nv_fp8_e4m3 value(static_cast<float>(static_cast<int>(rng() % 127) - 63) / 32.f);
          std::memcpy(data + d, &value, 1);
        }
        std::memcpy(data + dim, &scale, sizeof(float));
      }
    }
    CUDA_CHECK(cudaMemcpy(cache.GetPtr<void>(), cache_host.data(), cache_host.size(), cudaMemcpyHostToDevice));
    auto* cache_ptrs = meta.layer_kv_cache_ptr_tensor.GetPtr<int64_t>();
    cache_ptrs[0] = blocks;
    cache_ptrs[1] = cache_ptrs[2] = reinterpret_cast<int64_t>(cache.GetPtr<void>());
    IndexerLogitsLayer layer;
    std::vector<std::any> params{static_cast<int>(heads),
                                 static_cast<int>(dim),
                                 0,
                                 512,
                                 static_cast<int>(64 * ratio),
                                 128,
                                 PositionEncoding::NO_ROPE,
                                 10000.f,
                                 static_cast<void*>(nullptr),
                                 RoPEScalingFactor{},
                                 4,
                                 2048,
                                 0,
                                 1,
                                 true,
                                 std::string("fp32"),
                                 ratio,
                                 0,
                                 uint32_t{2048},
                                 uint32_t{8},
                                 6};
    ASSERT_TRUE(layer.Init(params, runtime, context_, 0).OK());
    layer.SetWorkspaceBuffer(
        std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{layer.GetWorkspaceSize()}));
    Tensor q(LOCATION_DEVICE, TYPE_BF16, {rows, heads, dim});
    std::vector<__nv_bfloat16> q_host(q.GetElementNumber());
    for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = __float2bfloat16(std::sin(static_cast<float>(i) * .021f));
    CUDA_CHECK(cudaMemcpy(q.GetPtr<void>(), q_host.data(), q.GetTotalBytes(), cudaMemcpyHostToDevice));
    Tensor k(LOCATION_DEVICE, TYPE_BF16, {0, dim});
    Tensor weights(LOCATION_DEVICE, TYPE_FP32, {rows, heads});
    std::vector<float> weights_host(rows * heads, 1.f);
    CUDA_CHECK(
        cudaMemcpy(weights.GetPtr<void>(), weights_host.data(), weights.GetTotalBytes(), cudaMemcpyHostToDevice));
    Tensor quant(LOCATION_DEVICE, TYPE_UINT8, {rows * heads * (dim + sizeof(float))});
    Tensor output(LOCATION_DEVICE, TYPE_INT32, {rows, 512});
    PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams p{};
    p.q = &q;
    p.k = &k;
    p.weights = &weights;
    p.quant_workspace = &quant;
    p.indexer_meta = &meta;
    ASSERT_TRUE(layer.Forward(p, &output).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    const auto merged_logits = DeviceValues<float>(layer.Logits(rows));
    const auto merged_topk = DeviceValues<int32_t>(output);
    ASSERT_TRUE(layer.Forward(p, &output).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto repeated_topk = DeviceValues<int32_t>(output);
    for (size_t row = 0; row < rows; ++row) {
      // Ranked top-k has no ordering contract; compare the selected physical slots.
      std::sort(repeated_topk.begin() + row * 512, repeated_topk.begin() + (row + 1) * 512);
      std::vector<int32_t> expected(merged_topk.begin() + row * 512, merged_topk.begin() + (row + 1) * 512);
      std::sort(expected.begin(), expected.end());
      EXPECT_TRUE(std::equal(expected.begin(), expected.end(), repeated_topk.begin() + row * 512));
    }
    size_t offset = 0;
    auto& ratio_meta = meta.ratio_metas[ratio - 1];
    for (size_t r = 0; r < requests.size(); ++r) {
      const size_t count = lengths[r], pages = meta.block_table_tensor.shape[1];
      Tensor query = q.GetView({count, heads, dim}, offset * heads * dim);
      Tensor weight = weights.GetView({count, heads}, offset * heads);
      Tensor pos = meta.positions_tensor.GetView({count}, offset);
      Tensor table = meta.block_table_tensor.GetView({1, pages}, offset * pages);
      Tensor expanded = meta.block_table_tensor.GetView({count, pages}, offset * pages);
      Tensor seq = ratio_meta.seq_lens_tensor.GetView({count}, offset);
      Tensor selected = output.GetView({count, 512}, offset * 512);
      p.indexer_meta = nullptr;
      p.q = &query;
      p.weights = &weight;
      p.rotary_embedding_pos = &pos;
      p.block_table = &table;
      p.expanded_block_table = &expanded;
      p.cu_seq_len_end = &seq;
      p.layer_kv_cache_ptr = &meta.layer_kv_cache_ptr_tensor;
      p.schedule_meta = &ratio_meta.schedule_meta_tensor;
      p.max_compressed_seq_len = ratio_meta.max_seq_kv;
      p.sched_meta_initialized = false;
      ASSERT_TRUE(layer.Forward(p, &selected).OK());
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      const auto logits = DeviceValues<float>(layer.Logits(count));
      const size_t width = logits.size() / count;
      for (size_t t = 0; t < count; ++t) {
        const size_t visible = (prefixes[r] + t + 1) / ratio;
        for (size_t column = 0; column < visible; ++column) {
          const float reference = logits[t * width + column];
          ASSERT_NEAR(merged_logits[(offset + t) * width + column], reference, 1e-4f * (std::abs(reference) + 1.f));
        }
      }
      auto actual = DeviceValues<int32_t>(selected);
      for (size_t t = 0; t < count; ++t) {
        std::sort(actual.begin() + t * 512, actual.begin() + (t + 1) * 512);
        std::vector<int32_t> expected(merged_topk.begin() + (offset + t) * 512,
                                      merged_topk.begin() + (offset + t + 1) * 512);
        std::sort(expected.begin(), expected.end());
        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual.begin() + t * 512));
      }
      offset += count;
    }
  }
}

TEST_F(NvidiaIndexerMetaTest, ReplayPreservesSourceChunkCoordinatesAndIndependentStorage) {
  Dsv4IndexerBatchMeta full;
  owner_.BindBatchViews(Requests({33, 17, 5, 1}, {1, 50, 80, 99}), Dsv4IndexerBatchMeta::Type::kPrefill, full);
  owner_.Prepare(full, UploadStream());
  StreamSynchronize(UploadStream());
  const auto source_positions = DeviceValues<int64_t>(full.positions_tensor);
  Dsv4IndexerMeta replay_owner;
  replay_owner.Init(runtime_, model_, 2, 2048, 0);
  Dsv4IndexerBatchMeta replay;
  const std::vector<int64_t> rows{1, 18, 37, 53};
  ASSERT_TRUE(replay_owner.PrepareReplay(full, rows, replay, UploadStream()).OK());
  StreamSynchronize(UploadStream());
  EXPECT_NE(replay.positions_tensor.GetPtr<void>(), full.positions_tensor.GetPtr<void>());
  EXPECT_EQ(DeviceValues<int32_t>(replay.store_out_loc_tensor), std::vector<int32_t>(rows.size(), -1));
  for (size_t i = 0; i < 2; ++i) {
    const auto& ratio = replay.ratio_metas[i];
    const auto& source = full.ratio_metas[i];
    EXPECT_EQ(ratio.compressed_seq_len_offset_tensor.GetPtr<void>(),
              source.compressed_seq_len_offset_tensor.GetPtr<void>());
    EXPECT_EQ(ratio.max_seq_kv, source.max_seq_kv);
    const auto starts = HostValues<int32_t>(source.chunk_token_starts_host);
    const auto replay_starts = HostValues<int32_t>(ratio.chunk_token_starts_host);
    for (size_t row = 0; row < rows.size(); ++row) {
      const size_t c = std::upper_bound(starts.begin(), starts.end(), rows[row]) - starts.begin() - 1;
      const size_t rc = std::upper_bound(replay_starts.begin(), replay_starts.end(), row) - replay_starts.begin() - 1;
      EXPECT_EQ(HostValues<int32_t>(ratio.chunk_kv_token_ranges_host)[2 * rc],
                HostValues<int32_t>(source.chunk_kv_token_ranges_host)[2 * c]);
      EXPECT_EQ(HostValues<int32_t>(ratio.chunk_kv_token_ranges_host)[2 * rc + 1],
                HostValues<int32_t>(source.chunk_kv_token_ranges_host)[2 * c + 1]);
      EXPECT_EQ(HostValues<int32_t>(ratio.chunk_max_compressed_kv_lens_host)[rc],
                HostValues<int32_t>(source.chunk_max_compressed_kv_lens_host)[c]);
      EXPECT_EQ(HostValues<int32_t>(ratio.cu_seq_len_k_start_host)[row],
                HostValues<int32_t>(source.cu_seq_len_k_start_host)[rows[row]]);
      EXPECT_EQ(HostValues<int32_t>(ratio.cu_seq_len_k_end_host)[row],
                HostValues<int32_t>(source.cu_seq_len_k_end_host)[rows[row]]);
      EXPECT_EQ(HostValues<int32_t>(ratio.cu_seq_len_blocks_host)[row],
                HostValues<int32_t>(source.cu_seq_len_blocks_host)[rows[row]]);
      EXPECT_EQ(DeviceValues<int32_t>(ratio.seq_lens_tensor)[row],
                HostValues<int32_t>(source.seq_lens_host)[rows[row]]);
    }
  }
  void* backing = replay.positions_tensor.GetPtr<void>();
  ASSERT_TRUE(replay_owner.PrepareReplay(full, {0, 55}, replay, UploadStream()).OK());
  StreamSynchronize(UploadStream());
  EXPECT_EQ(replay.positions_tensor.GetPtr<void>(), backing);
  EXPECT_EQ(DeviceValues<int64_t>(full.positions_tensor), source_positions);
  EXPECT_FALSE(replay_owner.PrepareReplay(full, {2, 1}, replay, UploadStream()).OK());
  EXPECT_FALSE(replay_owner.PrepareReplay(full, {56}, replay, UploadStream()).OK());
  auto& source = full.ratio_metas[0];
  const auto starts = HostValues<int32_t>(source.chunk_token_starts_host);
  const size_t chunk = std::upper_bound(starts.begin(), starts.end(), rows.back()) - starts.begin() - 1;
  const auto* ranges = source.chunk_kv_token_ranges_host.GetPtr<int32_t>();
  source.cu_seq_len_k_end_host.GetPtr<int32_t>()[rows.back()] = ranges[2 * chunk + 1] - ranges[2 * chunk] + 1;
  EXPECT_FALSE(replay_owner.PrepareReplay(full, rows, replay, UploadStream()).OK());
}

TEST_F(NvidiaIndexerMetaTest, RejectsBatchBeyondTokenCapacity) {
  auto requests = Requests({64, 65}, {0, 0});
  Dsv4IndexerBatchMeta meta;
  EXPECT_THROW(owner_.BindBatchViews(requests, Dsv4IndexerBatchMeta::Type::kPrefill, meta), std::runtime_error);
}

// PCP shards the indexer's Q side: SetPcpPrefillRows narrows every Q-side view to this rank's zigzag rows
// and rebuilds the host chunk table over exactly those rows, while the K side (per-request compressed
// offsets and the visible-length walk) keeps addressing the CP group's global packed space. Nothing else
// drives that path -- it needs cp_size > 1 at Init and a prefill batch bound first -- so pin it here.
TEST_F(NvidiaIndexerMetaTest, PcpLocalPrefillRowsNarrowQAndKeepTheKvSideGlobal) {
  runtime_.parallel_basic_config.attn_cp_size = 4;
  Dsv4IndexerMeta owner;
  owner.Init(runtime_, model_, 2, 2048, 0);

  // Zero prefix and a real cached prefix, so both the extend-only and the prefix-offset row mapping run.
  for (const std::vector<int>& prefixes : std::vector<std::vector<int>>{{0, 0}, {11, 20}}) {
    SCOPED_TRACE(testing::PrintToString(prefixes));
    owner.ResetCursor();
    Dsv4IndexerBatchMeta meta;
    owner.BindBatchViews(Requests({6, 5}, prefixes), Dsv4IndexerBatchMeta::Type::kPrefill, meta);
    EXPECT_EQ(meta.token_num, 11u);

    // Zigzag share of two requests in the new-token-only space: request 0 owns {0,2,4}, request 1 {6,8,10}.
    const std::vector<int> local{0, 2, 4, 6, 8, 10};
    owner.SetPcpPrefillRows(meta, local);
    EXPECT_TRUE(meta.pcp_local);
    EXPECT_EQ(meta.pcp_local_abs_positions, local);
    EXPECT_EQ(meta.token_num, local.size());
    const std::vector<size_t> rows{local.size()};
    EXPECT_EQ(meta.positions_tensor.shape, rows);
    EXPECT_EQ(meta.positions_host.shape, rows);
    EXPECT_EQ(meta.store_out_loc_host.shape, rows);
    EXPECT_EQ(meta.batch_indices_host.shape, rows);
    for (auto& ratio : meta.ratio_metas) {
      EXPECT_EQ(ratio.seq_lens_host.shape, rows);
      EXPECT_EQ(ratio.cu_seq_len_k_start_host.shape, rows);
      EXPECT_EQ(ratio.cu_seq_len_k_end_host.shape, rows);
      EXPECT_EQ(ratio.cu_seq_len_blocks_host.shape, rows);
    }

    owner.Prepare(meta, UploadStream());
    StreamSynchronize(UploadStream());

    const size_t seq0 = 6 + prefixes[0];
    const size_t seq1 = 5 + prefixes[1];
    // One Q index per rank-local row, but every position stays absolute in the request's full sequence.
    std::vector<int64_t> positions;
    std::vector<int32_t> owners;
    std::vector<int32_t> store_loc;
    for (size_t r = 0; r < 2; ++r) {
      const int extend = r == 0 ? 6 : 5;
      const int prefix = prefixes[r];
      const int block = 17 + 8 * static_cast<int>(r);
      for (int abs_pos = 0; abs_pos < extend; abs_pos += 2) {
        const int pos = prefix + abs_pos;
        positions.push_back(pos);
        owners.push_back(static_cast<int32_t>(r));
        store_loc.push_back((block + pos / 16) * 16 + pos % 16);
      }
    }
    EXPECT_EQ(HostValues<int64_t>(meta.positions_host), positions);
    EXPECT_EQ(HostValues<int32_t>(meta.batch_indices_host), owners);
    EXPECT_EQ(HostValues<int32_t>(meta.store_out_loc_host), store_loc);
    EXPECT_EQ(DeviceValues<int64_t>(meta.positions_tensor), positions);
    EXPECT_EQ(DeviceValues<int32_t>(meta.store_out_loc_tensor), store_loc);

    // Six local rows fit a single chunk that still spans both requests' global compressed rows.
    EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[0].chunk_token_starts_host), (std::vector<int32_t>{0, 6}));
    EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[0].chunk_kv_token_ranges_host),
              (std::vector<int32_t>{0, static_cast<int32_t>(seq0 + seq1)}));
    EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[0].chunk_max_compressed_kv_lens_host),
              (std::vector<int32_t>{static_cast<int32_t>(seq0 + seq1)}));
    // K side stays global: the compressed offsets are the full requests', not this rank's rows.
    EXPECT_EQ(HostValues<uint64_t>(meta.ratio_metas[0].compressed_seq_len_offset_host),
              (std::vector<uint64_t>{0, seq0, seq0 + seq1}));
    EXPECT_EQ(HostValues<uint64_t>(meta.ratio_metas[1].compressed_seq_len_offset_host),
              (std::vector<uint64_t>{0, seq0 / 2, seq0 / 2 + seq1 / 2}));

    for (size_t i = 0; i < meta.ratio_metas.size(); ++i) {
      const int ratio = static_cast<int>(i) + 1;
      std::vector<int32_t> visible;
      std::vector<int32_t> k_start;
      std::vector<int32_t> k_end;
      std::vector<int32_t> blocks;
      for (size_t row = 0; row < positions.size(); ++row) {
        const int32_t pos = static_cast<int32_t>(positions[row]);
        const int32_t vis = (pos + 1) / ratio;
        // The single chunk starts at 0, and request 1's rows start at request 0's compressed length.
        const int32_t base = row < 3 ? 0 : static_cast<int32_t>(seq0 / ratio);
        visible.push_back(vis);
        k_start.push_back(base);
        k_end.push_back(base + vis);
        blocks.push_back(static_cast<int32_t>(DivRoundUp(static_cast<size_t>(vis),
                                                         static_cast<size_t>(attention_.candidate_block_size))));
      }
      EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[i].seq_lens_host), visible);
      EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[i].cu_seq_len_k_start_host), k_start);
      EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[i].cu_seq_len_k_end_host), k_end);
      EXPECT_EQ(HostValues<int32_t>(meta.ratio_metas[i].cu_seq_len_blocks_host), blocks);
    }
  }
}

// A PCP-local batch whose visible-length walk crosses the per-chunk KV budget splits into several
// chunks; each chunk restarts its KV range at the owner request's compressed start, which is what keeps
// every row's K offsets inside its own chunk.
TEST_F(NvidiaIndexerMetaTest, PcpLocalPrefillRowsSplitChunksWhenTheKvBudgetIsReached) {
  runtime_.parallel_basic_config.attn_cp_size = 4;
  Dsv4IndexerMeta owner;
  owner.Init(runtime_, model_, 2, 2048, 0);

  Dsv4IndexerBatchMeta meta;
  owner.BindBatchViews(Requests({64, 64}, {0, 0}), Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  ASSERT_EQ(meta.token_num, 128u);
  // This rank owns the whole (small) batch, in order: visible lengths then grow one per row and cross
  // the default 100-row KV budget, so the local chunker has to close a chunk mid-batch.
  std::vector<int> local(128);
  std::iota(local.begin(), local.end(), 0);
  owner.SetPcpPrefillRows(meta, local);
  owner.Prepare(meta, UploadStream());
  StreamSynchronize(UploadStream());

  const auto starts = HostValues<int32_t>(meta.ratio_metas[0].chunk_token_starts_host);
  ASSERT_GE(starts.size(), 3u) << "the 128-row local batch must not fit a single KV chunk";
  EXPECT_EQ(starts.front(), 0);
  EXPECT_EQ(starts.back(), 128);
  for (size_t chunk = 0; chunk + 1 < starts.size(); ++chunk) {
    EXPECT_LT(starts[chunk], starts[chunk + 1]) << "chunk " << chunk << " made no progress";
  }
  // Every row still lands inside its own chunk's KV range.
  const auto k_start = HostValues<int32_t>(meta.ratio_metas[0].cu_seq_len_k_start_host);
  const auto k_end = HostValues<int32_t>(meta.ratio_metas[0].cu_seq_len_k_end_host);
  ASSERT_EQ(k_start.size(), 128u);
  for (size_t row = 0; row < k_start.size(); ++row) {
    EXPECT_GE(k_start[row], 0) << "row " << row;
    EXPECT_LE(k_start[row], k_end[row]) << "row " << row;
  }
}

// A PCP-local prefill batch with no rows of its own must still prepare cleanly (a short request can be
// owned solely by other ranks), and the block table keeps one row per request rather than per token.
TEST_F(NvidiaIndexerMetaTest, PcpLocalPrefillRowsWithoutLocalRowsPrepares) {
  runtime_.parallel_basic_config.attn_cp_size = 4;
  Dsv4IndexerMeta owner;
  owner.Init(runtime_, model_, 2, 2048, 0);
  Dsv4IndexerBatchMeta meta;
  owner.BindBatchViews(Requests({3, 2}, {0, 0}), Dsv4IndexerBatchMeta::Type::kPrefill, meta);
  owner.SetPcpPrefillRows(meta, {});
  EXPECT_TRUE(meta.pcp_local);
  EXPECT_EQ(meta.token_num, 0u);
  owner.Prepare(meta, UploadStream());
  EXPECT_TRUE(meta.prepared);
}

}  // namespace
}  // namespace ksana_llm
