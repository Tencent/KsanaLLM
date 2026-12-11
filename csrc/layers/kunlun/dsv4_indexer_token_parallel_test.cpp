/* Copyright 2026 Tencent Inc. All rights reserved. */
// BKCL P2P tests use one process with one thread per device,
// like the production executor.
#include <Python.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <any>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "configure/env_setup.h"
#include "configure/global_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/kunlun/dsv4_indexer_layer.h"
#include "layers/kunlun/dsv4_indexer_meta.h"
#include "layers/position_encoding.h"
#include "utils/utils.h"

namespace ksana_llm {
namespace {

constexpr int kHeads = 16, kDim = 128, kRope = 64, kTopk = 512, kBlock = 8, kAttnDim = 512;
constexpr int kStride = kBlock * kAttnDim;
constexpr int32_t kSendSentinel = 0x5a5a5a5a;

class Barrier {
 public:
  explicit Barrier(int count) : count_(count) {}
  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    const int phase = phase_;
    if (++arrived_ == count_) {
      arrived_ = 0;
      ++phase_;
      ready_.notify_all();
    } else {
      ready_.wait(lock, [&] { return phase_ != phase; });
    }
  }

 private:
  const int count_;
  int arrived_ = 0, phase_ = 0;
  std::mutex mutex_;
  std::condition_variable ready_;
};

void CheckStatus(const Status& status) {
  if (!status.OK()) {
    std::fprintf(stderr, "Indexer test failed: %s\n", status.ToString().c_str());
    std::abort();  // A failed rank must not leave its peers waiting in a collective.
  }
}

template <typename T>
Tensor Upload(const std::vector<T>& host, DataType type, std::vector<size_t> shape = {}) {
  Tensor result(LOCATION_DEVICE, type, shape.empty() ? std::vector<size_t>{host.size()} : shape);
  Memcpy(result.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
  return result;
}

void AssignSeqLengths(Dsv4IndexerRatioMeta& meta, const std::vector<int32_t>& lengths) {
  meta.seq_lens_host = Tensor(LOCATION_HOST, TYPE_INT32, {lengths.size()});
  std::copy(lengths.begin(), lengths.end(), meta.seq_lens_host.GetPtr<int32_t>());
}

enum class ShardingMode { kAutomatic, kForced };

struct Case {
  uint32_t ratio;
  std::vector<int> query_lens;
  std::vector<int> seq_lens;
  int chunk_rows = 0;
  int max_rows = 0;
};

class IndexerInput {
 public:
  IndexerInput(std::shared_ptr<Context> context, int rank, const Case& spec,
               ShardingMode mode = ShardingMode::kAutomatic, bool decode = false)
      : context_(context), spec_(spec), decode_(decode) {
    rows_ = std::accumulate(spec.query_lens.begin(), spec.query_lens.end(), size_t{0});
    const size_t max_seq = *std::max_element(spec.seq_lens.begin(), spec.seq_lens.end());
    pages_ = (max_seq / spec.ratio + kBlock - 1) / kBlock;
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    config.max_batch_size =
        std::max(spec.query_lens.size(), static_cast<size_t>(context->global->GetTensorParallelSize()));
    config.max_step_token_num =
        std::max({rows_, static_cast<size_t>(spec.max_rows), decode_ ? size_t{512} : size_t{0}});
    config.max_seq_len = std::max(max_seq + 2, rows_ * spec.ratio);
    config.max_chunked_kv_tokens = spec.query_lens.size() * config.max_seq_len;
    config.attn_backend_config.block_token_num = spec.ratio * kBlock;
    config.attn_backend_config.block_size = kStride * sizeof(uint16_t);
    config.parallel_basic_config.tensor_parallel_size = context->global->GetTensorParallelSize();
    config.parallel_basic_config.attn_data_parallel_size = context->global->GetAttentionDataParallelSize();
    config.parallel_basic_config.attn_cp_size = context->global->GetContextParallelSize();
    cos_sin_ = Tensor(LOCATION_DEVICE, TYPE_FP32, {2, kRope});
    RoPEScalingFactor scaling;
    scaling.type = "default";
    std::vector<std::any> params = {kHeads,
                                    kDim,
                                    kRope,
                                    kTopk,
                                    static_cast<int>(spec.ratio * kBlock),
                                    128,
                                    ROPE,
                                    10000.0f,
                                    cos_sin_.GetPtr<void>(),
                                    scaling,
                                    static_cast<int>(spec.query_lens.size()),
                                    2,
                                    1,
                                    2,
                                    true,
                                    std::string(),
                                    spec.ratio,
                                    0,
                                    uint32_t{0},
                                    uint32_t{0}};
    auto init = [&](auto& layer) {
      CheckStatus(layer.Init(params, config, context, rank));
      auto ws = std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{layer.GetWorkspaceSize()});
      CheckStatus(layer.SetWorkspaceBuffer(ws));
    };
    if (decode_) {
      params.push_back(6);
      init(decode_baseline_);
      init(decode_sharded_);
    } else {
      init(baseline_);
      init(sharded_);
    }
    BaseModelConfig model;
    model.size_per_head = kAttnDim;
    owner_.Init(config, model, 2, pages_, rank);
    baseline_owner_.Init(config, model, 2, pages_, rank);
    baseline_owner_.shard_meta_.enabled_ = false;
    if (mode == ShardingMode::kForced && !decode_) {
      owner_.shard_meta_.enabled_ = false;
    }
    if (spec.chunk_rows) {
      owner_.max_chunked_q_tokens_ = {static_cast<size_t>(spec.chunk_rows), static_cast<size_t>(spec.chunk_rows)};
      baseline_owner_.max_chunked_q_tokens_ = owner_.max_chunked_q_tokens_;
    }
    // Shared, permuted block IDs produce physical output rows above the INT16 range.
    constexpr size_t base = 8200;
    std::vector<uint16_t> cache((base + spec.query_lens.size() * pages_) * kStride, 0);
    std::vector<ForwardRequest> requests(spec.query_lens.size());
    std::vector<ForwardRequest*> ptrs;
    table_.resize(spec.query_lens.size() * pages_);
    for (size_t r = 0; r < requests.size(); ++r) {
      for (size_t page = 0; page < pages_; ++page) {
        const int block = base + r * pages_ + pages_ - 1 - page;
        table_[r * pages_ + page] = block;
        for (int t = 0; t < kBlock; ++t) {
          const int token = page * kBlock + t;
          const size_t offset = block * kStride + t * kDim;
          const int endpoint = spec.seq_lens[r] / spec.ratio;
          // Give every causal row at least top-k strictly ranked candidates.
          // Opposite score directions distinguish requests after physical mapping.
          const int start = std::max(0, endpoint - spec.query_lens[r] - kTopk);
          const float value = r % 2 ? std::max(0, 640 - token) / 128.f : std::max(0, token - start + 1) / 128.f;
          cache[offset] = kunlun_host::Fp32ToHalf<float16>(value);
        }
      }
      auto& request = requests[r];
      request.forwarding_tokens = std::make_shared<std::vector<int>>(spec.seq_lens[r], 0);
      request.kv_cached_token_num = spec.seq_lens[r] - spec.query_lens[r];
      request.atb_kv_cache_base_blk_ids.assign(table_.begin() + r * pages_, table_.begin() + (r + 1) * pages_);
      ptrs.push_back(&request);
    }
    owner_.BindBatchViews(ptrs, decode_ ? Dsv4IndexerBatchMeta::Type::kDecode : Dsv4IndexerBatchMeta::Type::kPrefill,
                          meta_);
    // Decode C1 must reserve its fragment LOD view while sharding is enabled.
    // Disable only admission after binding when testing below workload gates.
    if (mode == ShardingMode::kForced && decode_) owner_.shard_meta_.enabled_ = false;
    owner_.Prepare(meta_, context_->device->GetH2DStream());
    if (mode == ShardingMode::kForced) {
      // Exercise layout/collective correctness below the production workload gates.
      StreamSynchronize(context_->device->GetH2DStream());
      for (auto& ratio_meta : meta_.ratio_metas) {
        owner_.shard_meta_.PrepareLayout(meta_, ratio_meta);
        if (!ratio_meta.chunk_lod_host.empty()) {
          MemcpyAsync(ratio_meta.chunk_lod_tensor.GetPtr<void>(), ratio_meta.chunk_lod_host.data(),
                      ratio_meta.chunk_lod_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
                      context_->device->GetH2DStream());
        }
      }
    }
    baseline_owner_.BindBatchViews(
        ptrs, decode_ ? Dsv4IndexerBatchMeta::Type::kDecode : Dsv4IndexerBatchMeta::Type::kPrefill, baseline_meta_);
    baseline_owner_.Prepare(baseline_meta_, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
    // The layer consumes prepared metadata only; request objects need not survive.
    meta_.requests.clear();
    baseline_meta_.requests.clear();
    meta_.positions_tensor = Upload(std::vector<int64_t>(rows_, 1), TYPE_INT64);
    baseline_meta_.positions_tensor = meta_.positions_tensor;
    cache_ = Upload(cache, TYPE_BF16);
    meta_.layer_kv_cache_ptr_tensor.GetPtr<void*>()[3] = cache_.GetPtr<void>();
    baseline_meta_.layer_kv_cache_ptr_tensor.GetPtr<void*>()[3] = cache_.GetPtr<void>();
    query_.resize(rows_ * kHeads * kDim, 0);
    for (size_t i = 0; i < rows_ * kHeads; ++i) query_[i * kDim] = kunlun_host::Fp32ToBf16Rounded(1.f);
    weights_host_.assign(rows_ * kHeads, 1.f);
    q_ = Upload(query_, TYPE_BF16, {rows_, static_cast<size_t>(kHeads), kDim});
    weights_ = Upload(weights_host_, TYPE_FP32, {rows_, static_cast<size_t>(kHeads)});
    const size_t world = context->global->GetTensorParallelSize();
    const size_t gather_rows = (rows_ + world - 1) / world * world;
    guarded_ = Upload(std::vector<int32_t>(gather_rows * kTopk + 2, -2), TYPE_INT32);
    output_ = guarded_.GetView({gather_rows, kTopk}, 1);
    params_.q = &q_;
    params_.weights = &weights_;
    params_.indexer_meta = &meta_;
  }

  void Reset() {
    auto& stream = context_->device->GetPrimaryComputeStream();
    MemcpyAsync(q_.GetPtr<void>(), query_.data(), q_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    MemcpyAsync(weights_.GetPtr<void>(), weights_host_.data(), weights_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    // Poison every output row so missing writes cannot reuse a previous result.
    MemsetAsync(output_.GetPtr<void>(), 0x5a, (guarded_.GetElementNumber() - 2) * sizeof(int32_t), stream);
    StreamSynchronize(stream);
  }

  void Run(bool shard) {
    params_.indexer_meta = shard ? &meta_ : &baseline_meta_;
    if (decode_) {
      PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams params{};
      params.q = &q_;
      params.weights = &weights_;
      params.indexer_meta = params_.indexer_meta;
      CheckStatus((shard ? decode_sharded_ : decode_baseline_).Forward(params, &output_));
    } else {
      CheckStatus((shard ? sharded_ : baseline_).Forward(params_, &output_));
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }

  std::vector<int32_t> Read() { return ReadOutput(guarded_, rows_); }

  static std::vector<int32_t> ReadOutput(const Tensor& guarded, size_t rows) {
    std::vector<int32_t> data(guarded.GetTotalBytes() / sizeof(int32_t));
    Memcpy(data.data(), guarded.GetPtr<void>(), guarded.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(data.front(), -2);
    EXPECT_EQ(data.back(), -2);
    return {data.begin() + 1, data.begin() + 1 + rows * kTopk};
  }

  void CheckBothPaths(Barrier& barrier) {
    for (bool shard : {false, true}) {
      Reset();
      barrier.Wait();
      Run(shard);
      CheckExpected(Read());
      barrier.Wait();
    }
  }

  void CheckExpected(const std::vector<int32_t>& data) {
    size_t row = 0;
    for (size_t r = 0; r < spec_.query_lens.size(); ++r) {
      for (int i = 0; i < spec_.query_lens[r]; ++i, ++row) {
        const int len = (spec_.seq_lens[r] - spec_.query_lens[r] + i + 1) / spec_.ratio;
        std::vector<int32_t> expected(kTopk, -1), actual(data.begin() + row * kTopk, data.begin() + (row + 1) * kTopk);
        for (int j = 0; j < std::min(len, kTopk); ++j) {
          const int token = r % 2 == 0 && len > kTopk ? len - kTopk + j : j;
          expected[j] = table_[r * pages_ + token / kBlock] * (kStride / kAttnDim) + token % kBlock;
        }
        if (len > kTopk) {
          std::sort(expected.begin(), expected.end());
          std::sort(actual.begin(), actual.end());
        }
        EXPECT_EQ(actual, expected) << "rank=" << sharded_.rank_ << " row=" << row << " len=" << len;
      }
    }
  }

  bool WillShard() const { return meta_.ratio_metas[spec_.ratio - 1].shard.enabled; }
  int64_t DecodeWork() const {
    const auto& lengths = meta_.ratio_metas[spec_.ratio - 1].seq_lens_host;
    const auto* begin = lengths.GetPtr<int32_t>();
    return std::accumulate(begin, begin + lengths.GetElementNumber(), int64_t{0});
  }

  Tensor LocalShardOutput() const {
    const size_t world = context_->global->GetTensorParallelSize();
    const size_t padded = (rows_ + world - 1) / world;
    const int rank = decode_ ? decode_sharded_.rank_ : sharded_.rank_;
    return output_.GetView({padded, kTopk}, rank * padded * kTopk);
  }

  void CheckPadding() const {
    const auto& shard = meta_.ratio_metas[spec_.ratio - 1].shard;
    std::vector<int32_t> local(shard.padded_rows * kTopk);
    Memcpy(local.data(), LocalShardOutput().GetPtr<void>(), local.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST);
    const size_t real_rows = std::min(shard.padded_rows, rows_ - shard.token_begin);
    EXPECT_TRUE(std::all_of(local.begin() + real_rows * kTopk, local.end(), [](int32_t value) {
      return value == kSendSentinel;
    })) << "padding must remain poisoned";
  }

 private:
  std::shared_ptr<Context> context_;
  Case spec_;
  bool decode_ = false;
  size_t rows_, pages_;
  FlashDsv4IndexerLayer baseline_, sharded_;
  PagedDsv4IndexerLayer decode_baseline_, decode_sharded_;
  Dsv4IndexerMeta owner_, baseline_owner_;
  Dsv4IndexerBatchMeta meta_, baseline_meta_;
  Tensor cos_sin_, cache_, q_, weights_, guarded_, output_;
  FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams params_{};
  std::vector<uint16_t> query_;
  std::vector<float> weights_host_;
  std::vector<int32_t> table_;
};

template <typename Fn>
void WithRanks(int world, Fn fn, size_t cp_size = 1) {
  int devices = 0;
  GetDeviceCount(&devices);
  if (devices < world) GTEST_SKIP() << "Need " << world << " XPU devices, found " << devices;
  Barrier barrier(world);
  BKCLUniqueId uid = GenerateBKCLUniqueID();
  std::vector<std::shared_ptr<Context>> contexts(world);
  std::mutex init_mutex;
  std::condition_variable init_ready;
  int next_rank = 0;
  // Serialize process-global device initialization; worker calls are stream-bound.
  std::vector<std::thread> threads;
  for (int r = 0; r < world; ++r)
    threads.emplace_back([&, r] {
      {
        std::unique_lock<std::mutex> lock(init_mutex);
        init_ready.wait(lock, [&] { return next_rank == r; });
        SetDevice(r);
        contexts[r] = std::make_shared<Context>();
        contexts[r]->device = std::make_shared<DeviceContext>(1);
        contexts[r]->global = std::make_shared<GlobalContext>(world, 1, 1, nullptr, cp_size);
        contexts[r]->device->ext->SetBKCLUniqueId(uid);
        ++next_rank;
        init_ready.notify_all();
      }
      barrier.Wait();
      contexts[r]->device->ext->InitBkcl(r, world);
      fn(contexts[r], r, barrier);
      barrier.Wait();
      DestroyBKCLParam(contexts[r]->device->ext->GetBKCLParam());
      // CUDA compatibility contexts are owned by their initialization thread.
      // Release device streams before that thread exits.
      contexts[r].reset();
    });
  for (auto& thread : threads) thread.join();
}

TEST(Dsv4IndexerTokenParallel, SupportedParallelConfigurations) {
  struct ConfigCase {
    const char* name;
    size_t tp;
    size_t dp;
    size_t cp;
    bool cuda_graph;
    bool supported;
  };
  for (const auto& spec : std::vector<ConfigCase>{{"TP2", 2, 1, 1, false, false},
                                                  {"TP4", 4, 1, 1, false, true},
                                                  {"TP8", 8, 1, 1, false, true},
                                                  {"attention DP", 4, 2, 1, false, false},
                                                  {"prefill CP", 4, 1, 2, false, false},
                                                  {"CP4 decode", 4, 1, 4, false, true},
                                                  {"CP4 with attention DP", 4, 2, 4, false, false},
                                                  {"CP4 with graph", 4, 1, 4, true, false},
                                                  {"CUDA graph", 4, 1, 1, true, false}}) {
    SCOPED_TRACE(spec.name);
    RuntimeConfig config;
    config.parallel_basic_config.tensor_parallel_size = spec.tp;
    config.parallel_basic_config.attn_data_parallel_size = spec.dp;
    config.parallel_basic_config.attn_cp_size = spec.cp;
    config.enable_cuda_graph = spec.cuda_graph;
    config.max_batch_size = spec.tp;
    config.max_step_token_num = 513;
    config.max_seq_len = 4096;
    EXPECT_EQ(Dsv4IndexerShardMeta::SupportsSharding(config), spec.supported);
  }
}

TEST(Dsv4IndexerTokenParallel, RoutedDecodeDisablesReplicatedTokenSharding) {
  RuntimeConfig config;
  config.parallel_basic_config.tensor_parallel_size = 4;
  config.parallel_basic_config.attn_data_parallel_size = 1;
  config.parallel_basic_config.attn_cp_size = 4;
  config.max_batch_size = 4;
  config.max_step_token_num = 512;
  ASSERT_TRUE(Dsv4IndexerShardMeta::SupportsSharding(config));
  config.parallel_basic_config.decode_grouping = 1;
  EXPECT_FALSE(Dsv4IndexerShardMeta::SupportsSharding(config));
  Dsv4IndexerShardMeta shard;
  shard.Init(config, 0);
  EXPECT_FALSE(shard.Enabled());
}

TEST(Dsv4IndexerTokenParallel, DecodeAllowsEmptyShards) {
  for (size_t world : {4u, 8u}) {
    RuntimeConfig config;
    config.parallel_basic_config.tensor_parallel_size = world;
    config.max_batch_size = world;
    config.max_step_token_num = 512;
    config.max_seq_len = 262144;
    Dsv4IndexerBatchMeta batch;
    batch.type = Dsv4IndexerBatchMeta::Type::kDecode;
    batch.token_num = 9;
    batch.query_lod_host = {0, 3, 9};
    for (uint32_t ratio : {1u, 2u}) {
      for (size_t rank = 0; rank < world; ++rank) {
        SCOPED_TRACE(testing::Message() << "TP=" << world << " C=" << ratio << " rank=" << rank);
        Dsv4IndexerShardMeta sharding;
        sharding.Init(config, rank);
        Dsv4IndexerRatioMeta local;
        local.compress_ratio = ratio;
        local.max_seq_kv = 262144 / ratio;
        local.seq_lens_host = Tensor(LOCATION_HOST, TYPE_INT32, {batch.token_num});
        std::fill_n(local.seq_lens_host.GetPtr<int32_t>(), batch.token_num, local.max_seq_kv);
        local.chunk_lod_host.assign(5, 0);
        sharding.Prepare(batch, local);
        const size_t padded = (batch.token_num + world - 1) / world;
        const size_t begin = std::min(batch.token_num, rank * padded);
        EXPECT_TRUE(local.shard.enabled);
        EXPECT_EQ(local.shard.padded_rows, padded);
        EXPECT_EQ(local.shard.token_begin, begin);
        EXPECT_EQ(local.shard.token_num, std::min(padded, batch.token_num - begin));
        if (ratio == 1 && begin == batch.token_num) {
          EXPECT_EQ(local.shard.request_begin, 2);
          EXPECT_EQ(local.shard.request_num, 0);
          ASSERT_EQ(local.chunk_lod_host.size(), 1u);
          EXPECT_EQ(local.chunk_lod_host[0], 0);
        }
      }
    }
  }
}

TEST(Dsv4IndexerTokenParallel, PrefillWorkThresholds) {
  struct Case {
    size_t rows;
    int max_kv, short_kv;
    size_t long_rows;
    bool enabled;
  };
  RuntimeConfig config;
  config.parallel_basic_config.tensor_parallel_size = 4;
  config.max_batch_size = 512;
  config.max_step_token_num = 2048;
  config.max_seq_len = 65536;
  Dsv4IndexerShardMeta sharding;
  sharding.Init(config, 0);
  for (uint32_t ratio : {1u, 2u}) {
    for (const auto& spec : std::vector<Case>{{511, 32768, 32768, 0, false},
                                              {512, 1536, 511, 0, false},
                                              {512, 1536, 512, 0, true},
                                              {512, 2048, 2047, 0, true},
                                              {512, 2048, 2048, 0, true},
                                              {512, 32768, 0, 4, true},
                                              {512, 32768, 0, 31, true},
                                              {512, 32768, 0, 32, true},
                                              {512, 32768, 1024, 64, true},
                                              {512, 32768, 8192, 256, true},
                                              {1024, 768, 768, 0, true},
                                              {1024, 1024, 1024, 0, true},
                                              {2048, 768, 768, 0, true}}) {
      SCOPED_TRACE(testing::Message() << "C=" << ratio << " rows=" << spec.rows << " long=" << spec.long_rows
                                      << " short KV=" << spec.short_kv);
      Dsv4IndexerBatchMeta batch;
      batch.token_num = spec.rows;
      Dsv4IndexerRatioMeta local;
      local.compress_ratio = ratio;
      local.max_seq_kv = spec.max_kv;
      local.seq_lens_host = Tensor(LOCATION_HOST, TYPE_INT32, {spec.rows});
      std::fill_n(local.seq_lens_host.GetPtr<int32_t>(), spec.rows, spec.short_kv);
      std::fill_n(local.seq_lens_host.GetPtr<int32_t>(), spec.long_rows, spec.max_kv);
      sharding.Prepare(batch, local);
      EXPECT_EQ(local.shard.enabled, spec.enabled);
    }
  }
}

TEST(Dsv4IndexerTokenParallel, Tp8ShardsPreserveCausalEndpoints) {
  constexpr size_t rows = 513, world = 8;
  constexpr int endpoint = 16003;
  RuntimeConfig config;
  config.parallel_basic_config.tensor_parallel_size = world;
  config.max_batch_size = world;
  config.max_step_token_num = rows;
  config.max_seq_len = endpoint;
  Dsv4IndexerBatchMeta batch;
  batch.token_num = rows;
  batch.batch_indices_host = Tensor(LOCATION_HOST, TYPE_INT32, {rows});
  std::fill_n(batch.batch_indices_host.GetPtr<int32_t>(), rows, 0);
  for (uint32_t ratio : {1u, 2u}) {
    Dsv4IndexerRatioMeta source;
    source.compress_ratio = ratio;
    source.max_seq_kv = endpoint / ratio;
    source.chunks.push_back({0, rows, endpoint / ratio, 0, 1, 0, rows, endpoint / static_cast<int>(ratio)});
    std::vector<int32_t> lods{0, rows, 0, endpoint / static_cast<int>(ratio)};
    if (ratio == 2) lods.insert(lods.end(), {0, endpoint});
    source.chunk_lod_host = lods;
    source.seq_lens_host = Tensor(LOCATION_HOST, TYPE_INT32, {rows});
    for (size_t row = 0; row < rows; ++row)
      source.seq_lens_host.GetPtr<int32_t>()[row] = (endpoint - rows + row + 1) / ratio;
    size_t covered = 0;
    for (size_t rank = 0; rank < world; ++rank) {
      SCOPED_TRACE(testing::Message() << "rank=" << rank << " C=" << ratio);
      Dsv4IndexerShardMeta sharding;
      sharding.Init(config, rank);
      auto local = source;
      local.chunk_lod_host = lods;
      sharding.Prepare(batch, local);
      ASSERT_TRUE(local.shard.enabled);
      for (const auto& chunk : local.chunks) {
        EXPECT_EQ(chunk.token_offset, covered);
        covered += chunk.token_num;
        const auto* lods = local.chunk_lod_host.data() + chunk.lod_offset;
        const int local_endpoint = ratio == 2 ? lods[5] : lods[3];
        for (size_t row = 0; row < chunk.token_num; ++row) {
          EXPECT_EQ((local_endpoint - static_cast<int>(chunk.token_num - row - 1)) / ratio,
                    source.seq_lens_host.GetPtr<int32_t>()[chunk.token_offset + row]);
        }
      }
    }
    EXPECT_EQ(covered, rows);
  }
}

TEST(Dsv4IndexerTokenParallel, CausalTopkMatchesReplicatedOutput) {
  WithRanks(4, [&](std::shared_ptr<Context> context, int rank, Barrier& barrier) {
    for (uint32_t ratio : {1u, 2u}) {
      const std::vector<Case> cases = {
          // Uneven shard sizes; C2 ends at an even uncompressed position.
          {ratio, {513}, {static_cast<int>(ratio * 2048)}},
          // Split requests and chunks across ranks; C2 retains odd endpoints.
          {ratio, {257, 256}, {static_cast<int>(ratio * 2048 + 1), static_cast<int>(ratio * 2304 + 1)}, 64},
          // The first three ranks exclude the long request and use a narrower logits stride.
          {ratio, {511, 1}, {static_cast<int>(ratio * 640), static_cast<int>(ratio * 8192 + 1)}},
          // Retain short rows beside long requests in the forced layout.
          {ratio, {3, 510}, {static_cast<int>(ratio * 3), static_cast<int>(ratio * 2048 + 1)}, 64}};
      for (const auto& spec : cases) {
        SCOPED_TRACE(testing::Message() << "rank=" << rank << " C=" << ratio << " requests=" << spec.query_lens.size());
        IndexerInput input(context, rank, spec, ShardingMode::kForced);
        EXPECT_TRUE(input.WillShard());
        const auto& ratio_meta = input.meta_.ratio_metas[ratio - 1];
        for (const auto& chunk : ratio_meta.chunks) {
          const auto lengths_begin = ratio_meta.seq_lens_host.GetPtr<int32_t>() + chunk.token_offset;
          EXPECT_EQ(chunk.max_seq_kv, *std::max_element(lengths_begin, lengths_begin + chunk.token_num));
        }
        input.CheckBothPaths(barrier);
        input.CheckPadding();
      }
    }
  });
}

TEST(Dsv4IndexerTokenParallel, PaddingAndShortRowsAreHandled) {
  WithRanks(4, [&](std::shared_ptr<Context> context, int rank, Barrier& barrier) {
    for (uint32_t ratio : {1u, 2u}) {
      const std::vector<Case> cases = {
          {ratio, {1}, {static_cast<int>(ratio * 640)}},  // Three empty ranks.
          {ratio, {3, 8}, {static_cast<int>(ratio * 3), static_cast<int>(ratio * 640 + 1)}, 4},
          {ratio, {520}, {static_cast<int>(ratio * 520)}, 128},  // Short rows precede top-k rows.
          {ratio, {5}, {static_cast<int>(ratio * 33001 + 1)}}};  // Logical positions above INT16 range.
      for (const auto& spec : cases) {
        SCOPED_TRACE(testing::Message() << "rank=" << rank << " C=" << ratio
                                        << " Q=" << std::accumulate(spec.query_lens.begin(), spec.query_lens.end(), 0));
        IndexerInput input(context, rank, spec, ShardingMode::kForced);
        EXPECT_TRUE(input.WillShard());
        input.CheckBothPaths(barrier);
        input.CheckPadding();
      }
    }
  });
}

TEST(Dsv4IndexerTokenParallel, SharedWorkspaceCanBeReusedAcrossLayers) {
  WithRanks(4, [&](std::shared_ptr<Context> context, int rank, Barrier& barrier) {
    auto& stream = context->device->GetPrimaryComputeStream();
    for (uint32_t ratio : {1u, 2u}) {
      // Allocate for a larger configured batch; AllGather must use the actual 513 rows.
      IndexerInput input(context, rank, {ratio, {513}, {static_cast<int>(ratio * 2048)}, 0, 8193},
                         ShardingMode::kForced);
      EXPECT_TRUE(input.WillShard());
      const size_t bytes = input.sharded_.GetWorkspaceSize();
      EXPECT_EQ(bytes, input.baseline_.GetWorkspaceSize());
      auto storage = std::make_shared<Tensor>(LOCATION_DEVICE, TYPE_BYTES, std::vector<size_t>{bytes + 32});
      MemsetAsync(storage->GetPtr<void>(), 0x5a, storage->GetTotalBytes(), stream);
      auto workspace = std::make_shared<Tensor>(storage->GetView({bytes}, 16));
      CheckStatus(input.baseline_.SetWorkspaceBuffer(workspace));
      CheckStatus(input.sharded_.SetWorkspaceBuffer(workspace));
      Tensor next_q = Upload(input.query_, TYPE_BF16, input.q_.shape);
      Tensor next_weights = Upload(input.weights_host_, TYPE_FP32, input.weights_.shape);
      Tensor next_guarded = Upload(std::vector<int32_t>(input.guarded_.GetElementNumber(), -2), TYPE_INT32);
      Tensor next_output = next_guarded.GetView(input.output_.shape, 1);
      auto next_params = input.params_;
      next_params.q = &next_q;
      next_params.weights = &next_weights;
      next_params.indexer_meta = &input.meta_;
      for (int repeat = 0; repeat < 2; ++repeat) {
        SCOPED_TRACE(testing::Message() << "rank=" << rank << " C=" << ratio << " repeat=" << repeat);
        input.Reset();
        MemcpyAsync(next_q.GetPtr<void>(), input.query_.data(), next_q.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
        MemcpyAsync(next_weights.GetPtr<void>(), input.weights_host_.data(), next_weights.GetTotalBytes(),
                    MEMCPY_HOST_TO_DEVICE, stream);
        barrier.Wait();
        // Both layer instances consume sharded metadata with independent inputs/outputs.
        // Enqueue consecutively on the same stream, without a host wait between calls.
        CheckStatus(input.sharded_.Forward(input.params_, &input.output_));
        CheckStatus(input.baseline_.Forward(next_params, &next_output));
        StreamSynchronize(stream);
        input.CheckExpected(input.Read());
        input.CheckExpected(IndexerInput::ReadOutput(next_guarded, input.rows_));
        std::vector<uint8_t> guards(32);
        Memcpy(guards.data(), storage->GetPtr<void>(), 16, MEMCPY_DEVICE_TO_HOST);
        Memcpy(guards.data() + 16, storage->GetPtr<uint8_t>() + 16 + bytes, 16, MEMCPY_DEVICE_TO_HOST);
        EXPECT_TRUE(std::all_of(guards.begin(), guards.end(), [](uint8_t value) { return value == 0x5a; }));
        barrier.Wait();
      }
    }
  });
}

TEST(Dsv4IndexerTokenParallel, GathersIntoOutputViewWithNonzeroOffset) {
  WithRanks(4, [&](std::shared_ptr<Context> context, int rank, Barrier& barrier) {
    for (uint32_t ratio : {1u, 2u}) {
      IndexerInput input(context, rank, {ratio, {513}, {static_cast<int>(ratio * 2048)}}, ShardingMode::kForced);
      ASSERT_TRUE(input.WillShard());
      const size_t gather_rows = 4 * input.meta_.ratio_metas[ratio - 1].shard.padded_rows;
      const size_t gather_count = gather_rows * kTopk;
      Tensor guarded = Upload(std::vector<int32_t>(gather_count + 2 * kTopk, -2), TYPE_INT32);
      Tensor output = guarded.GetView({gather_rows, kTopk}, kTopk);
      auto params = input.params_;
      params.indexer_meta = &input.meta_;
      input.Reset();
      barrier.Wait();
      CheckStatus(input.sharded_.Forward(params, &output));
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      std::vector<int32_t> actual(guarded.GetElementNumber());
      Memcpy(actual.data(), guarded.GetPtr<void>(), guarded.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
      EXPECT_TRUE(std::all_of(actual.begin(), actual.begin() + kTopk, [](int32_t value) { return value == -2; }));
      EXPECT_TRUE(std::all_of(actual.end() - kTopk, actual.end(), [](int32_t value) { return value == -2; }));
      input.CheckExpected({actual.begin() + kTopk, actual.begin() + kTopk + input.rows_ * kTopk});
      barrier.Wait();
    }
  });
}

}  // namespace
}  // namespace ksana_llm

// Shared entry point for kunlun_layer_test; XPU runtime initialization requires torch.
int main(int argc, char** argv) {
  // XRE reads the dual-launch queue configuration when Torch initializes XPU.
  // Set defaults before importing Torch, preserving shell overrides.
  if (!ksana_llm::IsEnvEnabled("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH")) {
    setenv("XPU_DUAL_LAUNCH_RESERVE_HWQ", "1", /*overwrite=*/0);
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8", /*overwrite=*/0);
  }
  ksana_llm::SetupDefaultRuntimeEnv();
  Py_Initialize();
  // C++ XMLIR kernels bypass Torch's lazy initialization of the scratch allocator.
  // Load the driver by the same soname Torch uses; libxpucuda may be a separate DSO.
  if (PyRun_SimpleString("import ctypes\n"
                         "import torch\n"
                         "if ctypes.CDLL('libcuda.so.1').cuInit(0) != 0:\n"
                         "    raise RuntimeError('Failed to initialize XPU CUDA compatibility driver')\n"
                         "torch.cuda.init()\n") != 0) {
    return 1;
  }
  testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Py_Finalize();
  return result;
}

namespace ksana_llm {
namespace {
TEST(Dsv4IndexerTokenParallelCp4, PrefillIsNeverShardedTwice) {
  RuntimeConfig config;
  config.parallel_basic_config.tensor_parallel_size = 4;
  config.parallel_basic_config.attn_cp_size = 4;
  config.max_batch_size = 64;
  config.max_step_token_num = 12288;
  Dsv4IndexerShardMeta shard;
  shard.Init(config, 0);
  ASSERT_TRUE(shard.Enabled());
  for (bool pcp_local : {false, true}) {
    Dsv4IndexerBatchMeta meta;
    meta.pcp_local = pcp_local;
    meta.token_num = 2048;
    for (uint32_t ratio : {1u, 2u}) {
      Dsv4IndexerRatioMeta local;
      local.compress_ratio = ratio;
      local.max_seq_kv = 32768;
      AssignSeqLengths(local, std::vector<int32_t>(meta.token_num, 32768));
      shard.Prepare(meta, local);
      EXPECT_FALSE(local.shard.enabled);
      EXPECT_EQ(local.shard.token_num, meta.token_num);
    }
  }
}

TEST(Dsv4IndexerTokenParallelCp4, DecodeWorkGatesAndEmptyFragments) {
  RuntimeConfig config;
  config.parallel_basic_config.tensor_parallel_size = 4;
  config.parallel_basic_config.attn_cp_size = 4;
  config.max_batch_size = 64;
  config.max_step_token_num = 512;
  for (uint32_t ratio : {1u, 2u}) {
    for (bool long_kv : {false, true}) {
      for (int rank = 0; rank < 4; ++rank) {
        Dsv4IndexerShardMeta owner;
        owner.Init(config, rank);
        Dsv4IndexerBatchMeta batch;
        batch.type = Dsv4IndexerBatchMeta::Type::kDecode;
        batch.token_num = 9;
        batch.query_lod_host = {0, 3, 9};
        Dsv4IndexerRatioMeta meta;
        meta.compress_ratio = ratio;
        meta.max_seq_kv = long_kv ? 262144 / ratio : 4095;
        AssignSeqLengths(meta, std::vector<int32_t>(9, meta.max_seq_kv));
        owner.Prepare(batch, meta);
        EXPECT_EQ(meta.shard.enabled, long_kv);
        if (long_kv && rank == 3) {
          EXPECT_EQ(meta.shard.token_num, 0u);
          if (ratio == 1) EXPECT_EQ(meta.chunk_lod_host, (std::vector<int32_t>{0}));
        }
      }
    }
  }
}

TEST(Dsv4IndexerTokenParallelCp4, LowerDecodeWorkBoundaryPreservesCp1Policy) {
  RuntimeConfig config;
  config.parallel_basic_config.tensor_parallel_size = 4;
  config.max_batch_size = 64;
  config.max_step_token_num = 512;
  for (size_t cp : {1u, 4u}) {
    config.parallel_basic_config.attn_cp_size = cp;
    Dsv4IndexerShardMeta owner;
    owner.Init(config, 0);
    ASSERT_TRUE(owner.Enabled());
    for (uint32_t ratio : {1u, 2u}) {
      for (bool at_boundary : {false, true}) {
        Dsv4IndexerBatchMeta batch;
        batch.type = Dsv4IndexerBatchMeta::Type::kDecode;
        batch.token_num = 4;
        batch.query_lod_host = {0, 1, 2, 3, 4};
        Dsv4IndexerRatioMeta meta;
        meta.compress_ratio = ratio;
        meta.max_seq_kv = 65536;
        AssignSeqLengths(meta, {65536, 65536, 65536, at_boundary ? 65536 : 65535});
        owner.Prepare(batch, meta);
        EXPECT_EQ(meta.shard.enabled, cp == 4 && at_boundary);
      }
    }
    Dsv4IndexerBatchMeta batch;
    batch.type = Dsv4IndexerBatchMeta::Type::kDecode;
    batch.token_num = 8;
    batch.query_lod_host = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    Dsv4IndexerRatioMeta meta;
    meta.compress_ratio = 1;
    meta.max_seq_kv = 131072;
    AssignSeqLengths(meta, std::vector<int32_t>(8, 131072));
    owner.Prepare(batch, meta);
    EXPECT_TRUE(meta.shard.enabled);  // Original CP1 1M boundary still works.
  }
}

TEST(Dsv4IndexerTokenParallelCp4, AutomaticallyShardsBelowOldWorkGateWithExactPhysicalTopk) {
  WithRanks(
      4,
      [&](std::shared_ptr<Context> context, int rank, Barrier& barrier) {
        for (uint32_t ratio : {1u, 2u}) {
          Case spec{ratio,
                    {2, 5, 6},
                    {static_cast<int>(ratio * 8192 + 1), static_cast<int>(ratio * 24576 + 1),
                     static_cast<int>(ratio * 32768 + 1)}};
          SCOPED_TRACE(testing::Message() << "rank=" << rank << " ratio=" << ratio);
          IndexerInput input(context, rank, spec, ShardingMode::kAutomatic, true);
          EXPECT_GE(input.DecodeWork(), 262144);
          EXPECT_LT(input.DecodeWork(), 1048576);
          ASSERT_TRUE(input.WillShard());
          input.CheckBothPaths(barrier);
          input.CheckPadding();
        }
      },
      4);
}

TEST(Dsv4IndexerTokenParallelCp4, DecodeTopkMatchesReplicatedAcrossMixedWidthsAndEmptyRanks) {
  WithRanks(
      4,
      [&](std::shared_ptr<Context> context, int rank, Barrier& barrier) {
        for (uint32_t ratio : {1u, 2u}) {
          for (const Case& spec :
               std::vector<Case>{{ratio, {1}, {static_cast<int>(ratio * 640)}},
                                 {ratio,
                                  {2, 5, 6},
                                  {static_cast<int>(ratio * 2048 + 1), static_cast<int>(ratio * 4096 + 1),
                                   static_cast<int>(ratio * 8192 + 1)}}}) {
            SCOPED_TRACE(testing::Message() << "CP4 rank=" << rank << " ratio=" << ratio);
            IndexerInput input(context, rank, spec, ShardingMode::kForced, true);
            ASSERT_TRUE(input.WillShard());
            input.CheckBothPaths(barrier);
            input.CheckPadding();
          }
        }
      },
      4);
}
}  // namespace
}  // namespace ksana_llm
