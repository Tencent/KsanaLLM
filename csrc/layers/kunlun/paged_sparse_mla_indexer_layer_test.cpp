/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Paged (kpool) indexer layer, persistent decode branch, through the real
// Forward. Nothing else in the suite drives this branch end to end: the kernel
// tests compare F1/F3 in isolation, so a step that writes the wrong K into the
// pool cache still passes every existing case.
//
// The first two cases assert what the layer publishes to the pool state and stay
// independent of top-k. The replay cases additionally compare the published
// indices against an eager step taken from the same raw inputs, so a captured
// graph that froze its gather extent fails instead of silently scoring a row
// that was never gathered.

#include <cuda_runtime.h>

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/glm5_int8_kv.h"
#include "configure/context.h"
#include "configure/global_context.h"
#include "configure/model_structures.h"
#include "device/device_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/dsa_indexer_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/paged_sparse_mla_indexer_layer.h"
#include "layers/position_encoding.h"
#include "test.h"

namespace ksana_llm {
namespace {

// Serving injects CUDART_DUMMY_REGISTER=1 unconditionally
// (csrc/configure/kunlun/env_setup.cpp); a standalone gtest binary must match it
// before the XPU runtime initializes or every cudaStreamBeginCapture returns 801.
const bool kCudartDummyRegisterReady = [] {
  setenv("CUDART_DUMMY_REGISTER", "1", /*overwrite=*/0);
  return true;
}();

using kunlun_host::Fp32ToBf16Rounded;
using kunlun_host::HalfToFp32;

constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kIndexTopk = 2048;
constexpr int kKpool = 4;
constexpr int kBlockTokens = 64;
constexpr int kMaxSeq = 256;
constexpr int kMaxPools = kMaxSeq / kKpool;
constexpr int kTailSize = kKpool - 1 + 1;  // pool_size - 1 + max_decode_tokens
constexpr int kSlots = 2;
constexpr int kBlockBytes = 1 << 16;
constexpr int kRowsPerBlock = kBlockBytes / (kHeadDim * 2);
// Distinctive bf16 bit pattern used to detect rows the gather never wrote.
constexpr uint16_t kSentinel = 0x7f00;
constexpr int kBlocks = 8;
constexpr int kTableCols = 4 * (kMaxSeq / kBlockTokens - 1) + 1;
constexpr int kOutCols = kIndexTopk + kKpool - 1;
constexpr int kAttentionStride = kOutCols + kOutCols % 2;  // XFA requires an even physical row width.
constexpr int kScoreStride = std::max(kMaxPools, 2051);
// Above 2052 pools while still fitting the workspace envelope: the replay case
// captures at 2051 valid gather rows and replays with 2052.
constexpr int kReplayMaxSeq = 8256;

class PagedSparseMlaIndexerLayerTest : public testing::Test {
 protected:
  // Workload envelope hook: the base fixture stays tiny, the replay case needs
  // to cross the 2052-pool boundary.
  virtual int MaxSeq() const { return kMaxSeq; }
  virtual int CacheBlocks() const { return kBlocks; }

  void SetUp() override {
    max_seq_ = MaxSeq();
    max_pools_ = max_seq_ / kKpool;
    table_cols_ = 4 * (max_seq_ / kBlockTokens - 1) + 1;
    score_stride_ = std::max(max_pools_, 2051);
    blocks_ = CacheBlocks();
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = 16;
    runtime_config_.max_batch_size = 1;
    runtime_config_.attn_backend_config.block_size = kBlockBytes;

    layer_ = std::make_unique<PagedSparseMlaIndexerLayer>();
    ASSERT_TRUE(layer_->Init(InitParams(), runtime_config_, context_, 0).OK());
    workspace_ = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                                          std::vector<size_t>{layer_->GetWorkspaceSize()});
    ASSERT_TRUE(layer_->SetWorkspaceBuffer(workspace_).OK());

    // Pool state: one ring of kTailSize K rows per slot, one pooled row per
    // 128-wide bf16 index row inside a physical cache block.
    state_stride_ = kTailSize * kHeadDim;  // bf16 elements per slot
    state_buffer_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {kSlots, static_cast<size_t>(state_stride_ * 2)});
    tail_k_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kSlots * state_stride_)});
    tail_score_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(kSlots * state_stride_)});
    cache_rows_ = static_cast<size_t>(blocks_) * kRowsPerBlock;
    cache_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {cache_rows_, kHeadDim});
    FillDevice(tail_k_, 0x3f80);  // 1.0f, so an unwritten row is detectable
    FillDevice(tail_score_, 0x3f80);
    FillDevice(cache_, 0x3f80);

    cache_ptrs_host_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
    cache_ptrs_host_.GetPtr<int64_t>()[0] = blocks_;
    cache_ptrs_host_.GetPtr<int64_t>()[1] = reinterpret_cast<int64_t>(cache_.GetPtr<uint16_t>());
    state_ptrs_host_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
    state_ptrs_host_.GetPtr<int64_t>()[0] = kBlocks;
    state_ptrs_host_.GetPtr<int64_t>()[1] = reinterpret_cast<int64_t>(tail_k_.GetPtr<uint16_t>());
    state_ptrs_host_.GetPtr<int64_t>()[2] = reinterpret_cast<int64_t>(tail_score_.GetPtr<uint16_t>());

    BuildMeta();
    BuildParams();
  }

  std::vector<std::any> InitParams() const {
    return {std::any(kHeads),
            std::any(kHeadDim),
            std::any(0),  // rope_head_dim: NO_ROPE keeps the cos/sin cache out
            std::any(kIndexTopk),
            std::any(kBlockTokens),
            std::any(128),  // quant_block_size
            std::any(NO_ROPE),
            std::any(0.0f),  // rope_theta, unused
            std::any(static_cast<void*>(nullptr)),
            std::any(RoPEScalingFactor{}),
            std::any(1),        // max_batch_size
            std::any(max_seq_),  // max_seq_len
            std::any(0),        // layer_index: selects the first tail/cache slot pair
            std::any(1),        // layer_num
            std::any(false),    // is_neox (negated by Init)
            std::any(std::string("")),
            std::any(static_cast<uint32_t>(kKpool)),  // compress_ratio
            std::any(0),                              // hierarchical_mode
            std::any(static_cast<uint32_t>(0)),
            std::any(static_cast<uint32_t>(0)),
            std::any(1)};  // max_decode_tokens_per_req: one query token per request
  }

  template <typename T>
  Tensor Upload(DataType dtype, const std::vector<T>& host, std::vector<size_t> shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return tensor;
  }

  template <typename T>
  Tensor HostTensor(DataType dtype, const std::vector<T>& host, std::vector<size_t> shape) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    std::memcpy(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T));
    return tensor;
  }

  // Forward runs on the primary compute stream; the copy helpers below use the
  // memory-manage stream, so a readback or a refill issued without this wait can
  // race the kernels of the step under test.
  void WaitCompute() { StreamSynchronize(context_->device->GetPrimaryComputeStream()); }

  void FillDevice(Tensor& tensor, uint16_t bits) {
    WaitCompute();
    std::vector<uint16_t> host(tensor.GetElementNumber(), bits);
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
  }

  std::vector<uint16_t> DownloadBf16(const Tensor& tensor) {
    WaitCompute();
    std::vector<uint16_t> host(tensor.GetElementNumber());
    MemcpyAsync(host.data(), tensor.GetPtr<uint16_t>(), host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return host;
  }

  std::vector<int32_t> DownloadInt32(const Tensor& tensor) {
    WaitCompute();
    std::vector<int32_t> host(tensor.GetElementNumber());
    MemcpyAsync(host.data(), tensor.GetPtr<int32_t>(), host.size() * sizeof(int32_t), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());
    return host;
  }

  void PoisonPublishedIndices() {
    WaitCompute();
    // Force every invocation, including replay, to write the alignment lane.
    const std::vector<int32_t> poison(output_.GetElementNumber(), 0x13572468);
    Memcpy(output_.GetPtr<void>(), poison.data(), output_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  }

  // Refresh one step's inputs in place. A captured graph holds these device
  // addresses, so capture and replay must reuse the same buffers.
  void UpdateStep(int seq_len) {
    seq_len_ = seq_len;
    const std::vector<int64_t> params{0, static_cast<int64_t>(seq_len) - 1, 1};
    Memcpy(meta_params_.GetPtr<void>(), params.data(), params.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);
    // Mirror Glm5NextPagedAttentionMetaBuilder::PrepareKpoolDecode: at most 512
    // closed pools keep one visible dummy score row, above that the ranked path
    // packs every pool into the score LoD.
    const int32_t pools = seq_len / kKpool;
    const int32_t score_rows = pools > 512 ? pools : 1;
    const std::vector<int32_t> meta{pools, seq_len % kKpool, 0, 1, 0, score_rows};
    std::memcpy(meta_host_.GetPtr<void>(), meta.data(), meta.size() * sizeof(int32_t));
    Memcpy(meta_device_.GetPtr<void>(), meta.data(), meta.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
    const int32_t len32 = seq_len;
    Memcpy(seq_lens_.GetPtr<void>(), &len32, sizeof(len32), MEMCPY_HOST_TO_DEVICE);
    Memcpy(kpool_seq_lens_.GetPtr<void>(), &len32, sizeof(len32), MEMCPY_HOST_TO_DEVICE);
  }

  // Persistent decode metadata for one request at `seq_len` tokens.
  void BuildMeta() {
    std::vector<int64_t> params(3, 0);
    params[0] = 0;             // state slot
    params[1] = seq_len_ - 1;  // position of this step's token
    params[2] = 1;             // active gate
    meta_params_ = Upload(TYPE_INT64, params, {3});

    std::vector<int32_t> meta(4 + 2, 0);
    meta[0] = seq_len_ / kKpool;  // closed pools
    meta[1] = seq_len_ % kKpool;  // ring remainder
    meta[2] = 0;                  // query LoD start
    meta[3] = 1;                  // query LoD end
    meta[4] = 0;                  // score LoD start
    meta[5] = max_pools_;         // score LoD end: keep the full gather
    meta_host_ = HostTensor(TYPE_INT32, meta, {meta.size()});
    std::vector<size_t> meta_shape{6};
    meta_device_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, meta_shape);
    Memcpy(meta_device_.GetPtr<void>(), meta.data(), meta.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);

    std::vector<int32_t> table(static_cast<size_t>(kSlots) * table_cols_, 0);
    table_host_ = HostTensor(TYPE_INT32, table, {static_cast<size_t>(kSlots), static_cast<size_t>(table_cols_)});
    table_device_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                           {static_cast<size_t>(kSlots), static_cast<size_t>(table_cols_)});
    Memcpy(table_device_.GetPtr<void>(), table.data(), table.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);

    std::vector<int64_t> score_loc(static_cast<size_t>(max_pools_), 0);
    score_loc_host_ = HostTensor(TYPE_INT64, score_loc, {1, static_cast<size_t>(max_pools_)});
    score_loc_device_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {1, static_cast<size_t>(max_pools_)});
    Memcpy(score_loc_device_.GetPtr<void>(), score_loc.data(), score_loc.size() * sizeof(int64_t),
           MEMCPY_HOST_TO_DEVICE);

    pages_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, static_cast<size_t>(max_seq_ / kBlockTokens)});
    std::vector<int32_t> pages(static_cast<size_t>(max_seq_ / kBlockTokens));
    for (size_t i = 0; i < pages.size(); ++i) pages[i] = static_cast<int32_t>(i);
    Memcpy(pages_.GetPtr<void>(), pages.data(), pages.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);

    meta_tail_k_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kSlots, kTailSize, static_cast<size_t>(kHeadDim)});
    meta_tail_score_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kSlots, kTailSize, static_cast<size_t>(kHeadDim)});
    gathered_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, static_cast<size_t>(max_pools_),
                                                                    static_cast<size_t>(kHeadDim)});
    rotated_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, static_cast<size_t>(kHeadDim)});
    meta_weights_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, kHeads});
    logits_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, static_cast<size_t>(score_stride_)});
    mqa_logits_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, static_cast<size_t>(max_pools_)});
    packed_indices_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, static_cast<size_t>(kOutCols)});

    std::vector<int32_t> seq_lens{seq_len_};
    seq_lens_ = Upload(TYPE_INT32, seq_lens, {1});
  }

  void BuildParams() {
    // K is the raw wk projection: a nonzero mean and a wide range make the
    // normalized row differ from the input well beyond bf16 rounding.
    std::vector<uint16_t> k_bits(static_cast<size_t>(kHeadDim));
    k_host_float_.assign(static_cast<size_t>(kHeadDim), 0.f);
    for (int i = 0; i < kHeadDim; ++i) {
      k_host_float_[static_cast<size_t>(i)] = 2.0f + 0.5f * static_cast<float>(i);
      k_bits[static_cast<size_t>(i)] = Fp32ToBf16Rounded(k_host_float_[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < kHeadDim; ++i) {
      k_host_float_[static_cast<size_t>(i)] = HalfToFp32<bfloat16>(k_bits[static_cast<size_t>(i)]);
    }
    k_ = Upload(TYPE_BF16, k_bits, {1, static_cast<size_t>(kHeadDim)});

    std::vector<uint16_t> gamma(static_cast<size_t>(kHeadDim));
    std::vector<uint16_t> beta(static_cast<size_t>(kHeadDim));
    for (int i = 0; i < kHeadDim; ++i) {
      // Non-trivial scale/bias so a missing norm cannot be masked by gamma==1.
      gamma[static_cast<size_t>(i)] = Fp32ToBf16Rounded(1.0f + 0.001f * static_cast<float>(i));
      beta[static_cast<size_t>(i)] = Fp32ToBf16Rounded(0.25f);
    }
    k_norm_weight_ = Upload(TYPE_BF16, gamma, {static_cast<size_t>(kHeadDim)});
    k_norm_bias_ = Upload(TYPE_BF16, beta, {static_cast<size_t>(kHeadDim)});

    std::vector<float> weights(static_cast<size_t>(kHeads), 1.0f);
    weights_ = Upload(TYPE_FP32, weights, {1, kHeads});

    std::vector<uint16_t> gate(static_cast<size_t>(kHeadDim), Fp32ToBf16Rounded(1.0f));
    gate_score_ = Upload(TYPE_BF16, gate, {1, static_cast<size_t>(kHeadDim)});

    std::vector<float> ape(static_cast<size_t>(kKpool) * kHeadDim, 0.0f);
    for (size_t i = 0; i < ape.size(); ++i) ape[i] = 0.01f * static_cast<float>(i % 7);
    ape_ = Upload(TYPE_FP32, ape, {kKpool, static_cast<size_t>(kHeadDim)});

    std::vector<int32_t> slots{0};
    state_indices_ = Upload(TYPE_INT32, slots, {1});
    std::vector<int32_t> seq_lens{seq_len_};
    kpool_seq_lens_ = Upload(TYPE_INT32, seq_lens, {1});
    std::vector<int32_t> table(static_cast<size_t>(kSlots) * table_cols_, 0);
    block_table_ = Upload(TYPE_INT32, table, {static_cast<size_t>(kSlots), static_cast<size_t>(table_cols_)});
    output_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, static_cast<size_t>(kAttentionStride)});

    decode_meta_.params_host = meta_params_;
    decode_meta_.params = meta_params_;
    decode_meta_.meta_host = meta_host_;
    decode_meta_.meta = meta_device_;
    decode_meta_.seq_lens = seq_lens_;
    decode_meta_.table_host = table_host_;
    decode_meta_.table = table_device_;
    decode_meta_.score_loc_host = score_loc_host_;
    decode_meta_.score_loc = score_loc_device_;
    decode_meta_.pages = pages_;
    decode_meta_.tail_k = meta_tail_k_;
    decode_meta_.tail_score = meta_tail_score_;
    decode_meta_.gathered = gathered_;
    decode_meta_.rotated = rotated_;
    decode_meta_.weights = meta_weights_;
    decode_meta_.logits = logits_;
    decode_meta_.mqa_logits = mqa_logits_;
    decode_meta_.packed_indices = packed_indices_;
    decode_meta_.max_seq_len = max_seq_;

    params_ = PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams{};
    params_.q = &q_tensor_;
    params_.k = &k_;
    params_.k_norm_weight = &k_norm_weight_;
    params_.k_norm_bias = &k_norm_bias_;
    params_.k_norm_eps = kEps;
    params_.weights = &weights_;
    params_.quant_workspace = nullptr;
    params_.rotary_embedding_pos = nullptr;
    params_.block_table = &block_table_;
    params_.expanded_block_table = nullptr;
    params_.cu_seq_len_end = nullptr;
    params_.layer_kv_cache_ptr = &cache_ptrs_host_;
    params_.schedule_meta = nullptr;
    params_.max_compressed_seq_len = max_seq_ / kKpool;
    params_.sched_meta_initialized = true;
    params_.gate_score = &gate_score_;
    params_.index_kpool_compress_ape = &ape_;
    params_.layer_kpool_state_ptr = &state_ptrs_host_;
    params_.kpool_state_indices = &state_indices_;
    params_.kpool_state_buffer = &state_buffer_;
    params_.kpool_seq_lens = &kpool_seq_lens_;
    params_.kunlun_decode_meta = &decode_meta_;
  }

  std::vector<float> ExpectedNormalizedK() {
    float mean = 0.f;
    for (float v : k_host_float_) mean += v;
    mean /= static_cast<float>(k_host_float_.size());
    float var = 0.f;
    for (float v : k_host_float_) var += (v - mean) * (v - mean);
    var /= static_cast<float>(k_host_float_.size());
    const float denom = std::sqrt(var + kEps);
    std::vector<uint16_t> gamma_bits = DownloadBf16(k_norm_weight_);
    std::vector<uint16_t> beta_bits = DownloadBf16(k_norm_bias_);
    std::vector<float> out(static_cast<size_t>(kHeadDim));
    for (int i = 0; i < kHeadDim; ++i) {
      const float g = HalfToFp32<bfloat16>(gamma_bits[static_cast<size_t>(i)]);
      const float b = HalfToFp32<bfloat16>(beta_bits[static_cast<size_t>(i)]);
      out[static_cast<size_t>(i)] = (k_host_float_[static_cast<size_t>(i)] - mean) / denom * g + b;
    }
    return out;
  }

  // Row of the tail ring this step's token lands in (see kpool_decode_update_write:
  // tail_k[req, positions % tail_size]).
  const uint16_t* RingRow(const std::vector<uint16_t>& ring, int slot, int row) const {
    return ring.data() + (static_cast<size_t>(slot) * state_stride_ + static_cast<size_t>(row) * kHeadDim);
  }

  static constexpr float kEps = 1e-5f;

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
  std::unique_ptr<PagedSparseMlaIndexerLayer> layer_{nullptr};
  std::shared_ptr<Tensor> workspace_{nullptr};

  int seq_len_ = 6;
  int max_seq_ = kMaxSeq;
  int max_pools_ = kMaxPools;
  int table_cols_ = kTableCols;
  int score_stride_ = kScoreStride;
  int blocks_ = kBlocks;
  int state_stride_ = 0;
  size_t cache_rows_ = 0;
  Tensor state_buffer_;
  Tensor tail_k_;
  Tensor tail_score_;
  Tensor cache_;
  Tensor cache_ptrs_host_;
  Tensor state_ptrs_host_;

  Tensor meta_params_;
  Tensor meta_host_;
  Tensor meta_device_;
  Tensor table_host_;
  Tensor table_device_;
  Tensor score_loc_host_;
  Tensor score_loc_device_;
  Tensor pages_;
  Tensor meta_tail_k_;
  Tensor meta_tail_score_;
  Tensor gathered_;
  Tensor rotated_;
  Tensor meta_weights_;
  Tensor logits_;
  Tensor mqa_logits_;
  Tensor packed_indices_;
  Tensor seq_lens_;

  Tensor k_;
  Tensor q_tensor_;
  Tensor k_norm_weight_;
  Tensor k_norm_bias_;
  Tensor weights_;
  Tensor gate_score_;
  Tensor ape_;
  Tensor state_indices_;
  Tensor kpool_seq_lens_;
  Tensor block_table_;
  Tensor output_;
  KunlunKpoolDecodeMeta decode_meta_;
  PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams params_;
  std::vector<float> k_host_float_;
};

// The persistent branch stores its own K into the pool ring; it must store the
// same normalized K the prefill path writes, otherwise decode rows and history
// live in different spaces and every later top-k is polluted.
TEST_F(PagedSparseMlaIndexerLayerTest, PersistentDecodeStoresNormalizedK) {
  q_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, static_cast<size_t>(kHeadDim)});
  FillDevice(q_tensor_, Fp32ToBf16Rounded(0.5f));
  PoisonPublishedIndices();

  const Status status = layer_->Forward(params_, &output_);
  ASSERT_TRUE(status.OK()) << "Forward failed: " << status.GetMessage();
  // The selector stays packed at 2051 while the real published row is 2052.
  // The even-alignment column must be padding, not an additional selected token.
  ASSERT_EQ(output_.shape[1], static_cast<size_t>(kAttentionStride));
  EXPECT_EQ(packed_indices_.shape, (std::vector<size_t>{1, static_cast<size_t>(kOutCols)}));
  EXPECT_EQ(DownloadInt32(output_).back(), -1);

  const std::vector<uint16_t> ring = DownloadBf16(tail_k_);
  const int ring_row = (seq_len_ - 1) % kTailSize;
  const uint16_t* stored = RingRow(ring, /*slot=*/0, ring_row);
  const std::vector<float> expected = ExpectedNormalizedK();

  float max_abs = 0.f;
  for (int i = 0; i < kHeadDim; ++i) {
    const float got = HalfToFp32<bfloat16>(stored[i]);
    // std::max would keep a finite max_abs when one element is NaN, so check
    // finiteness first: a NaN output must fail rather than look like a match.
    ASSERT_TRUE(std::isfinite(got)) << "normalized K is not finite at element " << i;
    max_abs = std::max(max_abs, std::fabs(got - expected[static_cast<size_t>(i)]));
  }
  // The expected row is the fp32 normalization rounded once to bf16, so the only
  // room needed is bf16 storage: |x| <= 1 makes one ulp 2^-8. Two steps cover a
  // normalize-then-round difference; the old 0.05 bound could not tell a
  // correctly normalized row from a slightly wrong one.
  constexpr float kTwoBf16Ulp = 2.0f * 0.00390625f;  // 2 * 2^-8
  EXPECT_LT(max_abs, kTwoBf16Ulp) << "stored K is not the normalized K; max_abs=" << max_abs;

  // The exact regression: the raw projection must not appear anywhere in the ring.
  int raw_rows = 0;
  for (int slot = 0; slot < kSlots; ++slot) {
    for (int row = 0; row < kTailSize; ++row) {
      const uint16_t* candidate = RingRow(ring, slot, row);
      bool equal = true;
      for (int i = 0; i < kHeadDim && equal; ++i) {
        equal = candidate[i] == Fp32ToBf16Rounded(k_host_float_[static_cast<size_t>(i)]);
      }
      if (equal) ++raw_rows;
    }
  }
  EXPECT_EQ(raw_rows, 0) << "the un-normalized wk output reached the pool cache";
}

// The gather may narrow to the rows the MQA LoD addresses, but only when the row
// count is chosen per step. A captured graph freezes that count, so capture must
// keep the full capacity even though the device LoD is smaller.
TEST_F(PagedSparseMlaIndexerLayerTest, GraphCaptureKeepsFullGatherCapacity) {
  q_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, static_cast<size_t>(kHeadDim)});
  FillDevice(q_tensor_, Fp32ToBf16Rounded(0.5f));

  // Address only one row so eager is allowed to narrow.
  std::vector<int32_t> meta(6, 0);
  meta[0] = seq_len_ / kKpool;
  meta[1] = seq_len_ % kKpool;
  meta[2] = 0;
  meta[3] = 1;
  meta[4] = 0;
  meta[5] = 1;  // score LoD end == one valid row
  meta_host_ = HostTensor(TYPE_INT32, meta, {meta.size()});
  meta_device_ = Upload(TYPE_INT32, meta, {meta.size()});
  decode_meta_.meta_host = meta_host_;
  decode_meta_.meta = meta_device_;

  auto sentinel_rows = [this]() {
    const std::vector<uint16_t> gathered = DownloadBf16(gathered_);
    int untouched = 0;
    for (int row = 0; row < max_pools_; ++row) {
      const uint16_t* candidate = gathered.data() + static_cast<size_t>(row) * kHeadDim;
      bool sentinel = true;
      for (int i = 0; i < kHeadDim && sentinel; ++i) sentinel = candidate[i] == kSentinel;
      if (sentinel) ++untouched;
    }
    return untouched;
  };

  params_.graph_capturing = false;
  FillDevice(gathered_, kSentinel);
  PoisonPublishedIndices();
  const Status eager_status = layer_->Forward(params_, &output_);
  ASSERT_TRUE(eager_status.OK()) << "Forward failed: " << eager_status.GetMessage();
  EXPECT_GT(sentinel_rows(), 0) << "eager did not narrow the gather to the addressed rows";
  EXPECT_EQ(DownloadInt32(output_).back(), -1);

  params_.graph_capturing = true;
  FillDevice(gathered_, kSentinel);
  PoisonPublishedIndices();
  const Status capture_status = layer_->Forward(params_, &output_);
  ASSERT_TRUE(capture_status.OK()) << "Forward failed: " << capture_status.GetMessage();
  EXPECT_EQ(sentinel_rows(), 0) << "graph capture narrowed the gather; a later replay would read stale rows";
  EXPECT_EQ(DownloadInt32(output_).back(), -1);
}

// The replay cases run on a wider envelope than the tiny base fixture: one needs
// the pool boundary, the other the visible-to-ranked token boundary.
class PagedSparseMlaIndexerRankedChainTest : public PagedSparseMlaIndexerLayerTest {
 protected:
  int MaxSeq() const override { return 4096; }
  int CacheBlocks() const override { return 66; }

  KunlunKpoolDecodeMeta MakeQueryMeta(int len) {
    auto step = decode_meta_;
    const int count = len / kKpool;
    const std::vector<int64_t> params{0, len - 1, 1};
    const std::vector<int32_t> info{count, len % kKpool, 0, 1, 0, count};
    std::vector<int64_t> locs(max_pools_, 0);
    for (int pool = 0; pool < count; ++pool) locs[pool] = (1 + pool / 16) * kRowsPerBlock + pool % 16;
    step.params_host = HostTensor(TYPE_INT64, params, {3});
    step.params = Upload(TYPE_INT64, params, {3});
    step.meta_host = HostTensor(TYPE_INT32, info, {6});
    step.meta = Upload(TYPE_INT32, info, {6});
    step.score_loc_host = HostTensor(TYPE_INT64, locs, {1, static_cast<size_t>(max_pools_)});
    step.score_loc = Upload(TYPE_INT64, locs, {1, static_cast<size_t>(max_pools_)});
    step.seq_lens_host = HostTensor(TYPE_INT32, std::vector<int32_t>{len}, {1});
    step.seq_lens = Upload(TYPE_INT32, std::vector<int32_t>{len}, {1});
    return step;
  }

  void RunChain(int q_len) {
    constexpr int kRounds = 4;
    constexpr int kPrefix = 2562;  // The first two queries cross score_loc's old 640 -> 641 row boundary.
    // One block id per page group of kPageTableCols columns: the page table interleaves the block id with the
    // other per-page fields, so a page's id lives at page * kPageTableCols.
    constexpr int kPageTableCols = 4;
    // table_cols_ is the row width, kPageTableCols the per-page group: page p's block id sits at p * kPageTableCols,
    // followed by that page's other three fields. So the width is (pages - 1) full groups plus the last block id.
    ASSERT_EQ((table_cols_ - 1) % kPageTableCols, 0) << "page group width changed; update the fill below";
    std::vector<int32_t> table(kSlots * table_cols_, 0);
    std::vector<int32_t> blocks(max_seq_ / kBlockTokens);
    for (size_t page = 0; page < blocks.size(); ++page) {
      blocks[page] = 1 + page;
      table[kPageTableCols * page] = blocks[page];
    }
    table_host_ = HostTensor(TYPE_INT32, table, {kSlots, static_cast<size_t>(table_cols_)});
    table_device_ = Upload(TYPE_INT32, table, {kSlots, static_cast<size_t>(table_cols_)});
    decode_meta_.table_host = table_host_;
    decode_meta_.table = table_device_;
    block_table_ = Upload(TYPE_INT32, blocks, {1, blocks.size()});

    auto prefix_cache = DownloadBf16(cache_);
    for (int pool = 0; pool < kPrefix / kKpool; ++pool) {
      const size_t loc = static_cast<size_t>(1 + pool / 16) * kRowsPerBlock + pool % 16;
      for (int c = 0; c < kHeadDim; ++c) {
        prefix_cache[loc * kHeadDim + c] = Fp32ToBf16Rounded(0.2f * std::sin(pool * 0.07f + c * 0.03f));
      }
    }
    Memcpy(cache_.GetPtr<void>(), prefix_cache.data(), cache_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    const auto prefix_tail_k = DownloadBf16(tail_k_);
    const auto prefix_tail_score = DownloadBf16(tail_score_);
    std::vector<std::vector<KunlunKpoolDecodeMeta>> plans(kRounds);
    for (int round = 0; round < kRounds; ++round) {
      for (int t = 0; t < q_len; ++t) plans[round].push_back(MakeQueryMeta(kPrefix + round * q_len + t + 1));
    }
    std::vector<uint16_t> q_bits(q_len * kHeads * kHeadDim), k_bits(q_len * kHeadDim), gate_bits(k_bits.size());
    std::vector<float> weights(q_len * kHeads);
    for (size_t i = 0; i < q_bits.size(); ++i) q_bits[i] = Fp32ToBf16Rounded(0.3f * std::sin(i * 0.013f));
    for (size_t i = 0; i < k_bits.size(); ++i) {
      k_bits[i] = Fp32ToBf16Rounded(0.1f * std::cos(i * 0.017f));
      gate_bits[i] = Fp32ToBf16Rounded(0.1f * std::sin(i * 0.019f));
    }
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.5f + 0.001f * i;
    Tensor full_q = Upload(TYPE_BF16, q_bits, {static_cast<size_t>(q_len), kHeads, kHeadDim});
    Tensor full_k = Upload(TYPE_BF16, k_bits, {static_cast<size_t>(q_len), kHeadDim});
    Tensor full_gate = Upload(TYPE_BF16, gate_bits, {static_cast<size_t>(q_len), kHeadDim});
    Tensor full_weights = Upload(TYPE_FP32, weights, {static_cast<size_t>(q_len), kHeads});
    Tensor query(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, kHeadDim});
    Tensor key(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeadDim});
    Tensor reference(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kRounds * q_len), kAttentionStride});
    Stream& compute = context_->device->GetPrimaryComputeStream();
    auto* xctx = static_cast<xpytorch::xpu::api::Context*>(context_->device->ext->GetXpuKernelContext(compute.Get()));
    for (int round = 0; round < kRounds; ++round) {
      for (int t = 0; t < q_len; ++t) {
        ASSERT_EQ(XpuCopy<bfloat16>(xctx, full_q.GetPtr<bfloat16>() + t * kHeads * kHeadDim,
                                    query.GetPtr<bfloat16>(), query.GetElementNumber()), 0);
        ASSERT_EQ(XpuCopy<bfloat16>(xctx, full_k.GetPtr<bfloat16>() + t * kHeadDim,
                                    key.GetPtr<bfloat16>(), key.GetElementNumber()), 0);
        Tensor gate = full_gate.GetView({1, kHeadDim}, t * kHeadDim);
        Tensor weight = full_weights.GetView({1, kHeads}, t * kHeads);
        auto input = params_;
        input.q = &query;
        input.k = &key;
        input.gate_score = &gate;
        input.weights = &weight;
        input.kunlun_decode_meta = &plans[round][t];
        input.kpool_seq_lens = &plans[round][t].seq_lens;
        ASSERT_TRUE(layer_->Forward(input, &output_).OK());
        ASSERT_EQ(XpuCopy<int32_t>(xctx, output_.GetPtr<int32_t>(),
                                   reference.GetPtr<int32_t>() + (round * q_len + t) * kAttentionStride,
                                   output_.GetElementNumber()), 0);
      }
    }
    const auto expected = DownloadInt32(reference);
    const auto expected_cache = DownloadBf16(cache_);
    const auto expected_tail_k = DownloadBf16(tail_k_);
    const auto expected_tail_score = DownloadBf16(tail_score_);
    Memcpy(cache_.GetPtr<void>(), prefix_cache.data(), cache_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Memcpy(tail_k_.GetPtr<void>(), prefix_tail_k.data(), tail_k_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Memcpy(tail_score_.GetPtr<void>(), prefix_tail_score.data(), tail_score_.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);

    KpoolWritePlan write_plan;
    write_plan.req = state_indices_;
    write_plan.write_start = Upload(TYPE_INT32, std::vector<int32_t>{kPrefix}, {1});
    write_plan.write_loc = Upload(TYPE_INT32, std::vector<int32_t>{0}, {1, 1});
    const int32_t slot = 0;
    Tensor chain_out(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(q_len), kAttentionStride});
    Tensor actual(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, reference.shape);
    for (int round = 0; round < kRounds; ++round) {
      const int32_t start = kPrefix + round * q_len;
      auto input = params_;
      input.q = &full_q;
      input.k = &full_k;
      input.gate_score = &full_gate;
      input.weights = &full_weights;
      input.kpool_write_plan = &write_plan;
      input.kpool_write_req_host = &slot;
      input.kpool_write_req_host_count = 1;
      input.kpool_write_start_host = &start;
      input.kpool_write_start_host_count = 1;
      input.kunlun_verify_meta = &plans[round];
      input.block_table_host = blocks.data();
      input.block_table_host_count = blocks.size();
      ASSERT_TRUE(layer_->Forward(input, &chain_out).OK());
      ASSERT_EQ(XpuCopy<int32_t>(xctx, chain_out.GetPtr<int32_t>(),
                                 actual.GetPtr<int32_t>() + round * q_len * kAttentionStride,
                                 chain_out.GetElementNumber()), 0);
    }
    // No readback or host wait between verify calls. Require exact indices, pool rows and all tail slots.
    EXPECT_EQ(DownloadInt32(actual), expected);
    EXPECT_EQ(DownloadBf16(cache_), expected_cache);
    EXPECT_EQ(DownloadBf16(tail_k_), expected_tail_k);
    EXPECT_EQ(DownloadBf16(tail_score_), expected_tail_score);
  }
};

TEST_F(PagedSparseMlaIndexerRankedChainTest, TwoQueriesMatchSequentialDecodeWithoutReadback) { RunChain(2); }

TEST_F(PagedSparseMlaIndexerRankedChainTest, Int8VisibleWritePlanEmitsPhysicalSlots) {
  struct Int8KvGuard {
    Int8KvGuard() : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(true); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_guard;

  constexpr int kBatch = 2;
  constexpr int kQLen = 3;
  constexpr int kTotal = kBatch * kQLen;
  const int table_cols = static_cast<int>(max_seq_ / kBlockTokens);
  std::vector<int32_t> blocks(static_cast<size_t>(kBatch) * table_cols, 0);
  // Non-contiguous physical pages for both requests (skip block 0 dummy page).
  for (int c = 0; c < table_cols; ++c) {
    blocks[c] = 10 + ((c * 3) % 20);
    blocks[table_cols + c] = 40 - ((c * 2) % 20);
  }
  block_table_ = Upload(TYPE_INT32, blocks, {kBatch, static_cast<size_t>(table_cols)});

  const std::vector<int32_t> slots = {0, 1};
  const std::vector<int32_t> starts = {62, 600};  // <= 2051 -> unranked ForwardKpoolWritePlan
  const int loc_cols = (kQLen + kKpool - 1) / kKpool + 1;
  std::vector<int32_t> write_locs(static_cast<size_t>(kBatch) * loc_cols, 1);

  KpoolWritePlan write_plan;
  write_plan.req = Upload(TYPE_INT32, slots, {kBatch});
  write_plan.write_start = Upload(TYPE_INT32, starts, {kBatch});
  write_plan.write_loc = Upload(TYPE_INT32, write_locs, {kBatch, static_cast<size_t>(loc_cols)});

  std::vector<uint16_t> q_bits(kTotal * kHeads * kHeadDim, 0x3f80);
  std::vector<uint16_t> k_bits(kTotal * kHeadDim, 0x3f80);
  std::vector<uint16_t> gate_bits(kTotal * kHeadDim, 0x3f80);
  std::vector<float> weights(kTotal * kHeads, 1.0f);
  Tensor full_q = Upload(TYPE_BF16, q_bits, {kTotal, kHeads, kHeadDim});
  Tensor full_k = Upload(TYPE_BF16, k_bits, {kTotal, kHeadDim});
  Tensor full_gate = Upload(TYPE_BF16, gate_bits, {kTotal, kHeadDim});
  Tensor full_weights = Upload(TYPE_FP32, weights, {kTotal, kHeads});
  Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTotal, kAttentionStride});

  auto input = params_;
  input.q = &full_q;
  input.k = &full_k;
  input.gate_score = &full_gate;
  input.weights = &full_weights;
  input.kpool_write_plan = &write_plan;
  input.kpool_write_req_host = slots.data();
  input.kpool_write_req_host_count = slots.size();
  input.kpool_write_start_host = starts.data();
  input.kpool_write_start_host_count = starts.size();
  input.kpool_write_loc_host = write_locs.data();
  input.kpool_write_loc_host_count = write_locs.size();
  input.block_table_host = blocks.data();
  input.block_table_host_count = blocks.size();
  ASSERT_TRUE(layer_->Forward(input, &out).OK());

  const auto got = DownloadInt32(out);
  for (int b = 0; b < kBatch; ++b) {
    for (int t = 0; t < kQLen; ++t) {
      const int row = b * kQLen + t;
      const int visible = starts[b] + t + 1;
      for (int c = 0; c < kAttentionStride; ++c) {
        const int32_t want =
            (c < visible) ? (blocks[static_cast<size_t>(b) * table_cols + c / kBlockTokens] * kBlockTokens +
                             (c % kBlockTokens))
                          : -1;
        ASSERT_EQ(got[static_cast<size_t>(row) * kAttentionStride + c], want)
            << "b=" << b << " t=" << t << " c=" << c;
      }
    }
  }
}

class PagedSparseMlaIndexerReplayTest : public PagedSparseMlaIndexerLayerTest {
 protected:
  int MaxSeq() const override { return kReplayMaxSeq; }
  int CacheBlocks() const override { return 64; }

  // One distinct cache row per pool with a per-row bit pattern, so a row the
  // replay never gathered still reads back as the sentinel.
  void InstallDistinctCache() {
    std::vector<int64_t> loc(static_cast<size_t>(max_pools_));
    for (int pool = 0; pool < max_pools_; ++pool) loc[static_cast<size_t>(pool)] = pool;
    Memcpy(score_loc_device_.GetPtr<void>(), loc.data(), loc.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);
    std::vector<uint16_t> rows(cache_rows_ * kHeadDim);
    for (size_t row = 0; row < cache_rows_; ++row) {
      for (int col = 0; col < kHeadDim; ++col) {
        rows[row * kHeadDim + static_cast<size_t>(col)] = static_cast<uint16_t>(0x3f80 | ((row + col) & 0x3f));
      }
    }
    Memcpy(cache_.GetPtr<void>(), rows.data(), rows.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    // The F1 update writes into this physical block, far above every gathered row.
    std::vector<int32_t> table(static_cast<size_t>(kSlots) * table_cols_, blocks_ - 1);
    Memcpy(table_device_.GetPtr<void>(), table.data(), table.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  }

  // Restore the raw Q/K and the pool state a step starts from. Forward normalizes
  // K, rotates Q and updates the tail/cache in place, so capture, replay and the
  // eager reference must each begin from the same content. Only contents are
  // restored: the buffers keep the addresses the captured graph holds.
  void ResetStepInputs(int seq_len) {
    if (q_tensor_.GetPtr<void>(false) == nullptr) {
      q_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, static_cast<size_t>(kHeadDim)});
    }
    FillDevice(q_tensor_, Fp32ToBf16Rounded(0.5f));
    std::vector<uint16_t> k_bits(static_cast<size_t>(kHeadDim));
    for (int i = 0; i < kHeadDim; ++i) {
      k_bits[static_cast<size_t>(i)] = Fp32ToBf16Rounded(k_host_float_[static_cast<size_t>(i)]);
    }
    Memcpy(k_.GetPtr<void>(), k_bits.data(), k_bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    FillDevice(tail_k_, 0x3f80);
    FillDevice(tail_score_, 0x3f80);
    InstallDistinctCache();
    UpdateStep(seq_len);
    PoisonPublishedIndices();
  }

  // Each helper records the first failure and returns an empty handle, so the
  // caller's ASSERT stops the case instead of running on a stale graph handle.
  cudaGraphExec_t CaptureStep(int seq_len) {
    ResetStepInputs(seq_len);
    params_.graph_capturing = true;
    auto* stream = reinterpret_cast<cudaStream_t>(context_->device->GetPrimaryComputeStream().Get());
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
      ADD_FAILURE() << "cudaStreamBeginCapture failed";
      return nullptr;
    }
    const Status capture = layer_->Forward(params_, &output_);
    const cudaError_t end_rc = cudaStreamEndCapture(stream, &graph);
    if (!capture.OK() || end_rc != cudaSuccess || graph == nullptr) {
      ADD_FAILURE() << "capture failed: " << capture.GetMessage() << " end=" << cudaGetErrorString(end_rc);
      if (graph != nullptr) {
        cudaGraphDestroy(graph);
      }
      return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t instantiate_rc = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (instantiate_rc != cudaSuccess || exec == nullptr) {
      ADD_FAILURE() << "cudaGraphInstantiate failed: " << cudaGetErrorString(instantiate_rc);
      return nullptr;
    }
    return exec;
  }

  std::vector<int32_t> ReplayStep(cudaGraphExec_t exec, int seq_len) {
    ResetStepInputs(seq_len);
    FillDevice(gathered_, kSentinel);
    auto* stream = reinterpret_cast<cudaStream_t>(context_->device->GetPrimaryComputeStream().Get());
    if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
      ADD_FAILURE() << "cudaGraphLaunch failed";
      return {};
    }
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      ADD_FAILURE() << "xpu_wait after replay failed";
      return {};
    }
    const std::vector<int32_t> output = DownloadInt32(output_);
    EXPECT_EQ(output_.shape[1], static_cast<size_t>(kAttentionStride));
    EXPECT_EQ(output.back(), -1) << "even-alignment lane is not padding";
    return output;
  }

  // Eager reference taken from the same raw inputs as the replay.
  std::vector<int32_t> EagerStep(int seq_len) {
    ResetStepInputs(seq_len);
    params_.graph_capturing = false;
    const Status status = layer_->Forward(params_, &output_);
    if (!status.OK()) {
      ADD_FAILURE() << status.GetMessage();
      return {};
    }
    const std::vector<int32_t> output = DownloadInt32(output_);
    EXPECT_EQ(output_.shape[1], static_cast<size_t>(kAttentionStride));
    EXPECT_EQ(output.back(), -1) << "eager even-alignment lane is not padding";
    return output;
  }

  int UntouchedRows(const std::vector<uint16_t>& gathered) {
    int untouched = 0;
    for (int pool = 0; pool < max_pools_; ++pool) {
      bool sentinel = true;
      for (int col = 0; col < kHeadDim && sentinel; ++col) {
        sentinel = gathered[static_cast<size_t>(pool) * kHeadDim + static_cast<size_t>(col)] == kSentinel;
      }
      untouched += sentinel ? 1 : 0;
    }
    return untouched;
  }

  void ExpectCacheRow(const std::vector<uint16_t>& gathered, int pool) {
    for (int col = 0; col < kHeadDim; ++col) {
      const uint16_t want = static_cast<uint16_t>(0x3f80 | ((pool + col) & 0x3f));
      ASSERT_EQ(gathered[static_cast<size_t>(pool) * kHeadDim + static_cast<size_t>(col)], want)
          << "pool=" << pool << " col=" << col;
    }
  }
};

// Capture at 2051 pools, replay at 2052: the first row outside the capture-time
// LoD must still be gathered, otherwise the replayed MQA scores a stale row.
TEST_F(PagedSparseMlaIndexerReplayTest, CapturedGatherKeepsRowsBeyondCaptureTimeLoD) {
  constexpr int kCaptureSeq = 8204;  // 2051 pools = capture-time valid rows
  constexpr int kReplaySeq = 8208;   // 2052 pools = one row past it
  constexpr int kCaptureRows = kCaptureSeq / kKpool;
  constexpr int kReplayRows = kReplaySeq / kKpool;

  cudaGraphExec_t exec = CaptureStep(kCaptureSeq);
  ASSERT_NE(exec, nullptr);
  const std::vector<int32_t> replay_out = ReplayStep(exec, kReplaySeq);
  ASSERT_FALSE(replay_out.empty());

  const std::vector<uint16_t> gathered = DownloadBf16(gathered_);
  EXPECT_EQ(UntouchedRows(gathered), 0) << "capture narrowed the gather; replay left rows unread";
  for (int pool = kCaptureRows; pool < kReplayRows; ++pool) {
    ExpectCacheRow(gathered, pool);
  }
  const std::vector<int32_t> eager_out = EagerStep(kReplaySeq);
  ASSERT_FALSE(eager_out.empty());
  EXPECT_EQ(replay_out, eager_out);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

// Capture at 2051 tokens, where the builder keeps a single visible score row,
// and replay at 2052 tokens, where it switches to the ranked path with 513 score
// rows. A capture that froze the visible count gathers one row and the replay
// ranks rows that were never written.
TEST_F(PagedSparseMlaIndexerReplayTest, CapturedGatherCoversTheVisibleToRankedBoundary) {
  constexpr int kCaptureSeq = 2051;  // 512 pools: one visible score row
  constexpr int kReplaySeq = 2052;   // 513 pools: 513 ranked score rows
  constexpr int kRankedRows = kReplaySeq / kKpool;

  cudaGraphExec_t exec = CaptureStep(kCaptureSeq);
  ASSERT_NE(exec, nullptr);
  const std::vector<int32_t> replay_out = ReplayStep(exec, kReplaySeq);
  ASSERT_FALSE(replay_out.empty());

  const std::vector<uint16_t> gathered = DownloadBf16(gathered_);
  EXPECT_EQ(UntouchedRows(gathered), 0) << "capture kept the visible row count; ranked rows were never gathered";
  for (int pool = 1; pool < kRankedRows; ++pool) {
    ExpectCacheRow(gathered, pool);
  }
  const std::vector<int32_t> eager_out = EagerStep(kReplaySeq);
  ASSERT_FALSE(eager_out.empty());
  EXPECT_EQ(replay_out, eager_out);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
}

// Verify XpuDsaMqaLogits + XpuFastTopkTransformExpand produces identical top-k indices when the
// un-written logits tail is poisoned with +1e9f instead of pre-filled with -inf.
TEST_F(PagedSparseMlaIndexerLayerTest, PoisonLogitsTailMatchesNegInf) {
  constexpr int kBatch = 2;
  constexpr int kLocalMaxPools = 600;
  constexpr int kLocalScoreStride = 640;
  constexpr int kLocalOutCols = kIndexTopk + kKpool - 1;
  constexpr int kLocalBlockSize = 64;
  constexpr int kLocalTableCols = 48;
  const std::vector<int32_t> lens = {540, 580};
  const std::vector<int32_t> tails = {1, 3};
  const std::vector<int32_t> cu = {0, 1, 2};
  std::vector<int32_t> kvlod = {0, lens[0], lens[0] + lens[1]};

  std::vector<uint16_t> q_h(kBatch * kHeads * kHeadDim), k_h((lens[0] + lens[1]) * kHeadDim);
  std::vector<float> w_h(kBatch * kHeads);
  for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = Fp32ToBf16Rounded(0.05f * std::sin(static_cast<float>(i)));
  for (size_t i = 0; i < k_h.size(); ++i) k_h[i] = Fp32ToBf16Rounded(0.07f * std::cos(static_cast<float>(i)));
  for (size_t i = 0; i < w_h.size(); ++i) w_h[i] = 0.25f + 0.01f * static_cast<float>(i % 7);
  std::vector<int32_t> pages_h(kBatch * kLocalTableCols);
  for (int b = 0; b < kBatch; ++b) {
    for (int c = 0; c < kLocalTableCols; ++c) pages_h[b * kLocalTableCols + c] = b * kLocalTableCols + c + 1;
  }

  Tensor q_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kBatch, kHeads, kHeadDim});
  Tensor w_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kBatch, kHeads});
  Tensor k_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(lens[0] + lens[1]), kHeadDim});
  Tensor mqa_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kBatch * kLocalMaxPools});
  Tensor logits_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kBatch, kLocalScoreStride});
  Tensor lens_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch});
  Tensor tails_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch});
  Tensor pages_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch, kLocalTableCols});
  Tensor cu_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch + 1});
  Tensor kvlod_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch + 1});
  Tensor out_neginf(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch, kLocalOutCols});
  Tensor out_poison(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch, kLocalOutCols});

  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemcpyAsync(q_dev.GetPtr<void>(), q_h.data(), q_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(w_dev.GetPtr<void>(), w_h.data(), w_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(k_dev.GetPtr<void>(), k_h.data(), k_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(lens_dev.GetPtr<void>(), lens.data(), lens_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tails_dev.GetPtr<void>(), tails.data(), tails_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(pages_dev.GetPtr<void>(), pages_h.data(), pages_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(cu_dev.GetPtr<void>(), cu.data(), cu_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(kvlod_dev.GetPtr<void>(), kvlod.data(), kvlod_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));
  auto* xpu_ctx = static_cast<xpytorch::xpu::api::Context*>(context_->device->ext->GetXpuKernelContext(stream.Get()));

  auto run_with_fill = [&](float fill_val, Tensor& dst) {
    ASSERT_EQ(xdnn::constant<float>(xdnn_ctx, logits_dev.GetPtr<float>(), kBatch * kLocalScoreStride, fill_val), 0);
    ASSERT_EQ(XpuDsaMqaLogits<bfloat16>(xdnn_ctx, q_dev.GetPtr<bfloat16>(), w_dev.GetPtr<float>(),
                                        k_dev.GetPtr<bfloat16>(), mqa_dev.GetPtr<float>(), kBatch, 1, kLocalMaxPools,
                                        kHeads, kHeadDim, cu.data(), cu_dev.GetPtr<int32_t>(), kvlod.data(),
                                        kvlod_dev.GetPtr<int32_t>(), false),
              0);
    ASSERT_EQ(XpuCopy2d<float>(xpu_ctx, mqa_dev.GetPtr<float>(), logits_dev.GetPtr<float>(), kBatch, kLocalMaxPools,
                               kLocalScoreStride, kLocalMaxPools),
              0);
    ASSERT_EQ(XpuFastTopkTransformExpand(xdnn_ctx, logits_dev.GetPtr<float>(), lens_dev.GetPtr<int32_t>(),
                                         tails_dev.GetPtr<int32_t>(), pages_dev.GetPtr<int32_t>(),
                                         dst.GetPtr<int32_t>(), kBatch, kBatch, kLocalScoreStride, kLocalTableCols,
                                         kLocalOutCols, cu.data(), cu_dev.GetPtr<int32_t>(), kIndexTopk / kKpool,
                                         kKpool, kLocalBlockSize),
              0);
  };
  run_with_fill(-std::numeric_limits<float>::infinity(), out_neginf);
  run_with_fill(1e9f, out_poison);
  StreamSynchronize(stream);

  std::vector<int32_t> a(kBatch * kLocalOutCols), b(kBatch * kLocalOutCols);
  Memcpy(a.data(), out_neginf.GetPtr<void>(), out_neginf.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  Memcpy(b.data(), out_poison.GetPtr<void>(), out_poison.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(a, b);
}

// Verify XpuDsaPagedMqaLogits with clean_logits=false + poisoned buffer matches clean_logits=true
// when downstream XpuFastTopkTransformExpand masks by per-row pooled length.
TEST_F(PagedSparseMlaIndexerLayerTest, RankedVerifyNoCleanLogitsMatchesClean) {
  constexpr int kBatch = 2;
  constexpr int kDraft = 6;
  constexpr int kTokens = kBatch * kDraft;
  constexpr int kLocalBlockSize = 64;
  constexpr int kPoolsPerBlock = kLocalBlockSize / kKpool;  // 16
  constexpr int kLocalTableCols = 40;
  constexpr int kNumBlocks = kBatch * kLocalTableCols + 2;
  constexpr int kKStride = kPoolsPerBlock * kHeadDim;
  constexpr int kLocalOutCols = kIndexTopk + kKpool - 1;

  std::vector<int32_t> lens_tok(kTokens), tails_tok(kTokens);
  int max_pool = 0;
  for (int b = 0; b < kBatch; ++b) {
    const int base_seq = 2200 + b * 120;
    for (int t = 0; t < kDraft; ++t) {
      const int seq = base_seq + t;
      lens_tok[b * kDraft + t] = seq / kKpool;
      tails_tok[b * kDraft + t] = seq % kKpool;
      max_pool = std::max(max_pool, lens_tok[b * kDraft + t]);
    }
  }
  const std::vector<int32_t> cu = {0, kDraft, 2 * kDraft};

  std::vector<int32_t> tbl_compact(kBatch * kLocalTableCols), tbl_rep(kTokens * kLocalTableCols);
  for (int b = 0; b < kBatch; ++b) {
    for (int c = 0; c < kLocalTableCols; ++c) {
      const int blk = 1 + b * kLocalTableCols + c;
      tbl_compact[b * kLocalTableCols + c] = blk;
      for (int t = 0; t < kDraft; ++t) tbl_rep[(b * kDraft + t) * kLocalTableCols + c] = blk;
    }
  }
  std::vector<uint16_t> q_h(kTokens * kHeads * kHeadDim), k_cache_h(kNumBlocks * kPoolsPerBlock * kHeadDim);
  std::vector<float> w_h(kTokens * kHeads);
  for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = Fp32ToBf16Rounded(0.05f * std::sin(static_cast<float>(i)));
  for (size_t i = 0; i < k_cache_h.size(); ++i) {
    k_cache_h[i] = Fp32ToBf16Rounded(0.06f * std::cos(static_cast<float>(i)));
  }
  for (size_t i = 0; i < w_h.size(); ++i) w_h[i] = 0.2f + 0.01f * static_cast<float>(i % 11);

  Tensor q_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHeads, kHeadDim});
  Tensor w_dev(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHeads});
  Tensor k_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kNumBlocks * kPoolsPerBlock, kHeadDim});
  Tensor tbl_c_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch, kLocalTableCols});
  Tensor tbl_r_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, kLocalTableCols});
  Tensor lens_tok_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens});
  Tensor tails_tok_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens});
  Tensor cu_dev(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch + 1});
  Tensor logits_exp(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(max_pool)});
  Tensor logits_cmp(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(max_pool)});
  Tensor out_exp(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, kLocalOutCols});
  Tensor out_cmp(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, kLocalOutCols});

  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemcpyAsync(q_dev.GetPtr<void>(), q_h.data(), q_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(w_dev.GetPtr<void>(), w_h.data(), w_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(k_dev.GetPtr<void>(), k_cache_h.data(), k_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tbl_c_dev.GetPtr<void>(), tbl_compact.data(), tbl_c_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(tbl_r_dev.GetPtr<void>(), tbl_rep.data(), tbl_r_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(lens_tok_dev.GetPtr<void>(), lens_tok.data(), lens_tok_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              stream);
  MemcpyAsync(tails_tok_dev.GetPtr<void>(), tails_tok.data(), tails_tok_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              stream);
  MemcpyAsync(cu_dev.GetPtr<void>(), cu.data(), cu_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

  auto* xdnn_ctx = static_cast<baidu::xpu::api::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));
  ASSERT_EQ(XpuDsaPagedMqaLogits<bfloat16>(xdnn_ctx, q_dev.GetPtr<bfloat16>(), w_dev.GetPtr<float>(),
                                           k_dev.GetPtr<bfloat16>(), logits_exp.GetPtr<float>(), kTokens, max_pool,
                                           kHeads, kHeadDim, kPoolsPerBlock, kLocalTableCols, kKStride, true,
                                           lens_tok.data(), lens_tok_dev.GetPtr<int32_t>(), tbl_r_dev.GetPtr<int32_t>(),
                                           nullptr, nullptr, kTokens),
            0);
  ASSERT_EQ(XpuFastTopkTransformExpand(xdnn_ctx, logits_exp.GetPtr<float>(), lens_tok_dev.GetPtr<int32_t>(),
                                       tails_tok_dev.GetPtr<int32_t>(), tbl_c_dev.GetPtr<int32_t>(),
                                       out_exp.GetPtr<int32_t>(), kTokens, kBatch, max_pool, kLocalTableCols,
                                       kLocalOutCols, cu.data(), cu_dev.GetPtr<int32_t>(), kIndexTopk / kKpool,
                                       kKpool, kLocalBlockSize),
            0);

  ASSERT_EQ(xdnn::constant<float>(xdnn_ctx, logits_cmp.GetPtr<float>(), kTokens * max_pool, 1e9f), 0);
  ASSERT_EQ(XpuDsaPagedMqaLogits<bfloat16>(xdnn_ctx, q_dev.GetPtr<bfloat16>(), w_dev.GetPtr<float>(),
                                           k_dev.GetPtr<bfloat16>(), logits_cmp.GetPtr<float>(), kTokens, max_pool,
                                           kHeads, kHeadDim, kPoolsPerBlock, kLocalTableCols, kKStride, false,
                                           lens_tok.data(), lens_tok_dev.GetPtr<int32_t>(), tbl_r_dev.GetPtr<int32_t>(),
                                           nullptr, nullptr, kTokens),
            0);
  ASSERT_EQ(XpuFastTopkTransformExpand(xdnn_ctx, logits_cmp.GetPtr<float>(), lens_tok_dev.GetPtr<int32_t>(),
                                       tails_tok_dev.GetPtr<int32_t>(), tbl_c_dev.GetPtr<int32_t>(),
                                       out_cmp.GetPtr<int32_t>(), kTokens, kBatch, max_pool, kLocalTableCols,
                                       kLocalOutCols, cu.data(), cu_dev.GetPtr<int32_t>(), kIndexTopk / kKpool,
                                       kKpool, kLocalBlockSize),
            0);
  StreamSynchronize(stream);

  std::vector<int32_t> a(kTokens * kLocalOutCols), b(kTokens * kLocalOutCols);
  Memcpy(a.data(), out_exp.GetPtr<void>(), out_exp.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  Memcpy(b.data(), out_cmp.GetPtr<void>(), out_cmp.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(a, b);
}

TEST_F(PagedSparseMlaIndexerLayerTest, BlockTableValidationRejectsBadDtypeAndZeroCols) {
  q_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, kHeads, static_cast<size_t>(kHeadDim)});
  auto p = params_;
  Tensor bad_dtype_tbl(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1, 4});
  p.block_table = &bad_dtype_tbl;
  EXPECT_EQ(layer_->Forward(p, &output_).GetCode(), RET_INVALID_ARGUMENT);

  Tensor zero_col_tbl(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 1});
  zero_col_tbl.shape = {1, 0};
  p.block_table = &zero_col_tbl;
  EXPECT_EQ(layer_->Forward(p, &output_).GetCode(), RET_INVALID_ARGUMENT);
}

TEST_F(PagedSparseMlaIndexerLayerTest, Int8WritePlanAndRankedVerifyCacheAndFold) {
  struct Int8KvGuard {
    explicit Int8KvGuard(bool enabled) : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(enabled); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_guard(true);

  constexpr int kBatch = 1;
  constexpr int kQlen = 2;
  constexpr int kTokens = kBatch * kQlen;
  Tensor q = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHeads, kHeadDim});
  Tensor k = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHeadDim});
  Tensor gate = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kTokens, kHeadDim});
  Tensor w = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, kHeads});
  Tensor out_wide(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, static_cast<size_t>(kAttentionStride)});
  Stream& stream = context_->device->GetPrimaryComputeStream();
  MemsetAsync(q.GetPtr<void>(), 0, q.GetTotalBytes(), stream);
  MemsetAsync(k.GetPtr<void>(), 0, k.GetTotalBytes(), stream);
  MemsetAsync(gate.GetPtr<void>(), 0, gate.GetTotalBytes(), stream);
  MemsetAsync(w.GetPtr<void>(), 0, w.GetTotalBytes(), stream);

  KpoolWritePlan plan;
  plan.req = Upload(TYPE_INT32, std::vector<int32_t>{0}, {kBatch});
  plan.write_start = Upload(TYPE_INT32, std::vector<int32_t>{0}, {kBatch});
  plan.write_loc = Upload(TYPE_INT32, std::vector<int32_t>{10}, {kBatch, 1});
  std::vector<int32_t> req_h{0};
  std::vector<int32_t> start_vis_h{0}, loc_h{10};
  std::vector<int32_t> bt_h(kSlots * table_cols_, 1);

  PagedSparseMlaIndexerLayer::PagedSparseMlaIndexerParams p = params_;
  p.q = &q;
  p.k = &k;
  p.gate_score = &gate;
  p.weights = &w;
  p.kunlun_decode_meta = nullptr;
  p.kpool_write_plan = &plan;
  p.kpool_write_req_host = req_h.data();
  p.kpool_write_req_host_count = req_h.size();
  p.kpool_write_start_host = start_vis_h.data();
  p.kpool_write_start_host_count = start_vis_h.size();
  p.kpool_write_loc_host = loc_h.data();
  p.kpool_write_loc_host_count = loc_h.size();
  p.block_table_host = bt_h.data();
  p.block_table_host_count = bt_h.size();
  p.fold_int8_slots = true;
  ASSERT_TRUE(layer_->Forward(p, &out_wide).OK());
  EXPECT_EQ(out_wide.shape, (std::vector<size_t>{kTokens, static_cast<size_t>(kAttentionStride)}));

  // Ranked verify path (start + q_len > 2051) twice consecutively to cover RankedVerifyUploadCache miss + hit.
  RuntimeConfig long_rt = runtime_config_;
  long_rt.max_seq_len = 4096;
  long_rt.attn_backend_config.block_size = kBlockBytes;
  auto ranked_layer = std::make_unique<PagedSparseMlaIndexerLayer>();
  auto init_p = InitParams();
  init_p[11] = std::any(4096);  // max_seq_len
  init_p[20] = std::any(kQlen);
  ASSERT_TRUE(ranked_layer->Init(init_p, long_rt, context_, 0).OK());
  ASSERT_TRUE(ranked_layer->SetWorkspaceBuffer(workspace_).OK());

  constexpr int kRankedTailElems = (kKpool - 1 + kQlen) * kHeadDim;
  Tensor r_tail_k(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kSlots * kRankedTailElems});
  Tensor r_tail_s(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kSlots * kRankedTailElems});
  Tensor r_state_buf(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                     {kSlots, static_cast<size_t>(kRankedTailElems * 2)});
  Tensor r_state_ptrs(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  r_state_ptrs.GetPtr<int64_t>()[0] = kBlocks;
  r_state_ptrs.GetPtr<int64_t>()[1] = reinterpret_cast<int64_t>(r_tail_k.GetPtr<void>());
  r_state_ptrs.GetPtr<int64_t>()[2] = reinterpret_cast<int64_t>(r_tail_s.GetPtr<void>());
  MemsetAsync(r_tail_k.GetPtr<void>(), 0, r_tail_k.GetTotalBytes(), stream);
  MemsetAsync(r_tail_s.GetPtr<void>(), 0, r_tail_s.GetTotalBytes(), stream);

  constexpr int kLongTableCols = (4096 + 63) / 64;
  std::vector<int32_t> bt_long_h(kBatch * kLongTableCols, 1);
  Tensor bt_long = Upload(TYPE_INT32, bt_long_h, {kBatch, static_cast<size_t>(kLongTableCols)});
  Tensor r_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kSlots, 4 * (kLongTableCols - 1) + 1});
  Tensor r_gathered = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kBatch, 1024, kHeadDim});
  std::vector<KunlunKpoolDecodeMeta> vmeta(kQlen);
  for (int t = 0; t < kQlen; ++t) {
    vmeta[t].tail_k = r_tail_k.GetView({kSlots, kKpool - 1 + kQlen, kHeadDim});
    vmeta[t].tail_score = r_tail_s.GetView({kSlots, kKpool - 1 + kQlen, kHeadDim});
    vmeta[t].table = r_table;
    vmeta[t].gathered = r_gathered;
    vmeta[t].pages = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kBatch, static_cast<size_t>(kLongTableCols)});
    vmeta[t].params = Upload(TYPE_INT64, std::vector<int64_t>{0, 2060 + t, 1}, {3});
    vmeta[t].seq_lens = Upload(TYPE_INT32, std::vector<int32_t>{2060 + t + 1}, {kBatch});
    vmeta[t].seq_lens_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {kBatch});
    vmeta[t].seq_lens_host.GetPtr<int32_t>()[0] = 2060 + t + 1;
    vmeta[t].meta_host = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {4 * kBatch + 2});
    auto* mh = vmeta[t].meta_host.GetPtr<int32_t>();
    mh[0] = (2060 + t + 1) / kKpool;
    mh[1] = (2060 + t + 1) % kKpool;
    mh[2] = 0;
    mh[3] = 1;
    mh[4] = 0;
    mh[5] = mh[0];
  }
  std::vector<int32_t> start_ranked_h{2060};
  p.layer_kpool_state_ptr = &r_state_ptrs;
  p.kpool_state_buffer = &r_state_buf;
  p.block_table = &bt_long;
  p.block_table_host = bt_long_h.data();
  p.block_table_host_count = bt_long_h.size();
  p.kpool_write_start_host = start_ranked_h.data();
  p.kunlun_verify_meta = &vmeta;
  out_wide.shape = {kTokens, static_cast<size_t>(kAttentionStride)};
  auto st2 = ranked_layer->Forward(p, &out_wide);
  ASSERT_TRUE(st2.OK()) << st2.GetMessage();
  EXPECT_EQ(out_wide.shape, (std::vector<size_t>{kTokens, static_cast<size_t>(kAttentionStride)}));
  out_wide.shape = {kTokens, static_cast<size_t>(kAttentionStride)};
  auto st3 = ranked_layer->Forward(p, &out_wide);
  ASSERT_TRUE(st3.OK()) << st3.GetMessage();
  StreamSynchronize(stream);
}

}  // namespace
}  // namespace ksana_llm
