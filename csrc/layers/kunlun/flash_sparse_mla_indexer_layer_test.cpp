/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Contract tests for the Kunlun sparse-MLA indexer layer. The module always
// supplies a complete, valid parameter set, so the layer's own guards never run
// under any existing test; each case below starts from a valid set and breaks
// exactly one field. Every case fails before the first device kernel, so the
// assertions stay independent of the device state.

#include <any>
#include <cstdint>
#include <string>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "configure/model_structures.h"
#include "device/device_context.h"
#include "layers/flash_sparse_mla_indexer_layer.h"
#include "layers/position_encoding.h"
#include "test.h"

namespace ksana_llm {
namespace {

constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kIndexTopk = 512;
constexpr int kBlockSize = 64;
constexpr size_t kTokens = 2;

class FlashSparseMlaIndexerLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = kTokens;
    runtime_config_.max_seq_len = 4096;
    runtime_config_.attn_backend_config.block_size = 1 << 20;
    layer_ = std::make_unique<FlashSparseMlaIndexerLayer>();
    ASSERT_TRUE(layer_->Init(Params(), runtime_config_, context_, 0).OK());
    workspace_ = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                                          std::vector<size_t>{layer_->GetWorkspaceSize()});
    ASSERT_TRUE(layer_->SetWorkspaceBuffer(workspace_).OK());
  }

  // index_topk 512 with compress_ratio 1 keeps use_kpool_ false, so the layer
  // takes the dense path and no kpool side tensors are needed.
  std::vector<std::any> Params() const {
    return {std::any(kHeads),
            std::any(kHeadDim),
            std::any(0),  // rope_head_dim: NO_ROPE keeps the cos/sin cache out
            std::any(kIndexTopk),
            std::any(kBlockSize),
            std::any(128),  // quant_block_size
            std::any(NO_ROPE),
            std::any(0.0f),  // rope_theta, unused
            std::any(static_cast<void*>(nullptr)),
            std::any(RoPEScalingFactor{}),
            std::any(1),     // max_batch_size, unused
            std::any(0),     // rope_max_position
            std::any(0),     // layer_index
            std::any(1),     // layer_num
            std::any(false),  // is_neox (negated by Init)
            std::any(std::string("")),
            std::any(static_cast<uint32_t>(1)),  // compress_ratio
            std::any(0),                         // hierarchical_mode
            std::any(static_cast<uint32_t>(0)),
            std::any(static_cast<uint32_t>(0))};
  }

  Tensor MakeBf16(std::vector<size_t> shape) {
    return Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
  }

  // A parameter set that passes every guard ahead of the field each case breaks.
  FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams ValidParams() {
    q_ = MakeBf16({kTokens, static_cast<size_t>(kHeads), static_cast<size_t>(kHeadDim)});
    k_ = MakeBf16({kTokens, static_cast<size_t>(kHeadDim)});
    k_norm_weight_ = MakeBf16({static_cast<size_t>(kHeadDim)});
    output_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {kTokens, static_cast<size_t>(kIndexTopk)});
    // An empty weights tensor means "store KV only"; the DSA checks need real
    // weights, so the default set carries a valid fp32 [tokens, heads] tensor.
    weights_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(kHeads)});

    FlashSparseMlaIndexerLayer::FlashSparseMlaIndexerParams p{};
    p.q = &q_;
    p.k = &k_;
    p.k_norm_weight = &k_norm_weight_;
    p.k_norm_bias = nullptr;
    p.k_norm_eps = 1e-6f;
    p.weights = &weights_;
    p.quant_workspace = nullptr;
    p.rotary_embedding_pos = nullptr;
    p.seq_len_offset = nullptr;
    p.block_table = nullptr;
    p.cu_seq_len_end = nullptr;
    p.cu_seq_len_k_start = nullptr;
    p.cu_seq_len_k_end = nullptr;
    p.batch_indices = nullptr;
    p.layer_kv_cache_ptr = nullptr;
    p.chunk_token_starts_host = nullptr;
    p.chunk_kv_token_ranges_host = nullptr;
    p.chunk_max_compressed_kv_lens_host = nullptr;
    p.batch_size = 1;
    p.total_prefix_tokens = 0;
    return p;
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
  std::unique_ptr<FlashSparseMlaIndexerLayer> layer_{nullptr};
  std::shared_ptr<Tensor> workspace_{nullptr};
  Tensor q_;
  Tensor k_;
  Tensor k_norm_weight_;
  Tensor weights_;
  Tensor output_;
};

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsMissingInputsAndShapes) {
  auto p = ValidParams();
  EXPECT_EQ(layer_->Forward(p, nullptr).GetCode(), RET_INVALID_ARGUMENT) << "null output";

  auto no_q = p;
  no_q.q = nullptr;
  EXPECT_EQ(layer_->Forward(no_q, &output_).GetCode(), RET_INVALID_ARGUMENT) << "null q";

  auto no_k = p;
  no_k.k = nullptr;
  EXPECT_EQ(layer_->Forward(no_k, &output_).GetCode(), RET_INVALID_ARGUMENT) << "null k";

  // A prefix history needs the kpool path; this configuration does not take it.
  auto prefix = p;
  prefix.total_prefix_tokens = 4;
  EXPECT_EQ(layer_->Forward(prefix, &output_).GetCode(), RET_INVALID_ARGUMENT) << "prefix history";

  // The token count must fit the workspace the layer was initialised with.
  Tensor long_q = MakeBf16({kTokens + 1, static_cast<size_t>(kHeads), static_cast<size_t>(kHeadDim)});
  Tensor long_k = MakeBf16({kTokens + 1, static_cast<size_t>(kHeadDim)});
  auto too_many = p;
  too_many.q = &long_q;
  too_many.k = &long_k;
  EXPECT_EQ(layer_->Forward(too_many, &output_).GetCode(), RET_INVALID_ARGUMENT) << "token count";

  // q and k must agree on the token count and on the declared geometry.
  Tensor bad_q = MakeBf16({kTokens, static_cast<size_t>(kHeads) + 1, static_cast<size_t>(kHeadDim)});
  auto bad_heads = p;
  bad_heads.q = &bad_q;
  EXPECT_EQ(layer_->Forward(bad_heads, &output_).GetCode(), RET_INVALID_ARGUMENT) << "head count";
}

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsWrongDtypesAndWeightShapes) {
  auto p = ValidParams();

  Tensor fp32_k(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(kHeadDim)});
  auto wrong_k = p;
  wrong_k.k = &fp32_k;
  EXPECT_EQ(layer_->Forward(wrong_k, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k dtype";

  Tensor bad_weights(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {kTokens, static_cast<size_t>(kHeads) + 1});
  auto bad_w = p;
  bad_w.weights = &bad_weights;
  EXPECT_EQ(layer_->Forward(bad_w, &output_).GetCode(), RET_INVALID_ARGUMENT) << "weights shape";

  Tensor fp32_norm(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kHeadDim)});
  auto bad_norm = p;
  bad_norm.k_norm_weight = &fp32_norm;
  EXPECT_EQ(layer_->Forward(bad_norm, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k norm weight dtype";

  Tensor short_norm = MakeBf16({static_cast<size_t>(kHeadDim) / 2});
  auto bad_norm_len = p;
  bad_norm_len.k_norm_weight = &short_norm;
  EXPECT_EQ(layer_->Forward(bad_norm_len, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k norm weight length";

  Tensor bad_bias = MakeBf16({static_cast<size_t>(kHeadDim) / 2});
  auto with_bias = p;
  with_bias.k_norm_bias = &bad_bias;
  EXPECT_EQ(layer_->Forward(with_bias, &output_).GetCode(), RET_INVALID_ARGUMENT) << "k norm bias length";
}

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsSmallOutputAndMissingWorkspace) {
  auto p = ValidParams();

  // The DSA path writes index_topk entries per token.
  Tensor small_out(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kTokens, static_cast<size_t>(kIndexTopk) / 2});
  EXPECT_EQ(layer_->Forward(p, &small_out).GetCode(), RET_INVALID_ARGUMENT) << "small output";

  // Drop the workspace the fixture installed; the check runs before any kernel.
  FlashSparseMlaIndexerLayer fresh;
  ASSERT_TRUE(fresh.Init(Params(), runtime_config_, context_, 0).OK());
  EXPECT_EQ(fresh.Forward(p, &output_).GetCode(), RET_INVALID_ARGUMENT) << "missing workspace";
}

TEST_F(FlashSparseMlaIndexerLayerTest, RejectsPackedBatchWithoutChunkStarts) {
  auto p = ValidParams();

  // A packed batch cannot infer its chunk boundaries from the token count alone.
  auto packed = p;
  packed.batch_size = 2;
  EXPECT_EQ(layer_->Forward(packed, &output_).GetCode(), RET_INVALID_ARGUMENT) << "missing chunk starts";

  // Starts must be a host int32 tensor and must cover every query token.
  Tensor device_starts(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {3});
  auto on_device = packed;
  on_device.chunk_token_starts_host = &device_starts;
  EXPECT_EQ(layer_->Forward(on_device, &output_).GetCode(), RET_INVALID_ARGUMENT) << "starts on device";

  std::vector<int32_t> host_values = {0, static_cast<int32_t>(kTokens) - 1};
  Tensor short_starts(MemoryLocation::LOCATION_HOST, TYPE_INT32, {host_values.size()}, host_values.data());
  auto not_covering = p;
  not_covering.chunk_token_starts_host = &short_starts;
  EXPECT_EQ(layer_->Forward(not_covering, &output_).GetCode(), RET_INVALID_ARGUMENT) << "starts do not cover";
}

}  // namespace
}  // namespace ksana_llm
