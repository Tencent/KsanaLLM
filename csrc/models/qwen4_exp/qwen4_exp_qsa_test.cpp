/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "helpers/block_cache_layout_helper.h"
#include "models/base/fake_weight_for_test.h"
#include "modules/attention/qsa_attention.h"

namespace ksana_llm {

// Exercise the real allocation and metadata path, without TileLang/MQA AOT
// kernels or a production checkpoint. cpp_test enables -fno-access-control.
class Qwen4ExpQsaTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    SetDevice(0);
    env_ = Singleton<Environment>::GetInstance();
    model_ = std::make_shared<Qwen4ExpConfig>();
    model_->hidden_units = 256;
    model_->head_num = 2;
    model_->num_key_value_heads = 1;
    model_->size_per_head = 128;
    model_->rotary_embedding = 64;
    model_->max_position_embeddings = 32;
    model_->num_layer = 4;
    model_->weight_data_type = TYPE_BF16;
    runtime_.inter_data_type = TYPE_BF16;
    runtime_.max_step_token_num = 16;
    runtime_.max_batch_size = 4;
    runtime_.max_seq_len = 32;
    runtime_.max_pp_batch_num = 1;
    runtime_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime_.parallel_basic_config.attn_data_parallel_size = 1;
    runtime_.attn_backend_config.block_token_num = 4;
    runtime_.attn_backend_config.block_size = 4096;
    runtime_.attn_backend_config.kv_cache_dtype = TYPE_BF16;
    runtime_.attn_backend_config.full_attention_layer_num = 2;
    env_->SetBaseModelConfig(model_);
    env_->SetTensorParallelSize(1);
    env_->schedule_config_parser_.runtime_config_ = runtime_;
    pipeline_.world_size = 1;
    pipeline_.node_rank = 0;
    pipeline_.lower_layer_idx = 0;
    pipeline_.upper_layer_idx = 3;
    pipeline_.lower_nextn_layer_idx = -1;
    pipeline_.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pipeline_);
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    buffer_mgr_.SetRank(0);
    creation_.context = context_;
    creation_.base_cfg = model_.get();
    qsa_.indexer_compress_ratio = 4;
    qsa_.indexer_head_dim = 128;
    qsa_.indexer_n_heads = 4;
    qsa_.indexer_kv_heads = 1;
    auto& info = model_creation_.attn_config.layer_info;
    info.base_cfg = model_.get();
    info.head_num_per_tp = 2;
    info.num_kv_heads_per_tp = 1;
    info.quant_backend = DEFAULT_LINEAR_BACKEND;
    ASSERT_TRUE(Qwen4ExpQsaAttention::CreateBuffers(&buffer_mgr_, creation_, runtime_, model_creation_.attn_config,
                                                    qsa_, 2, 8, 8, buffers_)
                    .OK());
  }

  void InitAttention() {
    auto weights = std::make_shared<FakeWeight>(0);
    const std::string prefix = "model.layers.1.self_attn.";
    for (const char* name : {"q_proj", "attn_gate", "o_proj"}) {
      weights->CreateWeight(prefix + name + ".weight", {256, 256}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    }
    for (const char* name : {"k_proj", "v_proj"}) {
      weights->CreateWeight(prefix + name + ".weight", {256, 128}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    }
    weights->CreateWeight(prefix + "indexer.index_qk_proj.weight", {256, 640}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    for (const char* name : {"q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"}) {
      weights->CreateWeight(prefix + name + ".weight", {128}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    }
    creation_.Init(weights, context_, 0, pipeline_, *model_, runtime_, &buffer_mgr_);
    rope_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {32, 64});
    model_creation_.attn_config.layer_info.cos_sin_cache_ptr = rope_.GetPtr<void>();
    ASSERT_NO_THROW(attention_ =
                        std::make_unique<Qwen4ExpQsaAttention>(1, 0, true, qsa_, creation_, model_creation_, buffers_));
    forwarding_.SetContext(context_);
    ASSERT_NO_THROW(forwarding_.GetModelInput() =
                        std::make_shared<ModelInput>(runtime_, 0, context_, GetTestModelCacheLayout(env_)));
    shared_.slot_indices_buf = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {4});
    const int32_t slots[] = {1, 2, 3, 4};
    Memcpy(shared_.slot_indices_buf.GetPtr<void>(), slots, sizeof(slots), MEMCPY_HOST_TO_DEVICE);
  }

  ForwardRequest Request(size_t length, int cached, std::vector<int32_t> flat_blocks) {
    ForwardRequest req{};
    req.forwarding_tokens = std::make_shared<std::vector<int>>(length, 1);
    req.kv_cached_token_num = cached;
    req.atb_kv_cache_base_blk_ids = std::move(flat_blocks);
    return req;
  }

  template <typename T>
  std::vector<T> Read(const void* device, size_t count) {
    std::vector<T> result(count);
    Memcpy(result.data(), device, count * sizeof(T), MEMCPY_DEVICE_TO_HOST);
    return result;
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Qwen4ExpConfig> model_;
  RuntimeConfig runtime_{};
  PipelineConfig pipeline_{};
  std::shared_ptr<Context> context_;
  BufferManager buffer_mgr_;
  QsaBuffers buffers_;
  QsaConfig qsa_;
  LayerCreationContext creation_{};
  ModelCreationConfig model_creation_{};
  Tensor rope_;
  std::unique_ptr<Qwen4ExpQsaAttention> attention_;
  ForwardingContext forwarding_;
  Qwen35SharedAttentionMeta shared_;
  Qwen35FlashAttentionMeta flash_;
};

TEST_F(Qwen4ExpQsaTest, CreateBuffersAllocatesDeviceBlockTable) {
  EXPECT_EQ(buffers_.block_table.location, MemoryLocation::LOCATION_DEVICE);
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, buffers_.block_table.GetPtr<void>()), cudaSuccess);
  EXPECT_EQ(attributes.type, cudaMemoryTypeDevice);
  EXPECT_EQ(buffers_.kv_block_stride_rows, 16u);
  EXPECT_EQ(buffers_.ring_slots, 20u);
  EXPECT_EQ(buffers_.compressed_slots, 9u);
  EXPECT_EQ(buffers_.block_table.shape, (std::vector<size_t>{4, 8}));
}

TEST_F(Qwen4ExpQsaTest, BuildMetaMapsMixedRequestsAcrossBlocks) {
  ASSERT_NO_FATAL_FAILURE(InitAttention());
  // 2 FA layers => flat divisor 4; raw blocks {1, 2} and {3}.
  // Prefill resumes at position 2 and crosses a block boundary; decode
  // completes a compressed group using three old ring rows and one new row.
  auto prefill = Request(6, 2, {4, 8});
  auto decode = Request(4, 3, {12});
  flash_.dp_reqs = {&prefill};
  auto paged = std::make_unique<PagedAttentionMeta>();
  paged->dp_reqs = {&decode};
  forwarding_.GetModelInput()->page_metas.push_back(std::move(paged));
  ASSERT_TRUE(attention_->BuildMeta(forwarding_, shared_, flash_, 5, 4).OK());
  ASSERT_EQ(cudaStreamSynchronize(context_->device->GetPrimaryComputeStream().Get()), cudaSuccess);
  EXPECT_EQ(buffers_.num_prefill_reqs, 1u);
  EXPECT_EQ(buffers_.num_decode_reqs, 1u);
  EXPECT_EQ(buffers_.groups, 2u);
  EXPECT_EQ(buffers_.max_req_blocks, 2u);
  EXPECT_EQ(buffers_.chunk_req_stride, 8u);
  EXPECT_EQ(Read<int32_t>(buffers_.block_table.GetPtr<void>(), 4), (std::vector<int32_t>{1, 2, 3, -1}));
  const auto* meta = buffers_.meta_i32.GetPtr<int32_t>();
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.kv_slots, 5), (std::vector<int32_t>{18, 19, 32, 33, 51}));
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.req_starts, 3), (std::vector<int32_t>{0, 4, 5}));
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.req_cu_c, 3), (std::vector<int32_t>{0, 1, 2}));
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.req_cu_q, 2), (std::vector<int32_t>{0, 4}));
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.req_cu_k, 2), (std::vector<int32_t>{0, 6}));
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.group_locs, 8), (std::vector<int32_t>{4, 5, 20, 21, 8, 9, 10, 24}));
  EXPECT_EQ(Read<int32_t>(meta + buffers_.meta32.write_locs, 2), (std::vector<int32_t>{2, 4}));
  EXPECT_EQ(Read<int32_t>(buffers_.req_to_token.k, 16),
            (std::vector<int32_t>{16, 17, 18, 19, 32, 33, 34, 35, 48, 49, 50, 51, -1, -1, -1, -1}));
  EXPECT_EQ(Read<int32_t>(buffers_.block_rows.GetPtr<void>(), 2), (std::vector<int32_t>{4, 0}));
}

TEST_F(Qwen4ExpQsaTest, BuildMetaRejectsInvalidFlatBlockIds) {
  ASSERT_NO_FATAL_FAILURE(InitAttention());
  auto req = Request(4, 0, {5});
  flash_.dp_reqs = {&req};
  EXPECT_THROW(attention_->BuildMeta(forwarding_, shared_, flash_, 4, 4), std::runtime_error);
  req.atb_kv_cache_base_blk_ids = {32};  // raw block 8 is outside [0, 8).
  EXPECT_THROW(attention_->BuildMeta(forwarding_, shared_, flash_, 4, 4), std::runtime_error);
}

TEST_F(Qwen4ExpQsaTest, BuildMetaClearsRequestCountsForEmptyBatch) {
  ASSERT_NO_FATAL_FAILURE(InitAttention());
  buffers_.num_reqs = 2;
  buffers_.num_prefill_reqs = 1;
  buffers_.num_decode_reqs = 1;
  buffers_.groups = 2;
  ASSERT_TRUE(attention_->BuildMeta(forwarding_, shared_, flash_, 0, 0).OK());
  EXPECT_EQ(buffers_.num_reqs, 0u);
  EXPECT_EQ(buffers_.num_prefill_reqs, 0u);
  EXPECT_EQ(buffers_.num_decode_reqs, 0u);
  EXPECT_EQ(buffers_.groups, 0u);
}

}  // namespace ksana_llm
