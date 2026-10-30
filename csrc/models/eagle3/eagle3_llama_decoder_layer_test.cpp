/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_llama_decoder_layer.h"

#include <memory>
#include <string>
#include <vector>

#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/common_device.h"
#include "device/nvidia/nccl_utils.h"
#include "models/base/buffer_manager.h"
#include "models/base/fake_weight_for_test.h"
#include "test.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

class Eagle3LlamaDecoderLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    SetDevice(0);

    model_config_ = std::make_shared<BaseModelConfig>();
    model_config_->type = "llama";
    model_config_->weight_data_type = TYPE_BF16;
    model_config_->hidden_units = kHiddenSize;
    model_config_->inter_size = kIntermediateSize;
    model_config_->head_num = kHeadNum;
    model_config_->num_key_value_heads = kKvHeadNum;
    model_config_->size_per_head = kHeadDim;
    model_config_->num_layer = kDraftLayerIdx;
    model_config_->max_position_embeddings = 128;
    model_config_->rotary_embedding = kHeadDim;
    model_config_->rope_theta = 10000.0f;
    model_config_->layernorm_eps = 1e-6f;
    model_config_->quant = &quant_config_;
    model_config_->k_scales.assign(kDraftLayerIdx + 1, 1.0f);
    model_config_->v_scales.assign(kDraftLayerIdx + 1, 1.0f);

    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;
    runtime_config_.parallel_basic_config.attn_data_parallel_size = 1;
    runtime_config_.attn_backend_config.kv_cache_dtype = TYPE_BF16;
    runtime_config_.attn_backend_config.block_token_num = 16;
    runtime_config_.attn_backend_config.block_size = 4096;
    runtime_config_.max_batch_size = 2;
    runtime_config_.max_seq_len = 128;
    runtime_config_.max_step_token_num = 4;
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.eagle3_step_num = 2;

    pipeline_config_.lower_layer_idx = 0;
    pipeline_config_.upper_layer_idx = kDraftLayerIdx - 1;
    buffer_manager_.SetRank(0);

    env_ = Singleton<Environment>::GetInstance();
    env_->SetBaseModelConfig(model_config_);
    env_->schedule_config_parser_.runtime_config_ = runtime_config_;

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
  }

  void TearDown() override {
    DeviceSynchronize();
    context_.reset();
  }

  std::shared_ptr<FakeWeight> MakeWeights() {
    auto weights = std::make_shared<FakeWeight>(0);
    const std::string prefix = "model.layers.0.";
    weights->CreateWeight("eagle3.fc.weight", {3 * kHiddenSize, kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "input_layernorm.weight", {kHiddenSize}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "hidden_norm.weight", {kHiddenSize}, TYPE_BF16, MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "self_attn.query_key_value.weight", {2 * kHiddenSize, 2 * kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "self_attn.o_proj.weight", {kHiddenSize, kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "mlp.gate_up_proj.weight", {kHiddenSize, 2 * kIntermediateSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "mlp.down_proj.weight", {kIntermediateSize, kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    weights->CreateWeight(prefix + "post_attention_layernorm.weight", {kHiddenSize}, TYPE_BF16,
                          MemoryLocation::LOCATION_DEVICE);
    return weights;
  }

  static constexpr int kDraftLayerIdx = 2;
  static constexpr size_t kHiddenSize = 128;
  static constexpr size_t kIntermediateSize = 256;
  static constexpr size_t kHeadNum = 2;
  static constexpr size_t kKvHeadNum = 1;
  static constexpr size_t kHeadDim = 64;

  std::shared_ptr<Environment> env_;
  std::shared_ptr<BaseModelConfig> model_config_;
  QuantConfig quant_config_;
  RuntimeConfig runtime_config_{};
  PipelineConfig pipeline_config_{};
  BufferManager buffer_manager_;
  std::shared_ptr<Context> context_;
};

TEST_F(Eagle3LlamaDecoderLayerTest, ConstructorBindsDraftSpecificModulesAndWeights) {
  auto weights = MakeWeights();
  LayerCreationContext creation_context;
  creation_context.Init(weights, context_, 0, pipeline_config_, *model_config_, runtime_config_, &buffer_manager_);

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(model_config_->max_position_embeddings), model_config_->rotary_embedding});
  Tensor empty_compress_cos_sin_cache;
  ModelCreationConfig creation_config;
  creation_config.Init(*model_config_, runtime_config_, context_, cos_sin_cache, empty_compress_cos_sin_cache,
                       PositionEncoding::ROPE, /*reuse_prefix_caching=*/false, /*layer_num_on_node=*/1, nullptr,
                       nullptr);

  creation_config.attn_config.use_draft_kv_pool = true;
  Eagle3LlamaDecoderLayer layer(0, creation_context, creation_config);

  ASSERT_NE(layer.fc_, nullptr);
  EXPECT_EQ(layer.fc_->weight_.shape, (std::vector<size_t>{3 * kHiddenSize, kHiddenSize}));
  ASSERT_NE(layer.input_layernorm_, nullptr);
  EXPECT_EQ(layer.input_layernorm_->weight_.shape, (std::vector<size_t>{kHiddenSize}));
  ASSERT_NE(layer.hidden_norm_, nullptr);
  EXPECT_EQ(layer.hidden_norm_->weight_.shape, (std::vector<size_t>{kHiddenSize}));
  EXPECT_NE(layer.concat_layer_, nullptr);

  ASSERT_NE(layer.mha_, nullptr);
  ASSERT_NE(layer.mha_->attn_qkv_projs_, nullptr);
  EXPECT_EQ(layer.mha_->attn_qkv_projs_->weight_.shape, (std::vector<size_t>{2 * kHiddenSize, 2 * kHiddenSize}));
  ASSERT_NE(layer.mha_->attentions_, nullptr);
  ASSERT_NE(layer.mha_->attentions_->attn_o_projs_, nullptr);
  EXPECT_EQ(layer.mha_->attentions_->attn_o_projs_->weight_.shape, (std::vector<size_t>{kHiddenSize, kHiddenSize}));

  ASSERT_NE(layer.mlp_, nullptr);
  EXPECT_TRUE(layer.mlp_->fuse_gate_up_proj_);
  ASSERT_NE(layer.mlp_->mlp_gate_up_projs_, nullptr);
  EXPECT_EQ(layer.mlp_->mlp_gate_up_projs_->weight_.shape, (std::vector<size_t>{kHiddenSize, 2 * kIntermediateSize}));
  ASSERT_NE(layer.mlp_->mlp_down_projs_, nullptr);
  EXPECT_EQ(layer.mlp_->mlp_down_projs_->weight_.shape, (std::vector<size_t>{kIntermediateSize, kHiddenSize}));

  ASSERT_NE(layer.post_attention_add_norm_, nullptr);
  EXPECT_EQ(layer.post_attention_add_norm_->layernorm_weight_.shape, (std::vector<size_t>{kHiddenSize}));
  ASSERT_NE(layer.post_mlp_add_, nullptr);
  EXPECT_EQ(layer.post_mlp_add_->layernorm_weight_.shape, (std::vector<size_t>{kHiddenSize}));
}

}  // namespace
}  // namespace ksana_llm
