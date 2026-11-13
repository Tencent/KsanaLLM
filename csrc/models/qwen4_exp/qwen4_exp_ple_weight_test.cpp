/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "models/qwen4_exp/qwen4_exp_weight_loader.h"
#include "utils/singleton.h"

namespace ksana_llm {

class Qwen4ExpPleWeightTest : public testing::Test {
 protected:
  using Weights = std::unordered_map<std::string, Tensor>;

  void SetUp() override {
    InitLoguru();
    SetDevice(0);
    env_ = Singleton<Environment>::GetInstance();
    env_->SetTensorParallelSize(8);
    auto& runtime = env_->schedule_config_parser_.runtime_config_;
    runtime.parallel_basic_config.tensor_parallel_size = 8;
    runtime.parallel_basic_config.attn_tensor_parallel_size = 8;
    runtime.parallel_basic_config.attn_data_parallel_size = 1;
    PipelineConfig pipeline;
    pipeline.world_size = 2;
    pipeline.node_rank = 1;
    pipeline.lower_layer_idx = 1;
    pipeline.upper_layer_idx = 1;
    pipeline.lower_nextn_layer_idx = -1;
    pipeline.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pipeline);
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(8, 1, 1, env_);
    context_->global->InitDistributedConfig();
    // Exercise logical shard ranks on one physical GPU; no multi-GPU collectives.
    context_->device = std::make_shared<DeviceContext>(1);
    model_ = std::make_shared<Qwen4ExpConfig>();
    model_->num_layer = 2;
    model_->hidden_units = 4;
    model_->num_key_value_heads = 8;
    model_->moe = &model_->moe_config;
    model_->ple_config.split_ngram_parts = 16;
    loader_ = std::make_unique<Qwen4ExpWeightLoader>(model_, env_, context_);
    for (int shard = 0; shard < 16; ++shard) {
      Tensor tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, {2, 2});
      for (int i = 0; i < 4; ++i) tensor.GetPtr<float>()[i] = static_cast<float>(shard * 10 + i);
      shards_[ShardName(shard)] = tensor;
    }
  }

  std::string ShardName(int shard) {
    return "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(shard) + ".weight";
  }

  std::vector<float> ReadMerged(const Weights& device) {
    StreamSynchronize(context_->device->GetMemoryManageStream());
    const Tensor& table = device.at("model.layers.1.ple.ple_embedding.ngram_embedding.weight");
    EXPECT_EQ(table.shape, (std::vector<size_t>{4, 2}));
    std::vector<float> data(table.GetElementNumber());
    Memcpy(data.data(), table.GetPtr<void>(), table.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    return data;
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<Qwen4ExpConfig> model_;
  std::unique_ptr<Qwen4ExpWeightLoader> loader_;
  Weights shards_;
};

TEST_F(Qwen4ExpPleWeightTest, MergeUsesTensorParallelRankAcrossPipelineStages) {
  for (int rank : {0, 1, 7, 8, 9, 15}) {
    SCOPED_TRACE(rank);
    Weights device;
    Weights pending = shards_;
    ASSERT_TRUE(loader_->MergePleShards(shards_, rank, device, pending).OK());
    const int first_shard = (rank % 8) * 2;
    std::vector<float> expected;
    for (int shard = first_shard; shard < first_shard + 2; ++shard) {
      for (int i = 0; i < 4; ++i) expected.push_back(static_cast<float>(shard * 10 + i));
      EXPECT_EQ(pending.count(ShardName(shard)), 0u);
    }
    EXPECT_EQ(ReadMerged(device), expected);
  }
}

TEST_F(Qwen4ExpPleWeightTest, ProcessRetainsLocalShardsUntilNextFile) {
  Weights device;
  Weights pending;
  Weights first{{ShardName(1), shards_.at(ShardName(1))}, {ShardName(2), shards_.at(ShardName(2))}};
  ASSERT_TRUE(loader_->ProcessModelWeights(first, 9, device, pending).OK());
  EXPECT_TRUE(device.empty());
  ASSERT_EQ(pending.size(), 1u);
  ASSERT_EQ(pending.count(ShardName(2)), 1u);
  Weights second = pending;
  second.emplace(ShardName(3), shards_.at(ShardName(3)));
  ASSERT_TRUE(loader_->ProcessModelWeights(second, 9, device, pending).OK());
  EXPECT_TRUE(pending.empty());
  EXPECT_EQ(ReadMerged(device), (std::vector<float>{20, 21, 22, 23, 30, 31, 32, 33}));
}

}  // namespace ksana_llm
