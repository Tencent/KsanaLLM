/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "models/qwen3_moe/qwen3_moe_weight_loader.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "models/qwen3_moe/qwen3_moe_config.h"
#include "test.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

class LmHeadProcessRecorder {
 public:
  Status Process(std::unordered_map<std::string, Tensor>& /*device_model_weights*/,
                 const std::string& /*weight_prefix_name*/, int /*dev_rank*/) {
    ++call_count;
    return Status();
  }

  size_t call_count = 0;
};

class Qwen3MoeWeightLoaderStageRoleTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    env_ = Singleton<Environment>::GetInstance();
    env_->SetTensorParallelSize(1);
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);

    config_ = std::make_shared<Qwen3MoeConfig>();
    config_->quant = nullptr;
    config_->quant_config.method = QUANT_NONE;
    config_->weight_data_type = DataType::TYPE_BF16;
    config_->num_layer = 0;
  }

  std::shared_ptr<Qwen3MoeWeightLoader> MakeLoader(int world_size, int node_rank) {
    PipelineConfig pipeline_config;
    pipeline_config.world_size = world_size;
    pipeline_config.node_rank = node_rank;
    pipeline_config.master_host = "127.0.0.1";
    pipeline_config.master_port = 34567;
    // Keep the layer loop empty: these tests isolate embed/lm_head stage routing.
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = -1;
    pipeline_config.lower_nextn_layer_idx = -1;
    pipeline_config.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pipeline_config);
    context_->global->InitDistributedConfig();
    return std::make_shared<Qwen3MoeWeightLoader>(config_, env_, context_);
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<Qwen3MoeConfig> config_;
};

TEST_F(Qwen3MoeWeightLoaderStageRoleTest, FilterWeightNamesRoutesEmbedAndLmHeadByStage) {
  struct TestCase {
    int world_size;
    int node_rank;
    std::vector<std::string> expected;
  };
  const std::vector<TestCase> cases = {
      {1, 0, {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "lm_head.weight"}},
      {3, 0, {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"}},
      {3, 1, {"model.layers.0.self_attn.q_proj.weight"}},
      {3, 2, {"model.layers.0.self_attn.q_proj.weight", "lm_head.weight"}},
  };

  for (const auto& test_case : cases) {
    auto loader = MakeLoader(test_case.world_size, test_case.node_rank);
    std::vector<std::string> names = {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                                      "lm_head.weight"};

    ASSERT_TRUE(loader->FilterWeightNames(names).OK());
    EXPECT_EQ(names, test_case.expected) << "world_size=" << test_case.world_size
                                         << ", node_rank=" << test_case.node_rank;
  }
}

TEST_F(Qwen3MoeWeightLoaderStageRoleTest, PostProcessLmHeadRunsOnlyOnStandaloneOrTailStage) {
  struct TestCase {
    int world_size;
    int node_rank;
    bool processes_lm_head;
  };
  const std::vector<TestCase> cases = {{1, 0, true}, {3, 0, false}, {3, 1, false}, {3, 2, true}};

  for (const auto& test_case : cases) {
    auto loader = MakeLoader(test_case.world_size, test_case.node_rank);
    const std::unordered_map<std::string, Tensor> host_weights;
    ASSERT_TRUE(loader->PreProcessModelWeights(host_weights).OK());
    LmHeadProcessRecorder recorder;
    loader->weight_method_->GetRegistry()["process"]["lm_head"].Add(&recorder, &LmHeadProcessRecorder::Process);

    std::unordered_map<std::string, Tensor> device_weights;
    EXPECT_TRUE(loader->PostProcessModelWeights(device_weights, 0).OK())
        << "world_size=" << test_case.world_size << ", node_rank=" << test_case.node_rank;
    EXPECT_EQ(recorder.call_count, test_case.processes_lm_head ? 1u : 0u)
        << "world_size=" << test_case.world_size << ", node_rank=" << test_case.node_rank;
  }
}

}  // namespace
}  // namespace ksana_llm
