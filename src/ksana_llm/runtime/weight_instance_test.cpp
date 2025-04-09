/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/runtime/weight_instance.h"
#include "ksana_llm/block_manager/block_manager.h"
#include "tests/test.h"

namespace ksana_llm {

class WeightInstanceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    Py_Initialize();
    InitLoguru();
    setenv("ENABLE_MODEL_CACHE", "1", 1);
    context_ = std::make_shared<Context>(1, 1);
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();
    tmp_cache_model_path_ =
        std::filesystem::absolute(parent_path / "../../../build/tmp" / std::to_string(std::time(nullptr)));
    setenv("MODEL_CACHE_PATH", tmp_cache_model_path_.c_str(), 1);

    const auto &env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path);
    env->batch_scheduler_config_.max_token_len = 256;
    env->ParseModelConfig("/model/deepseek_v3", "/model/deepseek_v3");
    env->GetModelConfig("", model_config_);

    AttnBackendConfig attn_backend_config;
    attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
    env->SetAttnBackendConfig(attn_backend_config);

    BlockManagerConfig block_manager_config;
    env->InitializeBlockManagerConfig();
    env->GetBlockManagerConfig(block_manager_config);
    block_manager_config.device_allocator_config.blocks_num = 10;  // This test just need a few blocks;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    block_manager_ = new BlockManager(block_manager_config, context_);
    block_manager_->PreAllocateBlocks();
    SetBlockManager(block_manager_);
  }

  void TearDown() override {
    unsetenv("ENABLE_MODEL_CACHE");
    unsetenv("MODEL_CACHE_PATH");
    delete block_manager_;
    uintmax_t n = std::filesystem::remove_all(tmp_cache_model_path_);
    Py_Finalize();
  }

  ModelConfig model_config_;
  BlockManager *block_manager_ = nullptr;
  std::shared_ptr<Context> context_{nullptr};
  std::filesystem::path tmp_cache_model_path_;
};

TEST_F(WeightInstanceTest, SaveAndLoadCacheModel) {
  WeightInstance instance_to_save_cache(model_config_, context_);
  instance_to_save_cache.Load();

  WeightInstance instance_to_load_cache(model_config_, context_);
  instance_to_load_cache.CreateWeightInstances();

  // test load from cache
  bool loaded_from_cache = false;
  instance_to_load_cache.LoadWeightsAndModelsMap(loaded_from_cache);
  EXPECT_TRUE(loaded_from_cache);

  // test weights_map_'s size is equal
  size_t real_tensor_num = instance_to_save_cache.GetWeight(0)->weights_map_.size();
  size_t expect_tensor_num = instance_to_load_cache.GetWeight(0)->weights_map_.size();
  EXPECT_EQ(real_tensor_num, expect_tensor_num);

  // test some tensors in weights_map_ is equal
  static constexpr size_t max_compared_tensor_num = 10;
  size_t compared_cnt = 0;
  for (const auto &weight_pair : instance_to_save_cache.GetWeight(0)->weights_map_) {
    EXPECT_TRUE(weight_pair.second.Equal(instance_to_load_cache.GetWeight(0)->weights_map_[weight_pair.first]));
    compared_cnt++;
    if (compared_cnt >= max_compared_tensor_num) {
      break;
    }
  }
}

}  // namespace ksana_llm
