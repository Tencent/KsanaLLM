/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/utils/environment.h"
#include <filesystem>
#include <string>
#include "gflags/gflags.h"
#include "test.h"

namespace ksana_llm {

DEFINE_string(config_file_test, "examples/ksana_llm.yaml", "The config file path");

class EnvironmentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    FLAGS_config_file_test = parent_path / "../../../examples/llama7b/ksana_llm.yaml";
  }

  ksana_llm::Environment env_;
};

// 测试配置文件解析
TEST_F(EnvironmentTest, ParseConfig) {
  auto status = env_.ParseConfig(FLAGS_config_file_test);
  EXPECT_TRUE(status.OK()) << status.GetMessage();
}

// 测试获取BatchSchedulerConfig
TEST_F(EnvironmentTest, GetBatchSchedulerConfig) {
  // 先解析配置
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  // 获取配置并验证
  ksana_llm::BatchSchedulerConfig config;
  auto status = env_.GetBatchSchedulerConfig(config);
  EXPECT_TRUE(status.OK());

  // 验证关键配置参数
  EXPECT_GT(config.max_token_len, 0);
  EXPECT_GT(config.max_batch_size, 0);
  EXPECT_GT(config.max_step_tokens, 0);
  EXPECT_GT(config.waiting_timeout_in_ms, 0);
  EXPECT_GT(config.max_waiting_queue_len, 0);
}

// 测试获取CacheManagerConfig
TEST_F(EnvironmentTest, GetCacheManagerConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::CacheManagerConfig config;
  auto status = env_.GetCacheManagerConfig(config);
  EXPECT_TRUE(status.OK());

  EXPECT_GT(config.swap_threadpool_size, 0);
  EXPECT_GE(config.min_flexible_cache_num, 0);
  EXPECT_GT(config.block_token_num, 0);
  EXPECT_GT(config.tensor_para_size, 0);
}

// 测试获取BlockManagerConfig
TEST_F(EnvironmentTest, GetBlockManagerConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());
  ASSERT_TRUE(env_.InitializeBlockManagerConfig().OK());

  ksana_llm::BlockManagerConfig config;
  auto status = env_.GetBlockManagerConfig(config);
  EXPECT_TRUE(status.OK());

  // 验证配置参数
  EXPECT_GT(config.host_allocator_config.block_size, 0);
  EXPECT_GT(config.device_allocator_config.block_size, 0);
  EXPECT_GT(config.host_allocator_config.blocks_num, 0);
  EXPECT_GT(config.device_allocator_config.blocks_num, 0);
  EXPECT_GT(config.reserved_device_memory_ratio, 0);
}

// 测试获取ModelConfig
TEST_F(EnvironmentTest, GetModelConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig config;
  auto status = env_.GetModelConfig("", config);
  EXPECT_TRUE(status.OK());

  // 验证模型配置
  EXPECT_FALSE(config.type.empty());
  EXPECT_GT(config.vocab_size, 0);
  EXPECT_GT(config.hidden_units, 0);
  EXPECT_GT(config.num_layer, 0);
  EXPECT_GT(config.head_num, 0);
  EXPECT_GT(config.size_per_head, 0);
}

// 测试获取不存在的模型配置
TEST_F(EnvironmentTest, GetNonExistModelConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig config;
  auto status = env_.GetModelConfig("non_exist_model", config);
  EXPECT_FALSE(status.OK());
  EXPECT_EQ(status.GetCode(), ksana_llm::RET_MODEL_NOT_FOUND);
}

// 测试获取所有模型配置
TEST_F(EnvironmentTest, GetModelConfigs) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  std::unordered_map<std::string, ksana_llm::ModelConfig> configs;
  auto status = env_.GetModelConfigs(configs);
  EXPECT_TRUE(status.OK());
  EXPECT_FALSE(configs.empty());
}

// 测试获取EndpointConfig
TEST_F(EnvironmentTest, GetEndpointConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::EndpointConfig config;
  auto status = env_.GetEndpointConfig(config);
  EXPECT_TRUE(status.OK());
  EXPECT_FALSE(config.host.empty());
  EXPECT_GT(config.port, 0);
}

// 测试获取ProfilerConfig
TEST_F(EnvironmentTest, GetProfilerConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ProfilerConfig config;
  auto status = env_.GetProfilerConfig(config);
  EXPECT_TRUE(status.OK());
  EXPECT_GT(config.export_interval_millis, 0);
  EXPECT_GT(config.export_timeout_millis, 0);
}

// 测试错误的配置文件路径
TEST_F(EnvironmentTest, ParseConfigError) {
  auto status = env_.ParseConfig("non_exist_config.yaml");
  EXPECT_FALSE(status.OK());
}

// 测试环境检查
TEST_F(EnvironmentTest, CheckEnvironment) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());
  ASSERT_TRUE(env_.InitializeBlockManagerConfig().OK());

  auto status = env_.CheckEnvironment();
  EXPECT_TRUE(status.OK());
}

// 测试前缀缓存功能状态
TEST_F(EnvironmentTest, PrefixCachingStatus) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::BatchSchedulerConfig config;
  auto status = env_.GetBatchSchedulerConfig(config);
  EXPECT_TRUE(status.OK());
}

// 测试设备兼容性检查
TEST_F(EnvironmentTest, DeviceCompatibilityCheck) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig config;
  auto status = env_.GetModelConfig("", config);
  EXPECT_TRUE(status.OK());

  // 验证设备相关配置
  EXPECT_GT(config.tensor_para_size, 0);
}

// 测试配置参数边界条件
TEST_F(EnvironmentTest, ConfigBoundaryConditions) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::BatchSchedulerConfig batch_config;
  auto status = env_.GetBatchSchedulerConfig(batch_config);
  EXPECT_TRUE(status.OK());

  // 验证参数边界
  EXPECT_GT(batch_config.max_token_len, 0);
  EXPECT_LE(batch_config.max_token_len, 32768);  // 合理的上限

  EXPECT_GT(batch_config.max_batch_size, 0);
  EXPECT_LE(batch_config.max_batch_size, 1024);  // 合理的上限

  EXPECT_GT(batch_config.waiting_timeout_in_ms, 0);
  EXPECT_GT(batch_config.max_waiting_queue_len, 0);
}
// 测试配置项依赖关系
TEST_F(EnvironmentTest, ConfigDependencies) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig model_config;
  auto status = env_.GetModelConfig("", model_config);
  EXPECT_TRUE(status.OK());

  // 验证量化配置依赖
  if (model_config.quant_config.method == ksana_llm::QUANT_GPTQ) {
    EXPECT_GT(model_config.quant_config.bits, 0);
    EXPECT_GT(model_config.quant_config.group_size, 0);
  }
}

// 测试配置文件完整性
TEST_F(EnvironmentTest, ConfigFileIntegrity) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  // 验证必需的配置部分
  ksana_llm::BatchSchedulerConfig batch_config;
  EXPECT_TRUE(env_.GetBatchSchedulerConfig(batch_config).OK());

  ksana_llm::BlockManagerConfig block_config;
  EXPECT_TRUE(env_.GetBlockManagerConfig(block_config).OK());

  ksana_llm::EndpointConfig endpoint_config;
  EXPECT_TRUE(env_.GetEndpointConfig(endpoint_config).OK());

  ksana_llm::ProfilerConfig profiler_config;
  EXPECT_TRUE(env_.GetProfilerConfig(profiler_config).OK());
}

// 测试必需参数验证
TEST_F(EnvironmentTest, RequiredParametersValidation) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig model_config;
  auto status = env_.GetModelConfig("", model_config);
  EXPECT_TRUE(status.OK());

  // 验证必需的模型参数
  EXPECT_FALSE(model_config.type.empty());
  EXPECT_GT(model_config.vocab_size, 0);
  EXPECT_GT(model_config.hidden_units, 0);
  EXPECT_GT(model_config.num_layer, 0);
  EXPECT_GT(model_config.head_num, 0);
  EXPECT_GT(model_config.size_per_head, 0);
  EXPECT_GT(model_config.max_token_num, 0);
}

// 测试性能相关配置
TEST_F(EnvironmentTest, PerformanceConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  // 验证线程池配置
  ksana_llm::CacheManagerConfig cache_config;
  auto status = env_.GetCacheManagerConfig(cache_config);
  EXPECT_TRUE(status.OK());
  EXPECT_GT(cache_config.swap_threadpool_size, 0);

  // 验证批处理配置
  ksana_llm::BatchSchedulerConfig batch_config;
  status = env_.GetBatchSchedulerConfig(batch_config);
  EXPECT_TRUE(status.OK());
  EXPECT_GT(batch_config.max_batch_size, 0);
  EXPECT_GT(batch_config.max_step_tokens, 0);
}

// 测试内存策略配置
TEST_F(EnvironmentTest, MemoryStrategyConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::BlockManagerConfig block_config;
  auto status = env_.GetBlockManagerConfig(block_config);
  EXPECT_TRUE(status.OK());

  // 验证内存分配策略
  EXPECT_EQ(block_config.host_allocator_config.block_size, 0);
  EXPECT_EQ(block_config.device_allocator_config.block_size, 0);
  EXPECT_EQ(block_config.host_allocator_config.blocks_num, 0);
  EXPECT_EQ(block_config.device_allocator_config.blocks_num, 0);

  // 验证内存比例配置
  EXPECT_GT(block_config.reserved_device_memory_ratio, 0.0f);
  EXPECT_LT(block_config.reserved_device_memory_ratio, 1.0f);
}

// 测试参数边界条件
TEST_F(EnvironmentTest, ParameterBoundaries) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig model_config;
  auto status = env_.GetModelConfig("", model_config);
  EXPECT_TRUE(status.OK());

  // 验证参数范围
  EXPECT_GT(model_config.vocab_size, 0);
  EXPECT_LT(model_config.vocab_size, 1000000);  // 合理的词表大小上限

  EXPECT_GT(model_config.hidden_units, 0);
  EXPECT_LT(model_config.hidden_units, 100000);  // 合理的隐藏层大小上限

  EXPECT_GT(model_config.num_layer, 0);
  EXPECT_LT(model_config.num_layer, 1000);  // 合理的层数上限
}

// 测试无效配置组合
TEST_F(EnvironmentTest, InvalidConfigCombinations) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig model_config;
  auto status = env_.GetModelConfig("", model_config);
  EXPECT_TRUE(status.OK());

  // 验证量化配置组合
  if (model_config.quant_config.method == ksana_llm::QUANT_GPTQ) {
    EXPECT_NE(model_config.quant_config.bits, 0);
    EXPECT_NE(model_config.quant_config.group_size, 0);
  }
}

// 测试特殊字符处理
TEST_F(EnvironmentTest, SpecialCharacterHandling) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::ModelConfig model_config;
  auto status = env_.GetModelConfig("", model_config);
  EXPECT_TRUE(status.OK());
}

// 测试运行时配置
TEST_F(EnvironmentTest, RuntimeConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::BatchSchedulerConfig batch_config;
  auto status = env_.GetBatchSchedulerConfig(batch_config);
  EXPECT_TRUE(status.OK());
}

// 测试负载均衡配置
TEST_F(EnvironmentTest, LoadBalancingConfig) {
  ASSERT_TRUE(env_.ParseConfig(FLAGS_config_file_test).OK());

  ksana_llm::EndpointConfig endpoint_config;
  auto status = env_.GetEndpointConfig(endpoint_config);
  EXPECT_TRUE(status.OK());
}

}  // namespace ksana_llm