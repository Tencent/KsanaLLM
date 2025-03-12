
/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <filesystem>

#include "ksana_llm/models/base/fake_weight_for_test.h"
#include "ksana_llm/models/common/common_config.h"
#include "ksana_llm/utils/tensor_test_helper.h"

#include "tests/test.h"

using namespace ksana_llm;

// 定义一个 LlamaTest 类,继承自 testing::Test
class FakeWeightTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = SetTestBlockManager();
    nlohmann::json config_json = nlohmann::json::parse("{}");
    PrepareCommonModelAttributes(config_json, model_config_);
    model_config_.tensor_para_size = 1;
    model_config_.weight_data_type = TYPE_FP16;
  }

  void TearDown() override { ClearTestBlockManager(); }

 protected:
  std::shared_ptr<Context> context_{nullptr};
  int rank_ = 0;
  ModelConfig model_config_;

  void ValueRangeCheckTest(DataType dtype) {
    const MemoryDevice memory_device = MEMORY_HOST;  // only test host based tensors.
    FakeWeight fake_weight(context_, rank_);
    KLLM_LOG_INFO << "DataType: " << dtype;
    // 创建测试权重
    const size_t elements = 100;
    const std::string weight_name = fmt::format("test_{}", dtype);
    ASSERT_TRUE(fake_weight.CreateWeight(weight_name, {elements}, dtype, memory_device));

    // 获取权重指针
    Tensor weight = fake_weight.GetModelWeights(weight_name);
    float max_val = 1.0f;
    float min_val = -1.0f;
    // 类型分派验证
    switch (dtype) {
      case TYPE_FP32: {
        float* data = weight.GetPtr<float>();
        for (size_t i = 0; i < elements; ++i) {
          EXPECT_GE(data[i], min_val);
          EXPECT_LE(data[i], max_val);
        }
        break;
      }
      case TYPE_FP16: {
        float16* data = weight.GetPtr<float16>();
        for (size_t i = 0; i < elements; ++i) {
#ifdef ENABLE_ACL
          float val = aclFloat16ToFloat(data[i]);
#else
          float val = static_cast<float>(data[i]);
#endif
          EXPECT_GE(val, min_val);
          EXPECT_LE(val, max_val);
        }
        break;
      }
#ifdef ENABLE_BFLOAT16
      case TYPE_BF16: {
        bfloat16* data = weight.GetPtr<bfloat16>();
        for (size_t i = 0; i < elements; ++i) {
          float val = static_cast<float>(data[i]);
          EXPECT_GE(val, min_val);
          EXPECT_LE(val, max_val);
        }
        break;
      }
#endif
      default:
        FAIL() << "Unsupported data type";
    }
  }
};

TEST_F(FakeWeightTest, FakeWeightBasic) {
  FakeWeight fake_weight(context_, rank_);

  // 测试创建HOST内存的权重
  const std::vector<size_t> shape{2, 3};
  EXPECT_TRUE(fake_weight.CreateWeight("test.weight", shape, TYPE_FP32, MEMORY_HOST));

  // 验证权重属性
  Tensor weight = fake_weight.GetModelWeights("test.weight");
  EXPECT_EQ(weight.shape, shape);
  EXPECT_EQ(weight.dtype, TYPE_FP32);
  EXPECT_EQ(weight.device, MEMORY_HOST);
}

TEST_F(FakeWeightTest, FakeWeightValueRangeTest) {
  ValueRangeCheckTest(TYPE_FP32);
  ValueRangeCheckTest(TYPE_FP16);
#ifdef ENABLE_BFLOAT16
  ValueRangeCheckTest(TYPE_BF16);
#endif
}

bool IsVectorSame(const std::vector<size_t>& a, const std::vector<size_t>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

TEST_F(FakeWeightTest, FakeLlamaWeightStructure) {
  FakeLlamaWeight llama_weight(model_config_, context_, rank_);

  // 验证基础权重形状
  const auto& embed_shape = llama_weight.GetModelWeights("model.embed_tokens.weight").shape;
  EXPECT_TRUE(IsVectorSame(embed_shape, std::vector<size_t>({model_config_.vocab_size, model_config_.hidden_units})));

  const auto& lm_head_shape = llama_weight.GetModelWeights("lm_head.weight").shape;
  EXPECT_TRUE(IsVectorSame(lm_head_shape, std::vector<size_t>({model_config_.hidden_units, model_config_.vocab_size})));

  // 验证层结构
  const uint32_t head_dim = model_config_.hidden_units / model_config_.head_num;

  for (uint32_t layer_idx = 0; layer_idx < model_config_.num_layer; ++layer_idx) {
    const std::string prefix = fmt::format("model.layers.{}", layer_idx);

    // 验证注意力层
    const auto& qkv_shape = llama_weight.GetModelWeights(prefix + ".self_attn.query_key_value.weight").shape;
    EXPECT_TRUE(
        IsVectorSame(qkv_shape, std::vector<size_t>({model_config_.hidden_units, head_dim * model_config_.head_num})));

    const auto& o_proj_shape = llama_weight.GetModelWeights(prefix + ".self_attn.o_proj.weight").shape;
    EXPECT_TRUE(IsVectorSame(o_proj_shape,
                             std::vector<size_t>({head_dim * model_config_.head_num, model_config_.hidden_units})));

    // 验证MLP层
    const auto& gate_shape = llama_weight.GetModelWeights(prefix + ".mlp.gate_proj.weight").shape;
    EXPECT_TRUE(IsVectorSame(gate_shape, std::vector<size_t>({model_config_.hidden_units, model_config_.inter_size})));

    const auto& up_shape = llama_weight.GetModelWeights(prefix + ".mlp.up_proj.weight").shape;
    EXPECT_TRUE(IsVectorSame(up_shape, std::vector<size_t>({model_config_.hidden_units, model_config_.inter_size})));

    const auto& down_shape = llama_weight.GetModelWeights(prefix + ".mlp.down_proj.weight").shape;
    EXPECT_TRUE(IsVectorSame(down_shape, std::vector<size_t>({model_config_.inter_size, model_config_.hidden_units})));

    // 验证LayerNorm
    const auto& input_ln_shape = llama_weight.GetModelWeights(prefix + ".input_layernorm.weight").shape;
    EXPECT_TRUE(IsVectorSame(input_ln_shape, std::vector<size_t>({model_config_.hidden_units})));

    const auto& post_ln_shape = llama_weight.GetModelWeights(prefix + ".post_attention_layernorm.weight").shape;
    EXPECT_TRUE(IsVectorSame(post_ln_shape, std::vector<size_t>({model_config_.hidden_units})));
  }
}
