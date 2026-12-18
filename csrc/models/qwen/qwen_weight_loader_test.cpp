/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// qwen_weight_loader_test.cpp — Qwen2/Qwen3 dense 载入期 INT8 量化的设备单测（昆仑专属）。
//
// 覆盖 QwenWeightLoader::PostProcessModelWeights 里由 yaml 开关驱动的两段新逻辑：
//   * setting.global.enable_mlp_int8     → mlp.gate_up_proj / mlp.down_proj
//   * setting.global.enable_lm_head_int8 → lm_head.weight
// 两者共用 QuantizeWeightToInt8（其自身的单测见 layers/kunlun/int8_weight_quant_test.cpp），
// 这里测的是 **loader 这一层的接线**：什么时候量化、量化哪些 key、跳过什么、开关默认关时不动手。
//
// 不打真实 checkpoint：直接构造 device 权重组后调 PostProcessModelWeights。逐层 process_*
// 会 at() 这些 key（merge/布局处理），所以权重必须齐全 —— 但都只是小张量，与模型规模无关。
//
// 运行：./bin/qwen_weight_loader_test --gtest_filter='QwenInt8LoaderTest.*'

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/common_device.h"
#include "device/device_types.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"  // kunlun_host::Fp32ToHalf
#include "models/qwen/qwen_config.h"
#include "models/qwen/qwen_weight_loader.h"
#include "test.h"
#include "utils/logger.h"
#include "utils/singleton.h"
#include "utils/tensor.h"

#ifdef ENABLE_KUNLUN

namespace ksana_llm {
namespace {

constexpr size_t kHidden = 32;
constexpr size_t kInter = 32;
constexpr size_t kAttnOut = 64;
constexpr size_t kVocab = 64;
constexpr size_t kLayers = 2;

class QwenInt8LoaderTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    env_ = Singleton<Environment>::GetInstance();

    cfg_ = std::make_shared<QwenConfig>();
    cfg_->num_layer = kLayers;
    cfg_->hidden_units = kHidden;
    cfg_->weight_data_type = DataType::TYPE_BF16;
    cfg_->is_embedding_model = false;
    // loader 会用 quant != nullptr 判断是否按量化方法过滤权重后缀；这里不使用任何量化格式。
    cfg_->quant = &cfg_->quant_config;
    cfg_->quant_config.method = QUANT_NONE;

    env_->SetBaseModelConfig(cfg_);
    env_->SetTensorParallelSize(1);
    PipelineConfig pipeline_config;
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = static_cast<int>(kLayers) - 1;
    pipeline_config.lower_nextn_layer_idx = -1;
    pipeline_config.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pipeline_config);

    context_ = std::make_shared<Context>();
    // GlobalContext 是必须的：CommonModelWeightLoader 的构造函数会读
    // `context_->global->GetTensorParallelSize()`（按 TP resize 内部 buffer），global 为空时是
    // 裸空指针解引用（进程直接死掉，gtest 连 FAILED 行都来不及打）。
    // 顺序也有要求：InitDistributedConfig() 会从 Environment 读 pipeline / EP 配置，
    // 所以要放在上面 SetPipelineConfig 之后。
    context_->global.reset(new GlobalContext(/*tensor_parallel_size=*/1, /*attn_data_parallel_size=*/1,
                                             /*max_multi_batch_size=*/1, env_));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
  }

  void TearDown() override {
    if (context_ && context_->device) {
      StreamSynchronize(context_->device->GetMemoryManageStream());
    }
  }

  // loader 在构造时把 runtime_config 拷进成员，所以开关必须在构造之前写进 Environment。
  void MakeLoader(bool mlp_int8, bool lm_head_int8) {
    RuntimeConfig runtime_config;
    ASSERT_TRUE(env_->GetRuntimeConfig(runtime_config).OK());
    runtime_config.enable_mlp_int8 = mlp_int8;
    runtime_config.enable_lm_head_int8 = lm_head_int8;
    env_->SetRuntimeConfig(runtime_config);

    loader_ = std::make_shared<QwenWeightLoader>(cfg_, env_, context_);
    ASSERT_TRUE(loader_->PreProcessModelWeights(std::unordered_map<std::string, Tensor>{}).OK());
  }

  // device 权重。逐行幅值不同，per-output-channel 的 scale 才有区分度；
  // 每行都非零，避免 absmax=0 让 scale 无意义。
  static Tensor DeviceWeight(const std::vector<size_t>& shape, DataType dtype, float base) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    if (dtype != DataType::TYPE_BF16) {
      return tensor;  // 只用于"应当被跳过"的 dtype，内容无关。
    }
    const size_t rows = shape[0];
    const size_t cols = tensor.GetElementNumber() / rows;
    std::vector<uint16_t> bits(tensor.GetElementNumber());
    for (size_t r = 0; r < rows; ++r) {
      const float row_scale = base * static_cast<float>(1 + r % 3);
      for (size_t c = 0; c < cols; ++c) {
        bits[r * cols + c] = kunlun_host::Fp32ToHalf<bfloat16>(row_scale * static_cast<float>(c + 1) /
                                                              static_cast<float>(cols));
      }
    }
    Memcpy(tensor.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  // 一层完整的 dense 权重 + lm_head。`mlp_dtype` / `lm_head_dtype` 用来构造"不该被量化"的场景
  // （如 FP8 checkpoint）。
  std::unordered_map<std::string, Tensor> MakeDenseWeights(DataType mlp_dtype = DataType::TYPE_BF16,
                                                           bool with_lm_head = true,
                                                           DataType lm_head_dtype = DataType::TYPE_BF16) {
    std::unordered_map<std::string, Tensor> weights;
    for (size_t i = 0; i < kLayers; ++i) {
      const std::string prefix = "model.layers." + std::to_string(i) + ".";
      weights[prefix + "self_attn.q_proj.weight"] = DeviceWeight({kAttnOut, kHidden}, DataType::TYPE_BF16, 0.5f);
      weights[prefix + "self_attn.k_proj.weight"] = DeviceWeight({kHidden, kHidden}, DataType::TYPE_BF16, 0.5f);
      weights[prefix + "self_attn.v_proj.weight"] = DeviceWeight({kHidden, kHidden}, DataType::TYPE_BF16, 0.5f);
      weights[prefix + "self_attn.o_proj.weight"] = DeviceWeight({kHidden, kAttnOut}, DataType::TYPE_BF16, 0.5f);
      weights[prefix + "mlp.gate_proj.weight"] = DeviceWeight({kInter, kHidden}, mlp_dtype, 0.25f);
      weights[prefix + "mlp.up_proj.weight"] = DeviceWeight({kInter, kHidden}, mlp_dtype, 0.25f);
      weights[prefix + "mlp.down_proj.weight"] = DeviceWeight({kHidden, kInter}, mlp_dtype, 0.25f);
    }
    if (with_lm_head) {
      weights["lm_head.weight"] = DeviceWeight({kVocab, kHidden}, lm_head_dtype, 0.5f);
    }
    return weights;
  }

  void PostProcess(std::unordered_map<std::string, Tensor>& weights) {
    ASSERT_TRUE(loader_->PostProcessModelWeights(weights, 0).OK());
    StreamSynchronize(context_->device->GetMemoryManageStream());
  }

  // INT8 权重 + per-output-channel fp32 scale 的自洽校验。
  void ExpectInt8(const std::unordered_map<std::string, Tensor>& weights, const std::string& name,
                  const std::vector<size_t>& shape) {
    auto it = weights.find(name);
    ASSERT_NE(it, weights.end()) << name << " is missing";
    EXPECT_EQ(it->second.dtype, DataType::TYPE_INT8) << name << " was not quantized";
    EXPECT_EQ(it->second.shape, shape) << name << " shape changed";

    const std::string scale_name = name + ".int8_scale";
    auto scale_it = weights.find(scale_name);
    ASSERT_NE(scale_it, weights.end()) << scale_name << " is missing";
    EXPECT_EQ(scale_it->second.dtype, DataType::TYPE_FP32) << scale_name;
    // 每个输出通道一个 scale（不是整张量一个）。
    EXPECT_EQ(scale_it->second.GetElementNumber(), shape[0]) << scale_name;
    // 借用指针必须指向 map 里的那个张量（Linear 构造时再拷一份自持，见 modules/basic/linear.cpp）。
    EXPECT_EQ(it->second.weight_scales, &scale_it->second) << name << " weight_scales is not bound to the map entry";

    std::vector<float> scales(shape[0]);
    Memcpy(scales.data(), scale_it->second.GetPtr<void>(), scales.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
    for (size_t r = 0; r < scales.size(); ++r) {
      EXPECT_TRUE(std::isfinite(scales[r])) << name << " row " << r << " scale is not finite";
      EXPECT_GT(scales[r], 0.0f) << name << " row " << r << " scale must be the (positive) absmax";
    }
  }

  static size_t CountInt8Scales(const std::unordered_map<std::string, Tensor>& weights) {
    size_t count = 0;
    for (const auto& [name, tensor] : weights) {
      if (name.find(".int8_scale") != std::string::npos) {
        ++count;
      }
    }
    return count;
  }

  std::shared_ptr<Environment> env_{nullptr};
  std::shared_ptr<Context> context_{nullptr};
  std::shared_ptr<QwenConfig> cfg_{nullptr};
  std::shared_ptr<QwenWeightLoader> loader_{nullptr};
};

// ── 两个开关默认关：MLP 与 lm_head 必须保持 bf16，且不产生任何 scale key ──
TEST_F(QwenInt8LoaderTest, SwitchesOffKeepBf16) {
  MakeLoader(/*mlp_int8=*/false, /*lm_head_int8=*/false);
  auto weights = MakeDenseWeights();
  PostProcess(weights);

  EXPECT_EQ(CountInt8Scales(weights), 0u);
  for (size_t i = 0; i < kLayers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".mlp.";
    // gate/up 仍然合并（融合是默认路径，与 INT8 开关无关），但 dtype 不变。
    EXPECT_EQ(weights.at(prefix + "gate_up_proj.weight").dtype, DataType::TYPE_BF16);
    EXPECT_EQ(weights.at(prefix + "down_proj.weight").dtype, DataType::TYPE_BF16);
  }
  EXPECT_EQ(weights.at("lm_head.weight").dtype, DataType::TYPE_BF16);
}

// ── 两个开关都开：MLP 两个 GEMM + lm_head 全部量化 ──
TEST_F(QwenInt8LoaderTest, QuantizesMlpAndLmHead) {
  MakeLoader(/*mlp_int8=*/true, /*lm_head_int8=*/true);
  auto weights = MakeDenseWeights();
  PostProcess(weights);

  for (size_t i = 0; i < kLayers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".mlp.";
    // gate_up 是合并后的权重（n = 2*inter），说明量化发生在 merge 之后。
    ExpectInt8(weights, prefix + "gate_up_proj.weight", {2 * kInter, kHidden});
    ExpectInt8(weights, prefix + "down_proj.weight", {kHidden, kInter});
    // merge 已经把输入 key erase 掉；量化不能把它们"复活"。
    EXPECT_EQ(weights.count(prefix + "gate_proj.weight"), 0u);
    EXPECT_EQ(weights.count(prefix + "up_proj.weight"), 0u);
  }
  ExpectInt8(weights, "lm_head.weight", {kVocab, kHidden});
  // 每层 2 个 + lm_head 1 个。
  EXPECT_EQ(CountInt8Scales(weights), 2 * kLayers + 1);

  // 未开启量化的 attention 权重保持原样（q/k/v 仍被合并成 query_key_value）。
  EXPECT_EQ(weights.at("model.layers.0.self_attn.query_key_value.weight").dtype, DataType::TYPE_BF16);
}

// ── 非 bf16/fp16 的 MLP / lm_head 权重（如 FP8 checkpoint）必须跳过，而不是静默量化 ──
//    同时覆盖"一个都没量化"的告警分支。
TEST_F(QwenInt8LoaderTest, SkipsNonBf16MlpWeights) {
  MakeLoader(/*mlp_int8=*/true, /*lm_head_int8=*/true);
  auto weights = MakeDenseWeights(DataType::TYPE_FP8_E4M3, /*with_lm_head=*/true, DataType::TYPE_FP8_E4M3);
  PostProcess(weights);

  for (size_t i = 0; i < kLayers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".mlp.";
    EXPECT_EQ(weights.at(prefix + "gate_up_proj.weight").dtype, DataType::TYPE_FP8_E4M3);
    EXPECT_EQ(weights.at(prefix + "down_proj.weight").dtype, DataType::TYPE_FP8_E4M3);
    EXPECT_EQ(weights.count(prefix + "gate_up_proj.weight.int8_scale"), 0u);
    EXPECT_EQ(weights.count(prefix + "down_proj.weight.int8_scale"), 0u);
  }
  EXPECT_EQ(weights.at("lm_head.weight").dtype, DataType::TYPE_FP8_E4M3);
  EXPECT_EQ(weights.count("lm_head.weight.int8_scale"), 0u);
  EXPECT_EQ(CountInt8Scales(weights), 0u);
}

// ── embedding 模型没有 lm_head：即使开关打开也不能去量化它 ──
TEST_F(QwenInt8LoaderTest, EmbeddingModelSkipsLmHead) {
  cfg_->is_embedding_model = true;
  MakeLoader(/*mlp_int8=*/true, /*lm_head_int8=*/true);
  auto weights = MakeDenseWeights(DataType::TYPE_BF16, /*with_lm_head=*/false);
  PostProcess(weights);

  ExpectInt8(weights, "model.layers.0.mlp.gate_up_proj.weight", {2 * kInter, kHidden});
  EXPECT_EQ(weights.count("lm_head.weight"), 0u);
  EXPECT_EQ(weights.count("lm_head.weight.int8_scale"), 0u);
  EXPECT_EQ(CountInt8Scales(weights), 2 * kLayers);
}

}  // namespace
}  // namespace ksana_llm

#endif  // ENABLE_KUNLUN
