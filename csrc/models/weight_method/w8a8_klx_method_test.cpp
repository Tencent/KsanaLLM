/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/weight_method/w8a8_klx_method.h"

#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/common_device.h"
#include "model_loader/weight_loader/model_weight_loader.h"
#include "models/base/common_model_weight_loader.h"
#include "models/hy_v3/hy_v3_config.h"
#include "models/hy_v3/hy_v3_weight_loader.h"
#include "models/weight_method/weight_method.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/singleton.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/bkcl_utils.h"
#endif

namespace ksana_llm {
namespace {

// The checkpoint serializes every scale as absmax / 127; the Kunlun kernels take absmax.
constexpr float kCheckpointScaleFactor = 127.0f;

// Copy a device tensor back to the host. The loader's copies run on the memory-manage stream, so
// drain it first: the framework's synchronous Memcpy only orders against the copy stream itself.
template <typename T>
std::vector<T> CopyToHost(const std::shared_ptr<Context>& context, const Tensor& tensor) {
  StreamSynchronize(context->device->GetMemoryManageStream());
  std::vector<T> host(tensor.GetElementNumber());
  if (tensor.location == MemoryLocation::LOCATION_HOST) {
    std::memcpy(host.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes());
  } else {
    Memcpy(host.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  }
  return host;
}

// Host INT8 tensor whose element i holds base + i (distinct values make split/merge order visible).
Tensor MakeHostInt8(const std::vector<size_t>& shape, int base) {
  Tensor tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_INT8, shape);
  int8_t* data = tensor.GetPtr<int8_t>();
  for (size_t i = 0; i < tensor.GetElementNumber(); ++i) {
    data[i] = static_cast<int8_t>(base + static_cast<int>(i));
  }
  return tensor;
}

// Host FP32 scale tensor holding start, start + step, ... (checkpoint convention: absmax / 127).
Tensor MakeHostScale(const std::vector<size_t>& shape, float start, float step) {
  Tensor tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, shape);
  float* data = tensor.GetPtr<float>();
  for (size_t i = 0; i < tensor.GetElementNumber(); ++i) {
    data[i] = start + step * static_cast<float>(i);
  }
  return tensor;
}

}  // namespace

class W8A8KlxMethodTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    SetDevice(0);

    env_ = Singleton<Environment>::GetInstance();
    env_->GetRuntimeConfig(original_runtime_);
    env_->GetExpertParallelConfig(original_expert_config_);
    env_->GetPipelineConfig(original_pipeline_config_);
    ExpertParallelConfig expert_config;
    expert_config.expert_node_rank = 0;
    env_->SetExpertParallelConfig(expert_config);
    PipelineConfig pipeline_config;
    pipeline_config.world_size = 1;
    pipeline_config.node_rank = 0;
    env_->SetPipelineConfig(pipeline_config);

    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#elif defined(ENABLE_KUNLUN)
    // Single-card test: InitBkcl no-ops the real bkcl_init_rank when world_size <= 1.
    context_->device->ext->InitBkcl(context_->device->GetDeviceId(), /*world_size=*/1);
#endif

    model_config_ = std::make_shared<BaseModelConfig>();
    loader_ = std::make_shared<CommonModelWeightLoader>(model_config_, env_, context_);
  }

  void TearDown() override {
    weights_.clear();
    DeviceSynchronize();
    env_->SetRuntimeConfig(original_runtime_);
    env_->SetExpertParallelConfig(original_expert_config_);
    env_->SetPipelineConfig(original_pipeline_config_);
    context_.reset();
    if (!temp_model_dir_.empty()) {
      std::filesystem::remove_all(temp_model_dir_);
    }
  }

  std::shared_ptr<W8A8KlxMethod> MakeMethod(int tp) {
    return std::make_shared<W8A8KlxMethod>(loader_, tp);
  }

 protected:
  std::shared_ptr<Context> context_{nullptr};
  std::shared_ptr<Environment> env_{nullptr};
  std::shared_ptr<BaseModelConfig> model_config_{nullptr};
  std::shared_ptr<CommonModelWeightLoader> loader_{nullptr};
  RuntimeConfig original_runtime_;
  ExpertParallelConfig original_expert_config_;
  PipelineConfig original_pipeline_config_;
  std::unordered_map<std::string, Tensor> weights_;
  std::filesystem::path temp_model_dir_;
};

TEST_F(W8A8KlxMethodTest, RowParallelSplitCoversWeightAndScale) {
  auto method = MakeMethod(2);
  const size_t N = 4, K = 6;

  for (int dev_rank = 0; dev_rank < 2; ++dev_rank) {
    weights_.clear();
    const std::string prefix = "model.layers.0.self_attn.q_proj.";
    const Tensor weight = MakeHostInt8({N, K}, 1);
    const Tensor scale = MakeHostScale({N}, 0.25f, 0.25f);
    EXPECT_TRUE(method->load_attn_q_k_v_proj(weights_, prefix + "weight", weight, dev_rank).OK());
    EXPECT_TRUE(method->load_attn_q_k_v_proj(weights_, prefix + "weight_scale", scale, dev_rank).OK());

    // q/k/v are row-parallel: rows [dev_rank * N/2, ...) of the weight.
    const Tensor& dev_weight = weights_.at(prefix + "weight");
    ASSERT_EQ(dev_weight.shape, std::vector<size_t>({N / 2, K}));
    ASSERT_EQ(dev_weight.dtype, DataType::TYPE_INT8);
    const std::vector<int8_t> got_weight = CopyToHost<int8_t>(context_, dev_weight);
    for (size_t i = 0; i < got_weight.size(); ++i) {
      EXPECT_EQ(got_weight[i], static_cast<int8_t>(1 + dev_rank * (N / 2) * K + i)) << "dev_rank=" << dev_rank;
    }

    // One scale value per output channel, so it splits with the rows and is converted to absmax.
    const Tensor& dev_scale = weights_.at(prefix + "weight_scale");
    ASSERT_EQ(dev_scale.shape, std::vector<size_t>({N / 2}));
    const std::vector<float> got_scale = CopyToHost<float>(context_, dev_scale);
    for (size_t i = 0; i < got_scale.size(); ++i) {
      const float checkpoint_scale = 0.25f + 0.25f * static_cast<float>(dev_rank * (N / 2) + i);
      EXPECT_FLOAT_EQ(got_scale[i], checkpoint_scale * kCheckpointScaleFactor)
          << "dev_rank=" << dev_rank << " i=" << i << " got=" << got_scale[i];
    }
  }
}

TEST_F(W8A8KlxMethodTest, ColumnParallelKeepsFullScale) {
  auto method = MakeMethod(2);
  const size_t N = 4, K = 6;

  for (int dev_rank = 0; dev_rank < 2; ++dev_rank) {
    weights_.clear();
    const std::string prefix = "model.layers.0.self_attn.o_proj.";
    const Tensor weight = MakeHostInt8({N, K}, 1);
    const Tensor scale = MakeHostScale({N}, 0.5f, 1.0f);
    EXPECT_TRUE(method->load_attn_o_proj(weights_, prefix + "weight", weight, dev_rank).OK());
    EXPECT_TRUE(method->load_attn_o_proj(weights_, prefix + "weight_scale", scale, dev_rank).OK());

    const Tensor& dev_weight = weights_.at(prefix + "weight");
    ASSERT_EQ(dev_weight.shape, std::vector<size_t>({N, K / 2}));
    const std::vector<int8_t> got_weight = CopyToHost<int8_t>(context_, dev_weight);
    for (size_t row = 0; row < N; ++row) {
      for (size_t col = 0; col < K / 2; ++col) {
        const int expected = 1 + static_cast<int>(row * K + dev_rank * (K / 2) + col);
        EXPECT_EQ(got_weight[row * (K / 2) + col], static_cast<int8_t>(expected))
            << "dev_rank=" << dev_rank << " row=" << row << " col=" << col;
      }
    }

    // Every rank needs the full per-output-channel scale (its rows are not split).
    const Tensor& dev_scale = weights_.at(prefix + "weight_scale");
    ASSERT_EQ(dev_scale.shape, std::vector<size_t>({N}));
    const std::vector<float> got_scale = CopyToHost<float>(context_, dev_scale);
    for (size_t i = 0; i < N; ++i) {
      EXPECT_FLOAT_EQ(got_scale[i], (0.5f + static_cast<float>(i)) * kCheckpointScaleFactor) << "i=" << i;
    }
  }
}

TEST_F(W8A8KlxMethodTest, LoadsExplicitShardWithoutExpertConfig) {
  auto method = MakeMethod(4);
  ASSERT_EQ(model_config_->moe, nullptr);
  const std::string name = "model.layers.0.mlp.experts.7.gate_proj.weight";
  const Tensor weight = MakeHostInt8({4, 6}, 1);
  const Tensor scale = MakeHostScale({4}, 0.25f, 0.25f);
  ASSERT_TRUE(method->LoadW8Weight(weights_, name, weight, 0, TensorParallelMode::RowPara, 2, 1).OK());
  ASSERT_TRUE(method->LoadW8Weight(weights_, name + "_scale", scale, 0, TensorParallelMode::RowPara, 2, 1).OK());
  EXPECT_EQ(weights_.at(name).shape, (std::vector<size_t>{2, 6}));
  const auto values = CopyToHost<int8_t>(context_, weights_.at(name));
  ASSERT_EQ(values.size(), 12);
  for (size_t i = 0; i < values.size(); ++i) {
    EXPECT_EQ(values[i], static_cast<int8_t>(13 + i));
  }
  const auto scales = CopyToHost<float>(context_, weights_.at(name + "_scale"));
  ASSERT_EQ(scales.size(), 2);
  EXPECT_FLOAT_EQ(scales[0], 0.75f * kCheckpointScaleFactor);
  EXPECT_FLOAT_EQ(scales[1], 1.0f * kCheckpointScaleFactor);
}

TEST_F(W8A8KlxMethodTest, RejectsInvalidExplicitShardParameters) {
  auto method = MakeMethod(1);
  const std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight";
  const Tensor weight = MakeHostInt8({4, 6}, 1);
  EXPECT_EQ(method->LoadW8Weight(weights_, name, weight, 0, TensorParallelMode::RowPara, 0, 0).GetCode(),
            RET_MODEL_LOAD_FAILED);
  EXPECT_EQ(method->LoadW8Weight(weights_, name, weight, 0, TensorParallelMode::RowPara, 2, 2).GetCode(),
            RET_MODEL_LOAD_FAILED);
  EXPECT_EQ(method->LoadW8Weight(weights_, name, weight, -1, TensorParallelMode::RowPara, 1, 0).GetCode(),
            RET_MODEL_LOAD_FAILED);
  EXPECT_TRUE(weights_.empty());
}

TEST_F(W8A8KlxMethodTest, ProcessQkvMergesWeightsAndScales) {
  auto method = MakeMethod(2);
  const size_t out_dim = 4, in_dim = 6;  // per-rank rows after the row split: 2

  struct Proj {
    const char* suffix;
    int weight_base;
    float scale_start;
  };
  const std::vector<Proj> projs = {
      {"q_proj.", /*weight_base=*/1, /*scale_start=*/0.25f},
      {"k_proj.", /*weight_base=*/41, /*scale_start=*/1.0f},
      {"v_proj.", /*weight_base=*/81, /*scale_start=*/2.0f},
  };
  const std::string prefix = "model.layers.0.self_attn.q_proj.";
  for (const Proj& proj : projs) {
    const std::string name = std::string("model.layers.0.self_attn.") + proj.suffix + "weight";
    EXPECT_TRUE(method
                    ->load_attn_q_k_v_proj(weights_, name, MakeHostInt8({out_dim, in_dim}, proj.weight_base),
                                           /*dev_rank=*/0)
                    .OK());
    EXPECT_TRUE(method
                    ->load_attn_q_k_v_proj(weights_, name + "_scale", MakeHostScale({out_dim}, proj.scale_start, 0.25f),
                                           /*dev_rank=*/0)
                    .OK());
  }

  const auto unfused_weights = weights_;
  EXPECT_TRUE(method->process_attn_qkv_proj(weights_, prefix, /*dev_rank=*/0).OK());

  const std::string fused_weight = "model.layers.0.self_attn.query_key_value.weight";
  const std::string fused_scale = fused_weight + "_scale";
  ASSERT_EQ(weights_.count(fused_weight), 1u);
  ASSERT_EQ(weights_.count(fused_scale), 1u);
  for (const Proj& proj : projs) {
    EXPECT_EQ(weights_.count(std::string("model.layers.0.self_attn.") + proj.suffix + "weight"), 0u)
        << "the per-projection weight must be consumed by the merge";
    EXPECT_EQ(weights_.count(std::string("model.layers.0.self_attn.") + proj.suffix + "weight_scale"), 0u);
  }

  const size_t per_rank_rows = out_dim / 2;
  ASSERT_EQ(weights_.at(fused_weight).shape, std::vector<size_t>({3 * per_rank_rows, in_dim}));
  const std::vector<int8_t> got_weight = CopyToHost<int8_t>(context_, weights_.at(fused_weight));
  const std::vector<int8_t> expected_weight = [&] {
    std::vector<int8_t> expected;
    for (const Proj& proj : projs) {
      for (size_t i = 0; i < per_rank_rows * in_dim; ++i) {
        expected.push_back(static_cast<int8_t>(proj.weight_base + static_cast<int>(i)));
      }
    }
    return expected;
  }();
  EXPECT_EQ(got_weight, expected_weight);

  ASSERT_EQ(weights_.at(fused_scale).shape, std::vector<size_t>({3 * per_rank_rows}));
  EXPECT_EQ(weights_.at(fused_weight).weight_scales, &weights_.at(fused_scale));
  const std::vector<float> got_scale = CopyToHost<float>(context_, weights_.at(fused_scale));
  for (size_t j = 0; j < projs.size(); ++j) {
    for (size_t i = 0; i < per_rank_rows; ++i) {
      const float checkpoint_scale = projs[j].scale_start + 0.25f * static_cast<float>(i);
      EXPECT_FLOAT_EQ(got_scale[j * per_rank_rows + i], checkpoint_scale * kCheckpointScaleFactor)
          << "proj=" << projs[j].suffix << " i=" << i;
    }
  }

  weights_ = unfused_weights;
  const std::string missing_scale = "model.layers.0.self_attn.v_proj.weight_scale";
  weights_.erase(missing_scale);
  const Status status = method->process_attn_qkv_proj(weights_, prefix, /*dev_rank=*/0);
  EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_NE(status.ToString().find(missing_scale), std::string::npos);
  ASSERT_EQ(weights_.count(fused_weight), 1u);
  EXPECT_EQ(weights_.count(fused_scale), 0u);
  EXPECT_EQ(weights_.at(fused_weight).weight_scales, nullptr);
  StreamSynchronize(context_->device->GetMemoryManageStream());
}

TEST_F(W8A8KlxMethodTest, ProcessGateUpMergesWeightsAndScales) {
  auto method = MakeMethod(1);
  const size_t out_dim = 4, in_dim = 6;
  const std::string prefix = "model.layers.3.mlp.gate_proj.";
  EXPECT_TRUE(method->load_mlp_gate_up_proj(weights_, prefix + "weight", MakeHostInt8({out_dim, in_dim}, 1), 0).OK());
  EXPECT_TRUE(
      method->load_mlp_gate_up_proj(weights_, prefix + "weight_scale", MakeHostScale({out_dim}, 1.0f, 0.25f), 0).OK());
  EXPECT_TRUE(
      method
          ->load_mlp_gate_up_proj(weights_, "model.layers.3.mlp.up_proj.weight", MakeHostInt8({out_dim, in_dim}, 61), 0)
          .OK());
  EXPECT_TRUE(method
                  ->load_mlp_gate_up_proj(weights_, "model.layers.3.mlp.up_proj.weight_scale",
                                          MakeHostScale({out_dim}, 2.0f, 0.25f), 0)
                  .OK());

  EXPECT_TRUE(method->process_mlp_gate_up_proj(weights_, prefix, /*dev_rank=*/0).OK());

  const std::string fused_weight = "model.layers.3.mlp.gate_up_proj.weight";
  const std::string fused_scale = fused_weight + "_scale";
  ASSERT_EQ(weights_.count(fused_weight), 1u);
  ASSERT_EQ(weights_.count(fused_scale), 1u);
  ASSERT_EQ(weights_.at(fused_weight).shape, std::vector<size_t>({2 * out_dim, in_dim}));
  EXPECT_EQ(weights_.at(fused_weight).weight_scales, &weights_.at(fused_scale));

  const std::vector<int8_t> got_weight = CopyToHost<int8_t>(context_, weights_.at(fused_weight));
  for (size_t i = 0; i < out_dim * in_dim; ++i) {
    EXPECT_EQ(got_weight[i], static_cast<int8_t>(1 + static_cast<int>(i))) << "gate half, i=" << i;
    EXPECT_EQ(got_weight[out_dim * in_dim + i], static_cast<int8_t>(61 + static_cast<int>(i))) << "up half, i=" << i;
  }

  const std::vector<float> got_scale = CopyToHost<float>(context_, weights_.at(fused_scale));
  ASSERT_EQ(got_scale.size(), 2 * out_dim);
  for (size_t i = 0; i < out_dim; ++i) {
    EXPECT_FLOAT_EQ(got_scale[i], (1.0f + 0.25f * static_cast<float>(i)) * kCheckpointScaleFactor);
    EXPECT_FLOAT_EQ(got_scale[out_dim + i], (2.0f + 0.25f * static_cast<float>(i)) * kCheckpointScaleFactor);
  }
}

// The Kunlun int8 GEMM computes y[m, n] from x[m, k] and w[n, k]. gate/up must therefore shard
// n (RowPara) and down must shard k (ColPara) so its output stays full-width [m, hidden].
TEST_F(W8A8KlxMethodTest, MlpProjParallelModesMatchKernelLayout) {
  const size_t hidden = 6, inter = 8;
  auto method = MakeMethod(2);

  for (int dev_rank = 0; dev_rank < 2; ++dev_rank) {
    weights_.clear();
    const std::string gate_up_prefix = "model.layers.3.mlp.gate_proj.";
    EXPECT_TRUE(
        method
            ->load_mlp_gate_up_proj(weights_, gate_up_prefix + "weight", MakeHostInt8({2 * inter, hidden}, 1), dev_rank)
            .OK());
    EXPECT_TRUE(method
                    ->load_mlp_gate_up_proj(weights_, gate_up_prefix + "weight_scale",
                                            MakeHostScale({2 * inter}, 1.0f, 0.25f), dev_rank)
                    .OK());
    const std::string down_prefix = "model.layers.3.mlp.down_proj.";
    EXPECT_TRUE(
        method->load_mlp_down_proj(weights_, down_prefix + "weight", MakeHostInt8({hidden, inter}, 1), dev_rank).OK());
    EXPECT_TRUE(
        method
            ->load_mlp_down_proj(weights_, down_prefix + "weight_scale", MakeHostScale({hidden}, 1.0f, 0.25f), dev_rank)
            .OK());

    // gate/up: output channels split across ranks, one scale per remaining channel.
    ASSERT_EQ(weights_.at(gate_up_prefix + "weight").shape, std::vector<size_t>({inter, hidden}));
    ASSERT_EQ(weights_.at(gate_up_prefix + "weight_scale").shape, std::vector<size_t>({inter}));
    // down: input columns split, the full hidden-width output and its scale are replicated.
    ASSERT_EQ(weights_.at(down_prefix + "weight").shape, std::vector<size_t>({hidden, inter / 2}));
    ASSERT_EQ(weights_.at(down_prefix + "weight_scale").shape, std::vector<size_t>({hidden}));
  }
}

TEST_F(W8A8KlxMethodTest, ExplicitProjectionParallelModesMatchKernelLayout) {
  auto method = MakeMethod(4);
  const size_t hidden = 6, inter = 8;
  const std::string prefix = "model.layers.4.mlp.experts.0.";
  for (size_t para_size : {1u, 2u}) {
    weights_.clear();
    ASSERT_TRUE(method->LoadW8Weight(weights_, prefix + "gate_proj.weight", MakeHostInt8({inter, hidden}, 1), 0,
                                    TensorParallelMode::RowPara, para_size, 0).OK());
    ASSERT_TRUE(method->LoadW8Weight(weights_, prefix + "gate_proj.weight_scale", MakeHostScale({inter}, 1.0f, 0.25f),
                                    0, TensorParallelMode::RowPara, para_size, 0).OK());
    ASSERT_TRUE(method->LoadW8Weight(weights_, prefix + "down_proj.weight", MakeHostInt8({hidden, inter}, 1), 0,
                                    TensorParallelMode::ColPara, para_size, 0).OK());
    ASSERT_TRUE(method->LoadW8Weight(weights_, prefix + "down_proj.weight_scale", MakeHostScale({hidden}, 1.0f, 0.25f),
                                    0, TensorParallelMode::ColPara, para_size, 0).OK());
    EXPECT_EQ(weights_.at(prefix + "gate_proj.weight").shape, (std::vector<size_t>{inter / para_size, hidden}));
    EXPECT_EQ(weights_.at(prefix + "gate_proj.weight_scale").shape, (std::vector<size_t>{inter / para_size}));
    EXPECT_EQ(weights_.at(prefix + "down_proj.weight").shape, (std::vector<size_t>{hidden, inter / para_size}));
    EXPECT_EQ(weights_.at(prefix + "down_proj.weight_scale").shape, (std::vector<size_t>{hidden}));
  }
}

TEST_F(W8A8KlxMethodTest, ProcessesAlreadyStackedExpertsWithoutConfigOrScaleConversion) {
  auto method = MakeMethod(1);
  const std::string name = "model.layers.0.mlp.experts.up_gate_proj.weight";
  ASSERT_TRUE(method->LoadW8Weight(weights_, name, MakeHostInt8({8, 6}, 1), 0,
                                  TensorParallelMode::RowPara, 1, 0).OK());
  ASSERT_TRUE(method->LoadW8Weight(weights_, name + "_scale", MakeHostScale({8}, 0.25f, 0.25f), 0,
                                  TensorParallelMode::RowPara, 1, 0).OK());
  weights_.at(name).shape = {2, 4, 6};
  ASSERT_TRUE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  EXPECT_EQ(weights_.at(name).weight_scales, &weights_.at(name + "_scale"));
  ASSERT_TRUE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  const auto scales = CopyToHost<float>(context_, weights_.at(name + "_scale"));
  ASSERT_EQ(scales.size(), 8);
  for (size_t i = 0; i < scales.size(); ++i) {
    EXPECT_FLOAT_EQ(scales[i], (0.25f + i * 0.25f) * kCheckpointScaleFactor);
  }
}

TEST_F(W8A8KlxMethodTest, RejectsInvalidStackedExpertInputs) {
  auto method = MakeMethod(1);
  const std::string name = "model.layers.0.mlp.experts.up_gate_proj.weight";
  EXPECT_FALSE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  weights_[name] = MakeHostInt8({2, 4, 6}, 1);
  EXPECT_FALSE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  weights_[name + "_scale"] = MakeHostScale({7}, 1.0f, 0.0f);
  EXPECT_FALSE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  weights_[name + "_scale"] = MakeHostInt8({8}, 1);
  EXPECT_FALSE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  weights_[name + "_scale"] = MakeHostScale({8}, 1.0f, 0.0f);
  EXPECT_TRUE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
  weights_[name] = MakeHostScale({2, 4, 6}, 1.0f, 0.0f);
  EXPECT_FALSE(method->ProcessW8ExpertStackedWeight(weights_, name, 0).OK());
}

TEST_F(W8A8KlxMethodTest, BindWeightScaleRejectsMismatchedInputs) {
  auto method = MakeMethod(1);
  const std::string prefix = "model.layers.0.self_attn.o_proj.";

  // Missing scale.
  weights_[prefix + "weight"] = MakeHostInt8({4, 6}, 1);
  Status status = method->process_attn_o_proj(weights_, prefix, /*dev_rank=*/0);
  EXPECT_FALSE(status.OK());

  // Missing weight.
  weights_.clear();
  weights_[prefix + "weight_scale"] = MakeHostScale({4}, 1.0f, 0.25f);
  status = method->process_attn_o_proj(weights_, prefix, /*dev_rank=*/0);
  EXPECT_FALSE(status.OK());

  // Scale length that does not match the number of output channels.
  weights_.clear();
  weights_[prefix + "weight"] = MakeHostInt8({4, 6}, 1);
  weights_[prefix + "weight_scale"] = MakeHostScale({3}, 1.0f, 0.25f);
  status = method->process_attn_o_proj(weights_, prefix, /*dev_rank=*/0);
  EXPECT_FALSE(status.OK());

  // Sanity: the matched pair binds.
  weights_.clear();
  weights_[prefix + "weight"] = MakeHostInt8({4, 6}, 1);
  weights_[prefix + "weight_scale"] = MakeHostScale({4}, 1.0f, 0.25f);
  EXPECT_TRUE(method->process_attn_o_proj(weights_, prefix, /*dev_rank=*/0).OK());
  EXPECT_EQ(weights_.at(prefix + "weight").weight_scales, &weights_.at(prefix + "weight_scale"));
}

TEST_F(W8A8KlxMethodTest, RejectsInvalidQuantizedDtypes) {
  auto method = MakeMethod(1);
  const std::string prefix = "model.layers.0.self_attn.q_proj.";
  auto status = method->load_attn_q_k_v_proj(weights_, prefix + "weight_scale", MakeHostInt8({2}, 1), 0);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.ToString().find("must be float32"), std::string::npos);
  status = method->load_attn_q_k_v_proj(weights_, prefix + "weight", MakeHostScale({2, 2}, 1.f, 1.f), 0);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.ToString().find("must be int8"), std::string::npos);
  EXPECT_TRUE(weights_.empty());
}

TEST_F(W8A8KlxMethodTest, ColumnVectorScalesSplitMergeAndBind) {
  auto method = MakeMethod(2);
  const std::string attention = "model.layers.0.self_attn.";
  struct Projection {
    const char* name;
    size_t channels;
    float start;
  };
  const std::vector<Projection> projections = {{"q_proj", 4, 0.25f}, {"k_proj", 2, 1.0f}, {"v_proj", 2, 2.0f}};
  for (int rank = 0; rank < 2; ++rank) {
    weights_.clear();
    std::vector<float> expected;
    for (const auto& projection : projections) {
      const std::string name = attention + projection.name + ".weight";
      ASSERT_TRUE(method->load_attn_q_k_v_proj(weights_, name, MakeHostInt8({projection.channels, 6}, 1), rank).OK());
      const Tensor scale = MakeHostScale({projection.channels, 1}, projection.start, 0.25f);
      ASSERT_TRUE(method->load_attn_q_k_v_proj(weights_, name + "_scale", scale, rank).OK());
      EXPECT_EQ(scale.shape, (std::vector<size_t>{projection.channels, 1}));
      const auto unchanged = CopyToHost<float>(context_, scale);
      EXPECT_FLOAT_EQ(unchanged[0], projection.start);
      for (size_t i = 0; i < projection.channels / 2; ++i) {
        expected.push_back((projection.start + (rank * projection.channels / 2 + i) * 0.25f) * kCheckpointScaleFactor);
      }
    }
    ASSERT_TRUE(method->process_attn_qkv_proj(weights_, attention + "q_proj.", rank).OK());
    const std::string merged = attention + "query_key_value.weight";
    ASSERT_EQ(weights_.at(merged + "_scale").shape, (std::vector<size_t>{4}));
    EXPECT_EQ(weights_.at(merged).weight_scales, &weights_.at(merged + "_scale"));
    const auto values = CopyToHost<float>(context_, weights_.at(merged + "_scale"));
    ASSERT_EQ(values.size(), expected.size());
    for (size_t i = 0; i < values.size(); ++i) EXPECT_FLOAT_EQ(values[i], expected[i]) << i;

    const std::string output = attention + "o_proj.";
    ASSERT_TRUE(method->load_attn_o_proj(weights_, output + "weight", MakeHostInt8({4, 6}, 1), rank).OK());
    ASSERT_TRUE(
        method->load_attn_o_proj(weights_, output + "weight_scale", MakeHostScale({4, 1}, 0.5f, 0.25f), rank).OK());
    ASSERT_TRUE(method->process_attn_o_proj(weights_, output, rank).OK());
    EXPECT_EQ(weights_.at(output + "weight_scale").shape, (std::vector<size_t>{4}));
    EXPECT_EQ(weights_.at(output + "weight").weight_scales, &weights_.at(output + "weight_scale"));
    const auto replicated = CopyToHost<float>(context_, weights_.at(output + "weight_scale"));
    for (size_t i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(replicated[i], (0.5f + i * 0.25f) * kCheckpointScaleFactor);
  }
}

class HyV3W8A8LoaderTest : public W8A8KlxMethodTest {
 protected:
  void SetUp() override {
    W8A8KlxMethodTest::SetUp();
    env_->GetRuntimeConfig(saved_runtime_);
    SetParallelism(/*tp=*/1, /*ep=*/1, /*moe_tp=*/1);
  }

  void TearDown() override {
    env_->SetRuntimeConfig(saved_runtime_);
    W8A8KlxMethodTest::TearDown();
  }

  void SetParallelism(size_t tp, size_t ep, size_t moe_tp) {
    RuntimeConfig runtime = saved_runtime_;
    runtime.parallel_basic_config.tensor_parallel_size = tp;
    runtime.parallel_basic_config.expert_parallel_size = ep;
    runtime.parallel_basic_config.expert_world_size = 1;
    runtime.parallel_basic_config.moe_tensor_para_size = moe_tp;
    env_->SetRuntimeConfig(runtime);
  }

  std::shared_ptr<HyV3Config> MakeConfig() {
    auto config = std::make_shared<HyV3Config>();
    config->quant = &config->quant_config;
    config->moe = &config->moe_config;
    config->quant_config.method = QUANT_W8A8_KLX;
    config->hidden_units = 4096;
    config->head_num = 64;
    config->num_key_value_heads = 8;
    config->size_per_head = 128;
    config->inter_size = 13312;
    config->moe_config.num_experts = 192;
    config->moe_config.moe_inter_size = 1536;
    config->moe_config.shared_expert_inter_size = 1536;
    return config;
  }

  std::shared_ptr<HyV3Config> MakeSingleLayerConfig(size_t experts = 4) {
    PipelineConfig pipeline;
    pipeline.world_size = 1;
    pipeline.node_rank = 0;
    pipeline.lower_layer_idx = 0;
    pipeline.upper_layer_idx = 0;
    pipeline.lower_nextn_layer_idx = -1;
    pipeline.upper_nextn_layer_idx = -1;
    env_->SetPipelineConfig(pipeline);
    auto config = MakeConfig();
    config->num_layer = 1;
    config->hidden_units = 6;
    config->head_num = 2;
    config->num_key_value_heads = 1;
    config->size_per_head = 4;
    config->inter_size = 4;
    config->weight_data_type = TYPE_BF16;
    config->moe_config.num_experts = experts;
    config->moe_config.moe_inter_size = 2;
    config->moe_config.shared_expert_inter_size = 2;
    config->moe_config.first_k_dense_replace = 0;
    config->moe_config.use_vllm_moe = true;
    return config;
  }

  std::unordered_map<std::string, Tensor> MakeDecoderWeights(const HyV3Config& config, bool column_scales = false) {
    std::unordered_map<std::string, Tensor> host_weights;
    const size_t hidden = config.hidden_units;
    const auto add_projection = [&](const std::string& name, size_t rows, size_t cols, int base, float scale) {
      host_weights[name + ".weight"] = MakeHostInt8({rows, cols}, base);
      host_weights[name + ".weight_scale"] =
          MakeHostScale(column_scales ? std::vector<size_t>{rows, 1} : std::vector<size_t>{rows}, scale, 0.25f);
    };
    add_projection("model.layers.0.self_attn.q_proj", config.head_num * config.size_per_head, hidden, 1, 0.25f);
    add_projection("model.layers.0.self_attn.k_proj", config.num_key_value_heads * config.size_per_head,
                   hidden, 1, 0.5f);
    add_projection("model.layers.0.self_attn.v_proj", config.num_key_value_heads * config.size_per_head,
                   hidden, 1, 0.75f);
    add_projection("model.layers.0.self_attn.o_proj", hidden, config.head_num * config.size_per_head, 1, 1.0f);
    const std::string shared = "model.layers.0.mlp.shared_expert.";
    add_projection(shared + "gate_proj", config.moe_config.shared_expert_inter_size, hidden, 1, 0.25f);
    add_projection(shared + "up_proj", config.moe_config.shared_expert_inter_size, hidden, 1, 0.5f);
    add_projection(shared + "down_proj", hidden, config.moe_config.shared_expert_inter_size, 1, 0.75f);
    for (size_t expert = 0; expert < config.moe_config.num_experts; ++expert) {
      const std::string prefix = "model.layers.0.mlp.experts." + std::to_string(expert) + ".";
      const int base = static_cast<int>(expert) * 20;
      add_projection(prefix + "gate_proj", config.moe_config.moe_inter_size, hidden, base + 1, 1.0f);
      add_projection(prefix + "up_proj", config.moe_config.moe_inter_size, hidden, base + 101, 2.0f);
      add_projection(prefix + "down_proj", hidden, config.moe_config.moe_inter_size, base + 201, 4.0f);
    }
    for (const auto& name : {"model.layers.0.mlp.gate.weight", "lm_head.weight"}) {
      Tensor weight(MemoryLocation::LOCATION_HOST, TYPE_BF16, {1, hidden});
      std::memset(weight.GetPtr<void>(), 0, weight.GetTotalBytes());
      host_weights[name] = weight;
    }
    return host_weights;
  }

  RuntimeConfig saved_runtime_;
};

TEST_F(HyV3W8A8LoaderTest, WeightMethodCreatesKlxMethodsThroughExistingConstructors) {
  WeightMethod common(loader_, 1);
  EXPECT_NE(common.GetCommonMethod(), nullptr);
  EXPECT_NE(common.GetW4A8KlxMethod(), nullptr);
  EXPECT_NE(common.GetW8A8KlxMethod(), nullptr);

  auto config = MakeConfig();
  WeightMethod quantized(loader_, 1, config->quant_config);
  EXPECT_NE(quantized.GetFp8E4m3Method(), nullptr);
  EXPECT_NE(quantized.GetW4A8KlxMethod(), nullptr);
  EXPECT_NE(quantized.GetW8A8KlxMethod(), nullptr);

  std::weak_ptr<W8A8KlxMethod> weak_method;
  {
    WeightMethod methods(loader_, 1, config->quant_config);
    ASSERT_NE(methods.GetW8A8KlxMethod(), nullptr);
    weak_method = methods.GetW8A8KlxMethod();
    EXPECT_EQ(methods.GetW8A8KlxMethod().get(), weak_method.lock().get());
    EXPECT_NE(methods.GetCommonMethod(), nullptr);
  }
  EXPECT_TRUE(weak_method.expired());
}

TEST_F(HyV3W8A8LoaderTest, RepeatedPreProcessKeepsLoadAndProcessHandlersUsable) {
  PipelineConfig pipeline;
  pipeline.world_size = 1;
  pipeline.node_rank = 0;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 0;
  pipeline.lower_nextn_layer_idx = -1;
  pipeline.upper_nextn_layer_idx = -1;
  env_->SetPipelineConfig(pipeline);

  for (bool use_vllm_moe : {false, true}) {
    auto config = MakeConfig();
    config->num_layer = 1;
    config->hidden_units = 6;
    config->head_num = 2;
    config->num_key_value_heads = 1;
    config->size_per_head = 4;
    config->inter_size = 4;
    config->weight_data_type = TYPE_BF16;
    config->moe_config.num_experts = 1;
    config->moe_config.moe_inter_size = 2;
    config->moe_config.shared_expert_inter_size = 2;
    config->moe_config.first_k_dense_replace = 0;
    config->moe_config.use_vllm_moe = use_vllm_moe;
    HyV3WeightLoader loader(config, env_, context_);

    std::unordered_map<std::string, Tensor> host_weights;
    const auto add_projection = [&](const std::string& name, size_t rows, size_t cols, float scale) {
      host_weights[name + ".weight"] = MakeHostInt8({rows, cols}, 1);
      host_weights[name + ".weight_scale"] = MakeHostScale({rows}, scale, 0.0f);
    };
    add_projection("model.layers.0.self_attn.q_proj", 8, 6, 0.25f);
    add_projection("model.layers.0.self_attn.k_proj", 4, 6, 0.5f);
    add_projection("model.layers.0.self_attn.v_proj", 4, 6, 0.75f);
    add_projection("model.layers.0.self_attn.o_proj", 6, 8, 1.0f);
    add_projection("model.layers.0.mlp.shared_expert.gate_proj", 2, 6, 0.25f);
    add_projection("model.layers.0.mlp.shared_expert.up_proj", 2, 6, 0.5f);
    add_projection("model.layers.0.mlp.shared_expert.down_proj", 6, 2, 0.75f);
    add_projection("model.layers.0.mlp.experts.0.gate_proj", 2, 6, 0.25f);
    add_projection("model.layers.0.mlp.experts.0.up_proj", 2, 6, 0.5f);
    add_projection("model.layers.0.mlp.experts.0.down_proj", 6, 2, 0.75f);
    for (const auto& name : {"model.layers.0.mlp.gate.weight", "lm_head.weight"}) {
      Tensor weight(MemoryLocation::LOCATION_HOST, TYPE_BF16, {1, 6});
      std::memset(weight.GetPtr<void>(), 0, weight.GetTotalBytes());
      host_weights[name] = weight;
    }

    for (int iteration = 0; iteration < 2; ++iteration) {
      weights_.clear();
      ASSERT_TRUE(loader.PreProcessModelWeights(host_weights).OK());
      std::unordered_map<std::string, Tensor> left_host;
      ASSERT_TRUE(loader.ProcessModelWeights(host_weights, 0, weights_, left_host).OK());
      ASSERT_TRUE(loader.PostProcessModelWeights(weights_, 0).OK());

      const std::vector<std::pair<std::string, std::vector<size_t>>> expected_shapes{
          {"self_attn.query_key_value", {16, 6}},
          {"self_attn.o_proj", {6, 8}},
          {"mlp.shared_expert.gate_up_proj", {4, 6}},
          {"mlp.shared_expert.down_proj", {6, 2}},
          {"mlp.experts.up_gate_proj", {1, 4, 6}},
          {"mlp.experts.down_proj", {1, 6, 2}}};
      for (const auto& [projection, shape] : expected_shapes) {
        const std::string name = "model.layers.0." + projection + ".weight";
        ASSERT_EQ(weights_.count(name), 1);
        ASSERT_EQ(weights_.count(name + "_scale"), 1);
        EXPECT_EQ(weights_.at(name).dtype, TYPE_INT8);
        EXPECT_EQ(weights_.at(name).shape, shape);
        EXPECT_EQ(weights_.at(name).weight_scales, &weights_.at(name + "_scale"));
      }
      const auto qkv_scales =
          CopyToHost<float>(context_, weights_.at("model.layers.0.self_attn.query_key_value.weight_scale"));
      ASSERT_EQ(qkv_scales.size(), 16);
      for (size_t i = 0; i < qkv_scales.size(); ++i) {
        EXPECT_FLOAT_EQ(qkv_scales[i], (i < 8 ? 0.25f : (i < 12 ? 0.5f : 0.75f)) * kCheckpointScaleFactor);
      }
      const auto expert_scales =
          CopyToHost<float>(context_, weights_.at("model.layers.0.mlp.experts.up_gate_proj.weight_scale"));
      ASSERT_EQ(expert_scales.size(), 4);
      for (size_t i = 0; i < expert_scales.size(); ++i) {
        const float scale = ((i < 2) == use_vllm_moe) ? 0.25f : 0.5f;
        EXPECT_FLOAT_EQ(expert_scales[i], scale * kCheckpointScaleFactor);
      }
    }
  }
}

TEST_F(HyV3W8A8LoaderTest, ExpertParallelFiltersWeightsAndScalesAcrossNodes) {
  SetParallelism(2, 2, 1);
  RuntimeConfig runtime;
  env_->GetRuntimeConfig(runtime);
  runtime.parallel_basic_config.expert_world_size = 2;
  env_->SetRuntimeConfig(runtime);
  ExpertParallelConfig expert_config;
  expert_config.expert_node_rank = 1;
  env_->SetExpertParallelConfig(expert_config);
  auto config = MakeSingleLayerConfig(8);
  config->hidden_units = 512;
  config->num_key_value_heads = 2;
  HyV3WeightLoader loader(config, env_, context_);
  ASSERT_TRUE(loader.PreProcessModelWeights({}).OK());
  std::unordered_map<std::string, Tensor> host_weights, left_host;
  for (size_t expert = 0; expert < 8; ++expert) {
    const std::string prefix = "model.layers.0.mlp.experts." + std::to_string(expert) + ".";
    for (const std::string projection : {"gate_proj", "up_proj", "down_proj"}) {
      const auto shape = projection == "down_proj" ? std::vector<size_t>{512, 2} : std::vector<size_t>{2, 512};
      host_weights[prefix + projection + ".weight"] = MakeHostInt8(shape, 1);
      host_weights[prefix + projection + ".weight_scale"] = MakeHostScale({shape[0]}, 0.25f, 0.0f);
    }
  }
  for (int rank = 0; rank < 2; ++rank) {
    weights_.clear();
    ASSERT_TRUE(loader.ProcessModelWeights(host_weights, rank, weights_, left_host).OK());
    const size_t start = 4 + static_cast<size_t>(rank) * 2;
    for (const auto& [name, tensor] : host_weights) {
      const bool local = name.find(".experts." + std::to_string(start) + ".") != std::string::npos ||
                         name.find(".experts." + std::to_string(start + 1) + ".") != std::string::npos;
      EXPECT_EQ(weights_.count(name), local ? 1u : 0u);
      if (local) EXPECT_EQ(weights_.at(name).shape, tensor.shape);
    }
  }
}

TEST_F(HyV3W8A8LoaderTest, StacksNonzeroLocalExpertRangeWithMatchedWeightAndScaleOrder) {
  RuntimeConfig runtime;
  env_->GetRuntimeConfig(runtime);
  runtime.parallel_basic_config.expert_world_size = 2;
  env_->SetRuntimeConfig(runtime);
  ExpertParallelConfig expert_config;
  expert_config.expert_node_rank = 1;
  env_->SetExpertParallelConfig(expert_config);
  auto config = MakeSingleLayerConfig(4);
  for (bool gate_first : {false, true}) {
    config->moe_config.use_vllm_moe = gate_first;
    for (bool column_scales : {false, true}) {
      weights_.clear();
      HyV3WeightLoader loader(config, env_, context_);
      const auto host_weights = MakeDecoderWeights(*config, column_scales);
      ASSERT_TRUE(loader.PreProcessModelWeights(host_weights).OK());
      std::unordered_map<std::string, Tensor> left_host;
      ASSERT_TRUE(loader.ProcessModelWeights(host_weights, 0, weights_, left_host).OK());
      ASSERT_TRUE(loader.PostProcessModelWeights(weights_, 0).OK());
      const std::string prefix = "model.layers.0.mlp.experts.";
      const std::string up_gate = prefix + "up_gate_proj.weight";
      const std::string down = prefix + "down_proj.weight";
      EXPECT_EQ(weights_.at(up_gate).shape, (std::vector<size_t>{2, 4, 6}));
      EXPECT_EQ(weights_.at(down).shape, (std::vector<size_t>{2, 6, 2}));
      EXPECT_EQ(weights_.at(up_gate).weight_scales, &weights_.at(up_gate + "_scale"));
      EXPECT_EQ(weights_.at(down).weight_scales, &weights_.at(down + "_scale"));
      const auto up_gate_values = CopyToHost<int8_t>(context_, weights_.at(up_gate));
      const auto down_values = CopyToHost<int8_t>(context_, weights_.at(down));
      const auto up_gate_scales = CopyToHost<float>(context_, weights_.at(up_gate + "_scale"));
      const auto down_scales = CopyToHost<float>(context_, weights_.at(down + "_scale"));
      ASSERT_EQ(up_gate_values.size(), 48);
      ASSERT_EQ(down_values.size(), 24);
      ASSERT_EQ(up_gate_scales.size(), 8);
      ASSERT_EQ(down_scales.size(), 12);
      for (size_t local = 0; local < 2; ++local) {
        const int base = static_cast<int>(local + 2) * 20;
        for (size_t i = 0; i < 12; ++i) {
          EXPECT_EQ(up_gate_values[local * 24 + i], static_cast<int8_t>(base + (gate_first ? 1 : 101) + i));
          EXPECT_EQ(up_gate_values[local * 24 + 12 + i], static_cast<int8_t>(base + (gate_first ? 101 : 1) + i));
          EXPECT_EQ(down_values[local * 12 + i], static_cast<int8_t>(base + 201 + i));
        }
        for (size_t i = 0; i < 2; ++i) {
          EXPECT_FLOAT_EQ(up_gate_scales[local * 4 + i], ((gate_first ? 1.0f : 2.0f) + i * 0.25f) * 127.0f);
          EXPECT_FLOAT_EQ(up_gate_scales[local * 4 + 2 + i], ((gate_first ? 2.0f : 1.0f) + i * 0.25f) * 127.0f);
        }
        for (size_t i = 0; i < 6; ++i) {
          EXPECT_FLOAT_EQ(down_scales[local * 6 + i], (4.0f + i * 0.25f) * 127.0f);
        }
      }
      for (size_t expert = 0; expert < 4; ++expert) {
        for (const std::string projection : {"gate_proj", "up_proj", "down_proj"}) {
          const std::string name = prefix + std::to_string(expert) + "." + projection + ".weight";
          EXPECT_EQ(weights_.count(name), 0u);
          EXPECT_EQ(weights_.count(name + "_scale"), 0u);
        }
      }
    }
  }
}

TEST_F(HyV3W8A8LoaderTest, SkipsMissingAndInvalidLocalExpertInputsBeforeStacking) {
  auto config = MakeSingleLayerConfig(2);
  const std::string name = "model.layers.0.mlp.experts.1.gate_proj.weight";
  for (int invalid = 0; invalid < 3; ++invalid) {
    weights_.clear();
    auto host_weights = MakeDecoderWeights(*config);
    if (invalid == 0) host_weights.erase(name);
    if (invalid == 1) host_weights.erase(name + "_scale");
    if (invalid == 2) host_weights[name] = MakeHostInt8({2, 8}, 1);
    HyV3WeightLoader loader(config, env_, context_);
    ASSERT_TRUE(loader.PreProcessModelWeights(host_weights).OK());
    std::unordered_map<std::string, Tensor> left_host;
    ASSERT_TRUE(loader.ProcessModelWeights(host_weights, 0, weights_, left_host).OK());
    const auto status = loader.PostProcessModelWeights(weights_, 0);
    EXPECT_TRUE(status.OK());
    EXPECT_EQ(weights_.count("model.layers.0.mlp.experts.up_gate_proj.weight"), 0u);
    EXPECT_EQ(weights_.count("model.layers.0.mlp.experts.0.gate_proj.weight"), 1u);
  }
}

TEST_F(HyV3W8A8LoaderTest, SkipsInvalidExpertNamesRanksAndNodeRank) {
  auto config = MakeSingleLayerConfig(2);
  HyV3WeightLoader loader(config, env_, context_);
  ASSERT_TRUE(loader.PreProcessModelWeights({}).OK());
  std::unordered_map<std::string, Tensor> left_host;
  const std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale";
  const Tensor scale = MakeHostScale({2}, 0.25f, 0.0f);
  for (int rank : {-1, 1}) {
    EXPECT_TRUE(loader.ProcessModelWeights({{name, scale}}, rank, weights_, left_host).OK());
  }
  for (const std::string expert : {"-1", "invalid", "2"}) {
    const std::string invalid = "model.layers.0.mlp.experts." + expert + ".gate_proj.weight_scale";
    EXPECT_TRUE(loader.ProcessModelWeights({{invalid, scale}}, 0, weights_, left_host).OK());
  }
  ExpertParallelConfig expert_config;
  expert_config.expert_node_rank = 1;
  env_->SetExpertParallelConfig(expert_config);
  EXPECT_TRUE(loader.ProcessModelWeights({{name, scale}}, 0, weights_, left_host).OK());
  EXPECT_TRUE(weights_.empty());
}

TEST_F(HyV3W8A8LoaderTest, AcceptsTensorParallelAndExpertParallelLayouts) {
  struct Case {
    size_t tp;
    size_t ep;
    size_t moe_tp;
  };
  for (const auto& test_case : std::vector<Case>{{1, 1, 1}, {2, 1, 2}, {4, 1, 4}, {4, 4, 1}, {8, 8, 1}}) {
    SetParallelism(test_case.tp, test_case.ep, test_case.moe_tp);
    EXPECT_NO_THROW(HyV3WeightLoader loader(MakeConfig(), env_, context_));
  }
}

TEST_F(HyV3W8A8LoaderTest, LoadsTensorParallelExpertScales) {
  SetParallelism(/*tp=*/2, /*ep=*/1, /*moe_tp=*/2);
  auto config = MakeConfig();
  config->moe_config.moe_inter_size = 4;
  HyV3WeightLoader loader(config, env_, context_);
  ASSERT_TRUE(loader.PreProcessModelWeights({}).OK());
  const std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale";
  const Tensor scale = MakeHostScale({4}, 0.5f, 0.25f);
  std::unordered_map<std::string, Tensor> left_host;
  for (int rank = 0; rank < 2; ++rank) {
    weights_.clear();
    ASSERT_TRUE(loader.ProcessModelWeights({{name, scale}}, rank, weights_, left_host).OK());
    ASSERT_EQ(weights_.at(name).shape, (std::vector<size_t>{2}));
    const auto values = CopyToHost<float>(context_, weights_.at(name));
    for (size_t i = 0; i < values.size(); ++i) {
      EXPECT_FLOAT_EQ(values[i], (0.5f + (rank * 2 + i) * 0.25f) * kCheckpointScaleFactor);
    }
  }
}

TEST_F(HyV3W8A8LoaderTest, UsesResolvedMoeTensorParallelSizeForLoading) {
  SetParallelism(/*tp=*/4, /*ep=*/1, /*moe_tp=*/2);
  auto config = MakeConfig();
  config->moe_config.moe_inter_size = 4;
  HyV3WeightLoader loader(config, env_, context_);
  ASSERT_TRUE(loader.PreProcessModelWeights({}).OK());
  const std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale";
  const Tensor scale = MakeHostScale({4}, 0.5f, 0.25f);
  std::unordered_map<std::string, Tensor> left_host;
  ASSERT_TRUE(loader.ProcessModelWeights({{name, scale}}, 0, weights_, left_host).OK());
  ASSERT_EQ(weights_.at(name).shape, (std::vector<size_t>{2}));
  const auto values = CopyToHost<float>(context_, weights_.at(name));
  ASSERT_EQ(values.size(), 2);
  EXPECT_FLOAT_EQ(values[0], 0.5f * kCheckpointScaleFactor);
  EXPECT_FLOAT_EQ(values[1], 0.75f * kCheckpointScaleFactor);
}

TEST_F(HyV3W8A8LoaderTest, LoadsChannelScalesAndSkipsInvalidDtypes) {
  auto config = MakeConfig();
  config->hidden_units = 6;
  config->head_num = 2;
  config->num_key_value_heads = 1;
  config->size_per_head = 4;
  config->inter_size = 4;
  config->moe_config.moe_inter_size = 2;
  config->moe_config.shared_expert_inter_size = 2;
  config->moe_config.num_experts = 1;
  HyV3WeightLoader loader(config, env_, context_);
  ASSERT_TRUE(loader.PreProcessModelWeights({}).OK());
  std::unordered_map<std::string, Tensor> left_host;
  const std::vector<std::pair<std::string, size_t>> projections = {{"self_attn.q_proj", 8},
                                                                   {"self_attn.k_proj", 4},
                                                                   {"self_attn.v_proj", 4},
                                                                   {"self_attn.o_proj", 6},
                                                                   {"mlp.gate_proj", 4},
                                                                   {"mlp.down_proj", 6},
                                                                   {"mlp.shared_expert.gate_proj", 2},
                                                                   {"mlp.experts.0.gate_proj", 2},
                                                                   {"mlp.experts.0.up_proj", 2},
                                                                   {"mlp.experts.0.down_proj", 6}};
  for (const auto& projection : projections) {
    const std::string name = "model.layers.0." + projection.first + ".weight_scale";
    for (bool column : {false, true}) {
      weights_.clear();
      const auto shape = column ? std::vector<size_t>{projection.second, 1} : std::vector<size_t>{projection.second};
      ASSERT_TRUE(loader.ProcessModelWeights({{name, MakeHostScale(shape, 0.5f, 0.25f)}}, 0, weights_, left_host).OK());
      ASSERT_EQ(weights_.at(name).shape, (std::vector<size_t>{projection.second}));
      EXPECT_EQ(weights_.at(name).dtype, TYPE_FP32);
      const auto values = CopyToHost<float>(context_, weights_.at(name));
      ASSERT_EQ(values.size(), projection.second);
      for (size_t i = 0; i < values.size(); ++i)
        EXPECT_FLOAT_EQ(values[i], (0.5f + i * 0.25f) * kCheckpointScaleFactor);
    }
  }
  const std::string name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale";
  for (DataType dtype : {TYPE_INT8, TYPE_BF16}) {
    weights_.clear();
    const Tensor scale(MemoryLocation::LOCATION_HOST, dtype, {2, 1});
    const auto status = loader.ProcessModelWeights({{name, scale}}, 0, weights_, left_host);
    EXPECT_TRUE(status.OK());
    EXPECT_TRUE(weights_.empty());
  }
}

TEST_F(HyV3W8A8LoaderTest, IncompleteCheckpointThrowsDuringLoad) {
  const auto path = std::filesystem::temp_directory_path() / ("ksana_hy_v3_weights_" + std::to_string(getpid()));
  ASSERT_TRUE(std::filesystem::create_directory(path));
  temp_model_dir_ = path;
  PipelineConfig pipeline;
  pipeline.world_size = 1;
  pipeline.lower_layer_idx = 0;
  pipeline.upper_layer_idx = 0;
  pipeline.lower_nextn_layer_idx = -1;
  pipeline.upper_nextn_layer_idx = -1;
  env_->SetPipelineConfig(pipeline);
  auto config = MakeConfig();
  config->model_arch = ModelArchitecture::ARCH_HY_V3;
  config->model_dir = path.string();
  config->model_format = ModelFormat::PYTORCH_SAFETENSOR;
  config->num_layer = 1;
  config->hidden_units = 6;
  config->head_num = 2;
  config->num_key_value_heads = 1;
  config->size_per_head = 4;
  config->inter_size = 4;
  config->moe_config.moe_inter_size = 2;
  config->moe_config.shared_expert_inter_size = 2;
  config->moe_config.num_experts = 1;
  std::shared_ptr<BaseModelConfig> base_config = config;
  const std::vector<size_t> shape = {8, 6};
  const size_t bytes = shape[0] * shape[1];
  const nlohmann::json header = {
      {"model.layers.0.self_attn.q_proj.weight", {{"dtype", "I8"}, {"shape", shape}, {"data_offsets", {0, bytes}}}}};
  std::string serialized = header.dump();
  serialized.append((8 - serialized.size() % 8) % 8, ' ');
  const uint64_t header_size = serialized.size();
  {
    std::ofstream file(path / "model.safetensors", std::ios::binary);
    file.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    file.write(serialized.data(), serialized.size());
    const std::vector<int8_t> data(bytes, 1);
    file.write(reinterpret_cast<const char*>(data.data()), data.size());
    ASSERT_TRUE(file.good());
  }
  auto weights = std::make_shared<ModelWeight>();
  ModelWeightLoader loader(env_, context_);
  EXPECT_THROW(loader.LoadWeight(base_config, weights), std::out_of_range);
}

}  // namespace ksana_llm
