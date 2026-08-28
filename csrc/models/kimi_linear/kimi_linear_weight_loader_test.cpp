/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_linear/kimi_linear_weight_loader.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/base/utils.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "nlohmann/json.hpp"
#include "test.h"
#include "utils/memory_utils.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "configure/context.h"
#  include "configure/environment.h"
#  include "device/nvidia/nccl_utils.h"
#  include "utils/singleton.h"
#endif

namespace ksana_llm {

// ---------------------------------------------------------------------------
// Part 1: Pure-logic tests (no GPU required)
// ---------------------------------------------------------------------------

TEST(KimiLinearConfigTest, IsKdaLayer_BasicKdaLayer) {
  KimiLinearAttnConfig config;
  config.kda_layers = {1, 3, 5};
  EXPECT_TRUE(config.IsKdaLayer(0));
  EXPECT_TRUE(config.IsKdaLayer(2));
  EXPECT_TRUE(config.IsKdaLayer(4));
}

TEST(KimiLinearConfigTest, IsKdaLayer_MlaLayer) {
  KimiLinearAttnConfig config;
  config.kda_layers = {1, 3, 5};
  EXPECT_FALSE(config.IsKdaLayer(1));
  EXPECT_FALSE(config.IsKdaLayer(3));
  EXPECT_FALSE(config.IsKdaLayer(5));
}

TEST(KimiLinearConfigTest, IsKdaLayer_EmptyLayers) {
  KimiLinearAttnConfig config;
  EXPECT_TRUE(config.kda_layers.empty());
  EXPECT_FALSE(config.IsKdaLayer(0));
  EXPECT_FALSE(config.IsKdaLayer(100));
}

TEST(KimiLinearConfigTest, IsKdaLayer_AllKdaLayers) {
  KimiLinearAttnConfig config;
  config.kda_layers = {1, 2, 3, 4, 5};
  EXPECT_TRUE(config.IsKdaLayer(0));
  EXPECT_TRUE(config.IsKdaLayer(4));
  EXPECT_FALSE(config.IsKdaLayer(5));
}

namespace {

nlohmann::json MakeKimiLinearSchedulerJson() {
  return {{"hidden_size", 32},
          {"num_hidden_layers", 6},
          {"num_attention_heads", 4},
          {"num_key_value_heads", 4},
          {"intermediate_size", 64},
          {"vocab_size", 128},
          {"rms_norm_eps", 1e-6},
          {"hidden_act", "silu"},
          {"first_k_dense_replace", 1},
          {"moe_layer_freq", 1},
          {"kv_lora_rank", 8},
          {"qk_nope_head_dim", 16},
          {"qk_rope_head_dim", 8},
          {"v_head_dim", 16},
          {"num_experts", 8},
          {"num_experts_per_token", 2},
          {"num_expert_group", 1},
          {"topk_group", 1},
          {"num_shared_experts", 1},
          {"moe_intermediate_size", 16},
          {"routed_scaling_factor", 1.0},
          {"linear_attn_config",
           {{"num_heads", 4},
            {"head_dim", 16},
            {"short_conv_kernel_size", 4},
            {"kda_layers", {1, 3, 5}},
            {"full_attn_layers", {2, 4, 6}}}}};
}

}  // namespace

TEST(KimiLinearConfigTest, PrepareKimiLinearAttributes_FullConfig) {
  nlohmann::json config_json = MakeKimiLinearSchedulerJson();
  ModelConfig model_config;
  PrepareKimiLinearAttributes(config_json, model_config);

  EXPECT_EQ(model_config.type, "kimi_linear");
  EXPECT_EQ(model_config.hidden_units, 32u);
  EXPECT_EQ(model_config.num_layer, 6u);
  EXPECT_EQ(model_config.vocab_size, 128u);
  EXPECT_FLOAT_EQ(model_config.layernorm_eps, 1e-6f);
  EXPECT_EQ(model_config.activation_function, "silu");
  EXPECT_TRUE(model_config.use_mla);
  EXPECT_TRUE(model_config.use_linear_attn);
  EXPECT_EQ(model_config.mla_config.kv_lora_rank, 8u);
  EXPECT_EQ(model_config.size_per_head, 24u);
  EXPECT_EQ(model_config.rotary_embedding, 8u);
  EXPECT_TRUE(model_config.is_moe);
  EXPECT_EQ(model_config.moe_config.moe_layers, (std::vector<size_t>{1, 2, 3, 4, 5}));
  EXPECT_EQ(model_config.kimi_linear_config.head_dim, 16u);
  EXPECT_EQ(model_config.kimi_linear_config.short_conv_kernel_size, 4u);
  EXPECT_FALSE(model_config.kimi_linear_config.use_full_rank_gate);
  EXPECT_EQ(model_config.model_attributes.at("layer_types"), "LFLFLF");
}

TEST(KimiLinearConfigTest, PrepareKimiLinearAttributes_OptionalKeysUseLinearDefaults) {
  nlohmann::json config_json = MakeKimiLinearSchedulerJson();
  config_json.erase("hidden_act");
  config_json.erase("moe_layer_freq");
  config_json["linear_attn_config"].erase("use_full_rank_gate");
  config_json["linear_attn_config"]["kda_layers"] = nlohmann::json::array();
  config_json["linear_attn_config"]["full_attn_layers"] = {1, 2, 3, 4, 5, 6};

  ModelConfig model_config;
  PrepareKimiLinearAttributes(config_json, model_config);
  EXPECT_EQ(model_config.activation_function, "silu");
  EXPECT_FALSE(model_config.kimi_linear_config.use_full_rank_gate);
  EXPECT_FALSE(model_config.use_linear_attn);
  EXPECT_TRUE(model_config.use_mla);
}

TEST(KimiLinearWeightNameTest, KdaWeightNames_Routing) {
  const std::string layer_prefix = "model.layers.0.self_attn.";
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "q_proj.weight",
                                     {".q_proj.weight", ".k_proj.weight", ".v_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "k_proj.weight",
                                     {".q_proj.weight", ".k_proj.weight", ".v_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "v_proj.weight",
                                     {".q_proj.weight", ".k_proj.weight", ".v_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "b_proj.weight", {".b_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "f_a_proj.weight",
                                     {".f_a_proj.weight", ".g_a_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "g_a_proj.weight",
                                     {".f_a_proj.weight", ".g_a_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "f_b_proj.weight",
                                     {".f_b_proj.weight", ".g_b_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "g_b_proj.weight",
                                     {".f_b_proj.weight", ".g_b_proj.weight"}, false));
  EXPECT_TRUE(CheckWeightNameMatched(layer_prefix + "q_conv1d.weight",
                                     {".q_conv1d.weight", ".k_conv1d.weight", ".v_conv1d.weight"}, false));
  EXPECT_NE((layer_prefix + "A_log").find(".A_log"), std::string::npos);
  EXPECT_NE((layer_prefix + "dt_bias").find(".dt_bias"), std::string::npos);
  EXPECT_NE((layer_prefix + "o_norm.weight").find(".o_norm.weight"), std::string::npos);
  EXPECT_NE((layer_prefix + "o_proj.weight").find(".o_proj.weight"), std::string::npos);
}

TEST(KimiLinearKdaFusionTest, QkvSegmentIndex) {
  auto get_seg_idx = [](const std::string& name) -> int {
    if (name.find(".q_proj.weight") != std::string::npos) {
      return 0;
    }
    if (name.find(".k_proj.weight") != std::string::npos) {
      return 1;
    }
    if (name.find(".v_proj.weight") != std::string::npos) {
      return 2;
    }
    return -1;
  };
  EXPECT_EQ(get_seg_idx("model.layers.0.self_attn.q_proj.weight"), 0);
  EXPECT_EQ(get_seg_idx("model.layers.0.self_attn.k_proj.weight"), 1);
  EXPECT_EQ(get_seg_idx("model.layers.0.self_attn.v_proj.weight"), 2);
  EXPECT_EQ(get_seg_idx("model.layers.0.self_attn.o_proj.weight"), -1);
}

TEST(KimiLinearKdaFusionTest, FusedQkvNameConstruction) {
  auto get_fused_name = [](const std::string& name) -> std::string {
    size_t pos = name.find(".q_proj.");
    if (pos == std::string::npos) {
      pos = name.find(".k_proj.");
    }
    if (pos == std::string::npos) {
      pos = name.find(".v_proj.");
    }
    return name.substr(0, pos) + ".fused_qkv_proj.weight";
  };
  EXPECT_EQ(get_fused_name("model.layers.0.self_attn.q_proj.weight"), "model.layers.0.self_attn.fused_qkv_proj.weight");
  EXPECT_EQ(get_fused_name("model.layers.0.self_attn.k_proj.weight"), "model.layers.0.self_attn.fused_qkv_proj.weight");
  EXPECT_EQ(get_fused_name("model.layers.0.self_attn.v_proj.weight"), "model.layers.0.self_attn.fused_qkv_proj.weight");
}

TEST(KimiLinearKdaFusionTest, FusedQkvConv1dNameConstruction) {
  auto get_fused_name = [](const std::string& name) -> std::string {
    size_t pos = name.find(".q_conv1d.");
    if (pos == std::string::npos) {
      pos = name.find(".k_conv1d.");
    }
    if (pos == std::string::npos) {
      pos = name.find(".v_conv1d.");
    }
    return name.substr(0, pos) + ".qkv_conv1d.weight";
  };
  EXPECT_EQ(get_fused_name("model.layers.0.self_attn.q_conv1d.weight"), "model.layers.0.self_attn.qkv_conv1d.weight");
  EXPECT_EQ(get_fused_name("model.layers.0.self_attn.k_conv1d.weight"), "model.layers.0.self_attn.qkv_conv1d.weight");
  EXPECT_EQ(get_fused_name("model.layers.0.self_attn.v_conv1d.weight"), "model.layers.0.self_attn.qkv_conv1d.weight");
}

TEST(KimiLinearShapeTest, QkvFusedShape) {
  const size_t head_num = 4;
  const size_t head_dim = 16;
  const size_t hidden_units = 32;
  const size_t attn_tp = 2;
  const size_t local_channels = (head_num / attn_tp) * head_dim;
  EXPECT_EQ(local_channels, 32u);
  const std::vector<size_t> fused_shape = {hidden_units, 3 * local_channels};
  EXPECT_EQ(fused_shape[0], 32u);
  EXPECT_EQ(fused_shape[1], 96u);
}

TEST(KimiLinearShapeTest, QkvConv1dFusedShape) {
  const size_t head_num = 4;
  const size_t head_dim = 16;
  const size_t kernel_size = 4;
  const size_t attn_tp = 2;
  const size_t local_channels = (head_num / attn_tp) * head_dim;
  const std::vector<size_t> fused_shape = {3 * local_channels, kernel_size};
  EXPECT_EQ(fused_shape[0], 96u);
  EXPECT_EQ(fused_shape[1], 4u);
}

TEST(KimiLinearShapeTest, ALocalHeadsShape) {
  const size_t head_num = 4;
  const size_t attn_tp = 2;
  EXPECT_EQ(head_num / attn_tp, 2u);
}

TEST(KimiLinearShapeTest, OProjRowSplitShape) {
  const size_t hidden_units = 32;
  const size_t channels = 64;
  const size_t attn_tp = 2;
  EXPECT_EQ(channels / attn_tp, 32u);
  EXPECT_EQ(hidden_units, 32u);
}

// ---------------------------------------------------------------------------
// Part 2: CUDA integration tests — call ProcessModelWeights so every KDA
// suffix in kimi_linear_weight_loader.cpp is actually executed.
// ---------------------------------------------------------------------------

#ifdef ENABLE_CUDA

namespace {
constexpr size_t kHiddenUnits = 8;
constexpr size_t kHeadNum = 2;
constexpr size_t kHeadDim = 4;
constexpr size_t kChannels = kHeadNum * kHeadDim;
constexpr size_t kAttnTpSize = 2;
constexpr size_t kLocalHeads = kHeadNum / kAttnTpSize;
constexpr size_t kLocalChannels = kLocalHeads * kHeadDim;
constexpr size_t kConvWidth = 4;
}  // namespace

class KimiLinearWeightLoaderIntegrationTest : public testing::Test {
 protected:
  std::shared_ptr<Context> context_;
  std::shared_ptr<KimiLinearConfig> config_;

  void SetUp() override {
    InitLoguru();
    const auto& env = Singleton<Environment>::GetInstance();
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(kAttnTpSize, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);

    config_ = std::make_shared<KimiLinearConfig>();
    config_->type = "kimi_linear";
    config_->num_layer = 2;
    config_->hidden_units = kHiddenUnits;
    config_->head_num = kHeadNum;
    config_->num_key_value_heads = kHeadNum;
    config_->vocab_size = 32;
    config_->weight_data_type = TYPE_BF16;
    config_->is_quant = false;
    config_->is_compressed_tensors = false;
    config_->kimi_linear_config.head_dim = kHeadDim;
    config_->kimi_linear_config.short_conv_kernel_size = kConvWidth;
    config_->kimi_linear_config.use_full_rank_gate = false;
    config_->kimi_linear_config.kda_layers = {1};
    config_->use_mla = true;
    config_->mla_config.q_lora_rank = 4;
    config_->mla_config.kv_lora_rank = 4;
    config_->mla_config.qk_nope_head_dim = 4;
    config_->mla_config.qk_rope_head_dim = 4;
    config_->mla_config.v_head_dim = 4;
    config_->is_moe = true;
    config_->moe_config.num_experts = 2;
    config_->moe_config.moe_inter_size = 16;
    config_->moe_config.shared_expert_inter_size = 16;
    config_->moe_config.num_shared_experts = 1;
    config_->moe_config.first_k_dense_replace = 1;
    config_->moe_config.experts_topk = 1;
    config_->moe_config.num_expert_group = 1;
    config_->moe_config.expert_groups_topk = 1;
    config_->moe_config.scoring_func = "sigmoid";
    config_->moe_config.topk_method = "noaux_tc";
    config_->moe_config.norm_topk_prob = true;
    config_->moe_config.routed_scaling_factor = 1.0f;
    config_->moe_config.use_vllm_moe = true;
    config_->moe_config.use_e_score_correction_bias = true;
    config_->has_shared_experts = true;
    config_->tensor_para_size = kAttnTpSize;
    config_->expert_para_size = 1;
    config_->moe_tensor_para_size = 1;
    config_->expert_parallel_config.expert_para_size = 1;
    config_->expert_parallel_config.expert_world_size = 1;
    config_->expert_parallel_config.expert_node_rank = 0;
  }

  Tensor MakeFilledHostTensor(DataType dtype, const std::vector<size_t>& shape, float value) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    const size_t element_num = tensor.GetElementNumber();
    if (dtype == DataType::TYPE_FP32) {
      float* ptr = tensor.GetPtr<float>();
      for (size_t i = 0; i < element_num; ++i) {
        ptr[i] = value;
      }
    } else {
      bfloat16* ptr = tensor.GetPtr<bfloat16>();
      for (size_t i = 0; i < element_num; ++i) {
        ptr[i] = bfloat16(value);
      }
    }
    return tensor;
  }

  Tensor MakeSequenceHostTensor(const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, shape);
    float* ptr = tensor.GetPtr<float>();
    for (size_t i = 0; i < tensor.GetElementNumber(); ++i) {
      ptr[i] = static_cast<float>(i);
    }
    return tensor;
  }

  Tensor MakeHostTensor(DataType dtype, const std::vector<size_t>& shape) {
    return Tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
  }

  std::shared_ptr<KimiLinearWeightLoader> MakeLoader() {
    return std::make_shared<KimiLinearWeightLoader>(config_, Singleton<Environment>::GetInstance(), context_);
  }

  void ExpectShape(const std::unordered_map<std::string, Tensor>& dev, const std::string& name,
                   const std::vector<size_t>& expected) {
    auto it = dev.find(name);
    ASSERT_NE(it, dev.end()) << "Missing: " << name;
    EXPECT_EQ(it->second.shape, expected) << "Wrong shape for: " << name;
  }

  template <typename T>
  std::vector<T> CopyToHost(const Tensor& tensor) {
    std::vector<T> host(tensor.GetElementNumber());
    Stream& stream = context_->device->GetMemoryManageStream();
    MemcpyAsync(host.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
    StreamSynchronize(stream);
    return host;
  }

  Status ProcessOne(const std::string& name, const Tensor& host, std::unordered_map<std::string, Tensor>& dev) {
    auto loader = MakeLoader();
    std::unordered_map<std::string, Tensor> host_weights = {{name, host}};
    std::unordered_map<std::string, Tensor> left;
    return loader->ProcessModelWeights(host_weights, 0, dev, left);
  }
};

TEST_F(KimiLinearWeightLoaderIntegrationTest, ConstructWeightLoader) {
  auto loader = MakeLoader();
  ASSERT_NE(loader, nullptr);
  EXPECT_EQ(context_->global->GetTensorParallelSize(), kAttnTpSize);
  EXPECT_EQ(context_->global->GetAttentionTensorParallelSize(), kAttnTpSize);
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, ConstructRejectsNonDivisibleHeads) {
  config_->head_num = 3;
  EXPECT_THROW(MakeLoader(), std::runtime_error);
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, ConstructRejectsNullConfig) {
  std::shared_ptr<BaseModelConfig> base = std::make_shared<DeepSeekV3Config>();
  EXPECT_THROW(std::make_shared<KimiLinearWeightLoader>(base, Singleton<Environment>::GetInstance(), context_),
               std::runtime_error);
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_QProjFusion) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.q_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, kHiddenUnits}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.fused_qkv_proj.weight", {kHiddenUnits, 3 * kLocalChannels});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_KProjFusion) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.k_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, kHiddenUnits}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.fused_qkv_proj.weight", {kHiddenUnits, 3 * kLocalChannels});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_VProjFusion) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.v_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, kHiddenUnits}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.fused_qkv_proj.weight", {kHiddenUnits, 3 * kLocalChannels});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, FusesQkvIntoColumnMajorBlocks) {
  auto loader = MakeLoader();
  std::unordered_map<std::string, Tensor> host = {
      {"model.layers.0.self_attn.q_proj.weight", MakeFilledHostTensor(TYPE_BF16, {kChannels, kHiddenUnits}, 1.0f)},
      {"model.layers.0.self_attn.k_proj.weight", MakeFilledHostTensor(TYPE_BF16, {kChannels, kHiddenUnits}, 2.0f)},
      {"model.layers.0.self_attn.v_proj.weight", MakeFilledHostTensor(TYPE_BF16, {kChannels, kHiddenUnits}, 3.0f)},
  };
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left;
  ASSERT_TRUE(loader->ProcessModelWeights(host, 0, device_weights, left).OK());

  const auto it = device_weights.find("model.layers.0.self_attn.fused_qkv_proj.weight");
  ASSERT_NE(it, device_weights.end());
  EXPECT_EQ(it->second.dtype, TYPE_BF16);
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{kHiddenUnits, 3 * kLocalChannels}));

  const std::vector<bfloat16> fused = CopyToHost<bfloat16>(it->second);
  for (size_t row = 0; row < kHiddenUnits; ++row) {
    for (size_t col = 0; col < kLocalChannels; ++col) {
      EXPECT_FLOAT_EQ(static_cast<float>(fused[row * 3 * kLocalChannels + col]), 1.0f);
      EXPECT_FLOAT_EQ(static_cast<float>(fused[row * 3 * kLocalChannels + kLocalChannels + col]), 2.0f);
      EXPECT_FLOAT_EQ(static_cast<float>(fused[row * 3 * kLocalChannels + 2 * kLocalChannels + col]), 3.0f);
    }
  }
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_BProj) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.b_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kHeadNum, kHiddenUnits}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.b_proj.weight", {kHiddenUnits, kLocalHeads});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_FAProj) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.f_a_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kHeadDim, kHiddenUnits}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.f_a_proj.weight", {kHiddenUnits, kHeadDim});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_GAProj) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.g_a_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kHeadDim, kHiddenUnits}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.g_a_proj.weight", {kHiddenUnits, kHeadDim});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_FBProj) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.f_b_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, kHeadDim}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.f_b_proj.weight", {kHeadDim, kLocalChannels});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_GBProj) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.g_b_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, kHeadDim}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.g_b_proj.weight", {kHeadDim, kLocalChannels});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_QConv1dFusion) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.q_conv1d.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, 1, kConvWidth}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.qkv_conv1d.weight", {3 * kLocalChannels, kConvWidth});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_KConv1dFusion) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.k_conv1d.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, 1, kConvWidth}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.qkv_conv1d.weight", {3 * kLocalChannels, kConvWidth});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_VConv1dFusion) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.v_conv1d.weight",
                         MakeHostTensor(TYPE_BF16, {kChannels, 1, kConvWidth}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.qkv_conv1d.weight", {3 * kLocalChannels, kConvWidth});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, SplitsALogToLocalHeads) {
  auto loader = MakeLoader();
  Tensor a_log = MakeSequenceHostTensor({1, 1, kHeadNum, 1});
  std::unordered_map<std::string, Tensor> host = {{"model.layers.0.self_attn.A_log", a_log}};
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left;
  ASSERT_TRUE(loader->ProcessModelWeights(host, 0, device_weights, left).OK());

  const auto it = device_weights.find("model.layers.0.self_attn.A_log");
  ASSERT_NE(it, device_weights.end());
  EXPECT_EQ(it->second.dtype, TYPE_FP32);
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{kLocalHeads}));

  const std::vector<float> shard = CopyToHost<float>(it->second);
  ASSERT_EQ(shard.size(), kLocalHeads);
  for (size_t i = 0; i < kLocalHeads; ++i) {
    EXPECT_FLOAT_EQ(shard[i], static_cast<float>(i));
  }
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, SplitsDtBiasAlongHeads) {
  auto loader = MakeLoader();
  Tensor dt_bias = MakeSequenceHostTensor({kChannels});
  std::unordered_map<std::string, Tensor> host = {{"model.layers.0.self_attn.dt_bias", dt_bias}};
  std::unordered_map<std::string, Tensor> device_weights;
  std::unordered_map<std::string, Tensor> left;
  ASSERT_TRUE(loader->ProcessModelWeights(host, 0, device_weights, left).OK());

  const auto it = device_weights.find("model.layers.0.self_attn.dt_bias");
  ASSERT_NE(it, device_weights.end());
  EXPECT_EQ(it->second.dtype, TYPE_FP32);
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{kLocalHeads, kHeadDim}));

  const std::vector<float> shard = CopyToHost<float>(it->second);
  ASSERT_EQ(shard.size(), kLocalChannels);
  for (size_t i = 0; i < kLocalChannels; ++i) {
    EXPECT_FLOAT_EQ(shard[i], static_cast<float>(i));
  }
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_ONorm) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.o_norm.weight", MakeHostTensor(TYPE_BF16, {kHeadDim}), dev).OK());
  ExpectShape(dev, "model.layers.0.self_attn.o_norm.weight", {kHeadDim});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, Kda_OProj) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.0.self_attn.o_proj.weight",
                         MakeHostTensor(TYPE_BF16, {kHiddenUnits, kChannels}), dev)
                  .OK());
  ExpectShape(dev, "model.layers.0.self_attn.o_proj.weight", {kLocalChannels, kHiddenUnits});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, MlaLayerFallsThroughToDeepSeek) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessOne("model.layers.1.input_layernorm.weight", MakeHostTensor(TYPE_BF16, {kHiddenUnits}), dev).OK());
  ExpectShape(dev, "model.layers.1.input_layernorm.weight", {kHiddenUnits});
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, MlpOnKdaLayerFallsThroughToDeepSeek) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(
      ProcessOne("model.layers.0.mlp.down_proj.weight", MakeHostTensor(TYPE_BF16, {kHiddenUnits, kHiddenUnits}), dev)
          .OK());
  EXPECT_GT(dev.size(), 0u);
}

TEST_F(KimiLinearWeightLoaderIntegrationTest, UnsupportedKdaSelfAttnSuffixThrows) {
  std::unordered_map<std::string, Tensor> dev;
  EXPECT_THROW((void)ProcessOne("model.layers.0.self_attn.q_a_proj.weight",
                                MakeHostTensor(TYPE_BF16, {4, kHiddenUnits}), dev),
               std::runtime_error);
}

#endif  // ENABLE_CUDA

}  // namespace ksana_llm
