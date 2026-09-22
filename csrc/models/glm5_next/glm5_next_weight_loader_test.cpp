/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/glm5_next/glm5_next_weight_loader.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/base/utils.h"
#include "models/glm5_next/glm5_next_config.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "test.h"
#include "utils/logger.h"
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
// Part 1: pure-logic tests (no GPU required)
// ---------------------------------------------------------------------------

TEST(Glm5NextCanonicalizeNameTest, StripsLanguageModelPrefix) {
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("model.language_model.layers.0.self_attn.A_log"),
            "model.layers.0.self_attn.A_log");
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("model.language_model.embed_tokens.weight"),
            "model.embed_tokens.weight");
}

TEST(Glm5NextCanonicalizeNameTest, NameWithoutPrefixUnchanged) {
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("model.layers.0.hc_attn_fn"), "model.layers.0.hc_attn_fn");
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("lm_head.weight"), "lm_head.weight");
}

TEST(Glm5NextCanonicalizeNameTest, RenamesSharedExpertsToSingular) {
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("model.layers.0.mlp.shared_experts.gate_proj.weight"),
            "model.layers.0.mlp.shared_expert.gate_proj.weight");
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("model.layers.0.mlp.shared_experts.down_proj.weight"),
            "model.layers.0.mlp.shared_expert.down_proj.weight");
}

TEST(Glm5NextCanonicalizeNameTest, PrefixAndRenameCombined) {
  EXPECT_EQ(Glm5NextWeightLoader::CanonicalizeName("model.language_model.layers.0.mlp.shared_experts.down_proj.weight"),
            "model.layers.0.mlp.shared_expert.down_proj.weight");
}

// Skip list of Glm5NextWeightLoader::FilterWeightNames: GLM is multimodal (the
// vision tower must be dropped) and rotary inv_freq also appears without the
// self_attn part, unlike the DeepSeek loaders.
TEST(Glm5NextFilterSkipListTest, SkipsVisionAndRotaryInvFreq) {
  const std::vector<std::string> skip_list = {"self_attn.rotary_emb.inv_freq", "rotary_emb.inv_freq", "model.visual."};
  auto skipped = [&](const std::string& name) { return CheckWeightNameMatched(name, skip_list, false); };

  EXPECT_TRUE(skipped("model.visual.patch_embed.weight"));
  EXPECT_TRUE(skipped("model.layers.0.self_attn.rotary_emb.inv_freq"));
  EXPECT_TRUE(skipped("model.layers.0.rotary_emb.inv_freq"));
  EXPECT_FALSE(skipped("model.layers.0.self_attn.q_proj.weight"));
  EXPECT_FALSE(skipped("model.embed_tokens.weight"));
}

// ---------------------------------------------------------------------------
// Part 2: CUDA integration tests — call ProcessModelWeights /
// FilterWeightNames on a real Glm5NextWeightLoader so every GLM-specific
// branch in glm5_next_weight_loader.cpp is actually executed.
// ---------------------------------------------------------------------------

#ifdef ENABLE_CUDA

namespace {
constexpr size_t kHiddenUnits = 8;
constexpr size_t kHeadNum = 2;
constexpr size_t kHeadDim = 4;
constexpr size_t kConvWidth = 4;
constexpr size_t kAttnTpSize = 2;
constexpr size_t kLocalHeads = kHeadNum / kAttnTpSize;
}  // namespace

class Glm5NextWeightLoaderIntegrationTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    const auto& env = Singleton<Environment>::GetInstance();
    env->schedule_config_parser_.runtime_config_ = RuntimeConfig{};
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.tensor_parallel_size = kAttnTpSize;
    env->schedule_config_parser_.runtime_config_.parallel_basic_config.attn_tensor_parallel_size = kAttnTpSize;
    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(kAttnTpSize, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);

    config_ = std::make_shared<Glm5NextConfig>();
    config_->type = "glm5_next";
    config_->num_layer = 2;
    config_->hidden_units = kHiddenUnits;
    config_->head_num = kHeadNum;
    config_->num_key_value_heads = kHeadNum;
    config_->vocab_size = 32;
    config_->weight_data_type = TYPE_BF16;
    config_->is_compressed_tensors = false;
    config_->mla = &config_->mla_config;
    config_->mla_config.q_lora_rank = 4;
    config_->mla_config.kv_lora_rank = 4;
    config_->mla_config.qk_nope_head_dim = 4;
    config_->mla_config.qk_rope_head_dim = 4;
    config_->mla_config.v_head_dim = 4;
    config_->moe = &config_->moe_config;
    config_->moe_config.num_experts = 2;
    config_->moe_config.moe_inter_size = 16;
    config_->tensor_para_size = kAttnTpSize;
    config_->expert_para_size = 1;
    config_->moe_tensor_para_size = 1;
    config_->expert_parallel_config.expert_para_size = 1;
    config_->expert_parallel_config.expert_world_size = 1;
    config_->expert_parallel_config.expert_node_rank = 0;
    // kda_layers holds 1-based ids: layer 0 is KDA, layer 1 falls through to
    // the DeepSeek loader (the indexer-kpool weights live on such layers).
    config_->kimi_linear_config.head_dim = kHeadDim;
    config_->kimi_linear_config.short_conv_kernel_size = kConvWidth;
    config_->kimi_linear_config.kda_layers = {1};
  }

  Tensor MakeFilledHostTensor(DataType dtype, const std::vector<size_t>& shape, float value) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    const size_t element_num = tensor.GetElementNumber();
    if (dtype == TYPE_FP32) {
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

  Tensor MakeSequenceHostTensor(DataType dtype, const std::vector<size_t>& shape) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
    const size_t element_num = tensor.GetElementNumber();
    if (dtype == TYPE_FP32) {
      float* ptr = tensor.GetPtr<float>();
      for (size_t i = 0; i < element_num; ++i) {
        ptr[i] = static_cast<float>(i);
      }
    } else {
      bfloat16* ptr = tensor.GetPtr<bfloat16>();
      for (size_t i = 0; i < element_num; ++i) {
        ptr[i] = bfloat16(static_cast<float>(i));
      }
    }
    return tensor;
  }

  std::shared_ptr<Glm5NextWeightLoader> MakeLoader() {
    return std::make_shared<Glm5NextWeightLoader>(config_, Singleton<Environment>::GetInstance(), context_);
  }

  Status ProcessWeights(const std::unordered_map<std::string, Tensor>& host,
                        std::unordered_map<std::string, Tensor>& dev) {
    std::unordered_map<std::string, Tensor> left;
    return MakeLoader()->ProcessModelWeights(host, 0, dev, left);
  }

  template <typename T>
  std::vector<T> CopyToHost(const Tensor& tensor) {
    std::vector<T> host(tensor.GetElementNumber());
    Stream& stream = context_->device->GetMemoryManageStream();
    MemcpyAsync(host.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
    StreamSynchronize(stream);
    return host;
  }

  std::shared_ptr<Context> context_;
  std::shared_ptr<Glm5NextConfig> config_;
};

TEST_F(Glm5NextWeightLoaderIntegrationTest, ConstructRejectsNonGlmConfig) {
  std::shared_ptr<BaseModelConfig> kimi_config = std::make_shared<KimiLinearConfig>();
  EXPECT_THROW(std::make_shared<Glm5NextWeightLoader>(kimi_config, Singleton<Environment>::GetInstance(), context_),
               std::runtime_error);
}

// Standalone mode (default pipeline config): only the skip list applies.
TEST_F(Glm5NextWeightLoaderIntegrationTest, FilterWeightNamesSkipsVisionAndRotary) {
  std::vector<std::string> names = {"model.visual.patch_embed.weight", "model.layers.0.self_attn.rotary_emb.inv_freq",
                                    "model.layers.1.rotary_emb.inv_freq", "model.layers.0.input_layernorm.weight",
                                    "model.embed_tokens.weight"};
  auto loader = MakeLoader();
  ASSERT_TRUE(loader->FilterWeightNames(names).OK());
  EXPECT_EQ(names, (std::vector<std::string>{"model.layers.0.input_layernorm.weight", "model.embed_tokens.weight"}));
}

TEST_F(Glm5NextWeightLoaderIntegrationTest, NextNWhiteListAndDisabledFiltering) {
  config_->num_nextn_predict_layers = 1;
  const std::vector<std::string> names = {"model.layers.0.input_layernorm.weight",
                                          "model.layers.2.enorm.weight",
                                          "model.layers.2.hnorm.weight",
                                          "model.layers.2.eh_proj.weight",
                                          "model.layers.2.shared_head.norm.weight",
                                          "model.layers.2.self_attn.indexer.index_kpool_compress_gate",
                                          "model.layers.2.self_attn.indexer.wk.weight",
                                          "model.layers.2.mlp.shared_experts.up_proj.weight",
                                          "model.layers.2.hc_attn_fn",
                                          "model.layers.2.embed_tokens.weight",
                                          "model.layers.3.enorm.weight",
                                          "model.layers.2.hc_ffn_fn",
                                          "model.layers.2.shared_head.head.weight"};
  auto loader = MakeLoader();
  loader->runtime_config_.mtp_step_num = 0;
  auto filtered = names;
  ASSERT_TRUE(loader->FilterWeightNames(filtered).OK());
  EXPECT_EQ(filtered, (std::vector<std::string>{names[0]}));
  loader->runtime_config_.mtp_step_num = 1;
  filtered = names;
  ASSERT_TRUE(loader->FilterWeightNames(filtered).OK());
  EXPECT_EQ(filtered, (std::vector<std::string>(names.begin(), names.begin() + 8)));
  context_->global->is_standalone_ = false;
  context_->global->is_distributed_last_worker_ = false;
  filtered = names;
  ASSERT_TRUE(loader->FilterWeightNames(filtered).OK());
  EXPECT_EQ(filtered, (std::vector<std::string>{names[0]}));
}

TEST_F(Glm5NextWeightLoaderIntegrationTest, NextNProjectionShardsCheckpointOutputAxis) {
  config_->num_nextn_predict_layers = 1;
  const std::string name = "model.layers.2.eh_proj.weight";
  Tensor host = MakeSequenceHostTensor(TYPE_BF16, {kHiddenUnits, 2 * kHiddenUnits});
  for (bool transb : {false, true}) {
    auto loader = MakeLoader();
    loader->runtime_config_.mtp_step_num = 1;
    loader->fc_use_transb_layout_ = transb;
    for (int rank = 0; rank < static_cast<int>(kAttnTpSize); ++rank) {
      std::unordered_map<std::string, Tensor> dev, left;
      ASSERT_TRUE(loader->ProcessModelWeights({{name, host}}, rank, dev, left).OK());
      ASSERT_TRUE(loader->PostProcessModelWeights(dev, rank).OK());
      const auto& shard = dev.at(name);
      EXPECT_EQ(shard.dtype, TYPE_BF16);
      EXPECT_EQ(shard.shape, (transb ? std::vector<size_t>{kHiddenUnits / kAttnTpSize, 2 * kHiddenUnits}
                                     : std::vector<size_t>{2 * kHiddenUnits, kHiddenUnits / kAttnTpSize}));
      const auto values = CopyToHost<bfloat16>(shard);
      for (size_t out = 0; out < kHiddenUnits / kAttnTpSize; ++out) {
        for (size_t in = 0; in < 2 * kHiddenUnits; ++in) {
          const size_t index = transb ? out * 2 * kHiddenUnits + in : in * kHiddenUnits / kAttnTpSize + out;
          const size_t host_index = (rank * kHiddenUnits / kAttnTpSize + out) * 2 * kHiddenUnits + in;
          EXPECT_EQ(static_cast<float>(values[index]), static_cast<float>(host.GetPtr<bfloat16>()[host_index]));
        }
      }
    }
  }
}

// Hyper-connection weights: GLM ships hc_* in bf16 but the mhc kernels require
// fp32; they are replicated (no TP split / transpose).
TEST_F(Glm5NextWeightLoaderIntegrationTest, HyperConnectionWeightsCastToFp32) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessWeights({{"model.layers.0.hc_attn_fn", MakeFilledHostTensor(TYPE_BF16, {4, 8}, 1.5f)},
                              {"model.layers.0.hc_ffn_scale", MakeFilledHostTensor(TYPE_BF16, {3}, 2.5f)}},
                             dev)
                  .OK());

  const auto it = dev.find("model.layers.0.hc_attn_fn");
  ASSERT_NE(it, dev.end());
  EXPECT_EQ(it->second.dtype, TYPE_FP32);
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{4, 8}));
  const std::vector<float> vals = CopyToHost<float>(it->second);
  EXPECT_FLOAT_EQ(vals.front(), 1.5f);
  EXPECT_FLOAT_EQ(vals.back(), 1.5f);

  EXPECT_EQ(dev.at("model.layers.0.hc_ffn_scale").dtype, TYPE_FP32);
  EXPECT_EQ(dev.at("model.layers.0.hc_ffn_scale").shape, (std::vector<size_t>{3}));
}

// DSA indexer k-pool APE table: kpool kernels read it as fp32, the checkpoint
// ships it in bf16.
TEST_F(Glm5NextWeightLoaderIntegrationTest, KpoolCompressApeCastToFp32) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessWeights({{"model.layers.1.self_attn.indexer.index_kpool_compress_ape",
                               MakeFilledHostTensor(TYPE_BF16, {2, 4}, 2.5f)}},
                             dev)
                  .OK());

  const auto it = dev.find("model.layers.1.self_attn.indexer.index_kpool_compress_ape");
  ASSERT_NE(it, dev.end());
  EXPECT_EQ(it->second.dtype, TYPE_FP32);
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{2, 4}));
  EXPECT_FLOAT_EQ(CopyToHost<float>(it->second)[0], 2.5f);
}

TEST_F(Glm5NextWeightLoaderIntegrationTest, KpoolApeFullPostProcessPreservesFp32WithoutRoundTrip) {
  config_->num_nextn_predict_layers = 1;
  for (size_t k : {size_t{0}, size_t{1}}) {
    auto loader = MakeLoader();
    loader->runtime_config_.mtp_step_num = k;
    std::unordered_map<std::string, Tensor> dev, left;
    for (int layer : {1, 2}) {
      const std::string name = fmt::format("model.layers.{}.self_attn.indexer.index_kpool_compress_ape", layer);
      ASSERT_TRUE(
          loader->ProcessModelWeights({{name, MakeFilledHostTensor(TYPE_FP32, {4, 4}, 1.234567f)}}, 0, dev, left).OK());
    }
    ASSERT_TRUE(loader->PostProcessModelWeights(dev, 0).OK());
    for (int layer : {1, 2}) {
      const std::string name = fmt::format("model.layers.{}.self_attn.indexer.index_kpool_compress_ape", layer);
      const auto it = dev.find(name);
      ASSERT_NE(it, dev.end()) << name;
      const auto& tensor = it->second;
      EXPECT_EQ(tensor.dtype, TYPE_FP32);
      EXPECT_FLOAT_EQ(CopyToHost<float>(tensor)[0], 1.234567f);
    }
  }
}

// DSA indexer k-pool gate: the checkpoint ships [head_dim, hidden] without a
// ".weight" suffix; the linear consumer expects [K, N] = [hidden, head_dim].
TEST_F(Glm5NextWeightLoaderIntegrationTest, KpoolCompressGateTransposed) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessWeights({{"model.layers.1.self_attn.indexer.index_kpool_compress_gate",
                               MakeSequenceHostTensor(TYPE_BF16, {kHeadDim, kHiddenUnits})}},
                             dev)
                  .OK());

  const auto it = dev.find("model.layers.1.self_attn.indexer.index_kpool_compress_gate");
  ASSERT_NE(it, dev.end());
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{kHiddenUnits, kHeadDim}));
  const std::vector<bfloat16> vals = CopyToHost<bfloat16>(it->second);
  // Transposed: dst(i, j) == src(j, i), with src row-major [kHeadDim, kHiddenUnits].
  EXPECT_FLOAT_EQ(static_cast<float>(vals[0]), 0.0f);  // src(0, 0)
  EXPECT_FLOAT_EQ(static_cast<float>(vals[1]), 8.0f);  // src(1, 0)
  EXPECT_FLOAT_EQ(static_cast<float>(vals[4]), 1.0f);  // src(0, 1)
}

// GLM ships A_log as 1-D [head_num]; the loader reshapes it to the Kimi-Linear
// [1, 1, head_num, 1] layout and delegates the head split to the parent.
TEST_F(Glm5NextWeightLoaderIntegrationTest, ALogReshapedToKimiLayoutAndSplit) {
  Tensor a_log(MemoryLocation::LOCATION_HOST, TYPE_FP32, {kHeadNum});
  float* ptr = a_log.GetPtr<float>();
  ptr[0] = 10.0f;
  ptr[1] = 20.0f;

  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessWeights({{"model.layers.0.self_attn.A_log", a_log}}, dev).OK());

  const auto it = dev.find("model.layers.0.self_attn.A_log");
  ASSERT_NE(it, dev.end());
  EXPECT_EQ(it->second.dtype, TYPE_FP32);
  EXPECT_EQ(it->second.shape, (std::vector<size_t>{kLocalHeads}));
  // Rank 0 keeps the first kLocalHeads heads.
  EXPECT_FLOAT_EQ(CopyToHost<float>(it->second)[0], 10.0f);
}

// End-to-end canonicalization: the multimodal "model.language_model." prefix
// is stripped before the parent loader dispatches on the name.
TEST_F(Glm5NextWeightLoaderIntegrationTest, StripsLanguageModelPrefix) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(
      ProcessWeights({{"model.language_model.layers.0.hc_attn_fn", MakeFilledHostTensor(TYPE_BF16, {2, 4}, 1.0f)}}, dev)
          .OK());

  EXPECT_EQ(dev.count("model.layers.0.hc_attn_fn"), 1u);
  EXPECT_EQ(dev.count("model.language_model.layers.0.hc_attn_fn"), 0u);
  EXPECT_EQ(dev.at("model.layers.0.hc_attn_fn").dtype, TYPE_FP32);
}

// End-to-end canonicalization: the plural "shared_experts" checkpoint name
// must land under the singular DeepSeek-style name.
TEST_F(Glm5NextWeightLoaderIntegrationTest, RenamesSharedExpertsToSingular) {
  std::unordered_map<std::string, Tensor> dev;
  ASSERT_TRUE(ProcessWeights({{"model.layers.0.mlp.shared_experts.down_proj.weight",
                               MakeFilledHostTensor(TYPE_BF16, {kHiddenUnits, 16}, 1.0f)}},
                             dev)
                  .OK());

  EXPECT_EQ(dev.count("model.layers.0.mlp.shared_expert.down_proj.weight"), 1u);
  EXPECT_EQ(dev.count("model.layers.0.mlp.shared_experts.down_proj.weight"), 0u);
}

#endif  // ENABLE_CUDA

}  // namespace ksana_llm
