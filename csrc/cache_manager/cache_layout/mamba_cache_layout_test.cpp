/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>

#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "cache_manager/cache_layout/mamba_cache_layout.h"
#include "configure/schedule_config_parser.h"
#include "device/device_types.h"
#include "models/deepseek_v3/deepseek_v3_config.h"

namespace ksana_llm {

namespace {

std::shared_ptr<BaseModelConfig> MakeMambaModelConfig(uint32_t num_layer) {
  auto cfg = std::make_shared<BaseModelConfig>();
  cfg->type = "qwen3_5";  // 线性 attn 模型
  cfg->num_layer = num_layer;
  cfg->weight_data_type = TYPE_FP16;
  cfg->use_linear_attn = true;
  return cfg;
}

PipelineConfig MakePipelineConfig(uint32_t num_layer) {
  PipelineConfig cfg;
  cfg.lower_layer_idx = 0;
  cfg.upper_layer_idx = static_cast<int16_t>(num_layer - 1);
  cfg.lower_nextn_layer_idx = -1;
  cfg.upper_nextn_layer_idx = -1;
  return cfg;
}

RuntimeConfig MakeRuntimeConfig(size_t tp_size = 1) {
  RuntimeConfig cfg;
  cfg.attn_backend_config.block_token_num = 16;
  cfg.attn_backend_config.kv_cache_dtype = TYPE_FP16;
  cfg.max_batch_size = 4;
  cfg.max_pp_batch_num = 1;
  cfg.parallel_basic_config.tensor_parallel_size = tp_size;
  cfg.parallel_basic_config.attn_tensor_parallel_size = tp_size;
  return cfg;
}
}  // namespace

// ============================================================
// MambaBlockCacheLayout
// ============================================================

TEST(MambaBlockCacheLayoutTest, StoresBlockSize) {
  MambaBlockCacheLayout layout(/*block_cache_size=*/588);

  EXPECT_EQ(layout.GetBlockCacheSize(), 588u);
}

TEST(MambaBlockCacheLayoutTest, ImplementsDedicatedBlockCacheLayoutContract) {
  std::shared_ptr<BaseBlockCacheLayout> layout = std::make_shared<MambaBlockCacheLayout>(/*block_cache_size=*/256);

  EXPECT_EQ(layout->GetBlockCacheSize(), 256u);
}

// ============================================================
// MambaModelCacheLayout via CacheLayoutFactory
// ============================================================

TEST(MambaModelCacheLayoutTest, MlaLinearHybridRegistersMlaKvCache) {
  // MLA + LA 混合模型（如 Kimi）：kv-cache 走 Mla 布局而非假定 MHA。
  auto model_cfg = std::make_shared<DeepSeekV3Config>();
  model_cfg->type = "qwen3_5";
  model_cfg->num_layer = 10;
  model_cfg->weight_data_type = TYPE_FP16;
  model_cfg->use_linear_attn = true;
  model_cfg->mla = &model_cfg->mla_config;
  const auto pipeline_cfg = MakePipelineConfig(model_cfg->num_layer);
  const auto runtime_cfg = MakeRuntimeConfig();

  auto layout = CacheLayoutFactory::CreateModelCacheLayout(model_cfg->dsv4_attn != nullptr, model_cfg->dsa != nullptr,
                                                           model_cfg->use_linear_attn, model_cfg->mla != nullptr);
  layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("kv-cache"));
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("mamba-state"));
  EXPECT_NE(std::dynamic_pointer_cast<MlaBlockCacheLayout>(layout->GetBlockCacheLayout("kv-cache")), nullptr);
}

TEST(MambaModelCacheLayoutTest, NoConfigOverloadRegistersFlagOnly) {
  // The inference-executor path creates the layout without configs; it must
  // still report both cache types so the mamba allocator manager is created.
  const auto model_cfg = MakeMambaModelConfig(/*num_layer=*/10);
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(model_cfg->dsv4_attn != nullptr, model_cfg->dsa != nullptr,
                                                           model_cfg->use_linear_attn, model_cfg->mla != nullptr);
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("kv-cache"));
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("mamba-state"));
  auto mamba_layout = std::dynamic_pointer_cast<MambaBlockCacheLayout>(layout->GetBlockCacheLayout("mamba-state"));
  ASSERT_NE(mamba_layout, nullptr);
  EXPECT_EQ(mamba_layout->GetBlockCacheSize(), 0u);
}

TEST(MambaModelCacheLayoutTest, NoConfigOverloadPicksMlaWhenUseMla) {
  // MLA+LA 混合模型走单参工厂路径（inference-executor）：kv-cache 占位必须与
  // RegisterLayouts 一致（即 Mla），避免 Initialize 之前
  // dynamic_pointer_cast<MlaBlockCacheLayout> 误判为 nullptr。
  auto model_cfg = std::make_shared<DeepSeekV3Config>();
  model_cfg->type = "qwen3_5";
  model_cfg->num_layer = 10;
  model_cfg->weight_data_type = TYPE_FP16;
  model_cfg->use_linear_attn = true;
  model_cfg->mla = &model_cfg->mla_config;
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("kv-cache"));
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("mamba-state"));
  EXPECT_NE(std::dynamic_pointer_cast<MlaBlockCacheLayout>(layout->GetBlockCacheLayout("kv-cache")), nullptr);
  EXPECT_EQ(layout->GetBlockCacheLayout("kv-cache")->GetBlockCacheSize(), 0u);
  EXPECT_EQ(layout->GetBlockCacheLayout("mamba-state")->GetBlockCacheSize(), 0u);
}

TEST(MambaModelCacheLayoutTest, NonHybridModelsUnchanged) {
  // Non-hybrid models still get the plain MHA layout without mamba-state.
  auto model_cfg = std::make_shared<BaseModelConfig>();
  model_cfg->num_layer = 4;
  model_cfg->num_key_value_heads = 8;
  model_cfg->size_per_head = 128;
  model_cfg->weight_data_type = TYPE_FP16;
  model_cfg->use_linear_attn = false;

  auto layout = CacheLayoutFactory::CreateModelCacheLayout(model_cfg->dsv4_attn != nullptr, model_cfg->dsa != nullptr,
                                                           model_cfg->use_linear_attn, model_cfg->mla != nullptr);
  EXPECT_FALSE(layout->IsBlockCacheTypeExist("mamba-state"));
  EXPECT_NE(layout->GetBlockCacheLayout("kv-cache"), nullptr);
}

// ============================================================
// Hybrid kv-cache: linear-attention layers get zero-size placeholders
// ============================================================

namespace {
// MHA per-layer bytes under MakeMambaModelConfig geometry:
//   num_key_value_heads(8) * (size_per_head(128) + size_per_head(128)) * 2(fp16) * block_token_num(16)
constexpr size_t kMhaHybridPerLayerBytes = 8u * (128u + 128u) * 2u * 16u;

std::shared_ptr<BaseModelConfig> MakeMhaHybridConfig(KimiLinearAttnConfig& kimi_linear) {
  auto cfg = std::make_shared<BaseModelConfig>();
  cfg->type = "kimi_k3";
  cfg->num_layer = 4;
  cfg->num_key_value_heads = 8;
  cfg->size_per_head = 128;
  cfg->weight_data_type = TYPE_FP16;
  cfg->use_linear_attn = true;
  // 1-based ids {1, 3}: layers 0 and 2 are KDA (linear), layers 1 and 3 full.
  kimi_linear.kda_layers = {1u, 3u};
  cfg->kimi_linear = &kimi_linear;
  return cfg;
}

std::shared_ptr<BaseModelConfig> MakeMhaHybridConfig(GdnConfig& gdn) {
  auto cfg = std::make_shared<BaseModelConfig>();
  cfg->type = "qwen3_5";
  cfg->num_layer = 4;
  cfg->num_key_value_heads = 8;
  cfg->size_per_head = 128;
  cfg->weight_data_type = TYPE_FP16;
  cfg->use_linear_attn = true;
  // 0-based ids {1, 3}: layers 1 and 3 are full, layers 0 and 2 GDN (linear).
  gdn.full_attention_layers = {1u, 3u};
  cfg->gdn = &gdn;
  return cfg;
}
}  // namespace

TEST(MambaModelCacheLayoutTest, KdaHybridKvCacheSkipsLinearLayers) {
  KimiLinearAttnConfig kimi_linear;
  auto model_cfg = MakeMhaHybridConfig(kimi_linear);
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  layout->Initialize(*model_cfg, MakePipelineConfig(model_cfg->num_layer), MakeRuntimeConfig());

  auto kv = layout->GetBlockCacheLayout("kv-cache");
  // Only the two full-attn layers own kv-cache.
  EXPECT_EQ(kv->GetBlockCacheSize(), 2u * kMhaHybridPerLayerBytes);

  // Linear layers: zero-size placeholder at offset 0, never dereferenced.
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(2, "attention").k_offset, 0u);

  // Full-attn layers pack tightly: layer 1 at block start, layer 3 right after.
  const auto full1 = kv->GetKvCacheLayerOffsets(1, "attention");
  const auto full3 = kv->GetKvCacheLayerOffsets(3, "attention");
  EXPECT_EQ(full1.k_offset, 0u);
  EXPECT_EQ(full1.v_offset, kMhaHybridPerLayerBytes / 2);
  EXPECT_EQ(full3.k_offset, kMhaHybridPerLayerBytes);
  EXPECT_EQ(full3.v_offset, kMhaHybridPerLayerBytes + kMhaHybridPerLayerBytes / 2);
}

TEST(MambaModelCacheLayoutTest, GdnHybridKvCacheSkipsLinearLayers) {
  GdnConfig gdn;
  auto model_cfg = MakeMhaHybridConfig(gdn);
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  layout->Initialize(*model_cfg, MakePipelineConfig(model_cfg->num_layer), MakeRuntimeConfig());

  auto kv = layout->GetBlockCacheLayout("kv-cache");
  // Same expectation as the KDA case: GDN layers 0/2 own no kv-cache.
  EXPECT_EQ(kv->GetBlockCacheSize(), 2u * kMhaHybridPerLayerBytes);
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(2, "attention").k_offset, 0u);
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(1, "attention").k_offset, 0u);
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(3, "attention").k_offset, kMhaHybridPerLayerBytes);
}

TEST(MambaModelCacheLayoutTest, MtpLayersKeepFullKvCache) {
  KimiLinearAttnConfig kimi_linear;
  auto model_cfg = MakeMhaHybridConfig(kimi_linear);

  // One MTP layer (global index 4) after the 4 main layers.
  auto pipeline_cfg = MakePipelineConfig(model_cfg->num_layer);
  pipeline_cfg.lower_nextn_layer_idx = static_cast<int16_t>(model_cfg->num_layer);
  pipeline_cfg.upper_nextn_layer_idx = static_cast<int16_t>(model_cfg->num_layer);

  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  layout->Initialize(*model_cfg, pipeline_cfg, MakeRuntimeConfig());

  auto kv = layout->GetBlockCacheLayout("kv-cache");
  // Full-attn mains (1, 3) + MTP layer 4; linear layers 0/2 skipped.
  EXPECT_EQ(kv->GetBlockCacheSize(), 3u * kMhaHybridPerLayerBytes);
  EXPECT_EQ(kv->GetKvCacheLayerOffsets(4, "attention").k_offset, 2u * kMhaHybridPerLayerBytes);
}

}  // namespace ksana_llm
