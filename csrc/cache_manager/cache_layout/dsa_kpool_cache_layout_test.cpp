/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "cache_manager/cache_layout/dsa_cache_layout.h"
#include "cache_manager/cache_layout/dsa_kpool_cache_layout.h"
#include "configure/environment.h"
#include "configure/model_structures.h"
#include "configure/schedule_config_parser.h"
#include "device/device_types.h"

namespace ksana_llm {

namespace {
PipelineConfig MakePipelineConfig(uint32_t num_layer) {
  PipelineConfig cfg;
  cfg.lower_layer_idx = 0;
  cfg.upper_layer_idx = static_cast<int16_t>(num_layer - 1);
  cfg.lower_nextn_layer_idx = -1;
  cfg.upper_nextn_layer_idx = -1;
  return cfg;
}

RuntimeConfig MakeRuntimeConfig(size_t block_token_num = 16, size_t tp_size = 1, DataType kv_dtype = TYPE_FP16) {
  RuntimeConfig cfg;
  cfg.attn_backend_config.block_token_num = block_token_num;
  cfg.attn_backend_config.kv_cache_dtype = kv_dtype;
  cfg.parallel_basic_config.tensor_parallel_size = tp_size;
  cfg.parallel_basic_config.attn_tensor_parallel_size = tp_size;
  return cfg;
}

// BaseModelConfig only holds sub-config pointers, so a small derived struct owns
// the value members under test.
struct DsaKpoolTestConfig : public BaseModelConfig {
  MlaConfig mla_config;
  DsaConfig dsa_config;
  KimiLinearAttnConfig kimi_linear_config;
};

// DSA kpool hybrid: kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=256,
// index_kpool=4, block_token_num=16. weight_data_type=fp16.
std::shared_ptr<DsaKpoolTestConfig> MakeDsaKpoolModelConfig(uint32_t num_layer = 4, uint32_t index_kpool = 4) {
  auto cfg = std::make_shared<DsaKpoolTestConfig>();
  cfg->num_layer = num_layer;
  cfg->weight_data_type = TYPE_FP16;
  cfg->use_linear_attn = true;
  cfg->mla = &cfg->mla_config;
  cfg->dsa = &cfg->dsa_config;
  cfg->mla_config.kv_lora_rank = 512;
  cfg->mla_config.qk_rope_head_dim = 64;
  cfg->dsa_config.index_head_dim = 256;
  cfg->dsa_config.index_kpool = index_kpool;
  return cfg;
}
}  // namespace

// ============================================================
// DsaKpoolTailCacheLayout
// ============================================================
//
// Fixture: same model cfg. Per layer tail:
//   tail_token_num   = index_kpool - 1 + GetDecodeTokenNumThreshold() = 4 - 1 + 1 = 4
//   tail_region_size = 4 * 256 * sizeof(fp16) = 2048
//   k_offset         = base
//   score_offset     = base + 2048
//   cache_size       = 2 * 2048 = 4096
//   block (4 layers) = 16384
class DsaKpoolTailCacheLayoutTest : public ::testing::Test {
 protected:
  std::shared_ptr<DsaKpoolTestConfig> model_cfg_ = MakeDsaKpoolModelConfig();
  PipelineConfig pipeline_cfg_ = MakePipelineConfig(model_cfg_->num_layer);
  RuntimeConfig runtime_cfg_ = MakeRuntimeConfig();
};

TEST_F(DsaKpoolTailCacheLayoutTest, BlockCacheSizeMatchesManualCalculation) {
  DsaKpoolTailCacheLayout layout(*model_cfg_, pipeline_cfg_, runtime_cfg_);
  const size_t tail_token_num = 4 - 1 + GetDecodeTokenNumThreshold();
  const size_t tail_region_size = tail_token_num * 256 * 2;  // tokens * index_head_dim * sizeof(fp16)
  EXPECT_EQ(layout.GetBlockCacheSize(), 2u * tail_region_size * 4);
}

TEST_F(DsaKpoolTailCacheLayoutTest, KAndScoreOffsetsPerLayer) {
  DsaKpoolTailCacheLayout layout(*model_cfg_, pipeline_cfg_, runtime_cfg_);
  const size_t tail_region_size = (4 - 1 + GetDecodeTokenNumThreshold()) * 256 * 2;
  const size_t per_layer = 2u * tail_region_size;
  for (int32_t i = 0; i < 4; ++i) {
    const size_t base = static_cast<size_t>(i) * per_layer;
    auto k = layout.GetKvCacheLayerOffsets(i, "k");
    auto score = layout.GetKvCacheLayerOffsets(i, "score");
    EXPECT_EQ(k.k_offset, base) << "layer " << i;
    EXPECT_EQ(k.v_offset, base) << "layer " << i;
    EXPECT_EQ(score.k_offset, base + tail_region_size) << "layer " << i;
    EXPECT_EQ(score.v_offset, base + tail_region_size) << "layer " << i;
  }
}

TEST_F(DsaKpoolTailCacheLayoutTest, GetActiveKvCacheTypesIsEmpty) {
  // Tail layout is not part of the main KV loop.
  DsaKpoolTailCacheLayout layout(*model_cfg_, pipeline_cfg_, runtime_cfg_);
  EXPECT_TRUE(layout.GetActiveKvCacheTypes().empty());
}

// Hybrid model with interleaved KDA (non-full) layers: kda_layers={1,3} is
// 1-based, so layers 0 and 2 are non-full while layers 1 and 3 are full DSA.
TEST_F(DsaKpoolTailCacheLayoutTest, NonFullLayersGetZeroSizeLayout) {
  model_cfg_->kimi_linear = &model_cfg_->kimi_linear_config;
  model_cfg_->kimi_linear_config.kda_layers = {1, 3};

  DsaKpoolTailCacheLayout layout(*model_cfg_, pipeline_cfg_, runtime_cfg_);
  const size_t tail_region_size = (4 - 1 + GetDecodeTokenNumThreshold()) * 256 * 2;
  const size_t per_layer = 2u * tail_region_size;

  // Non-full layers: zero offsets, no space consumed.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "k").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "score").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "k").k_offset, 0u);

  // Full layers are packed contiguously after skipping non-full ones.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "k").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "score").k_offset, tail_region_size);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "k").k_offset, per_layer);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "score").k_offset, per_layer + tail_region_size);

  // Only the two full layers contribute to the block size.
  EXPECT_EQ(layout.GetBlockCacheSize(), 2u * per_layer);
}

TEST_F(DsaKpoolTailCacheLayoutTest, OutOfRangeLayerOrUnsupportedTypeThrows) {
  DsaKpoolTailCacheLayout layout(*model_cfg_, pipeline_cfg_, runtime_cfg_);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(4, "k"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "score"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "indexer"), std::runtime_error);
}

// ============================================================
// CacheLayoutFactory integration (LA + DSA kpool hybrid)
// ============================================================

// CacheLayoutFactory routes a use_linear_attn + dsa (index_kpool>1) model to
// MambaModelCacheLayout, which registers DsaBlockCacheLayout under "kv-cache"
// and DsaKpoolTailCacheLayout under "tail-cache".
TEST(DsaKpoolCacheLayoutFactoryTest, HybridModelRegistersKpoolAndTailLayouts) {
  auto model_cfg = MakeDsaKpoolModelConfig(/*num_layer=*/4, /*index_kpool=*/4);
  const auto pipeline_cfg = MakePipelineConfig(model_cfg->num_layer);
  const auto runtime_cfg = MakeRuntimeConfig();

  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("kv-cache"));
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("tail-cache"));
  auto kv = std::dynamic_pointer_cast<DsaBlockCacheLayout>(layout->GetBlockCacheLayout("kv-cache"));
  auto tail = std::dynamic_pointer_cast<DsaKpoolTailCacheLayout>(layout->GetBlockCacheLayout("tail-cache"));
  ASSERT_NE(kv, nullptr);
  ASSERT_NE(tail, nullptr);
  EXPECT_EQ(kv->GetActiveKvCacheTypes(), (std::vector<std::string>{"indexer", "attention"}));
  EXPECT_TRUE(tail->GetActiveKvCacheTypes().empty());
}

}  // namespace ksana_llm
