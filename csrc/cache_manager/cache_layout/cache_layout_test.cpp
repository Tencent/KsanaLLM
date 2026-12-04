/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <cstdlib>
#if defined(HAS_SM120) || defined(HAS_SM120A)
#  include <csrc/kernels/nvidia/others/flashinfer/main/v2/include/flashinfer/attention/sparse_mla_sm120/model/\
dsv4_nvfp4_layout.cuh>
#endif

#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache_manager/cache_layout/cache_layout_factory.h"
#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "cache_manager/cache_layout/deepseek_v4_cache_layout.h"
#include "cache_manager/cache_layout/dsa_cache_layout.h"
#include "cache_manager/cache_layout/eagle3_cache_layout.h"
#include "cache_manager/cache_layout/mha_cache_layout.h"
#include "cache_manager/cache_layout/mla_cache_layout.h"
#include "configure/model_structures.h"
#include "configure/schedule_config_parser.h"
#include "device/device_types.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "models/llama/llama_model_config.h"
#include "models/qwen/qwen_config.h"

namespace ksana_llm {

// ============================================================
// Helper: build minimal configs for each layout type
// ============================================================

// Build a PipelineConfig that covers [0, num_layer-1] with no MTP layers.
static PipelineConfig MakePipelineConfig(uint32_t num_layer) {
  PipelineConfig cfg;
  cfg.lower_layer_idx = 0;
  cfg.upper_layer_idx = static_cast<int16_t>(num_layer - 1);
  // Disable MTP: nextn indices stay at -1 (< num_layer), so predict_nextn == false.
  cfg.lower_nextn_layer_idx = -1;
  cfg.upper_nextn_layer_idx = -1;
  return cfg;
}

// Build a PipelineConfig that covers [0, num_layer-1] with MTP layers appended.
static PipelineConfig MakePipelineConfigWithMtp(uint32_t num_layer, uint32_t nextn_layers) {
  PipelineConfig cfg;
  cfg.lower_layer_idx = 0;
  cfg.upper_layer_idx = static_cast<int16_t>(num_layer - 1);
  // MTP: lower_nextn_layer_idx >= num_layer triggers predict_nextn == true.
  cfg.lower_nextn_layer_idx = static_cast<int16_t>(num_layer);
  cfg.upper_nextn_layer_idx = static_cast<int16_t>(num_layer + nextn_layers - 1);
  return cfg;
}

// Build a RuntimeConfig for MHA (standard attention).
static RuntimeConfig MakeMhaRuntimeConfig(size_t block_token_num = 16, size_t tp_size = 1,
                                          DataType kv_dtype = TYPE_FP16) {
  RuntimeConfig cfg;
  cfg.attn_backend_config.block_token_num = block_token_num;
  cfg.attn_backend_config.kv_cache_dtype = kv_dtype;
  cfg.parallel_basic_config.attn_tensor_parallel_size = tp_size;
  return cfg;
}

// Build a RuntimeConfig for MLA / DSA layouts.
static RuntimeConfig MakeMlaRuntimeConfig(size_t block_token_num = 16, DataType kv_dtype = TYPE_FP16) {
  RuntimeConfig cfg;
  cfg.attn_backend_config.block_token_num = block_token_num;
  cfg.attn_backend_config.kv_cache_dtype = kv_dtype;
  cfg.parallel_basic_config.attn_tensor_parallel_size = 1;
  return cfg;
}

// Build a minimal MHA config.
static std::shared_ptr<LlamaModelConfig> MakeMhaModelConfig(uint32_t num_layer = 4, uint32_t num_kv_heads = 8,
                                                            uint32_t size_per_head = 128) {
  auto cfg = std::make_shared<LlamaModelConfig>();
  cfg->num_layer = num_layer;
  cfg->num_key_value_heads = num_kv_heads;
  cfg->size_per_head = size_per_head;
  cfg->weight_data_type = TYPE_FP16;
  return cfg;
}

// Build a minimal MLA config.
static std::shared_ptr<DeepSeekV3Config> MakeMlaModelConfig(uint32_t num_layer = 4, uint32_t kv_lora_rank = 512,
                                                            uint32_t qk_rope_head_dim = 64) {
  auto cfg = std::make_shared<DeepSeekV3Config>();
  cfg->num_layer = num_layer;
  cfg->weight_data_type = TYPE_FP16;
  cfg->mla = &cfg->mla_config;
  cfg->mla_config.kv_lora_rank = kv_lora_rank;
  cfg->mla_config.qk_rope_head_dim = qk_rope_head_dim;
  return cfg;
}

// Build a minimal DSA config.
static std::shared_ptr<DeepSeekV3Config> MakeDsaModelConfig(uint32_t num_layer = 4, uint32_t kv_lora_rank = 512,
                                                            uint32_t qk_rope_head_dim = 64,
                                                            uint32_t index_head_dim = 256) {
  auto cfg = std::make_shared<DeepSeekV3Config>();
  cfg->num_layer = num_layer;
  cfg->weight_data_type = TYPE_FP16;
  cfg->mla = &cfg->mla_config;
  cfg->dsa = &cfg->dsa_config;
  cfg->mla_config.kv_lora_rank = kv_lora_rank;
  cfg->mla_config.qk_rope_head_dim = qk_rope_head_dim;
  cfg->dsa_config.index_head_dim = index_head_dim;
  return cfg;
}

// Build a minimal DeepSeekV4 config.
// compress_ratios: one entry per layer (0 = no cache, 4 = indexer+attn, 128 = attn only).
static std::shared_ptr<DeepSeekV4Config> MakeDsv4ModelConfig(uint32_t num_layer,
                                                             const std::vector<uint32_t>& compress_ratios,
                                                             uint32_t kv_lora_rank = 512,
                                                             uint32_t qk_rope_head_dim = 64,
                                                             uint32_t index_head_dim = 256) {
  auto cfg = std::make_shared<DeepSeekV4Config>();
  cfg->num_layer = num_layer;
  cfg->weight_data_type = TYPE_FP16;
  cfg->size_per_head = kv_lora_rank + qk_rope_head_dim;
  cfg->mla = &cfg->mla_config;
  cfg->dsa = &cfg->dsa_config;
  cfg->dsv4_attn = &cfg->dsv4_attn_config;
  cfg->mla_config.kv_lora_rank = kv_lora_rank;
  cfg->mla_config.qk_rope_head_dim = qk_rope_head_dim;
  cfg->dsa_config.index_head_dim = index_head_dim;
  cfg->dsv4_attn_config.compress_ratios = compress_ratios;
  return cfg;
}

// Build a minimal DeepSeekV4.1 config on top of the V4 fields.
// kv_source_layers / index_source_layers: global layer ids registered in dsv41_attn.
static std::shared_ptr<DeepSeekV41Config> MakeDsv41ModelConfig(
    uint32_t num_layer, const std::vector<uint32_t>& compress_ratios, const std::vector<uint32_t>& kv_source_layers,
    const std::vector<uint32_t>& index_source_layers, uint32_t kv_lora_rank = 512, uint32_t qk_rope_head_dim = 64,
    uint32_t index_head_dim = 256) {
  auto cfg = std::make_shared<DeepSeekV41Config>();
  cfg->num_layer = num_layer;
  cfg->weight_data_type = TYPE_FP16;
  cfg->size_per_head = kv_lora_rank + qk_rope_head_dim;
  cfg->mla = &cfg->mla_config;
  cfg->dsa = &cfg->dsa_config;
  cfg->mla_config.kv_lora_rank = kv_lora_rank;
  cfg->mla_config.qk_rope_head_dim = qk_rope_head_dim;
  cfg->dsa_config.index_head_dim = index_head_dim;
  cfg->dsv4_attn = &cfg->dsv4_attn_config;
  cfg->dsv4_attn_config.compress_ratios = compress_ratios;
  cfg->dsv41_attn = &cfg->dsv41_attn_config;
  cfg->dsv41_attn_config.kv_source_layer_ids =
      std::unordered_set<uint32_t>(kv_source_layers.begin(), kv_source_layers.end());
  cfg->dsv41_attn_config.index_source_layer_ids =
      std::unordered_set<uint32_t>(index_source_layers.begin(), index_source_layers.end());
  return cfg;
}

// ============================================================
// DsaBlockCacheLayout tests
// ============================================================

class DsaCacheLayoutTest : public ::testing::Test {};

TEST_F(DsaCacheLayoutTest, BlockCacheSizeIsPositive) {
  const uint32_t num_layer = 4;
  auto model_cfg = MakeDsaModelConfig(num_layer, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_GT(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DsaCacheLayoutTest, BlockCacheSizeMatchesManualCalculation) {
  // Manual formula (non-fp8 MLA path):
  //   indexer_key_bytes  = index_head_dim * sizeof(fp8_e4m3)
  //   indexer_val_bytes  = index_head_dim / 128 * sizeof(fp32)
  //   indexer_per_layer  = (indexer_key_bytes + indexer_val_bytes) * block_token_num
  //   mla_per_token      = (kv_lora_rank + qk_rope_head_dim) * sizeof(fp16)
  //   mla_per_layer      = mla_per_token * block_token_num
  //   total              = (indexer_per_layer + mla_per_layer) * num_layer
  const uint32_t num_layer = 4;
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;
  constexpr size_t QUANT_BLOCK_SIZE = 128;

  auto model_cfg = MakeDsaModelConfig(num_layer, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t indexer_key_bytes = index_head_dim * GetTypeSize(TYPE_FP8_E4M3);
  const size_t indexer_val_bytes = index_head_dim / QUANT_BLOCK_SIZE * GetTypeSize(TYPE_FP32);
  const size_t indexer_per_layer = (indexer_key_bytes + indexer_val_bytes) * block_token_num;

  const size_t mla_per_token = (kv_lora_rank + qk_rope_head_dim) * GetTypeSize(TYPE_FP16);
  const size_t mla_per_layer = mla_per_token * block_token_num;

  const size_t expected = (indexer_per_layer + mla_per_layer) * num_layer;
  EXPECT_EQ(layout.GetBlockCacheSize(), expected);
}

TEST_F(DsaCacheLayoutTest, IndexerAndAttentionOffsetsAreOrdered) {
  // indexer occupies the lower part of each layer's region;
  // attention starts right after the indexer.
  const uint32_t num_layer = 4;
  auto model_cfg = MakeDsaModelConfig(num_layer, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  for (int32_t i = 0; i < static_cast<int32_t>(num_layer); ++i) {
    auto idx_offsets = layout.GetKvCacheLayerOffsets(i, "indexer");
    auto attn_offsets = layout.GetKvCacheLayerOffsets(i, "attention");

    // Indexer K comes before attention K.
    EXPECT_LE(idx_offsets.k_offset, attn_offsets.k_offset)
        << "indexer k_offset must be <= attention k_offset at layer " << i;
    // Indexer V (scale) is between indexer K and attention K.
    EXPECT_GE(idx_offsets.v_offset, idx_offsets.k_offset)
        << "indexer v_offset must be >= indexer k_offset at layer " << i;
    EXPECT_LE(idx_offsets.v_offset, attn_offsets.k_offset)
        << "indexer v_offset must be <= attention k_offset at layer " << i;
    // Attention K and V share the same offset (MLA property).
    EXPECT_EQ(attn_offsets.k_offset, attn_offsets.v_offset) << "DSA attention K and V must share offset at layer " << i;
  }
}

TEST_F(DsaCacheLayoutTest, Layer0IndexerKOffsetStartsAtZero) {
  const uint32_t num_layer = 4;
  auto model_cfg = MakeDsaModelConfig(num_layer, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  auto offsets = layout.GetKvCacheLayerOffsets(0, "indexer");
  EXPECT_EQ(offsets.k_offset, 0u);
}

TEST_F(DsaCacheLayoutTest, Glm5Int8MixedBlockMatchesPagedRowMath) {
  const uint32_t num_layer = 11;
  const uint32_t kv_lora_rank = 512;
  const uint32_t index_head_dim = 128;
  const size_t block_token_num = 64;
  auto model_cfg = MakeDsaModelConfig(num_layer, kv_lora_rank, /*qk_rope_head_dim=*/0, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_BF16);

  // Save and restore the switch: the case must not leak it into later cases when an assertion fires.
  struct Int8KvGuard {
    explicit Int8KvGuard(bool enabled) : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(enabled); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_kv_guard(true);
  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t indexer_per_layer =
      (index_head_dim * GetTypeSize(TYPE_FP8_E4M3) + index_head_dim / 128 * GetTypeSize(TYPE_FP32)) * block_token_num;
  const size_t attn_per_layer = Glm5Int8MixedTokenBytes(kv_lora_rank) * block_token_num;
  EXPECT_EQ(indexer_per_layer, 8448u);
  EXPECT_EQ(attn_per_layer, 33792u);
  EXPECT_EQ(layout.GetBlockCacheSize(), num_layer * (indexer_per_layer + attn_per_layer));
  EXPECT_EQ(layout.GetBlockCacheSize(), 464640u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, indexer_per_layer);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "indexer").k_offset, indexer_per_layer + attn_per_layer);

  const int32_t block_rows = Glm5Int8BlockRows(layout.GetBlockCacheSize(), Glm5Int8MixedTokenBytes(kv_lora_rank));
  EXPECT_EQ(block_rows, 880);
  EXPECT_EQ(Glm5Int8PhysicalRow(0, 63, block_rows), 63);
  EXPECT_EQ(Glm5Int8PhysicalRow(1, 0, block_rows), 880);
  EXPECT_NE(Glm5Int8PhysicalRow(1, 0, block_rows), 64);
  // The live sidecar slot is compact. Block 0 stays the dummy page, so it is not added again.
  EXPECT_EQ(Glm5Int8Slot(1, 0, static_cast<int32_t>(block_token_num)), 64);
  EXPECT_EQ(Glm5Int8NumSlots(8, static_cast<int64_t>(block_token_num)), 512);
}

#ifdef ENABLE_KUNLUN
TEST_F(DsaCacheLayoutTest, Glm5NextInt8SidecarOmitsMainPoolAttentionAndPreservesOffsets) {
  const uint32_t num_layer = 4;
  KimiLinearAttnConfig kimi_linear;
  kimi_linear.kda_layers = {1, 3};  // layers 0 and 2 are KDA (non-full); layers 1 and 3 are DSA
  auto model_cfg = MakeDsaModelConfig(num_layer, /*kv_lora_rank=*/512, /*qk_rope_head_dim=*/0, /*index_head_dim=*/128);
  model_cfg->type = "glm5_next";
  model_cfg->kimi_linear = &kimi_linear;
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(/*block_token_num=*/64, TYPE_INT8);

  struct Int8KvGuard {
    explicit Int8KvGuard(bool enabled) : saved(Glm5Int8KvEnabled()) { Glm5Int8KvResolve(enabled); }
    ~Int8KvGuard() { Glm5Int8KvResolve(saved); }
    bool saved;
  } int8_kv_guard(true);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  const size_t indexer_per_layer = (128 * GetTypeSize(TYPE_FP8_E4M3) + 1 * GetTypeSize(TYPE_FP32)) * 64;
  EXPECT_EQ(indexer_per_layer, 8448u);
  EXPECT_EQ(layout.GetBlockCacheSize(), 2u * indexer_per_layer);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  EXPECT_NE(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "attention").k_offset, 0u);
  EXPECT_NE(layout.GetKvCacheLayerOffsets(3, "attention").k_offset, 0u);
}
#endif

TEST_F(DsaCacheLayoutTest, GetActiveKvCacheTypesReturnsIndexerAndAttention) {
  auto model_cfg = MakeDsaModelConfig(2, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(2);
  auto runtime_cfg = MakeMlaRuntimeConfig(8, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  auto types = layout.GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
}

// Hybrid model with interleaved KDA (non-full) layers: kda_layers={1,3} is
// 1-based, so layers 0 and 2 are non-full while layers 1 and 3 are full DSA.
TEST_F(DsaCacheLayoutTest, NonFullLayersGetZeroSizeLayout) {
  const uint32_t num_layer = 4;
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;
  constexpr size_t QUANT_BLOCK_SIZE = 128;

  KimiLinearAttnConfig kimi_linear;
  kimi_linear.kda_layers = {1, 3};
  auto model_cfg = MakeDsaModelConfig(num_layer, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  model_cfg->kimi_linear = &kimi_linear;
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t indexer_per_layer =
      (index_head_dim * GetTypeSize(TYPE_FP8_E4M3) + index_head_dim / QUANT_BLOCK_SIZE * GetTypeSize(TYPE_FP32)) *
      block_token_num;
  const size_t attn_per_layer = (kv_lora_rank + qk_rope_head_dim) * GetTypeSize(TYPE_FP16) * block_token_num;
  const size_t per_layer = indexer_per_layer + attn_per_layer;

  // Non-full layers: all indexer/attention offsets are zero, no space consumed.
  for (const int32_t layer : {0, 2}) {
    auto idx = layout.GetKvCacheLayerOffsets(layer, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(layer, "attention");
    EXPECT_EQ(idx.k_offset, 0u) << "layer " << layer;
    EXPECT_EQ(idx.v_offset, 0u) << "layer " << layer;
    EXPECT_EQ(attn.k_offset, 0u) << "layer " << layer;
    EXPECT_EQ(attn.v_offset, 0u) << "layer " << layer;
  }

  // Full layers are packed contiguously after skipping non-full ones.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "indexer").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, indexer_per_layer);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "indexer").k_offset, per_layer);

  // Only the two full layers contribute to the block size.
  EXPECT_EQ(layout.GetBlockCacheSize(), 2u * per_layer);
}

TEST_F(DsaCacheLayoutTest, OutOfRangeLayerIndexThrows) {
  const uint32_t num_layer = 2;
  auto model_cfg = MakeDsaModelConfig(num_layer, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(8, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(static_cast<int32_t>(num_layer), "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "indexer"), std::runtime_error);
}

TEST_F(DsaCacheLayoutTest, LayerOffsetsAreContiguous) {
  // The attention offset of layer i+1 should equal the base offset of layer i+1,
  // which is the sum of all previous layers' cache sizes.
  const uint32_t num_layer = 4;
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;
  constexpr size_t QUANT_BLOCK_SIZE = 128;

  auto model_cfg = MakeDsaModelConfig(num_layer, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DsaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t indexer_key_bytes = index_head_dim * GetTypeSize(TYPE_FP8_E4M3);
  const size_t indexer_val_bytes = index_head_dim / QUANT_BLOCK_SIZE * GetTypeSize(TYPE_FP32);
  const size_t indexer_per_layer = (indexer_key_bytes + indexer_val_bytes) * block_token_num;
  const size_t mla_per_layer = (kv_lora_rank + qk_rope_head_dim) * GetTypeSize(TYPE_FP16) * block_token_num;
  const size_t per_layer = indexer_per_layer + mla_per_layer;

  for (int32_t i = 1; i < static_cast<int32_t>(num_layer); ++i) {
    auto idx_offsets = layout.GetKvCacheLayerOffsets(i, "indexer");
    EXPECT_EQ(idx_offsets.k_offset, static_cast<size_t>(i) * per_layer)
        << "Layer " << i << " indexer k_offset should be i * per_layer";
  }
}

// ============================================================
// MlaBlockCacheLayout tests
// ============================================================

class MlaCacheLayoutTest : public ::testing::Test {};

// Hybrid model with interleaved KDA (non-full) layers: kda_layers={1,3} is
// 1-based, so layers 0 and 2 are non-full while layers 1 and 3 are full MLA.
TEST_F(MlaCacheLayoutTest, NonFullLayersGetZeroSizeLayout) {
  const uint32_t num_layer = 4;
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const size_t block_token_num = 16;

  KimiLinearAttnConfig kimi_linear;
  kimi_linear.kda_layers = {1, 3};
  auto model_cfg = MakeMlaModelConfig(num_layer, kv_lora_rank, qk_rope_head_dim);
  model_cfg->kimi_linear = &kimi_linear;
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  MlaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  const size_t per_layer = (kv_lora_rank + qk_rope_head_dim) * GetTypeSize(TYPE_FP16) * block_token_num;

  // Non-full layers: zero offsets, no space consumed.
  for (const int32_t layer : {0, 2}) {
    auto offsets = layout.GetKvCacheLayerOffsets(layer, "attention");
    EXPECT_EQ(offsets.k_offset, 0u) << "layer " << layer;
    EXPECT_EQ(offsets.v_offset, 0u) << "layer " << layer;
  }

  // Full layers are packed contiguously after skipping non-full ones.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "attention").k_offset, per_layer);

  // Only the two full layers contribute to the block size.
  EXPECT_EQ(layout.GetBlockCacheSize(), 2u * per_layer);
}

// ============================================================
// DeepSeekV4CacheLayout tests (主 KV layout 只含 indexer + attention)
// ============================================================

// c4 compressor overlap tail 由 DeepSeekV4SwaWithTailCacheLayout (block_cache_type = "SWA-cache") 管理;
// 主 KV layout 不持有 swa / tail_attn / tail_indexer。下列 helper 与
// deepseek_v4_cache_layout.h 中的常量保持一致, 供主 KV / SWA 两套测试复用。
//   kTailTokens  = 4   (一个 c4 group 的 token 数)
//   kCoffMax     = 2   (c4 overlap window 系数)
//   kKvScorePair = 2   (kv BF16 + score BF16 by default)
inline size_t ExpectedTailAttnSize(uint32_t size_per_head) {
  return 4u * 2u * 2u * size_per_head * GetTypeSize(TYPE_BF16);  // 32 * size_per_head bytes
}
inline size_t ExpectedTailIndexerSize(uint32_t index_head_dim) {
  return 4u * 2u * 2u * index_head_dim * GetTypeSize(TYPE_BF16);  // 32 * index_head_dim bytes
}
inline size_t ExpectedTailPerLayer(uint32_t size_per_head, uint32_t index_head_dim) {
  return ExpectedTailAttnSize(size_per_head) + ExpectedTailIndexerSize(index_head_dim);
}

#ifdef ENABLE_KUNLUN
static constexpr DataType kIndexerKeyType = TYPE_BF16;
static constexpr size_t kIndexerScaleBytes = 0;
#else
static constexpr DataType kIndexerKeyType = TYPE_FP8_E4M3;
static constexpr size_t kIndexerScaleBytes = sizeof(float);
#endif

class DeepSeekV4CacheLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV4CacheLayoutTest, AllZeroCompressRatiosGivesZeroBlockSize) {
  // compress_ratio == 0 for every layer means no indexer/attention cache.
  // swa/tail 不贡献到主 KV layout, 总大小为 0。
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios(num_layer, 0u);
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_EQ(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DeepSeekV4CacheLayoutTest, CompressRatio128NoIndexerCache) {
  // compress_ratio == 128: no indexer; attention cache = DSA size / 128; 主 KV layout 不含 SWA/tail。
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios(num_layer, 128u);
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 128;  // must be divisible by compress_ratio

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t size_per_head = kv_lora_rank + qk_rope_head_dim;
  const size_t mla_per_token = size_per_head * GetTypeSize(TYPE_FP16);
  const size_t attn_per_layer = mla_per_token * (block_token_num / 128);
  EXPECT_EQ(layout.GetBlockCacheSize(), attn_per_layer * num_layer);
}

TEST_F(DeepSeekV4CacheLayoutTest, CompressRatio4HasIndexerAndAttention) {
  // compress_ratio == 4: indexer present; attention cache = DSA size / 4; 主 KV layout 不含 SWA/tail。
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios(num_layer, 4u);
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;
  constexpr size_t QUANT_BLOCK_SIZE = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t compressed_block_token_num = block_token_num / 4;
  const size_t indexer_key_bytes = index_head_dim * GetTypeSize(kIndexerKeyType);
  const size_t indexer_val_bytes = index_head_dim / QUANT_BLOCK_SIZE * kIndexerScaleBytes;
  const size_t indexer_per_layer = (indexer_key_bytes + indexer_val_bytes) * compressed_block_token_num;

  const size_t size_per_head = kv_lora_rank + qk_rope_head_dim;
  const size_t mla_per_token = size_per_head * GetTypeSize(TYPE_FP16);
  const size_t attn_per_layer = mla_per_token * compressed_block_token_num;

  EXPECT_EQ(layout.GetBlockCacheSize(), (indexer_per_layer + attn_per_layer) * num_layer);
}

TEST_F(DeepSeekV4CacheLayoutTest, MixedCompressRatiosBlockSizeIsSum) {
  // Layer 0: ratio=0 (no cache), Layer 1: ratio=128, Layer 2: ratio=4, Layer 3: ratio=0
  // 主 KV layout 仅 indexer + attention; swa/tail 由 SWA-cache layout 管理。
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 128u, 4u, 0u};
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 128;
  constexpr size_t QUANT_BLOCK_SIZE = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  // ---- Pre-compute per-layer sizes ----
  const size_t mla_per_token = (kv_lora_rank + qk_rope_head_dim) * GetTypeSize(TYPE_FP16);

  // Layer 0 (ratio=0): cache_size = 0
  const size_t layer0_base = 0;
  const size_t layer0_size = 0;
  // Layer 1 (ratio=128): attn = mla_per_token * (block_token_num / 128)
  const size_t layer1_base = layer0_base + layer0_size;
  const size_t layer1_attn = mla_per_token * (block_token_num / 128);
  const size_t layer1_size = layer1_attn;
  // Layer 2 (ratio=4): indexer + compressed attention
  const size_t layer2_base = layer1_base + layer1_size;
  const size_t compressed_block_token_num_4 = block_token_num / 4;
  const size_t indexer_key_bytes = index_head_dim * GetTypeSize(kIndexerKeyType);
  const size_t indexer_val_bytes = index_head_dim / QUANT_BLOCK_SIZE * kIndexerScaleBytes;
  const size_t indexer_size = (indexer_key_bytes + indexer_val_bytes) * compressed_block_token_num_4;
  const size_t layer2_attn = mla_per_token * compressed_block_token_num_4;
  const size_t layer2_size = indexer_size + layer2_attn;
  // Layer 3 (ratio=0): cache_size = 0
  const size_t layer3_base = layer2_base + layer2_size;
  const size_t layer3_size = 0;

  EXPECT_EQ(layout.GetBlockCacheSize(), layer0_size + layer1_size + layer2_size + layer3_size);

  // ---- Verify per-layer GetKvCacheLayerOffsets ----
  // Layer 0 (ratio=0): indexer/attention offsets == base.
  {
    auto idx = layout.GetKvCacheLayerOffsets(0, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(0, "attention");
    EXPECT_EQ(idx.k_offset, layer0_base);
    EXPECT_EQ(idx.v_offset, layer0_base);
    EXPECT_EQ(attn.k_offset, layer0_base);
    EXPECT_EQ(attn.v_offset, layer0_base);
  }
  // Layer 1 (ratio=128): no indexer → indexer offsets == layer base.
  {
    auto idx = layout.GetKvCacheLayerOffsets(1, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(1, "attention");
    EXPECT_EQ(idx.k_offset, layer1_base);
    EXPECT_EQ(idx.v_offset, layer1_base);
    EXPECT_EQ(attn.k_offset, layer1_base);
    EXPECT_EQ(attn.v_offset, layer1_base);
  }
  // Layer 2 (ratio=4): indexer present, then attention.
  {
    auto idx = layout.GetKvCacheLayerOffsets(2, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(2, "attention");
    EXPECT_EQ(idx.k_offset, layer2_base);
    EXPECT_EQ(idx.v_offset, layer2_base + indexer_key_bytes * compressed_block_token_num_4);
    EXPECT_EQ(attn.k_offset, layer2_base + indexer_size);
    EXPECT_EQ(attn.v_offset, attn.k_offset);
  }
  // Layer 3 (ratio=0): indexer/attention offsets == base.
  {
    auto idx = layout.GetKvCacheLayerOffsets(3, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(3, "attention");
    EXPECT_EQ(idx.k_offset, layer3_base);
    EXPECT_EQ(idx.v_offset, layer3_base);
    EXPECT_EQ(attn.k_offset, layer3_base);
    EXPECT_EQ(attn.v_offset, layer3_base);
  }
  // 主 KV layout 不持有 swa/tail, 查询时必须 throw (这些类型已迁到 SWA-cache layout)。
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(2, "swa"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(2, "tail_attn"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(2, "tail_indexer"), std::runtime_error);
}

// pd_v2 addresses a decode stage's KV with base + block_id * block_size +
// layer_offsets[local_layer], so the table must be a prefix sum over exactly this
// node's layers with back() == GetBlockCacheSize(). Nothing downstream can detect
// a table that is off by one entry: it would just write a layer into a neighbour's
// bytes.
TEST_F(DeepSeekV4CacheLayoutTest, GetLayerBaseOffsetsIsPrefixSumOverLocalLayers) {
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 128u, 4u, 0u};
  const size_t block_token_num = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  const std::vector<uint64_t> table = layout.GetLayerBaseOffsets();

  ASSERT_EQ(table.size(), num_layer + 1u);
  EXPECT_EQ(table.front(), 0u);
  EXPECT_EQ(table.back(), layout.GetBlockCacheSize());
  for (size_t i = 1; i < table.size(); ++i) {
    EXPECT_GE(table[i], table[i - 1]) << "table must be monotonic at " << i;
  }
  // Each entry equals the layer's own base offset, and its delta is the layer size.
  for (uint32_t l = 0; l < num_layer; ++l) {
    EXPECT_EQ(table[l], layout.GetKvCacheLayerOffsets(l, "indexer").k_offset) << "layer " << l;
  }
  EXPECT_EQ(table[1] - table[0], 0u) << "ratio 0 layer caches nothing";
  EXPECT_EQ(table[4] - table[3], 0u) << "ratio 0 layer caches nothing";
  EXPECT_GT(table[2] - table[1], 0u) << "ratio 128 layer has attention only";
  EXPECT_GT(table[3] - table[2], table[2] - table[1]) << "ratio 4 layer adds the indexer";
}

// A PP stage's table is built from ITS OWN layer range, and compress_ratios is
// indexed globally, so stage 1's first entry is layer 22's size — not layer 0's.
// This is exactly the case the scalar element_size stride got wrong: the two
// stages of DeepSeek-V4-Flash have different per-block strides (422400 vs 463616
// bytes as observed in the tp=4 pp=2 topology logs) because the 43 main layers
// split 10/11 across the ratio-4 layers.
TEST_F(DeepSeekV4CacheLayoutTest, GetLayerBaseOffsetsPerPpStageOnV4FlashRatios) {
  // DeepSeek-V4-Flash compress_ratios: 44 entries (43 main + 1 MTP), ratio 0 at
  // 0/1/43, then 4 and 128 alternating from index 2.
  const uint32_t num_layer = 43;
  std::vector<uint32_t> ratios(num_layer + 1, 0u);
  for (uint32_t l = 2; l <= 42; ++l) ratios[l] = (l % 2 == 0) ? 4u : 128u;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, /*kv_lora_rank=*/512, /*qk_rope_head_dim=*/0,
                                       /*index_head_dim=*/256);
  auto runtime_cfg = MakeMlaRuntimeConfig(/*block_token_num=*/128, TYPE_FP16);

  // stage 0: main layers [0,21], no MTP.
  PipelineConfig stage0_cfg;
  stage0_cfg.lower_layer_idx = 0;
  stage0_cfg.upper_layer_idx = 21;
  stage0_cfg.lower_nextn_layer_idx = -1;
  stage0_cfg.upper_nextn_layer_idx = -1;
  // stage 1: main layers [22,42] plus the MTP layer 43.
  PipelineConfig stage1_cfg;
  stage1_cfg.lower_layer_idx = 22;
  stage1_cfg.upper_layer_idx = 42;
  stage1_cfg.lower_nextn_layer_idx = 43;
  stage1_cfg.upper_nextn_layer_idx = 43;

  DeepSeekV4CacheLayout stage0(*model_cfg, stage0_cfg, runtime_cfg);
  DeepSeekV4CacheLayout stage1(*model_cfg, stage1_cfg, runtime_cfg);
  const std::vector<uint64_t> t0 = stage0.GetLayerBaseOffsets();
  const std::vector<uint64_t> t1 = stage1.GetLayerBaseOffsets();

  // Both stages own 22 layers, so 23 entries each — but different totals.
  ASSERT_EQ(t0.size(), 23u);
  ASSERT_EQ(t1.size(), 23u);
  EXPECT_EQ(t0.back(), stage0.GetBlockCacheSize());
  EXPECT_EQ(t1.back(), stage1.GetBlockCacheSize());
  EXPECT_NE(t0.back(), t1.back()) << "the two stages must NOT share a per-block stride";

  // Per-layer sizes take exactly three values, keyed on the GLOBAL ratio.
  const uint64_t ratio128_bytes = t0[4] - t0[3];  // global layer 3
  const uint64_t ratio4_bytes = t0[3] - t0[2];    // global layer 2
  EXPECT_GT(ratio4_bytes, ratio128_bytes);
#ifdef ENABLE_KUNLUN
  // BF16 indexer keys occupy 16384 bytes per ratio-4 layer, without scales.
  EXPECT_EQ(ratio4_bytes, 49152u);
  EXPECT_EQ(t0.back(), 501760u);
  EXPECT_EQ(t1.back(), 550912u);
#else
  // Byte-exact against the production DeepSeek-V4-Flash-FP8 run (head_dim 512,
  // index_head_dim 256, block_token_num 128, bf16 KV): a ratio-4 layer is
  // indexer 8448 + attention 32768 B, a ratio-128 layer is attention only.
  EXPECT_EQ(ratio4_bytes, 41216u);
  EXPECT_EQ(t0.back(), 422400u) << "stage 0 per-block stride from the tp=4 pp=2 topology log";
  EXPECT_EQ(t1.back(), 463616u) << "stage 1 per-block stride from the tp=4 pp=2 topology log";
#endif
  EXPECT_EQ(ratio128_bytes, 1024u);
  auto check_deltas = [&](const std::vector<uint64_t>& t, uint32_t lo, uint32_t n_zero_expected) {
    uint32_t zeros = 0, r4 = 0, r128 = 0;
    for (size_t i = 0; i + 1 < t.size(); ++i) {
      const uint64_t d = t[i + 1] - t[i];
      const uint32_t global = lo + static_cast<uint32_t>(i);
      if (d == 0) {
        ++zeros;
        EXPECT_EQ(ratios[global], 0u) << "zero-size layer " << global;
      } else if (d == ratio4_bytes) {
        ++r4;
        EXPECT_EQ(ratios[global], 4u) << "ratio-4-size layer " << global;
      } else if (d == ratio128_bytes) {
        ++r128;
        EXPECT_EQ(ratios[global], 128u) << "ratio-128-size layer " << global;
      } else {
        ADD_FAILURE() << "layer " << global << " size " << d << " is none of the three per-ratio sizes";
      }
    }
    EXPECT_EQ(zeros, n_zero_expected);
    return std::make_pair(r4, r128);
  };
  // stage 0 owns global 0..21: ratio 0 at 0/1, then 10 ratio-4 and 10 ratio-128.
  EXPECT_EQ(check_deltas(t0, 0, 2), std::make_pair(10u, 10u));
  // stage 1 owns global 22..43: 11 ratio-4, 10 ratio-128, and the MTP layer 43 at ratio 0.
  EXPECT_EQ(check_deltas(t1, 22, 1), std::make_pair(11u, 10u));

  // The asymmetry the scalar stride could not express.
  EXPECT_EQ(t0.back(), 10u * ratio4_bytes + 10u * ratio128_bytes);
  EXPECT_EQ(t1.back(), 11u * ratio4_bytes + 10u * ratio128_bytes);
  EXPECT_EQ(t1.back() - t0.back(), ratio4_bytes);
#ifndef ENABLE_KUNLUN
  // block_size / node_layer_num is divisible here (422400 / 22 == 19200), which is
  // exactly why the legacy scalar path failed silently: the quotient is a clean
  // number that matches no layer's actual size.
  ASSERT_EQ(t0.back() % 22u, 0u);
#endif
  const uint64_t legacy_element_size = t0.back() / 22u;
  EXPECT_NE(legacy_element_size, ratio4_bytes);
  EXPECT_NE(legacy_element_size, ratio128_bytes);
  EXPECT_NE(legacy_element_size, 0u);
}

TEST_F(DeepSeekV4CacheLayoutTest, ZeroRatioLayerOffsetsAllPointToBase) {
  // For compress_ratio == 0, indexer/attention offsets all point to base; swa 由 SWA-cache layout 管理。
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios = {0u, 128u};
  const size_t block_token_num = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  auto idx_offsets = layout.GetKvCacheLayerOffsets(0, "indexer");
  auto attn_offsets = layout.GetKvCacheLayerOffsets(0, "attention");
  EXPECT_EQ(idx_offsets.k_offset, 0u);
  EXPECT_EQ(idx_offsets.v_offset, 0u);
  EXPECT_EQ(attn_offsets.k_offset, 0u);
  EXPECT_EQ(attn_offsets.v_offset, 0u);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "swa"), std::runtime_error);
}

TEST_F(DeepSeekV4CacheLayoutTest, Ratio128LayerIndexerOffsetsEqualBase) {
  // For compress_ratio == 128, indexer offsets should point to the layer base
  // (no indexer cache allocated).
  const uint32_t num_layer = 1;
  std::vector<uint32_t> ratios = {128u};
  const size_t block_token_num = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  auto idx_offsets = layout.GetKvCacheLayerOffsets(0, "indexer");
  auto attn_offsets = layout.GetKvCacheLayerOffsets(0, "attention");

  // No indexer: both indexer offsets equal the layer base (0 for layer 0).
  EXPECT_EQ(idx_offsets.k_offset, 0u);
  EXPECT_EQ(idx_offsets.v_offset, 0u);
  // Attention starts at base (no indexer prefix).
  EXPECT_EQ(attn_offsets.k_offset, 0u);
  EXPECT_EQ(attn_offsets.v_offset, attn_offsets.k_offset);
}

TEST_F(DeepSeekV4CacheLayoutTest, Ratio4LayerAttentionStartsAfterIndexer) {
  // For compress_ratio == 4, attention k_offset must be > indexer k_offset.
  const uint32_t num_layer = 1;
  std::vector<uint32_t> ratios = {4u};
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  auto idx_offsets = layout.GetKvCacheLayerOffsets(0, "indexer");
  auto attn_offsets = layout.GetKvCacheLayerOffsets(0, "attention");

  EXPECT_LT(idx_offsets.k_offset, attn_offsets.k_offset);
  EXPECT_EQ(attn_offsets.k_offset, attn_offsets.v_offset);
}

TEST_F(DeepSeekV4CacheLayoutTest, GetActiveKvCacheTypesReturnsIndexerAndAttention) {
  std::vector<uint32_t> ratios = {4u, 128u};
  auto model_cfg = MakeDsv4ModelConfig(2, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(2);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  auto types = layout.GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
}

TEST_F(DeepSeekV4CacheLayoutTest, OutOfRangeLayerIndexThrows) {
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios(num_layer, 128u);
  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(128, TYPE_FP16);

  DeepSeekV4CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(static_cast<int32_t>(num_layer), "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "attention"), std::runtime_error);
}

TEST_F(DeepSeekV4CacheLayoutTest, MtpLayersContributeNothingToMainKvLayout) {
  // MTP 层 (ratio=0) 在主 KV layout 中 cache_size 为 0, 启用 MTP 不会增大主 KV pool 单 block 大小。
  // 注: SWA pool (DeepSeekV4SwaWithTailCacheLayout) 仍会为 MTP 层分配 swa+tail,
  // 该部分覆盖见 DeepSeekV4SwaWithTailCacheLayoutTest.MtpLayersAddSwaAndTail。
  const uint32_t num_layer = 2;
  const uint32_t nextn_layers = 2;
  const size_t block_token_num = 128;
  std::vector<uint32_t> ratios = {128u, 128u, 0u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  model_cfg->num_nextn_predict_layers = nextn_layers;

  auto pipeline_no_mtp = MakePipelineConfig(num_layer);
  auto pipeline_with_mtp = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CacheLayout layout_no_mtp(*model_cfg, pipeline_no_mtp, runtime_cfg);
  DeepSeekV4CacheLayout layout_with_mtp(*model_cfg, pipeline_with_mtp, runtime_cfg);

  // MTP 层 ratio=0 → cache_size 0 → 启用 MTP 不增大主 KV layout 总大小。
  EXPECT_EQ(layout_with_mtp.GetBlockCacheSize(), layout_no_mtp.GetBlockCacheSize());
}

// ============================================================
// DeepSeekV4SwaWithTailCacheLayout tests (SWA pool 专属 layout)
// ============================================================

class DeepSeekV4SwaWithTailCacheLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV4SwaWithTailCacheLayoutTest, BlockCacheSizeFormulaIsLayerNumTimesPerLayer) {
  // 每层贡献 swa_cache_size + tail_attn_size + tail_indexer_size，公式与 compress_ratio 无关。
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {0u, 128u, 4u};
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4SwaWithTailCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t size_per_head = kv_lora_rank + qk_rope_head_dim;
  const size_t swa_per_layer = size_per_head * GetTypeSize(TYPE_FP16) * block_token_num;
  const size_t tail_per_layer = ExpectedTailPerLayer(size_per_head, index_head_dim);
  EXPECT_EQ(layout.GetBlockCacheSize(), (swa_per_layer + tail_per_layer) * num_layer);
}

TEST_F(DeepSeekV4SwaWithTailCacheLayoutTest, PerLayerOffsetsAreContiguous) {
  // 每层 layout: [swa | tail_attn | tail_indexer], offset 顺序严格递增。
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {0u, 128u, 4u};
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 128;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4SwaWithTailCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t size_per_head = kv_lora_rank + qk_rope_head_dim;
  const size_t swa_size = size_per_head * GetTypeSize(TYPE_FP16) * block_token_num;
  const size_t tail_attn_size = ExpectedTailAttnSize(size_per_head);
  const size_t tail_idx_size = ExpectedTailIndexerSize(index_head_dim);
  const size_t per_layer = swa_size + tail_attn_size + tail_idx_size;

  for (int32_t i = 0; i < static_cast<int32_t>(num_layer); ++i) {
    const size_t layer_base = static_cast<size_t>(i) * per_layer;
    auto swa = layout.GetKvCacheLayerOffsets(i, "swa");
    auto tail_attn = layout.GetKvCacheLayerOffsets(i, "tail_attn");
    auto tail_idx = layout.GetKvCacheLayerOffsets(i, "tail_indexer");
    EXPECT_EQ(swa.k_offset, layer_base) << "layer " << i;
    EXPECT_EQ(swa.v_offset, swa.k_offset) << "layer " << i;
    EXPECT_EQ(tail_attn.k_offset, layer_base + swa_size) << "layer " << i;
    EXPECT_EQ(tail_attn.v_offset, tail_attn.k_offset) << "layer " << i;
    EXPECT_EQ(tail_idx.k_offset, layer_base + swa_size + tail_attn_size) << "layer " << i;
    EXPECT_EQ(tail_idx.v_offset, tail_idx.k_offset) << "layer " << i;
  }
}

TEST_F(DeepSeekV4SwaWithTailCacheLayoutTest, MtpLayersAddSwaAndTail) {
  // 启用 MTP 后 SWA pool 应额外为 MTP 层分配 swa+tail (与主 KV layout 不同, 这里 ratio 不影响 swa+tail 分配)。
  const uint32_t num_layer = 2;
  const uint32_t nextn_layers = 2;
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 128;
  std::vector<uint32_t> ratios = {128u, 128u, 0u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, index_head_dim);
  model_cfg->num_nextn_predict_layers = nextn_layers;

  auto pipeline_no_mtp = MakePipelineConfig(num_layer);
  auto pipeline_with_mtp = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4SwaWithTailCacheLayout layout_no_mtp(*model_cfg, pipeline_no_mtp, runtime_cfg);
  DeepSeekV4SwaWithTailCacheLayout layout_with_mtp(*model_cfg, pipeline_with_mtp, runtime_cfg);

  const size_t size_per_head = kv_lora_rank + qk_rope_head_dim;
  const size_t swa_per_layer = size_per_head * GetTypeSize(TYPE_FP16) * block_token_num;
  const size_t tail_per_layer = ExpectedTailPerLayer(size_per_head, index_head_dim);
  const size_t expected_diff = (swa_per_layer + tail_per_layer) * nextn_layers;
  EXPECT_EQ(layout_with_mtp.GetBlockCacheSize(), layout_no_mtp.GetBlockCacheSize() + expected_diff);
}

TEST_F(DeepSeekV4SwaWithTailCacheLayoutTest, GetActiveKvCacheTypesIsEmpty) {
  // SWA pool 不参与 model_input.cpp 的 PrepareKVCacheBlocks 循环 (MqaSharedAttentionMeta 自己处理),
  // GetActiveKvCacheTypes 必须返回空。
  std::vector<uint32_t> ratios = {4u, 128u};
  auto model_cfg = MakeDsv4ModelConfig(2, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(2);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);
  DeepSeekV4SwaWithTailCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_TRUE(layout.GetActiveKvCacheTypes().empty());
}

TEST_F(DeepSeekV4SwaWithTailCacheLayoutTest, UnsupportedKvCacheTypeOrIndexThrows) {
  std::vector<uint32_t> ratios = {4u, 128u};
  auto model_cfg = MakeDsv4ModelConfig(2, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(2);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);
  DeepSeekV4SwaWithTailCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  // 不支持的 kv_cache_type 必须 throw (避免静默走错 layout)。
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "indexer"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "attention"), std::runtime_error);
  // layer_index 越界必须 throw。
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(2, "swa"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "swa"), std::runtime_error);
}

// ============================================================
// DeepSeekV4CompressorStateLayout tests
// ============================================================

class DeepSeekV4CompressorStateLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV4CompressorStateLayoutTest, BlockCompressRatio0GivesZeroForRatio0Layers) {
  // block_compress_ratio == 0: layers with layer_compress_ratio == 0 match, but their
  // contribution is coff * 0 * 2 * head_dim * sizeof(bf16) = 0.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 4u, 128u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/0u, false);

  // Layers 0 and 3 have ratio==0, match block_compress_ratio==0, but contribute 0 bytes.
  EXPECT_EQ(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, BlockCompressRatio4OnlyActivatesRatio4Layers) {
  // block_compress_ratio == 4: only layers with layer_compress_ratio == 4 are allocated.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 4u, 128u, 4u};
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/4u, false);

  // Layers 1 and 3 have ratio==4; layers 0 and 2 are inactive.
  // coff = 1 + (4==4) = 2; per active layer: 2 * 4 * 2 * head_dim * sizeof(bf16)
  const size_t head_dim = kv_lora_rank + qk_rope_head_dim;
  const size_t per_layer = 2u * 4u * 2u * head_dim * GetTypeSize(TYPE_BF16);
  EXPECT_EQ(layout.GetBlockCacheSize(), per_layer * 2);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, BlockCompressRatio128OnlyActivatesRatio128Layers) {
  // block_compress_ratio == 128: only layers with layer_compress_ratio == 128 are allocated.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {128u, 4u, 128u, 0u};
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/128u, false);

  // Layers 0 and 2 have ratio==128; layers 1 and 3 are inactive.
  // coff = 1 + (128==4) = 1; per active layer: 1 * 128 * 2 * head_dim * sizeof(bf16)
  const size_t head_dim = kv_lora_rank + qk_rope_head_dim;
  const size_t per_layer = 1u * 128u * 2u * head_dim * GetTypeSize(TYPE_BF16);
  EXPECT_EQ(layout.GetBlockCacheSize(), per_layer * 2);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, AllInactiveLayersGivesZeroBlockSize) {
  // block_compress_ratio == 4 but no layer has ratio==4: block size must be 0.
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {0u, 128u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/4u, false);
  EXPECT_EQ(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, KvShareSameOffsetMlaProperty) {
  // K and V must share the same offset (MLA property).
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {4u, 4u, 128u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/4u, false);

  for (int32_t i = 0; i < static_cast<int32_t>(num_layer); ++i) {
    auto offsets = layout.GetKvCacheLayerOffsets(i, "attention");
    EXPECT_EQ(offsets.k_offset, offsets.v_offset) << "K and V must share offset at layer " << i;
  }
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, InactiveLayerOffsetEqualsActiveLayerBase) {
  // Inactive layers use offset 0 as a safe placeholder (they are never accessed by the compressor).
  // Active layers get monotonically increasing offsets based on preceding active layers.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 4u, 128u, 4u};
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, kv_lora_rank, qk_rope_head_dim, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  // block_compress_ratio == 4: layers 1 and 3 are active; layers 0 and 2 are inactive.
  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/4u, false);

  // coff=2, per active layer: 2 * 4 * 2 * (kv_lora_rank + qk_rope_head_dim) * sizeof(fp32)
  const size_t head_dim = kv_lora_rank + qk_rope_head_dim;
  const size_t per_layer = 2u * 4u * 2u * head_dim * GetTypeSize(TYPE_BF16);

  // Layer 0 (inactive): offset == 0 (safe placeholder, not accessed)
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  // Layer 1 (active): offset == 0 (first active layer)
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, 0u);
  // Layer 2 (inactive): offset == 0 (safe placeholder, not accessed)
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "attention").k_offset, 0u);
  // Layer 3 (active): offset == per_layer (second active layer)
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "attention").k_offset, per_layer);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, GetActiveKvCacheTypesReturnsAttention) {
  std::vector<uint32_t> ratios = {4u, 128u};
  auto model_cfg = MakeDsv4ModelConfig(2, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(2);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/4u, false);
  auto types = layout.GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0], "attention");
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, OutOfRangeLayerIndexThrows) {
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios(num_layer, 4u);
  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, /*block_compress_ratio=*/4u, false);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(static_cast<int32_t>(num_layer), "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "attention"), std::runtime_error);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, DefaultInitializeUsesRatio0) {
  // The no-arg Initialize() override delegates to block_compress_ratio == 0, is_in_indexer == false.
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {0u, 4u, 128u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  // Construct via the base Initialize() path (block_compress_ratio defaults to 0).
  DeepSeekV4CompressorStateLayout layout;
  layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg);

  // block_compress_ratio=0: only layers with layer_compress_ratio==0 match (layer 0).
  // But contribution is coff * 0 * ... = 0. So total = 0.
  EXPECT_EQ(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DeepSeekV4CompressorStateLayoutTest, MtpLayersBeyondMainLayersAreInactive) {
  // MTP layers have compress_ratio == 0, so with block_compress_ratio == 4
  // those MTP layers are inactive and don't add to block size.
  const uint32_t num_layer = 2;
  const uint32_t nextn_layers = 2;
  // Pad ratios to cover MTP layers (they get ratio=0).
  std::vector<uint32_t> ratios = {4u, 4u, 0u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  model_cfg->num_nextn_predict_layers = nextn_layers;

  auto pipeline_no_mtp = MakePipelineConfig(num_layer);
  auto pipeline_with_mtp = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout_no_mtp(*model_cfg, pipeline_no_mtp, runtime_cfg, /*block_compress_ratio=*/4u,
                                                false);
  DeepSeekV4CompressorStateLayout layout_with_mtp(*model_cfg, pipeline_with_mtp, runtime_cfg,
                                                  /*block_compress_ratio=*/4u, false);

  // MTP layers have ratio==0, so they are inactive for block_compress_ratio==4.
  EXPECT_EQ(layout_no_mtp.GetBlockCacheSize(), layout_with_mtp.GetBlockCacheSize());
}

// ComputeC4SlotNum / ComputeC128SlotNum: the test env doesn't enable spec
// decode (GetDecodeTokenNumThreshold() defaults to 1), so both must return
// their non-spec base values.
TEST(DeepSeekV4CompressorSlotNumTest, NonSpecDecodeReturnsBaseValues) {
  EXPECT_EQ(GetDecodeTokenNumThreshold(), 1u);
  EXPECT_EQ(ComputeC4SlotNum(), 2u);
  EXPECT_EQ(ComputeC128SlotNum(), 1u);
}

// ============================================================
// DeepSeekV4CompressorStateLayout (indexer mode) tests
// ============================================================

class DeepSeekV4CompressorIndexerStateLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, OnlyRatio4LayersAllocateIndexerCache) {
  // Only layers with compress_ratio == 4 should contribute to the block cache size.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 4u, 128u, 4u};
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);

  // coff = 2 (since block_compress_ratio==4), compress_ratio=4, head_dim=index_head_dim
  // Per active layer: coff * compress_ratio * 2 * head_dim * sizeof(bf16) = 2 * 4 * 2 * 256 * 2 = 8192
  const size_t per_active_layer = 2u * 4u * 2u * index_head_dim * GetTypeSize(TYPE_BF16);
  // Layers 1 and 3 are active (ratio==4), so total = per_active_layer * 2
  EXPECT_EQ(layout.GetBlockCacheSize(), per_active_layer * 2);
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, NoRatio4LayersGivesZeroBlockSize) {
  // No layer has compress_ratio == 4: block size must be 0.
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {0u, 128u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);
  EXPECT_EQ(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, KvOffsetsShareSameOffset) {
  // For indexer mode (MLA property), k_offset == v_offset for all layers.
  const uint32_t num_layer = 1;
  std::vector<uint32_t> ratios = {4u};
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);

  auto offsets = layout.GetKvCacheLayerOffsets(0, "attention");
  EXPECT_EQ(offsets.k_offset, offsets.v_offset) << "MLA property: key and value share the same offset";
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, InactiveLayerKvOffsetsAreEqual) {
  // For an inactive layer (ratio != 4), k_offset == v_offset (no allocation).
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios = {128u, 4u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);

  // Layer 0 (ratio==128): inactive → k_offset == v_offset == 0
  auto offsets = layout.GetKvCacheLayerOffsets(0, "attention");
  EXPECT_EQ(offsets.k_offset, offsets.v_offset);
  EXPECT_EQ(offsets.k_offset, 0u);
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, OffsetLayoutMatchesManualCalculation) {
  // Verify exact offset values for a mixed-ratio configuration.
  // ratios = {0, 4, 128, 4}
  // coff=2 (block_compress_ratio==4), head_dim=index_head_dim=256
  // Per active layer: 2 * 4 * 2 * 256 * 2 = 8192 bytes
  //   Layer 0 (ratio=0):   inactive; offset=0 (safe placeholder)
  //   Layer 1 (ratio=4):   active;   offset=0; next_base = 8192
  //   Layer 2 (ratio=128): inactive; offset=0 (safe placeholder)
  //   Layer 3 (ratio=4):   active;   offset=8192
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {0u, 4u, 128u, 4u};
  const uint32_t index_head_dim = 256;
  const size_t block_token_num = 16;

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);

  const size_t per_active_layer = 2u * 4u * 2u * index_head_dim * GetTypeSize(TYPE_BF16);

  // Layer 0 (inactive): offset=0 (safe placeholder, never accessed)
  {
    auto off = layout.GetKvCacheLayerOffsets(0, "attention");
    EXPECT_EQ(off.k_offset, 0u);
    EXPECT_EQ(off.v_offset, 0u);
  }
  // Layer 1 (active, first): offset=0
  {
    auto off = layout.GetKvCacheLayerOffsets(1, "attention");
    EXPECT_EQ(off.k_offset, 0u);
    EXPECT_EQ(off.v_offset, 0u);
  }
  // Layer 2 (inactive): offset=0 (safe placeholder, never accessed)
  {
    auto off = layout.GetKvCacheLayerOffsets(2, "attention");
    EXPECT_EQ(off.k_offset, 0u);
    EXPECT_EQ(off.v_offset, 0u);
  }
  // Layer 3 (active, second): offset=per_active_layer
  {
    auto off = layout.GetKvCacheLayerOffsets(3, "attention");
    EXPECT_EQ(off.k_offset, per_active_layer);
    EXPECT_EQ(off.v_offset, per_active_layer);
  }
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, GetActiveKvCacheTypesReturnsAttention) {
  std::vector<uint32_t> ratios = {4u, 128u};
  auto model_cfg = MakeDsv4ModelConfig(2, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(2);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);
  auto types = layout.GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0], "attention");
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, OutOfRangeLayerIndexThrows) {
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios(num_layer, 4u);
  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg, 4u, true);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(static_cast<int32_t>(num_layer), "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "attention"), std::runtime_error);
}

TEST_F(DeepSeekV4CompressorIndexerStateLayoutTest, MtpLayersBeyondMainLayersAreInactive) {
  // MTP layers have compress_ratio == 0, so with block_compress_ratio == 4
  // those MTP layers are inactive and don't add to block size.
  const uint32_t num_layer = 2;
  const uint32_t nextn_layers = 2;
  // Pad ratios to cover MTP layers (they get ratio=0).
  std::vector<uint32_t> ratios = {4u, 4u, 0u, 0u};

  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  model_cfg->num_nextn_predict_layers = nextn_layers;

  auto pipeline_no_mtp = MakePipelineConfig(num_layer);
  auto pipeline_with_mtp = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV4CompressorStateLayout layout_no_mtp(*model_cfg, pipeline_no_mtp, runtime_cfg, 4u, true);
  DeepSeekV4CompressorStateLayout layout_with_mtp(*model_cfg, pipeline_with_mtp, runtime_cfg, 4u, true);

  // MTP layers have ratio==0, so they are inactive; block size must be the same.
  EXPECT_EQ(layout_no_mtp.GetBlockCacheSize(), layout_with_mtp.GetBlockCacheSize());
}

// ============================================================
// DeepSeekV41CompressorStateLayout tests
// ============================================================

class DeepSeekV41CompressorStateLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV41CompressorStateLayoutTest, OnlyRatio2LayersAreActive) {
  // Ring row (c2.cu): | kv (head_dim) | score (head_dim) | in the state dtype.
  // The layout covers ONE ring row; head_dim = 576; BF16 state.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {1u, 2u, 0u, 2u};

  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{1u, 3u}, {});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t head_dim = 576;
  const size_t per_layer = 2 * head_dim * GetTypeSize(TYPE_BF16);
  EXPECT_EQ(layout.GetBlockCacheSize(), 2u * per_layer);

  // Layers 1 and 3 (ratio 2) are active; layer 1 at base, layer 3 after layer 1's segment.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "attention").k_offset, per_layer);
  // Inactive layers (ratio 1 C1 / ratio 0) get the 0 placeholder.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "attention").k_offset, 0u);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, RingWidthIsTwoWithoutSpeculation) {
  // The ring width (slot_num) is derived from the decode token threshold by
  // ComputeC2RingSize; the layout itself is ring-width agnostic. The test env
  // has no MTP config, so the threshold is 1 and the ring is 2.
  EXPECT_EQ(ComputeC2RingSize(), 2u);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, BlockSizeScalesWithStateDtype) {
  // One ring row is | kv (head_dim) | score (head_dim) | in the compressor
  // state dtype, so the block size scales with sizeof(state_dtype).
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios = {2u, 2u};

  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u, 1u}, {});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout_bf16(*model_cfg, pipeline_cfg, runtime_cfg);
  const size_t head_dim = 576;
  EXPECT_EQ(layout_bf16.GetBlockCacheSize(), 2 * head_dim * GetTypeSize(TYPE_BF16) * num_layer);

  runtime_cfg.compressor_config.state_dtype = TYPE_FP32;
  DeepSeekV41CompressorStateLayout layout_fp32(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_EQ(layout_fp32.GetBlockCacheSize(), 2 * head_dim * GetTypeSize(TYPE_FP32) * num_layer);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, AllInactiveLayersGivesZeroBlockSize) {
  // No ratio-2 layer: no layer owns ring state, block size must be 0.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {1u, 1u, 0u, 0u};

  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u, 1u}, {});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_EQ(layout.GetBlockCacheSize(), 0u);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, KvShareSameOffsetAndActiveTypes) {
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios = {2u, 2u};

  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u, 1u}, {});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  // MLA property: K and V share the same offset.
  for (uint32_t layer = 0; layer < num_layer; ++layer) {
    auto offsets = layout.GetKvCacheLayerOffsets(layer, "attention");
    EXPECT_EQ(offsets.k_offset, offsets.v_offset);
  }

  auto types = layout.GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0], "attention");
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, OutOfRangeLayerIndexThrows) {
  const uint32_t num_layer = 2;
  std::vector<uint32_t> ratios = {2u, 2u};

  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u}, {});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(num_layer, "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "attention"), std::runtime_error);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, MtpRatio2LayersContribute) {
  // A ratio-2 MTP layer appended after the main layers also owns ring state.
  const uint32_t num_layer = 4;
  const uint32_t nextn_layers = 1;
  std::vector<uint32_t> ratios = {2u, 1u, 2u, 0u, 2u};  // last entry covers the MTP layer

  // kv_source covers exactly the ratio-2 layers (main 0, 2 and MTP 4);
  // num_layer stays at 4 so the pipeline MTP detection still applies.
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u, 2u, 4u}, {});
  model_cfg->num_nextn_predict_layers = nextn_layers;

  auto pipeline_no_mtp = MakePipelineConfig(num_layer);
  auto pipeline_with_mtp = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout_no_mtp(*model_cfg, pipeline_no_mtp, runtime_cfg);
  DeepSeekV41CompressorStateLayout layout_with_mtp(*model_cfg, pipeline_with_mtp, runtime_cfg);

  // Without MTP: layers 0 and 2 active. With MTP: + 1 ratio-2 MTP layer.
  const size_t per_layer = 2 * 576 * GetTypeSize(TYPE_BF16);
  EXPECT_EQ(layout_no_mtp.GetBlockCacheSize(), 2u * per_layer);
  EXPECT_EQ(layout_with_mtp.GetBlockCacheSize(), 3u * per_layer);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, NonKvSourceRatio2LayersAreInactive) {
  // Only kv-source ratio-2 layers own ring state (CompressorV41 is created on
  // kv-source layers only); non-kv-source ratio-2 layers take no space.
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {2u, 2u, 1u, 2u};

  // Only layer 1 is kv-source among the ratio-2 layers {0, 1, 3}.
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{1u}, /*index_source=*/{0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t head_dim = 576;
  const size_t per_layer = 2 * head_dim * GetTypeSize(TYPE_BF16);
  EXPECT_EQ(layout.GetBlockCacheSize(), per_layer);

  // The kv-source ratio-2 layer owns the only ring row.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, 0u);
  // Non-kv-source ratio-2 layers get the 0 placeholder.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(3, "attention").k_offset, 0u);
  // Ratio-1 layer: inactive either way.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "attention").k_offset, 0u);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, RejectsCompressRatiosShorterThanGlobalLayerRange) {
  auto model_cfg = MakeDsv41ModelConfig(4, {}, {2u, 3u}, {});
  auto pipeline_cfg = MakePipelineConfig(4);
  auto runtime_cfg = MakeMlaRuntimeConfig();
  DeepSeekV41CompressorStateLayout layout;

  EXPECT_THROW(layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg), std::runtime_error);
  model_cfg->dsv4_attn_config.compress_ratios = {1u, 1u, 2u};
  pipeline_cfg.lower_layer_idx = 2;
  EXPECT_THROW(layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg), std::runtime_error);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, RequiresCompressRatiosForMtpLayers) {
  auto model_cfg = MakeDsv41ModelConfig(2, {1u, 2u}, {1u}, {});
  auto pipeline_cfg = MakePipelineConfigWithMtp(2, 1);
  pipeline_cfg.lower_layer_idx = 1;
  auto runtime_cfg = MakeMlaRuntimeConfig();
  DeepSeekV41CompressorStateLayout layout;

  EXPECT_THROW(layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg), std::runtime_error);
}

TEST_F(DeepSeekV41CompressorStateLayoutTest, AcceptsGlobalLayerRangeEndingAtCompressRatiosSize) {
  auto model_cfg = MakeDsv41ModelConfig(2, {1u, 2u, 2u}, {1u, 2u}, {});
  auto pipeline_cfg = MakePipelineConfigWithMtp(2, 1);
  pipeline_cfg.lower_layer_idx = 1;
  auto runtime_cfg = MakeMlaRuntimeConfig();
  runtime_cfg.compressor_config.state_dtype = TYPE_FP32;
  DeepSeekV41CompressorStateLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t layer_state_size = 2 * model_cfg->size_per_head * GetTypeSize(TYPE_FP32);
  EXPECT_EQ(layout.GetLayerNumPerBlock(), 2u);
  EXPECT_EQ(layout.GetBlockCacheSize(), 2 * layer_state_size);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, layer_state_size);
}

// ============================================================
// DeepSeekV41CacheLayout tests
// ============================================================

class DeepSeekV41CacheLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV41CacheLayoutTest, SourceLayerAllocatesIndexerAndAttention) {
  // A kv-source ratio-1 layer allocates [indexer | attention],
  // both sized for block_token_num (uncompressed) entries.
  const uint32_t num_layer = 1;
  const size_t block_token_num = 64;
  const uint32_t kv_lora_rank = 512;
  const uint32_t qk_rope_head_dim = 64;
  const uint32_t index_head_dim = 256;
  constexpr size_t QUANT_BLOCK_SIZE = 128;

  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u}, /*kv_source=*/{0u}, /*index_source=*/{0u}, kv_lora_rank,
                                        qk_rope_head_dim, index_head_dim);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t indexer_key_bytes = index_head_dim * GetTypeSize(kIndexerKeyType) * block_token_num;
  const size_t indexer_value_bytes = index_head_dim / QUANT_BLOCK_SIZE * kIndexerScaleBytes * block_token_num;
  const size_t indexer_size = indexer_key_bytes + indexer_value_bytes;
  const size_t attn_size = (kv_lora_rank + qk_rope_head_dim) * GetTypeSize(TYPE_FP16) * block_token_num;

  EXPECT_EQ(layout.GetBlockCacheSize(), indexer_size + attn_size);

  auto idx = layout.GetKvCacheLayerOffsets(0, "indexer");
  auto attn = layout.GetKvCacheLayerOffsets(0, "attention");
  EXPECT_EQ(idx.k_offset, 0u);
  EXPECT_EQ(idx.v_offset, indexer_key_bytes);
  EXPECT_EQ(attn.k_offset, indexer_size);
  EXPECT_EQ(attn.v_offset, attn.k_offset);
}

TEST_F(DeepSeekV41CacheLayoutTest, Ratio2SourceLayerSizesAreHalved) {
  // A ratio-2 source layer holds block_token_num / 2 entries per region.
  const uint32_t num_layer = 1;
  const size_t block_token_num = 64;

  auto model_cfg = MakeDsv41ModelConfig(num_layer, {2u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t compressed = block_token_num / 2;
  const size_t indexer_size = (256 * GetTypeSize(kIndexerKeyType) + 256 / 128 * kIndexerScaleBytes) * compressed;
  const size_t attn_size = 576 * GetTypeSize(TYPE_FP16) * compressed;

  EXPECT_EQ(layout.GetBlockCacheSize(), indexer_size + attn_size);
}

TEST_F(DeepSeekV41CacheLayoutTest, NonSourceLayersReuseSourceLayerRegions) {
  // Only kv-source layers store cache; all other layers reuse the previous
  // layer's offsets. index-source alone does not allocate anything.
  // L0 (ratio 1, kv-source) owns [indexer | attention].
  // L1 (ratio 1, non-source) reuses L0's regions (offsets alias, size 0).
  // L2 (ratio 2, kv-source) owns fresh half-size [indexer | attention] regions.
  // L3 (ratio 1, index-source only, non-kv-source) reuses L2's regions.
  const uint32_t num_layer = 4;
  const size_t block_token_num = 64;
  const size_t size_per_head = 576;
  constexpr size_t QUANT_BLOCK_SIZE = 128;
  const size_t index_head_dim = 256;

  std::vector<uint32_t> ratios = {1u, 1u, 2u, 1u};
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u, 2u}, /*index_source=*/{0u, 3u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  // L0 region sizes (ratio 1: full block).
  const size_t indexer_key_bytes = index_head_dim * GetTypeSize(kIndexerKeyType) * block_token_num;
  const size_t indexer_size =
      (index_head_dim * GetTypeSize(kIndexerKeyType) + index_head_dim / QUANT_BLOCK_SIZE * kIndexerScaleBytes) *
      block_token_num;
  const size_t attn_full = size_per_head * GetTypeSize(TYPE_FP16) * block_token_num;
  const size_t layer0_size = indexer_size + attn_full;
  // L2 region sizes (ratio 2: half block).
  const size_t indexer_key_bytes_half = index_head_dim * GetTypeSize(kIndexerKeyType) * (block_token_num / 2);
  const size_t indexer_size_half =
      (index_head_dim * GetTypeSize(kIndexerKeyType) + index_head_dim / QUANT_BLOCK_SIZE * kIndexerScaleBytes) *
      (block_token_num / 2);
  const size_t attn_half = size_per_head * GetTypeSize(TYPE_FP16) * (block_token_num / 2);
  const size_t layer2_size = indexer_size_half + attn_half;

  EXPECT_EQ(layout.GetBlockCacheSize(), layer0_size + layer2_size);

  // L0: kv-source, owns both regions.
  {
    auto idx = layout.GetKvCacheLayerOffsets(0, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(0, "attention");
    EXPECT_EQ(idx.k_offset, 0u);
    EXPECT_EQ(idx.v_offset, indexer_key_bytes);
    EXPECT_EQ(attn.k_offset, indexer_size);
    EXPECT_EQ(attn.v_offset, attn.k_offset);
  }
  // L1: non-source, aliases L0's offsets.
  {
    auto idx = layout.GetKvCacheLayerOffsets(1, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(1, "attention");
    EXPECT_EQ(idx.k_offset, 0u);
    EXPECT_EQ(idx.v_offset, indexer_key_bytes);
    EXPECT_EQ(attn.k_offset, indexer_size);
    EXPECT_EQ(attn.v_offset, attn.k_offset);
  }
  // L2: kv-source, owns fresh indexer+attention regions at its base.
  {
    auto idx = layout.GetKvCacheLayerOffsets(2, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(2, "attention");
    EXPECT_EQ(idx.k_offset, layer0_size);
    EXPECT_EQ(idx.v_offset, layer0_size + indexer_key_bytes_half);
    EXPECT_EQ(attn.k_offset, layer0_size + indexer_size_half);
    EXPECT_EQ(attn.v_offset, attn.k_offset);
  }
  // L3: index-source only (non-kv-source), aliases L2's offsets.
  {
    auto idx = layout.GetKvCacheLayerOffsets(3, "indexer");
    auto attn = layout.GetKvCacheLayerOffsets(3, "attention");
    EXPECT_EQ(idx.k_offset, layer0_size);
    EXPECT_EQ(idx.v_offset, layer0_size + indexer_key_bytes_half);
    EXPECT_EQ(attn.k_offset, layer0_size + indexer_size_half);
    EXPECT_EQ(attn.v_offset, attn.k_offset);
  }
}

TEST_F(DeepSeekV41CacheLayoutTest, NextnRatioZeroLayerOffsetsPointToBase) {
  // MTP (ratio 0) layers take no main-KV footprint; their offsets point to the
  // layer base (V4 convention; these layers only access the SWA pool).
  const uint32_t num_layer = 1;
  const uint32_t nextn_layers = 1;
  const size_t block_token_num = 64;

  // ratios: 1 main layer + 1 ratio-0 MTP layer.
  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 0u}, {0u}, {0u});
  model_cfg->num_nextn_predict_layers = nextn_layers;
  auto pipeline_cfg = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t indexer_size = (256 * GetTypeSize(kIndexerKeyType) + 256 / 128 * kIndexerScaleBytes) * block_token_num;
  const size_t layer0_size = indexer_size + 576 * GetTypeSize(TYPE_FP16) * block_token_num;

  // Only the main layer allocates; the MTP layer adds nothing.
  EXPECT_EQ(layout.GetBlockCacheSize(), layer0_size);

  auto idx = layout.GetKvCacheLayerOffsets(1, "indexer");
  auto attn = layout.GetKvCacheLayerOffsets(1, "attention");
  EXPECT_EQ(idx.k_offset, layer0_size);
  EXPECT_EQ(idx.v_offset, layer0_size);
  EXPECT_EQ(attn.k_offset, layer0_size);
  EXPECT_EQ(attn.v_offset, layer0_size);
}

#ifdef ENABLE_KUNLUN
TEST_F(DeepSeekV41CacheLayoutTest, Bf16IndexerRequiresAlignedBlocksAndPreservesSourceAliases) {
  auto model_cfg = MakeDsv41ModelConfig(3, {2u, 2u, 1u}, {0u, 2u}, {0u, 1u},
                                        /*kv_lora_rank=*/448, /*rope_dim=*/64, /*index_head_dim=*/128);
  auto runtime_cfg = MakeMlaRuntimeConfig(/*block_token_num=*/4, TYPE_BF16);
  // Two BF16 indexer rows occupy 512 bytes, which must be rejected instead of padded.
  EXPECT_THROW(DeepSeekV41CacheLayout(*model_cfg, MakePipelineConfig(3), runtime_cfg), std::runtime_error);

  runtime_cfg.attn_backend_config.block_token_num = 8;
  DeepSeekV41CacheLayout layout(*model_cfg, MakePipelineConfig(3), runtime_cfg);

  // Four BF16 indexer rows occupy exactly 1024 bytes.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "indexer").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "indexer").v_offset, 1024u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(0, "attention").k_offset, 1024u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "indexer").k_offset, 0u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "indexer").v_offset, 1024u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(1, "attention").k_offset, 1024u);

  // The next source owns eight BF16 indexer rows and eight BF16 attention rows.
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "indexer").k_offset, 5120u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "indexer").v_offset, 7168u);
  EXPECT_EQ(layout.GetKvCacheLayerOffsets(2, "attention").k_offset, 7168u);
  EXPECT_EQ(layout.GetBlockCacheSize(), 15360u);
}
#endif

// pd_v2 addresses a V4.1 block through this table: kv-source layers own bytes, while
// non-source and ratio-0 layers must report a zero-size entry so they are skipped
// instead of being copied with a uniform stride into a neighbour's region.
TEST_F(DeepSeekV41CacheLayoutTest, GetLayerBaseOffsetsGivesZeroSizeToNonSourceLayers) {
  const uint32_t num_layer = 5;
  const uint32_t nextn_layers = 1;
  // L0 ratio 0, L1 ratio 2 source, L2 ratio 2 non-source, L3 ratio 1 source,
  // L4 ratio 1 non-source, L5 ratio 0 MTP.
  std::vector<uint32_t> ratios = {0u, 2u, 2u, 1u, 1u, 0u};
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{1u, 3u}, /*index_source=*/{1u, 3u});
  model_cfg->num_nextn_predict_layers = nextn_layers;
  auto pipeline_cfg = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  const std::vector<uint64_t> table = layout.GetLayerBaseOffsets();

  ASSERT_EQ(table.size(), num_layer + nextn_layers + 1u);
  EXPECT_EQ(table.front(), 0u);
  EXPECT_EQ(table.back(), layout.GetBlockCacheSize());
  for (size_t i = 1; i < table.size(); ++i) {
    EXPECT_GE(table[i], table[i - 1]) << "table must be monotonic at " << i;
  }
  const uint64_t ratio2_size = table[2] - table[1];
  const uint64_t ratio1_size = table[4] - table[3];
  EXPECT_EQ(table[1] - table[0], 0u) << "ratio 0 layer caches nothing";
  EXPECT_GT(ratio2_size, 0u) << "ratio 2 source layer owns indexer + attention";
  EXPECT_EQ(table[3] - table[2], 0u) << "non-source layer aliases the source layer";
  EXPECT_EQ(ratio1_size, 2 * ratio2_size) << "ratio 1 keeps twice the entries of ratio 2";
  EXPECT_EQ(table[5] - table[4], 0u) << "non-source layer aliases the source layer";
  EXPECT_EQ(table[6] - table[5], 0u) << "ratio 0 MTP layer caches nothing";
  EXPECT_EQ(layout.GetBlockCacheSize(), ratio2_size + ratio1_size);
  // The source layers' own regions start at their table entries.
  EXPECT_EQ(table[1], layout.GetKvCacheLayerOffsets(1, "indexer").k_offset);
  EXPECT_EQ(table[3], layout.GetKvCacheLayerOffsets(3, "indexer").k_offset);
}

// pd_v2 registers one table per PP stage, and create_block_manager rejects a table whose size
// is not this NODE's layer count + 1. A stage that holds only part of the model must therefore
// describe only its own layers, starting at 0 — not the whole model's.
TEST_F(DeepSeekV41CacheLayoutTest, GetLayerBaseOffsetsCoversOnlyThisPpStage) {
  const uint32_t num_layer = 8;
  const uint32_t nextn_layers = 1;
  // ratio 0 at the ends; kv-source layers 1 and 5 put one source in each stage.
  std::vector<uint32_t> ratios = {0u, 2u, 2u, 2u, 1u, 1u, 1u, 1u, 0u};
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{1u, 5u}, /*index_source=*/{1u, 5u});
  model_cfg->num_nextn_predict_layers = nextn_layers;
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  // stage 0: main layers [0,3], no MTP.
  PipelineConfig stage0_cfg;
  stage0_cfg.lower_layer_idx = 0;
  stage0_cfg.upper_layer_idx = 3;
  stage0_cfg.lower_nextn_layer_idx = -1;
  stage0_cfg.upper_nextn_layer_idx = -1;
  // stage 1: main layers [4,7] plus the MTP layer 8.
  PipelineConfig stage1_cfg;
  stage1_cfg.lower_layer_idx = 4;
  stage1_cfg.upper_layer_idx = 7;
  stage1_cfg.lower_nextn_layer_idx = 8;
  stage1_cfg.upper_nextn_layer_idx = 8;

  DeepSeekV41CacheLayout stage0(*model_cfg, stage0_cfg, runtime_cfg);
  DeepSeekV41CacheLayout stage1(*model_cfg, stage1_cfg, runtime_cfg);
  const std::vector<uint64_t> t0 = stage0.GetLayerBaseOffsets();
  const std::vector<uint64_t> t1 = stage1.GetLayerBaseOffsets();

  // Node-local layer counts: stage 0 holds 4 layers, stage 1 holds 4 + 1 MTP.
  ASSERT_EQ(t0.size(), 4u + 1u);
  ASSERT_EQ(t1.size(), 5u + 1u);
  EXPECT_EQ(t0.front(), 0u) << "each stage's table is relative to its own block";
  EXPECT_EQ(t1.front(), 0u);
  EXPECT_EQ(t0.back(), stage0.GetBlockCacheSize());
  EXPECT_EQ(t1.back(), stage1.GetBlockCacheSize());
  // Each stage owns exactly one kv-source layer, and only that layer takes bytes.
  EXPECT_EQ(t0[1] - t0[0], 0u) << "L0 ratio 0 caches nothing";
  EXPECT_GT(t0[2] - t0[1], 0u) << "L1 is this stage's kv-source layer";
  EXPECT_GT(t1[2] - t1[1], 0u) << "L5 is this stage's kv-source layer";
  EXPECT_EQ(t1.back() - t1[t1.size() - 2], 0u) << "the MTP layer caches nothing";
}

// The contract makes an EMPTY vector the "no table, fall back to the uniform stride" sentinel.
// A not-yet-initialized layout has no per-layer information, so it must return exactly that --
// a one-element table would read as a real (but wrong-sized) table to a caller checking empty().
TEST_F(DeepSeekV41CacheLayoutTest, GetLayerBaseOffsetsIsEmptyBeforeInitialize) {
  DeepSeekV41CacheLayout layout;
  EXPECT_TRUE(layout.GetLayerBaseOffsets().empty());
}

TEST_F(DeepSeekV41CacheLayoutTest, GetActiveKvCacheTypesReturnsIndexerAndAttention) {
  const uint32_t num_layer = 2;
  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 1u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  auto types = layout.GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
}

TEST_F(DeepSeekV41CacheLayoutTest, InvalidLayerIndexThrows) {
  const uint32_t num_layer = 2;
  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 1u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  EXPECT_THROW(layout.GetKvCacheLayerOffsets(static_cast<int32_t>(num_layer), "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "indexer"), std::runtime_error);
}

TEST_F(DeepSeekV41CacheLayoutTest, InvalidKvCacheTypeThrows) {
  // Only "indexer" and "attention" are valid kv_cache_types for the main kv-cache layout.
  const uint32_t num_layer = 2;
  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 1u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41CacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "swa"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "tail_attn"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "tail_indexer"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "unknown"), std::runtime_error);
}

// ============================================================
// DeepSeekV41SwaCacheLayout tests
// ============================================================

class DeepSeekV41SwaCacheLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV41SwaCacheLayoutTest, BlockCacheSizeIsUniformPerLayer) {
  // Every layer — source or not, MTP included — holds one full-size MLA swa
  // region; the block size is simply swa_size * layer_num.
  const uint32_t num_layer = 4;
  const size_t block_token_num = 64;

  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 2u, 0u, 1u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV41SwaCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t per_layer = 576 * GetTypeSize(TYPE_FP16) * block_token_num;
  EXPECT_EQ(layout.GetBlockCacheSize(), per_layer * num_layer);
}

TEST_F(DeepSeekV41SwaCacheLayoutTest, PerLayerOffsetsWithMtp) {
  // MTP layers get a swa region too (uniform stride addressing).
  const uint32_t num_layer = 2;
  const uint32_t nextn_layers = 1;
  const size_t block_token_num = 64;

  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 2u, 0u}, {0u}, {0u});
  model_cfg->num_nextn_predict_layers = nextn_layers;
  auto pipeline_cfg = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, TYPE_FP16);

  DeepSeekV41SwaCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  const size_t per_layer = 576 * GetTypeSize(TYPE_FP16) * block_token_num;
  EXPECT_EQ(layout.GetBlockCacheSize(), per_layer * (num_layer + nextn_layers));

  for (uint32_t layer = 0; layer < num_layer + nextn_layers; ++layer) {
    auto swa = layout.GetKvCacheLayerOffsets(layer, "swa");
    EXPECT_EQ(swa.k_offset, per_layer * layer);
    EXPECT_EQ(swa.v_offset, per_layer * layer);  // MLA: K/V share offset
  }
}

TEST_F(DeepSeekV41SwaCacheLayoutTest, TailAndInvalidTypesThrow) {
  // V4.1 has no tail regions; only "swa" is a valid kv_cache_type.
  const uint32_t num_layer = 2;
  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 1u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41SwaCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);

  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "tail_attn"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "tail_indexer"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(0, "attention"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(static_cast<int32_t>(num_layer), "swa"), std::runtime_error);
  EXPECT_THROW(layout.GetKvCacheLayerOffsets(-1, "swa"), std::runtime_error);
}

TEST_F(DeepSeekV41SwaCacheLayoutTest, GetActiveKvCacheTypesIsEmpty) {
  // The SWA pool does not participate in PrepareKVCacheBlocks.
  const uint32_t num_layer = 2;
  auto model_cfg = MakeDsv41ModelConfig(num_layer, {1u, 1u}, {0u}, {0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41SwaCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_TRUE(layout.GetActiveKvCacheTypes().empty());
}

// ============================================================
// DeepSeekV41ModelCacheLayout tests
// ============================================================

class DeepSeekV41ModelCacheLayoutTest : public ::testing::Test {};

TEST_F(DeepSeekV41ModelCacheLayoutTest, RegistersC2StateKvCacheAndSwaLayouts) {
  // The V41 model layout registers "kv-cache", "SWA-cache" and "C2-state".
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {1u, 2u, 2u, 0u};

  // kv-source includes both ratio-2 layers so they own C2 ring state.
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u, 1u, 2u}, /*index_source=*/{0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  DeepSeekV41ModelCacheLayout model_layout;
  model_layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg);

  EXPECT_TRUE(model_layout.IsBlockCacheTypeExist("C2-state"));
  EXPECT_TRUE(model_layout.IsBlockCacheTypeExist("kv-cache"));
  EXPECT_TRUE(model_layout.IsBlockCacheTypeExist("SWA-cache"));
  // 2 ratio-2 layers * 2 * head_dim(576) * sizeof(bf16) per ring row.
  EXPECT_EQ(model_layout.GetBlockCacheLayout("C2-state")->GetBlockCacheSize(), 2u * 2 * 576 * GetTypeSize(TYPE_BF16));

  auto types = model_layout.GetBlockCacheLayout("kv-cache")->GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
}

TEST_F(DeepSeekV41ModelCacheLayoutTest, SwaCacheLayoutUniformPerLayer) {
  // The SWA pool is V4.1-specific: every layer (source or not, MTP included)
  // gets a uniform full-size MLA swa region; there are no tail regions.
  const uint32_t num_layer = 3;
  std::vector<uint32_t> ratios = {1u, 2u, 0u};

  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u}, /*index_source=*/{0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  DeepSeekV41ModelCacheLayout model_layout;
  model_layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg);

  auto swa_layout = model_layout.GetBlockCacheLayout("SWA-cache");
  ASSERT_NE(swa_layout, nullptr);

  const size_t per_layer = 576 * GetTypeSize(TYPE_FP16) * 64;
  EXPECT_EQ(swa_layout->GetBlockCacheSize(), per_layer * num_layer);

  for (uint32_t layer = 0; layer < num_layer; ++layer) {
    auto swa = swa_layout->GetKvCacheLayerOffsets(layer, "swa");
    EXPECT_EQ(swa.k_offset, per_layer * layer);
    EXPECT_EQ(swa.v_offset, per_layer * layer);  // MLA: K/V share offset
  }

  // V4.1 has no tail regions; those queries must throw.
  EXPECT_THROW(swa_layout->GetKvCacheLayerOffsets(0, "tail_attn"), std::runtime_error);
  EXPECT_THROW(swa_layout->GetKvCacheLayerOffsets(0, "tail_indexer"), std::runtime_error);

  // The SWA pool does not participate in PrepareKVCacheBlocks.
  EXPECT_TRUE(swa_layout->GetActiveKvCacheTypes().empty());
}

// ============================================================
// CacheLayoutFactory tests
// ============================================================

class CacheLayoutFactoryTest : public ::testing::Test {};

TEST(Eagle3CacheLayoutTest, SharedKvDtypeBuildsKimiTargetAndDraftLayouts) {
  constexpr uint32_t target_layer_num = 61;
  constexpr size_t block_token_num = 64;
  auto model_cfg = MakeMlaModelConfig(target_layer_num, 512, 64);
  model_cfg->eagle3_config.draft_model_path = "/draft_model";
  model_cfg->eagle3_config.draft_layer_idx = target_layer_num;
  model_cfg->eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  model_cfg->eagle3_config.kv_head_num = 64;
  model_cfg->eagle3_config.size_per_head = 128;
  model_cfg->eagle3_config.hidden_size = 7168;
  model_cfg->eagle3_config.aux_layer_inputs = {2, 30, 57};
  model_cfg->eagle3_config.rope_scaling_factor_config.type = "yarn";
  model_cfg->eagle3 = &model_cfg->eagle3_config;
  model_cfg->k_scales.assign(target_layer_num, 0.25f);
  model_cfg->v_scales.assign(target_layer_num, 0.5f);

  LlamaModelConfig draft_cfg;
  FillEagle3DraftModelConfig(*model_cfg, draft_cfg);
  EXPECT_EQ(draft_cfg.num_layer, 1u);
  ASSERT_EQ(draft_cfg.k_scales.size(), 1u);
  ASSERT_EQ(draft_cfg.v_scales.size(), 1u);
  EXPECT_FLOAT_EQ(draft_cfg.k_scales.front(), 1.0f);
  EXPECT_FLOAT_EQ(draft_cfg.v_scales.front(), 1.0f);

  auto pipeline_cfg = MakePipelineConfigWithMtp(target_layer_num, 1);
  for (const DataType kv_dtype : {TYPE_BF16, TYPE_FP8_E4M3}) {
    auto runtime_cfg = MakeMlaRuntimeConfig(block_token_num, kv_dtype);
    runtime_cfg.parallel_basic_config.attn_tensor_parallel_size = 8;
    Eagle3SplitPoolModelCacheLayout layout;
    layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg);

    // Both pools use the configured dtype, but retain their native MLA/MHA page geometry without LCM padding.
    const size_t target_page_size = (512u + 64u) * block_token_num * GetTypeSize(kv_dtype);
    const size_t draft_page_size = (64u / 8u) * 128u * block_token_num * GetTypeSize(kv_dtype);
    auto target_layout = layout.GetBlockCacheLayout("kv-cache");
    auto draft_layout = layout.GetBlockCacheLayout("draft-kv-cache");
    EXPECT_EQ(target_layout->GetBlockCacheSize(), target_layer_num * target_page_size);
    EXPECT_EQ(target_layout->GetLayerNumPerBlock(), target_layer_num);
    EXPECT_EQ(draft_layout->GetBlockCacheSize(), 2u * draft_page_size);
    EXPECT_EQ(draft_layout->GetLayerNumPerBlock(), 1u);
    const auto draft_types = draft_layout->GetActiveKvCacheTypes();
    ASSERT_EQ(draft_types.size(), 1u);
    EXPECT_EQ(draft_types[0], "attention");

    const auto draft_offsets = draft_layout->GetKvCacheLayerOffsets(0, "attention");
    EXPECT_EQ(draft_offsets.k_offset, 0u);
    EXPECT_EQ(draft_offsets.v_offset, draft_page_size);
    EXPECT_ANY_THROW(target_layout->GetKvCacheLayerOffsets(target_layer_num, "attention"));
  }
}

TEST_F(MlaCacheLayoutTest, MtpNextnIsIncludedInLayerNumPerBlock) {
  constexpr uint32_t num_layer = 4;
  constexpr uint32_t nextn_layers = 1;
  auto model_cfg = MakeMlaModelConfig(num_layer, 512, 64);
  auto pipeline_cfg = MakePipelineConfigWithMtp(num_layer, nextn_layers);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);
  MlaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_EQ(layout.GetLayerNumPerBlock(), num_layer + nextn_layers);
  EXPECT_EQ(layout.GetBlockCacheSize(), (num_layer + nextn_layers) * (512u + 64u) * 16u * GetTypeSize(TYPE_FP16));
}

TEST_F(MlaCacheLayoutTest, PipelineSliceReportsLocalLayerNumPerBlock) {
  auto model_cfg = MakeMlaModelConfig(/*num_layer=*/8, /*kv_lora_rank=*/512, /*qk_rope_head_dim=*/64);
  auto pipeline_cfg = MakePipelineConfig(/*num_layer=*/8);
  pipeline_cfg.lower_layer_idx = 2;
  pipeline_cfg.upper_layer_idx = 4;
  auto runtime_cfg = MakeMlaRuntimeConfig(/*block_token_num=*/16, TYPE_FP16);

  MlaBlockCacheLayout layout(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_EQ(layout.GetLayerNumPerBlock(), 3u);
}

TEST_F(CacheLayoutFactoryTest, Eagle3MlaConfigCreatesSplitPools) {
  constexpr uint32_t target_layer_num = 61;
  auto model_cfg = MakeMlaModelConfig(target_layer_num, 512, 64);
  model_cfg->eagle3_config.draft_model_path = "/draft_model";
  model_cfg->eagle3_config.draft_layer_idx = target_layer_num;
  model_cfg->eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  model_cfg->eagle3_config.kv_head_num = 64;
  model_cfg->eagle3_config.size_per_head = 128;
  model_cfg->eagle3_config.rope_scaling_factor_config.type = "yarn";
  model_cfg->eagle3 = &model_cfg->eagle3_config;
  auto pipeline_cfg = MakePipelineConfigWithMtp(target_layer_num, 1);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_BF16);
  runtime_cfg.eagle3_step_num = 3;
  runtime_cfg.parallel_basic_config.attn_tensor_parallel_size = 8;
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg, runtime_cfg);
  layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  ASSERT_TRUE(layout->IsBlockCacheTypeExist("draft-kv-cache"));
  EXPECT_EQ(layout->GetBlockCacheLayout("kv-cache")->GetLayerNumPerBlock(), target_layer_num);
  EXPECT_EQ(layout->GetBlockCacheLayout("draft-kv-cache")->GetLayerNumPerBlock(), 1u);
}

// A dense Qwen target has mla == nullptr; the factory must still choose the split-pool layout and its
// pre-Initialize "kv-cache" placeholder must already be MHA (MHA/MLA page geometry differs).
TEST_F(CacheLayoutFactoryTest, Eagle3MhaTargetCreatesSplitPoolsWithMhaPlaceholder) {
  constexpr uint32_t target_layer_num = 4;
  auto model_cfg = std::make_shared<QwenConfig>();
  model_cfg->num_layer = target_layer_num;
  model_cfg->num_key_value_heads = 8;
  model_cfg->size_per_head = 128;
  model_cfg->weight_data_type = TYPE_FP16;
  model_cfg->eagle3_config.draft_model_path = "/draft_model";
  model_cfg->eagle3_config.draft_layer_idx = target_layer_num;
  model_cfg->eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  model_cfg->eagle3_config.kv_head_num = 8;
  model_cfg->eagle3_config.size_per_head = 128;
  model_cfg->eagle3_config.hidden_size = 512;
  model_cfg->eagle3_config.aux_layer_inputs = {2, 5, 8};
  model_cfg->eagle3_config.rope_scaling_factor_config.type = "yarn";
  model_cfg->eagle3 = &model_cfg->eagle3_config;

  auto pipeline_cfg = MakePipelineConfig(target_layer_num);
  auto runtime_cfg = MakeMhaRuntimeConfig(16);
  runtime_cfg.eagle3_step_num = 2;

  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg, runtime_cfg);
  ASSERT_NE(layout, nullptr);
  auto placeholder = layout->GetBlockCacheLayout("kv-cache");
  ASSERT_NE(placeholder, nullptr);
  EXPECT_NE(std::dynamic_pointer_cast<MhaBlockCacheLayout>(placeholder), nullptr);
  EXPECT_EQ(std::dynamic_pointer_cast<MlaBlockCacheLayout>(placeholder), nullptr);

  layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  EXPECT_TRUE(layout->IsBlockCacheTypeExist("draft-kv-cache"));
  EXPECT_NE(std::dynamic_pointer_cast<MhaBlockCacheLayout>(layout->GetBlockCacheLayout("kv-cache")), nullptr);
  EXPECT_EQ(layout->GetBlockCacheLayout("kv-cache")->GetLayerNumPerBlock(), target_layer_num);
  EXPECT_EQ(layout->GetBlockCacheLayout("draft-kv-cache")->GetLayerNumPerBlock(), 1u);
}

TEST_F(CacheLayoutFactoryTest, Eagle3InactiveKeepsTargetOnlyMlaLayout) {
  auto model_cfg = MakeMlaModelConfig(4, 512, 64);
  model_cfg->eagle3_config.draft_model_path = "/draft_model";
  model_cfg->eagle3_config.architecture = Eagle3Architecture::kLlamaForCausalLMEagle3;
  model_cfg->eagle3 = &model_cfg->eagle3_config;
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);
  runtime_cfg.eagle3_step_num = 0;
  auto layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg, runtime_cfg);
  EXPECT_FALSE(layout->IsBlockCacheTypeExist("draft-kv-cache"));
}

TEST(Eagle3CacheLayoutTest, UnimplementedDraftArchitectureFailsFast) {
  auto model_cfg = MakeMlaModelConfig(8, 512, 64);
  model_cfg->eagle3_config.draft_model_path = "/draft_model";
  model_cfg->eagle3_config.architecture = Eagle3Architecture::kEagle3DeepseekV2ForCausalLM;
  model_cfg->eagle3_config.rope_scaling_factor_config.type = "yarn";
  model_cfg->eagle3 = &model_cfg->eagle3_config;
  auto pipeline_cfg = MakePipelineConfig(8);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);
  Eagle3SplitPoolModelCacheLayout layout;
  EXPECT_THROW(layout.Initialize(*model_cfg, pipeline_cfg, runtime_cfg), std::runtime_error);
}

TEST_F(CacheLayoutFactoryTest, MhaModelConfigCreatesMhaLayout) {
  const uint32_t num_layer = 4;
  auto model_cfg = MakeMhaModelConfig(num_layer, 8, 128);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMhaRuntimeConfig(16);

  auto model_layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  model_layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  auto layout = model_layout->GetBlockCacheLayout("kv-cache");
  ASSERT_NE(layout, nullptr);

  // MHA layout returns only "attention".
  auto types = layout->GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0], "attention");
  EXPECT_GT(layout->GetBlockCacheSize(), 0u);
  EXPECT_EQ(layout->GetLayerNumPerBlock(), num_layer);
}

TEST_F(CacheLayoutFactoryTest, MlaModelConfigCreatesMlaLayout) {
  const uint32_t num_layer = 4;
  auto model_cfg = MakeMlaModelConfig(num_layer, 512, 64);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  auto model_layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  model_layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  auto layout = model_layout->GetBlockCacheLayout("kv-cache");
  ASSERT_NE(layout, nullptr);

  auto types = layout->GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 1u);
  EXPECT_EQ(types[0], "attention");

  // MLA: K and V share the same offset.
  auto offsets = layout->GetKvCacheLayerOffsets(0, "attention");
  EXPECT_EQ(offsets.k_offset, offsets.v_offset);
  EXPECT_EQ(layout->GetLayerNumPerBlock(), num_layer);
}

TEST_F(CacheLayoutFactoryTest, DsaModelConfigCreatesDsaLayout) {
  const uint32_t num_layer = 4;
  auto model_cfg = MakeDsaModelConfig(num_layer, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(16, TYPE_FP16);

  auto model_layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  model_layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  auto layout = model_layout->GetBlockCacheLayout("kv-cache");
  ASSERT_NE(layout, nullptr);

  auto types = layout->GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
}

TEST_F(CacheLayoutFactoryTest, Dsv4ModelConfigCreatesDsv4Layout) {
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios(num_layer, 128u);
  auto model_cfg = MakeDsv4ModelConfig(num_layer, ratios, 512, 64, 256);
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(128, TYPE_FP16);

  auto model_layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  model_layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  auto layout = model_layout->GetBlockCacheLayout("kv-cache");
  ASSERT_NE(layout, nullptr);

  auto types = layout->GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
}

TEST_F(CacheLayoutFactoryTest, Dsv41ModelConfigCreatesDsv41Layout) {
  const uint32_t num_layer = 4;
  std::vector<uint32_t> ratios = {1u, 1u, 2u, 1u};
  auto model_cfg = MakeDsv41ModelConfig(num_layer, ratios, /*kv_source=*/{0u}, /*index_source=*/{0u});
  auto pipeline_cfg = MakePipelineConfig(num_layer);
  auto runtime_cfg = MakeMlaRuntimeConfig(64, TYPE_FP16);

  // The config-based overload must prefer the V4.1 layout when dsv41_attn is
  // set, even though dsv4_attn is also non-null.
  auto model_layout = CacheLayoutFactory::CreateModelCacheLayout(*model_cfg);
  EXPECT_NE(std::dynamic_pointer_cast<DeepSeekV41ModelCacheLayout>(model_layout), nullptr);
  model_layout->Initialize(*model_cfg, pipeline_cfg, runtime_cfg);
  auto layout = model_layout->GetBlockCacheLayout("kv-cache");
  ASSERT_NE(layout, nullptr);
  EXPECT_TRUE(model_layout->IsBlockCacheTypeExist("SWA-cache"));

  auto types = layout->GetActiveKvCacheTypes();
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0], "indexer");
  EXPECT_EQ(types[1], "attention");
  EXPECT_GT(layout->GetBlockCacheSize(), 0u);
}

TEST_F(CacheLayoutFactoryTest, DefaultConstructorLayoutThrowsOnVirtualMethods) {
  // The default-constructed BaseBlockCacheLayout throws on all virtual methods.
  BaseBlockCacheLayout base;
  BaseModelConfig mc;
  PipelineConfig pc;
  RuntimeConfig rc;
  EXPECT_THROW(base.Initialize(mc, pc, rc), std::runtime_error);
  EXPECT_THROW(base.GetBlockCacheSize(), std::runtime_error);
  EXPECT_THROW(base.GetKvCacheLayerOffsets(0, "attention"), std::runtime_error);
  EXPECT_THROW(base.GetActiveKvCacheTypes(), std::runtime_error);
  EXPECT_THROW(base.GetLayerNumPerBlock(), std::runtime_error);
}

TEST_F(DeepSeekV4CacheLayoutTest, Nvfp4PageCodecPreservesIndexerAndTail) {
  auto model = MakeDsv4ModelConfig(3, {0u, 4u, 128u}, 448, 64, 128);
  model->dsv4_attn_config.qk_rope_head_dim = 64;
  model->weight_data_type = TYPE_BF16;
  const auto pipeline = MakePipelineConfig(3);
  auto fp8 = MakeMlaRuntimeConfig(256, TYPE_FP8_E4M3);
  auto cake = fp8;
  cake.attn_backend_config.kv_cache_dtype = TYPE_NVFP4_DS_MLA;
  EXPECT_EQ(ComputeKeyValueHeadBytes(*model, TYPE_NVFP4_DS_MLA, 256), 256u * 384u);
  EXPECT_ANY_THROW(GetTypeSize(TYPE_NVFP4_DS_MLA));
  DeepSeekV4CacheLayout a(*model, pipeline, fp8), b(*model, pipeline, cake);
  EXPECT_EQ(a.GetBlockCacheSize() - b.GetBlockCacheSize(), (64u + 2u) * 128u);
  EXPECT_EQ(a.GetKvCacheLayerOffsets(1, "indexer").v_offset,
            b.GetKvCacheLayerOffsets(1, "indexer").v_offset);
  EXPECT_EQ(a.GetKvCacheLayerOffsets(1, "attention").k_offset,
            b.GetKvCacheLayerOffsets(1, "attention").k_offset);
  DeepSeekV4SwaWithTailCacheLayout sa(*model, pipeline, fp8), sb(*model, pipeline, cake);
  EXPECT_EQ(sa.GetBlockCacheSize() - sb.GetBlockCacheSize(), 3u * 256u * 128u);
  const auto tail = sb.GetKvCacheLayerOffsets(0, "tail_attn");
  EXPECT_EQ(tail.k_offset, 256u * 384u);
}

#if defined(HAS_SM120) || defined(HAS_SM120A)
TEST_F(DeepSeekV4CacheLayoutTest, Nvfp4MainAndSwaPageBudgetsMatchKernelFooterOffsets) {
  using Layout = flashinfer::sparse_mla_sm120::Dsv4Nvfp4Layout;
  auto model = MakeDsv4ModelConfig(3, {0u, 4u, 128u}, 448, 64, 128);
  model->dsv4_attn_config.qk_rope_head_dim = 64;
  model->weight_data_type = TYPE_BF16;
  for (const size_t block_tokens : {128u, 256u, 512u}) {
    auto config = MakeMlaRuntimeConfig(block_tokens, TYPE_NVFP4_DS_MLA);
    DeepSeekV4CacheLayout main(*model, MakePipelineConfig(3), config);
    DeepSeekV4SwaWithTailCacheLayout swa(*model, MakePipelineConfig(3), config);
    size_t end = 0;
    for (int layer = 0; layer < 3; ++layer) {
      const size_t ratio = model->dsv4_attn_config.compress_ratios[layer];
      const size_t rows = ratio == 0 ? 0 : block_tokens / ratio;
      const size_t bytes = ComputeKeyValueHeadBytes(*model, TYPE_NVFP4_DS_MLA, rows);
      EXPECT_EQ(bytes, rows * Layout::BYTES_PER_TOKEN);
      if (rows > 0) {
        EXPECT_EQ(Layout::data_offset(rows), Layout::scale_offset(rows, size_t{0}));
        EXPECT_EQ(Layout::scale_offset(rows, rows - 1) + Layout::SCALE_BYTES, bytes);
      }
      const auto attention = main.GetKvCacheLayerOffsets(layer, "attention");
      EXPECT_EQ(attention.k_offset, attention.v_offset);
      EXPECT_GE(attention.k_offset, end);  // indexer, if present, precedes attention
      end = attention.k_offset + bytes;
      if (layer < 2) EXPECT_EQ(end, main.GetKvCacheLayerOffsets(layer + 1, "indexer").k_offset);
      const auto swa_page = swa.GetKvCacheLayerOffsets(layer, "swa");
      const auto tail = swa.GetKvCacheLayerOffsets(layer, "tail_attn");
      EXPECT_EQ(tail.k_offset - swa_page.k_offset, block_tokens * Layout::BYTES_PER_TOKEN);
      EXPECT_EQ(swa_page.k_offset + Layout::scale_offset(block_tokens, block_tokens - 1) + Layout::SCALE_BYTES,
                tail.k_offset);
    }
    EXPECT_EQ(end, main.GetBlockCacheSize());
  }
}
#endif

TEST_F(DeepSeekV41CacheLayoutTest, Nvfp4SourceAliasAndC2StateRemainIndependent) {
  auto model = MakeDsv41ModelConfig(4, {1u, 1u, 2u, 2u}, {0u, 2u}, {0u, 2u}, 448, 64, 128);
  model->dsv4_attn_config.qk_rope_head_dim = 64;
  model->weight_data_type = TYPE_BF16;
  const auto pipeline = MakePipelineConfig(4);
  auto fp8 = MakeMlaRuntimeConfig(256, TYPE_FP8_E4M3);
  auto cake = fp8;
  cake.attn_backend_config.kv_cache_dtype = TYPE_NVFP4_DS_MLA;
  DeepSeekV41ModelCacheLayout a, b;
  a.Initialize(*model, pipeline, fp8);
  b.Initialize(*model, pipeline, cake);
  auto aa = a.GetBlockCacheLayout("kv-cache"), bb = b.GetBlockCacheLayout("kv-cache");
  EXPECT_EQ(aa->GetBlockCacheSize() - bb->GetBlockCacheSize(), (256u + 128u) * 128u);
  EXPECT_EQ(bb->GetKvCacheLayerOffsets(0, "attention").k_offset,
            bb->GetKvCacheLayerOffsets(1, "attention").k_offset);
  EXPECT_EQ(bb->GetKvCacheLayerOffsets(2, "attention").k_offset,
            bb->GetKvCacheLayerOffsets(3, "attention").k_offset);
  EXPECT_EQ(a.GetBlockCacheLayout("C2-state")->GetBlockCacheSize(),
            b.GetBlockCacheLayout("C2-state")->GetBlockCacheSize());
  EXPECT_EQ(a.GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize() -
                b.GetBlockCacheLayout("SWA-cache")->GetBlockCacheSize(), 4u * 256u * 128u);
}

}  // namespace ksana_llm
