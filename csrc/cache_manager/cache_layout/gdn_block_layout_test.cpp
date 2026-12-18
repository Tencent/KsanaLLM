/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "test.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

using namespace ksana_llm;

namespace {

// 固定小几何便于手算（attn_tp=1）：nk=2, nv=2, K=2, V=2, KW=4。
// conv_dim = 2*2*2 + 2*2 = 12；CSL=3；conv_slot=12*3*2=72；rec_slot=HV*V*K*elem（elem 见下）。
// 几何经 Qwen35Config::gdn_config 持有并绑到 BaseModelConfig::gdn（与 parser 同构）。
//
// rec 池存储 dtype 由后端决定：CUDA bf16(2B) / 昆仑 fp32(4B)（见 GdnBlockLayout::RecPoolDtype）。
// 下面所有手算常量都按该 dtype 推导，保证两种后端下断言都成立。
constexpr size_t kRecElemSize = (GdnBlockLayout::RecPoolDtype() == TYPE_BF16) ? 2u : 4u;
constexpr size_t kConvSlotBytes = 72u;                         // conv_dim(12) * CSL(3) * 2B
constexpr size_t kRecSlotBytes = 2u * 2u * 2u * kRecElemSize;  // HV(2)*V(2)*K(2)*elem
constexpr size_t kLayerStride = kConvSlotBytes + kRecSlotBytes;
constexpr size_t kSlotStride = 2u * kLayerStride;  // L=2
// MTP(mtp=1)：versions=2、CSL'=4 → conv'=12*4*2=96；layer_stride=5*(96+2*rec)。
constexpr size_t kMtpConvSlotBytes = 96u;
constexpr size_t kMtpLayerStride = 5u * (kMtpConvSlotBytes + 2u * kRecSlotBytes);
std::shared_ptr<BaseModelConfig> MakeLayoutConfig(int num_layer = 2, int mtp_nextn = 0) {
  auto cfg = std::make_shared<Qwen35Config>();
  cfg->num_layer = num_layer;
  cfg->num_nextn_predict_layers = mtp_nextn;
  cfg->gdn_config.num_key_heads = 2;
  cfg->gdn_config.num_value_heads = 2;
  cfg->gdn_config.head_k_dim = 2;
  cfg->gdn_config.head_v_dim = 2;
  cfg->gdn_config.conv_kernel_dim = 4;  // CSL = 3
  cfg->gdn = &cfg->gdn_config;
  // full_attention_layers 为空 → 全部层是 LA。
  return cfg;
}

// 层窗口 [lower, lower+num)；nextn 是 FA 不占 state 池。
PipelineConfig MakeLayoutPipeline(int lower = 0, int upper = 1) {
  PipelineConfig pc;
  pc.lower_layer_idx = lower;
  pc.upper_layer_idx = upper;
  return pc;
}
RuntimeConfig MakeLayoutRuntime(size_t max_batch = 4, int mtp_step_num = 0, int attn_tp = 1) {
  RuntimeConfig rc;
  rc.max_batch_size = max_batch;
  rc.max_pp_batch_num = 1;
  rc.mtp_step_num = mtp_step_num;
  rc.parallel_basic_config.attn_tensor_parallel_size = attn_tp;
  return rc;
}

class GdnBlockLayoutTest : public testing::Test {
 protected:
  void SetUp() override { InitLoguru(); }
};

// --- Initialize 校验（纯逻辑） ----------------------------------------------

TEST_F(GdnBlockLayoutTest, InitializeTwiceFails) {
  GdnBlockLayout layout;
  layout.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime());
  EXPECT_ANY_THROW(layout.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime()));
}

// attn_tp 不整除 → 显式报错（几何单源校验收敛在 layout 内）。
TEST_F(GdnBlockLayoutTest, InitializeRejectsNonDivisibleHeads) {
  GdnBlockLayout layout;
  EXPECT_ANY_THROW(layout.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(4, 0, 3)));
}

// --- 静态几何（纯逻辑，无 base） --------------------------------------------

TEST_F(GdnBlockLayoutTest, GeometryMatchesHandCalc) {
  GdnBlockLayout pool;
  pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(/*max_batch=*/4));
  EXPECT_EQ(pool.NumLayers(), 2);
  EXPECT_EQ(pool.StateVersionNum(), 1);
  EXPECT_EQ(pool.ConvStateLen(), 3);
  EXPECT_EQ(pool.GetNumSlots(), 5u);  // N + 1
  EXPECT_EQ(pool.ConvSlotBytes(), 72u);
  EXPECT_EQ(pool.RecSlotBytes(), kRecSlotBytes);
  EXPECT_EQ(pool.PerLayerStride(), kLayerStride);
  EXPECT_EQ(pool.SlotStride(), kSlotStride);      // L * layer_stride
  EXPECT_EQ(pool.ConvSlotStride(), kSlotStride);  // versions==1: conv 行距 = slot_stride
  EXPECT_EQ(pool.RecRowStride(), kSlotStride);
  EXPECT_EQ(pool.TotalBytes(), 5u * kSlotStride);  // S * slot_stride
}

// slot 容量随 max_batch 缩放（max_pp=1 时 N = max_batch）。
TEST_F(GdnBlockLayoutTest, SlotsScaleWithBatch) {
  for (const size_t max_batch : {size_t{1}, size_t{4}, size_t{7}}) {
    GdnBlockLayout pool;
    pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(max_batch));
    EXPECT_EQ(pool.GetNumSlots(), max_batch + 1) << "max_batch=" << max_batch;
    EXPECT_EQ(pool.TotalBytes(), (max_batch + 1) * kSlotStride) << "max_batch=" << max_batch;
  }
}

// --- per-layer offset + 序号表（KDA 的 GetKvCacheLayerOffsets 对位） ---------

TEST_F(GdnBlockLayoutTest, LayerOffsetsMatchHandCalc) {
  GdnBlockLayout pool;
  pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(4));
  // conv 区在 layer 区开头；rec 区紧跟 conv 区（versions==1）。
  for (int l = 0; l < 2; ++l) {
    EXPECT_EQ(pool.ConvLayerOffset(l), static_cast<size_t>(l) * kLayerStride);
    EXPECT_EQ(pool.RecLayerOffset(l), static_cast<size_t>(l) * kLayerStride + kConvSlotBytes);
  }
  // 越界显式报错。
  EXPECT_ANY_THROW(pool.ConvLayerOffset(2));
  EXPECT_ANY_THROW(pool.RecLayerOffset(-1));
}

// KDA 的 GetKvCacheLayerOffsets 对位：local 直命中、K/V 共用 offset。
// （KDAStateLayoutTest::ComputesConvAndRecurrentSizes 同款断言形态）
TEST_F(GdnBlockLayoutTest, GetKvCacheLayerOffsetsLocalIndex) {
  GdnBlockLayout pool;
  pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(4));
  // versions==1：conv 区在 layer 开头、rec 紧跟（各 1 slot 行）。
  for (int l = 0; l < 2; ++l) {
    EXPECT_EQ(pool.GetKvCacheLayerOffsets(l, "conv").k_offset, static_cast<size_t>(l) * kLayerStride);
    EXPECT_EQ(pool.GetKvCacheLayerOffsets(l, "recurrent").k_offset,
              static_cast<size_t>(l) * kLayerStride + kConvSlotBytes);
    // K/V 共用同一 offset（GDN 单 state，KDA 同款）。
    EXPECT_EQ(pool.GetKvCacheLayerOffsets(l, "conv").k_offset, pool.GetKvCacheLayerOffsets(l, "conv").v_offset);
  }
  EXPECT_EQ(pool.GetActiveKvCacheTypes(), (std::vector<std::string>{"conv", "recurrent"}));
}

// 非 LA（full-attn hybrid）层在 GetKvCacheLayerOffsets 下显式报错（KDA 是 0
// 占位——GDN 层表是 int 序号 -1 哨兵，访问侧守卫在 GdnLayerIndexOf，接口语义
// 不同但都不静默给错 offset）。
TEST_F(GdnBlockLayoutTest, GetKvCacheLayerOffsetsFullAttnLayerThrows) {
  auto cfg = std::static_pointer_cast<Qwen35Config>(MakeLayoutConfig(/*num_layer=*/4));
  cfg->gdn_config.full_attention_layers = {1};
  GdnBlockLayout pool;
  pool.Initialize(*cfg, MakeLayoutPipeline(0, 3), MakeLayoutRuntime(4));
  EXPECT_ANY_THROW(pool.GetKvCacheLayerOffsets(1, "conv"));
  EXPECT_ANY_THROW(pool.GetKvCacheLayerOffsets(1, "recurrent"));
}

// 越界/非法 type 显式报错（KDAStateLayoutTest::ThrowsOnInvalidLayerOrType 同款）。
TEST_F(GdnBlockLayoutTest, GetKvCacheLayerOffsetsThrowsOnInvalid) {
  GdnBlockLayout pool;
  pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(4));
  EXPECT_ANY_THROW(pool.GetKvCacheLayerOffsets(2, "conv"));       // 超出 LA 窗口
  EXPECT_ANY_THROW(pool.GetKvCacheLayerOffsets(-1, "conv"));      // 负索引
  EXPECT_ANY_THROW(pool.GetKvCacheLayerOffsets(0, "attention"));  // 非法 type
}

// PP 分段（lower>0）：GetKvCacheLayerOffsets 用 local 索引直命中（与 model_input/
// KimiK3 调用语义一致），不受 lower 偏移影响。
TEST_F(GdnBlockLayoutTest, GetKvCacheLayerOffsetsPpWindow) {
  auto cfg = MakeLayoutConfig(/*num_layer=*/4);
  GdnBlockLayout pool;
  pool.Initialize(*cfg, MakeLayoutPipeline(/*lower=*/2, /*upper=*/3), MakeLayoutRuntime(4));
  // 窗口 [2,4) 两层都是 LA：local 0 → 全局 2，local 1 → 全局 3。
  EXPECT_EQ(pool.GdnLayerIndexOf(2), 0);  // 全局层 2 = LA 序号 0
  EXPECT_EQ(pool.GdnLayerIndexOf(3), 1);
  // local 直命中（KDA 同款；旧实现误减 lower 会越界）。
  EXPECT_EQ(pool.GetKvCacheLayerOffsets(0, "conv").k_offset, 0u);
  EXPECT_EQ(pool.GetKvCacheLayerOffsets(1, "conv").k_offset, kLayerStride);
  EXPECT_EQ(pool.GetKvCacheLayerOffsets(1, "recurrent").k_offset,
            kLayerStride + kConvSlotBytes);  // layer_stride + conv
}

TEST_F(GdnBlockLayoutTest, GdnLayerIndexOfHybridWindow) {
  // 混合窗口：layer 1 是 FA → LA 序号 [0, -1, 1, 2]。
  auto cfg = std::static_pointer_cast<Qwen35Config>(MakeLayoutConfig(/*num_layer=*/4));
  cfg->gdn_config.full_attention_layers = {1};
  GdnBlockLayout pool;
  pool.Initialize(*cfg, MakeLayoutPipeline(0, 3), MakeLayoutRuntime(4));
  EXPECT_EQ(pool.NumLayers(), 3);  // FA 层不占 state 池
  EXPECT_EQ(pool.GdnLayerIndexOf(0), 0);
  EXPECT_EQ(pool.GdnLayerIndexOf(1), -1);  // FA
  EXPECT_EQ(pool.GdnLayerIndexOf(2), 1);
  EXPECT_EQ(pool.GdnLayerIndexOf(3), 2);
  EXPECT_ANY_THROW(pool.GdnLayerIndexOf(4));
}

// --- MTP（versions>1）几何 ---------------------------------------------------

TEST_F(GdnBlockLayoutTest, MtpGeometryMatchesHandCalc) {
  // mtp=1 → versions=2, CSL'=4；conv'=12*4*2=96；layer_stride=5*(96+2*rec)；
  // slot_stride=L*layer_stride（= TotalBytes：MTP 全池）。
  GdnBlockLayout pool;
  pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), MakeLayoutRuntime(4, /*mtp=*/1));
  EXPECT_EQ(pool.StateVersionNum(), 2);
  EXPECT_EQ(pool.ConvStateLen(), 4);
  EXPECT_EQ(pool.PerLayerStride(), kMtpLayerStride);
  EXPECT_EQ(pool.SlotStride(), 2u * kMtpLayerStride);
  EXPECT_EQ(pool.TotalBytes(), 2u * kMtpLayerStride);  // MTP：slot_stride 即全池
  // rec 区在 conv 区（全部 S 行）之后。
  EXPECT_EQ(pool.ConvLayerOffset(0), 0u);
  EXPECT_EQ(pool.RecLayerOffset(0), 5u * kMtpConvSlotBytes);
}

TEST_F(GdnBlockLayoutTest, DFlashDraftTokenNumOverridesMtpStepNum) {
  auto runtime = MakeLayoutRuntime(/*max_batch=*/4, /*mtp_step_num=*/1);
  auto dflash_config = std::make_shared<DFlashConfig>();
  dflash_config->block_size = 4;  // DraftTokenNum() = 3.
  runtime.dflash_config = std::move(dflash_config);

  GdnBlockLayout pool;
  pool.Initialize(*MakeLayoutConfig(), MakeLayoutPipeline(), runtime);

  // DFlash must size the GDN state pool from its three draft tokens rather
  // than the deliberately different mtp_step_num above.
  EXPECT_EQ(pool.StateVersionNum(), 4);
  EXPECT_EQ(pool.ConvStateLen(), 6);
  constexpr size_t kDFlashConvSlotBytes = 12u * 6u * 2u;
  EXPECT_EQ(pool.ConvSlotBytes(), kDFlashConvSlotBytes);

  const size_t expected_layer_stride = 5u * (kDFlashConvSlotBytes + 4u * kRecSlotBytes);
  EXPECT_EQ(pool.PerLayerStride(), expected_layer_stride);
  EXPECT_EQ(pool.TotalBytes(), 2u * expected_layer_stride);
}

}  // namespace
