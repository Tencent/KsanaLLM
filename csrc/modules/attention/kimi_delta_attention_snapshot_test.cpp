/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// KDA state 快照（prefix cache）用例：
//  1) 搬运对拍：自建池几何与任务表，直接驱动共享的 kernel 入口，校验发布/恢复逐字节正确；
//  2) 端到端等价：64 token 冷跑 → 发布快照 → 换新 slot 恢复 → 续算后半段，结果应与一次性
//     128 token 冷跑的后半段一致；
//  3) 反向用例：把快照清零后再恢复，第 2 条的比对必须失败（证明用例真的覆盖了快照）。
// 本 binary 的 mtp_step_num = 0，即每个 slot 只有 1 个 version。

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/kda_cache_layout.h"
#include "device/device_utils.h"
#include "layers/nvidia/gdn_snapshot.h"
#include "modules/attention/kimi_delta_attention_test_base.h"

namespace ksana_llm {
namespace {

constexpr size_t kHalfTokens = 64;  // = kKdaChunkSize：快照只在 64 边界发布/恢复

}  // namespace

class KimiK3KdaSnapshotTest : public KimiDeltaAttentionTestBase {
 protected:
  // 本 fixture 用单 version（decode_token_num == 1）。
  size_t MtpStepNum() const override { return 0; }

  void SetUp() override {
    KimiDeltaAttentionTestBase::SetUp();
    if (!HasKdaAotArtifacts(static_cast<uint32_t>(model_config->head_num))) {
      GTEST_SKIP() << "KDA AOT artifacts not found for H=" << model_config->head_num;
    }
    runtime_config.linear_attn_snapshot_enabled = true;
    runtime_config.enable_prefix_caching = true;
    runtime_config.attn_backend_config.block_token_num = 64;  // 快照边界 = FA 块大小
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;
  }

  KDAStateLayout* SnapshotLayout() {
    auto base = block_cache_layout_->GetBlockCacheLayout("SWA-cache");
    auto* layout = dynamic_cast<KDAStateLayout*>(base.get());
    EXPECT_NE(layout, nullptr) << "SWA-cache must be registered as KDAStateLayout for KDA models";
    return layout;
  }
};

// ── 搬运对拍：发布 / 恢复逐字节正确 ─────────────────────────────────────────
TEST_F(KimiK3KdaSnapshotTest, PublishRestoreRoundTripIsByteExact) {
  SetDevice(0);
  KDAStateLayout* snap = SnapshotLayout();
  ASSERT_NE(snap, nullptr);
  const size_t block_bytes = snap->GetBlockCacheSize();
  ASSERT_EQ(block_bytes, snap->NumKdaLayers() * snap->LayerStride());

  // working 池：[2 个 slot][1 个 version][整块]；快照池：3 块。
  Tensor work_pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {2 * block_bytes});
  Tensor snap_pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {3 * block_bytes});
  Tensor tasks_buf(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 3});

  std::vector<uint8_t> row0(block_bytes);
  std::vector<uint8_t> row1(block_bytes, 0xA5);
  std::vector<uint8_t> zeros(3 * block_bytes, 0);
  for (size_t i = 0; i < block_bytes; ++i) {
    row0[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
  }
  Memcpy(work_pool.GetPtr<void>(), row0.data(), block_bytes, MEMCPY_HOST_TO_DEVICE);
  Memcpy(work_pool.GetPtr<uint8_t>() + block_bytes, row1.data(), block_bytes, MEMCPY_HOST_TO_DEVICE);
  Memcpy(snap_pool.GetPtr<void>(), zeros.data(), zeros.size(), MEMCPY_HOST_TO_DEVICE);

  Stream& stream = context->device->GetPrimaryComputeStream();
  GdnSnapshotCopyParams params;
  params.work_base = work_pool.GetPtr<uint8_t>();
  params.snap_base = snap_pool.GetPtr<uint8_t>();
  params.tasks = tasks_buf.GetPtr<int32_t>();
  params.num_tasks = 1;
  params.num_layers = static_cast<int>(snap->NumKdaLayers());
  params.state_versions = 1;
  params.work_slot_stride = block_bytes;
  params.work_layer_stride = snap->LayerStride();
  params.snap_block = block_bytes;
  params.snap_layer_stride = snap->LayerStride();

  const int32_t publish[3] = {0, 1, 0};  // working 行 0 → 快照块 1
  Memcpy(tasks_buf.GetPtr<void>(), publish, sizeof(publish), MEMCPY_HOST_TO_DEVICE);
  InvokeGdnSnapshotCopy(params, /*restore=*/false, stream.Get());
  StreamSynchronize(stream);

  std::vector<uint8_t> snap_bytes(3 * block_bytes);
  Memcpy(snap_bytes.data(), snap_pool.GetPtr<void>(), snap_bytes.size(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(std::memcmp(snap_bytes.data() + block_bytes, row0.data(), block_bytes), 0);
  EXPECT_EQ(std::memcmp(snap_bytes.data(), zeros.data(), block_bytes), 0);
  EXPECT_EQ(std::memcmp(snap_bytes.data() + 2 * block_bytes, zeros.data(), block_bytes), 0);

  // 破坏 working 行 0，再 restore 回去。
  std::vector<uint8_t> junk(block_bytes, 0x5A);
  Memcpy(work_pool.GetPtr<void>(), junk.data(), block_bytes, MEMCPY_HOST_TO_DEVICE);
  const int32_t restore[3] = {0, 1, 0};
  Memcpy(tasks_buf.GetPtr<void>(), restore, sizeof(restore), MEMCPY_HOST_TO_DEVICE);
  InvokeGdnSnapshotCopy(params, /*restore=*/true, stream.Get());
  StreamSynchronize(stream);

  std::vector<uint8_t> work(2 * block_bytes);
  Memcpy(work.data(), work_pool.GetPtr<void>(), work.size(), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(std::memcmp(work.data(), row0.data(), block_bytes), 0);
  EXPECT_EQ(std::memcmp(work.data() + block_bytes, row1.data(), block_bytes), 0);
}

// ── 端到端：前缀命中续算的结果 == 一次性全长 prefill ─────────────────────────────
TEST_F(KimiK3KdaSnapshotTest, PrefixStateRestoreMatchesFullPrefill) {
  SetDevice(0);
  KDAStateLayout* snap = SnapshotLayout();
  ASSERT_NE(snap, nullptr);

  auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddKdaWeights();
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

  auto slot_bundle = AttachSlotResource(*test_model);
  auto slot_res = slot_bundle.slots;

  Tensor snap_pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {snap->GetBlockCacheSize()});

  const size_t hidden = model_config->hidden_units;
  std::vector<FlexibleCachedCopyTask> flex_a, flex_b, flex_c;
  EmbeddingSlice embed_a, embed_b, embed_c;

  // ① 冷跑前半段（skip=0，64 token）：结束时位置 64 落在块边界，触发发布。
  std::vector<int> prefix_ids(kHalfTokens);
  for (size_t i = 0; i < kHalfTokens; ++i) {
    prefix_ids[i] = static_cast<int>(233 + i);
  }
  ForwardRequest req_a = MakeRequest(prefix_ids, flex_a, embed_a, /*req_id=*/1);
  req_a.swa_kv_cache_blocks = {0};
  req_a.swa_kv_cache_block_idx_offsets = {0};
  req_a.swa_block_base_addr = snap_pool.GetPtr<void>();
  slot_res->Alloc(req_a.req_id);
  std::vector<float> out_a;
  ASSERT_TRUE(test_model->RunKda({req_a}, &out_a).OK());
  ASSERT_EQ(test_model->GetLastRouting().flash_tokens, kHalfTokens);
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  // ② 命中续算：新请求、新 slot，复用 64 token 前缀，state 从快照恢复。
  std::vector<int> full_ids(2 * kHalfTokens);
  for (size_t i = 0; i < 2 * kHalfTokens; ++i) {
    full_ids[i] = static_cast<int>(233 + i);
  }
  ForwardRequest req_b = MakeRequest(full_ids, flex_b, embed_b, /*req_id=*/2);
  req_b.prefix_cache_len = static_cast<int>(kHalfTokens);
  req_b.kv_cached_token_num = static_cast<int>(kHalfTokens);
  req_b.swa_kv_cache_blocks = {0};
  req_b.swa_kv_cache_block_idx_offsets = {0};
  req_b.swa_block_base_addr = snap_pool.GetPtr<void>();
  slot_res->Alloc(req_b.req_id);
  ASSERT_NE(slot_res->Get(req_b.req_id), slot_res->Get(req_a.req_id)) << "resumed request must use a fresh slot";
  std::vector<float> out_b;
  ASSERT_TRUE(test_model->RunKda({req_b}, &out_b).OK());
  ASSERT_EQ(test_model->GetLastRouting().flash_tokens, kHalfTokens);
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  // ③ 参照组：一次性跑完 128 token 的冷启动（另一个新 slot）。
  ForwardRequest req_c = MakeRequest(full_ids, flex_c, embed_c, /*req_id=*/3);
  slot_res->Alloc(req_c.req_id);
  std::vector<float> out_c;
  ASSERT_TRUE(test_model->RunKda({req_c}, &out_c).OK());
  ASSERT_EQ(test_model->GetLastRouting().flash_tokens, 2 * kHalfTokens);

  // ④ 续算的 64 个 token 必须与参照组后 64 个 token 一致。
  const float atol = 2e-2f;
  out_b.resize(kHalfTokens * hidden);
  for (size_t token = 0; token < kHalfTokens; ++token) {
    ExpectHiddenTokenClose(out_b, token, out_c, kHalfTokens + token, hidden, atol,
                           "prefix-cache restore vs full prefill");
  }
}

// ── 反向用例：快照被清零（等价于恢复到错误的 state）时，上面的比对必须失败 ──────────
TEST_F(KimiK3KdaSnapshotTest, CorruptedSnapshotDivergesFromFullPrefill) {
  SetDevice(0);
  KDAStateLayout* snap = SnapshotLayout();
  ASSERT_NE(snap, nullptr);

  auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddKdaWeights();
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

  auto slot_bundle = AttachSlotResource(*test_model);
  auto slot_res = slot_bundle.slots;

  Tensor snap_pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {snap->GetBlockCacheSize()});
  const size_t hidden = model_config->hidden_units;
  std::vector<FlexibleCachedCopyTask> flex_a, flex_b, flex_c;
  EmbeddingSlice embed_a, embed_b, embed_c;

  std::vector<int> full_ids(2 * kHalfTokens);
  for (size_t i = 0; i < 2 * kHalfTokens; ++i) {
    full_ids[i] = static_cast<int>(233 + i);
  }
  std::vector<int> prefix_ids(full_ids.begin(), full_ids.begin() + kHalfTokens);

  ForwardRequest req_a = MakeRequest(prefix_ids, flex_a, embed_a, /*req_id=*/1);
  req_a.swa_kv_cache_blocks = {0};
  req_a.swa_kv_cache_block_idx_offsets = {0};
  req_a.swa_block_base_addr = snap_pool.GetPtr<void>();
  slot_res->Alloc(req_a.req_id);
  ASSERT_TRUE(test_model->RunKda({req_a}).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  // 反向用例：把刚发布的快照清零。
  std::vector<uint8_t> zeros(snap->GetBlockCacheSize(), 0);
  Memcpy(snap_pool.GetPtr<void>(), zeros.data(), zeros.size(), MEMCPY_HOST_TO_DEVICE);

  ForwardRequest req_b = MakeRequest(full_ids, flex_b, embed_b, /*req_id=*/2);
  req_b.prefix_cache_len = static_cast<int>(kHalfTokens);
  req_b.kv_cached_token_num = static_cast<int>(kHalfTokens);
  req_b.swa_kv_cache_blocks = {0};
  req_b.swa_kv_cache_block_idx_offsets = {0};
  req_b.swa_block_base_addr = snap_pool.GetPtr<void>();
  slot_res->Alloc(req_b.req_id);
  std::vector<float> out_b;
  ASSERT_TRUE(test_model->RunKda({req_b}, &out_b).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  ForwardRequest req_c = MakeRequest(full_ids, flex_c, embed_c, /*req_id=*/3);
  slot_res->Alloc(req_c.req_id);
  std::vector<float> out_c;
  ASSERT_TRUE(test_model->RunKda({req_c}, &out_c).OK());

  out_b.resize(kHalfTokens * hidden);
  float max_abs_err = 0.0f;
  for (size_t token = 0; token < kHalfTokens; ++token) {
    for (size_t i = 0; i < hidden; ++i) {
      max_abs_err = std::max(max_abs_err,
                             std::abs(out_b[token * hidden + i] - out_c[(kHalfTokens + token) * hidden + i]));
    }
  }
  EXPECT_GT(max_abs_err, 1e-2f) << "corrupted snapshot did not change the result: the case would be a no-op";
}

// ── 反向用例：命中前缀但长度不按块对齐时，必须报错而不是静默恢复错 state ─────────────
// 冷跑 64 token 发布快照（绑定 FA 块 0），再构造 kv_cached = 70 的首个 forward：
// skip / block - 1 会向下取整到块 0，恢复出位置 64 的 state 而请求要的是位置 70 的 state。
TEST_F(KimiK3KdaSnapshotTest, MisalignedPrefixHitFailsInsteadOfRestoringWrongState) {
  SetDevice(0);
  KDAStateLayout* snap = SnapshotLayout();
  ASSERT_NE(snap, nullptr);

  auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddKdaWeights();
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);

  auto slot_bundle = AttachSlotResource(*test_model);
  auto slot_res = slot_bundle.slots;

  Tensor snap_pool(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {snap->GetBlockCacheSize()});
  std::vector<FlexibleCachedCopyTask> flex_a, flex_b;
  EmbeddingSlice embed_a, embed_b;

  std::vector<int> prefix_ids(kHalfTokens);
  for (size_t i = 0; i < kHalfTokens; ++i) {
    prefix_ids[i] = static_cast<int>(233 + i);
  }
  ForwardRequest req_a = MakeRequest(prefix_ids, flex_a, embed_a, /*req_id=*/1);
  req_a.swa_kv_cache_blocks = {0};
  req_a.swa_kv_cache_block_idx_offsets = {0};
  req_a.swa_block_base_addr = snap_pool.GetPtr<void>();
  slot_res->Alloc(req_a.req_id);
  ASSERT_TRUE(test_model->RunKda({req_a}).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  // 非对齐命中：kv_cached / prefix_cache_len = 70（块边界 64），必须报错。
  constexpr size_t kMisalignedHit = kHalfTokens + 6;
  std::vector<int> ids(kMisalignedHit + 1);
  for (size_t i = 0; i < ids.size(); ++i) {
    ids[i] = static_cast<int>(233 + i);
  }
  ForwardRequest req_b = MakeRequest(ids, flex_b, embed_b, /*req_id=*/2);
  req_b.prefix_cache_len = static_cast<int>(kMisalignedHit);
  req_b.kv_cached_token_num = static_cast<int>(kMisalignedHit);
  req_b.swa_kv_cache_blocks = {0};
  req_b.swa_kv_cache_block_idx_offsets = {0};
  req_b.swa_block_base_addr = snap_pool.GetPtr<void>();
  slot_res->Alloc(req_b.req_id);
  EXPECT_THROW(test_model->RunKda({req_b}), std::runtime_error);
}

}  // namespace ksana_llm
