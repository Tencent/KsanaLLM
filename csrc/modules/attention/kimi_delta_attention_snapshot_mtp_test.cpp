/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// KDA state 快照 × MTP：链式校验时按 version 行发布，换新 slot 后恢复。
//  参考组：slot a 一次跑完 64 token，再 decode 1 个 token → out_ref
//  被测组：slot b 跑 63 token，再用链式校验送 2 个 token（kv_cached=63），其中位置 64 的那个
//          version 行被发布；另起 slot c 命中 64 token 前缀（恢复快照）后 decode 1 个 token → out_test
// 恢复正确时 out_test 应与 out_ref 一致；把快照清零后必须不一致（反向用例）。
// 本 binary 的 mtp_step_num = 2，即每个 slot 有 3 个 version；块边界刻意落在中间那一行。

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/kda_cache_layout.h"
#include "device/device_utils.h"
#include "modules/attention/kimi_delta_attention.h"
#include "modules/attention/kimi_delta_attention_test_base.h"

namespace ksana_llm {
namespace {

constexpr size_t kPrefillTokens = 64;  // 快照边界
constexpr size_t kMtpSteps = 2;        // → decode_token_num = kMtpSteps + 1 = 3
// flash 段停在边界前 kMtpSteps 个 token，让边界（64）落到链中间那一行。
constexpr size_t kFlashPrefixTokens = kPrefillTokens - kMtpSteps;

}  // namespace

class KimiK3KdaSnapshotMtpTest : public KimiDeltaAttentionTestBase {
 protected:
  size_t MtpStepNum() const override { return kMtpSteps; }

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

  struct Harness {
    std::shared_ptr<KimiDeltaAttentionTestModel> model;
    SlotResources slot_bundle;  // manager 必须比 model 活得久
    std::shared_ptr<KimiK3CompressorSlotResource> slots;
    Tensor snap_pool;
  };

  Harness MakeHarness(size_t pool_blocks) {
    auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
    base_weight->AddKdaWeights();
    std::shared_ptr<BaseWeight> bs1 = base_weight;
    Harness h;
    h.model = std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);
    h.slot_bundle = AttachSlotResource(*h.model);
    h.slots = h.slot_bundle.slots;
    h.snap_pool = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                         {pool_blocks * SnapshotLayout()->GetBlockCacheSize()});
    return h;
  }

  // 造一个"隐藏态按全局 token 位置生成"的请求（RunKda 用 token 位置做伪随机种子）。
  ForwardRequest MakeSeqRequest(size_t tokens, int64_t req_id, std::vector<FlexibleCachedCopyTask>& flex,
                                EmbeddingSlice& embedding, Harness& h) {
    std::vector<int> ids(tokens);
    for (size_t i = 0; i < tokens; ++i) {
      ids[i] = static_cast<int>(233 + i);
    }
    ForwardRequest req = MakeRequest(ids, flex, embedding, req_id);
    req.swa_kv_cache_blocks = {0};
    req.swa_kv_cache_block_idx_offsets = {0};
    req.swa_block_base_addr = h.snap_pool.GetPtr<void>();
    h.slots->Alloc(req.req_id);
    return req;
  }
};

TEST_F(KimiK3KdaSnapshotMtpTest, MtpChainPublishThenRestoreMatchesReferenceDecode) {
  SetDevice(0);
  ASSERT_NE(SnapshotLayout(), nullptr);
  Harness h = MakeHarness(/*pool_blocks=*/1);
  const size_t hidden = model_config->hidden_units;

  std::vector<FlexibleCachedCopyTask> flex_ref, flex_seq, flex_new;
  EmbeddingSlice embed_ref, embed_seq, embed_new;

  // ── 参考：slot a，一次 flash prefill 64 token，再 decode 1 token ──────────────
  ForwardRequest ref = MakeSeqRequest(kPrefillTokens, /*req_id=*/1, flex_ref, embed_ref, h);
  std::vector<float> ref_prefill;
  ASSERT_TRUE(h.model->RunKda({ref}, &ref_prefill).OK());
  ASSERT_EQ(h.model->GetLastRouting().flash_tokens, kPrefillTokens);
  ref.infer_stage = InferStage::kDecode;
  ref.forwarding_tokens->push_back(999);
  ref.kv_cached_token_num = static_cast<int>(kPrefillTokens);
  ref.prefix_cache_len = static_cast<int>(kPrefillTokens);
  std::vector<float> ref_decode;
  ASSERT_TRUE(h.model->RunKda({ref}, &ref_decode).OK());
  ASSERT_EQ(ref_decode.size(), hidden);

  // ── 被测：slot b，flash 63 token + 链式 verify 2 token（发布 pos=64 的版本行）───
  ForwardRequest seq = MakeSeqRequest(kPrefillTokens + 1, /*req_id=*/2, flex_seq, embed_seq, h);
  seq.forwarding_tokens->resize(kFlashPrefixTokens);
  std::vector<float> seq_prefill;
  ASSERT_TRUE(h.model->RunKda({seq}, &seq_prefill).OK());
  ASSERT_EQ(h.model->GetLastRouting().flash_tokens, kFlashPrefixTokens);

  seq.forwarding_tokens->resize(kPrefillTokens + 1);
  seq.infer_stage = InferStage::kDecode;
  seq.kv_cached_token_num = static_cast<int>(kFlashPrefixTokens);
  seq.prefix_cache_len = static_cast<int>(kFlashPrefixTokens);
  seq.num_accepted_tokens = static_cast<int>(kMtpSteps);
  std::vector<float> seq_verify;
  ASSERT_TRUE(h.model->RunKda({seq}, &seq_verify).OK());
  // 必须真的走 chain（q_seq_len == decode_token_num），否则发布逻辑没被执行。
  EXPECT_EQ(h.model->GetLastRouting().flash_tokens, 0u);
  EXPECT_EQ(h.model->GetLastRouting().paged_q_seq_lens, (std::vector<size_t>{kMtpSteps + 1}));
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  // ── 被测续段：slot c，命中 64 token 前缀（restore）→ decode 1 token ───────────
  ForwardRequest next = MakeSeqRequest(kPrefillTokens + 1, /*req_id=*/3, flex_new, embed_new, h);
  ASSERT_NE(h.slots->Get(next.req_id), h.slots->Get(ref.req_id));
  next.infer_stage = InferStage::kDecode;
  next.kv_cached_token_num = static_cast<int>(kPrefillTokens);
  next.prefix_cache_len = static_cast<int>(kPrefillTokens);
  next.forwarding_tokens->resize(kPrefillTokens + 1);
  std::vector<float> next_decode;
  ASSERT_TRUE(h.model->RunKda({next}, &next_decode).OK());
  ASSERT_EQ(next_decode.size(), hidden);

  // 快照恢复 + 链式发布都没问题时，两步 decode 必须一致（跨 kernel，留 rtol）。
  ExpectHiddenTokenClose(next_decode, 0, ref_decode, 0, hidden, /*atol=*/2e-2f,
                         "MTP chain snapshot restore vs reference decode", /*rtol=*/2e-2f);
}

TEST_F(KimiK3KdaSnapshotMtpTest, MtpCorruptedSnapshotDiverges) {
  SetDevice(0);
  ASSERT_NE(SnapshotLayout(), nullptr);
  Harness h = MakeHarness(/*pool_blocks=*/1);
  const size_t hidden = model_config->hidden_units;

  std::vector<FlexibleCachedCopyTask> flex_ref, flex_seq, flex_new;
  EmbeddingSlice embed_ref, embed_seq, embed_new;

  // 参考组 decode（与上一个用例相同）。
  ForwardRequest ref = MakeSeqRequest(kPrefillTokens, /*req_id=*/1, flex_ref, embed_ref, h);
  ASSERT_TRUE(h.model->RunKda({ref}).OK());
  ref.infer_stage = InferStage::kDecode;
  ref.forwarding_tokens->push_back(999);
  ref.kv_cached_token_num = static_cast<int>(kPrefillTokens);
  ref.prefix_cache_len = static_cast<int>(kPrefillTokens);
  std::vector<float> ref_decode;
  ASSERT_TRUE(h.model->RunKda({ref}, &ref_decode).OK());

  // 造出一份快照：先跑 63 token，再用链式校验送 2 个 token。
  ForwardRequest seq = MakeSeqRequest(kPrefillTokens + 1, /*req_id=*/2, flex_seq, embed_seq, h);
  seq.forwarding_tokens->resize(kFlashPrefixTokens);
  ASSERT_TRUE(h.model->RunKda({seq}).OK());
  seq.forwarding_tokens->resize(kPrefillTokens + 1);
  seq.infer_stage = InferStage::kDecode;
  seq.kv_cached_token_num = static_cast<int>(kFlashPrefixTokens);
  seq.prefix_cache_len = static_cast<int>(kFlashPrefixTokens);
  ASSERT_TRUE(h.model->RunKda({seq}).OK());
  StreamSynchronize(context->device->GetPrimaryComputeStream());

  // 反向用例：把已发布的快照清零（等价于恢复到错误的 state），命中后的输出必须明显分叉。
  std::vector<uint8_t> zero_block(h.snap_pool.GetTotalBytes(), 0);
  Memcpy(h.snap_pool.GetPtr<void>(), zero_block.data(), zero_block.size(), MEMCPY_HOST_TO_DEVICE);
  ForwardRequest next = MakeSeqRequest(kPrefillTokens + 1, /*req_id=*/3, flex_new, embed_new, h);
  next.infer_stage = InferStage::kDecode;
  next.kv_cached_token_num = static_cast<int>(kPrefillTokens);
  next.prefix_cache_len = static_cast<int>(kPrefillTokens);
  next.forwarding_tokens->resize(kPrefillTokens + 1);
  std::vector<float> next_decode;
  ASSERT_TRUE(h.model->RunKda({next}, &next_decode).OK());
  ASSERT_EQ(next_decode.size(), hidden);

  float max_abs_err = 0.0f;
  for (size_t i = 0; i < hidden; ++i) {
    max_abs_err = std::max(max_abs_err, std::abs(next_decode[i] - ref_decode[i]));
  }
  EXPECT_GT(max_abs_err, 1e-2f) << "corrupted snapshot did not change the result: the case would be a no-op";
}

}  // namespace ksana_llm
