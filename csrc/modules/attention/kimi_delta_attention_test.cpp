/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/attention/kimi_delta_attention_test_base.h"

namespace ksana_llm {

// MTP 用例需要多版本行（decode_token_num = mtp+1）。
class KimiDeltaAttentionTest : public KimiDeltaAttentionTestBase {
 protected:
  size_t MtpStepNum() const override { return kMtpStepNum; }
};

TEST_F(KimiDeltaAttentionTest, ForwardLowRankPrefillAndDecode) {
  RunPrefillAndOptionalDecode(/*use_full_rank_gate=*/false, kShortPrefillTokens, /*run_decode=*/true);
}

TEST_F(KimiDeltaAttentionTest, ForwardFullRankPrefill) {
  RunPrefillAndOptionalDecode(/*use_full_rank_gate=*/true, kShortPrefillTokens, /*run_decode=*/false);
}

TEST_F(KimiDeltaAttentionTest, ForwardLowRankChunkPrefill) {
  RunPrefillAndOptionalDecode(/*use_full_rank_gate=*/false, kLongPrefillTokens, /*run_decode=*/false);
}

TEST_F(KimiDeltaAttentionTest, VerifyThenSelectedDecodeMatchesSequentialOracle) {
  SetDevice(0);
  auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
  base_weight->AddKdaWeights();
  std::shared_ptr<BaseWeight> bs1 = base_weight;
  auto test_model = std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);
  auto slot_bundle = AttachSlotResource(*test_model);
  auto slot_res = slot_bundle.slots;

  const std::vector<int> prompt = {233, 234};
  const std::vector<int> decode_tokens = {301, 302, 303, 304};
  const size_t hidden = model_config->hidden_units;
  std::vector<int> oracle_storage = prompt;
  oracle_storage.resize(prompt.size() + decode_tokens.size(), 0);
  std::vector<FlexibleCachedCopyTask> oracle_flex;
  EmbeddingSlice oracle_embedding;
  ForwardRequest oracle_req = MakeRequest(oracle_storage, oracle_flex, oracle_embedding, /*req_id=*/1);
  oracle_req.forwarding_tokens->assign(prompt.begin(), prompt.end());
  slot_res->Alloc(oracle_req.req_id);

  std::vector<int> mtp_storage = prompt;
  mtp_storage.resize(prompt.size() + decode_tokens.size(), 0);
  std::vector<FlexibleCachedCopyTask> mtp_flex;
  EmbeddingSlice mtp_embedding;
  ForwardRequest mtp_req = MakeRequest(mtp_storage, mtp_flex, mtp_embedding, /*req_id=*/2);
  mtp_req.forwarding_tokens->assign(prompt.begin(), prompt.end());
  slot_res->Alloc(mtp_req.req_id);

  ASSERT_TRUE(test_model->RunKda({oracle_req}).OK());
  ASSERT_TRUE(test_model->RunKda({mtp_req}).OK());

  std::vector<std::vector<float>> sequential(decode_tokens.size());
  oracle_req.infer_stage = InferStage::kDecode;
  for (size_t step = 0; step < decode_tokens.size(); ++step) {
    oracle_req.forwarding_tokens->push_back(decode_tokens[step]);
    oracle_req.kv_cached_token_num = static_cast<int>(prompt.size() + step);
    oracle_req.prefix_cache_len = oracle_req.kv_cached_token_num;
    ASSERT_TRUE(test_model->RunKda({oracle_req}, &sequential[step]).OK());
    ASSERT_EQ(sequential[step].size(), hidden);
  }

  mtp_req.num_accepted_tokens = 1;
  mtp_req.infer_stage = InferStage::kDecode;
  for (size_t i = 0; i < kVerifyTokens; ++i) {
    mtp_req.forwarding_tokens->push_back(decode_tokens[i]);
  }
  mtp_req.kv_cached_token_num = static_cast<int>(prompt.size());
  mtp_req.prefix_cache_len = mtp_req.kv_cached_token_num;
  std::vector<float> verify_hidden;
  ASSERT_TRUE(test_model->RunKda({mtp_req}, &verify_hidden).OK());
  ASSERT_EQ(verify_hidden.size(), kVerifyTokens * hidden);
  for (size_t step = 0; step < kVerifyTokens; ++step) {
    ExpectHiddenTokenClose(verify_hidden, step, sequential[step], 0, hidden, 2e-2f, "verify vs sequential");
  }

  // All-reject rereads the source line that verify overwrote in place.
  mtp_req.forwarding_tokens->resize(prompt.size() + 2);
  mtp_req.kv_cached_token_num = static_cast<int>(prompt.size() + 1);
  mtp_req.prefix_cache_len = mtp_req.kv_cached_token_num;
  std::vector<float> reject_hidden;
  ASSERT_TRUE(test_model->RunKda({mtp_req}, &reject_hidden).OK());
  ASSERT_EQ(reject_hidden.size(), hidden);
  ExpectHiddenTokenClose(reject_hidden, 0, sequential[1], 0, hidden, 2e-2f,
                         "decode from overwritten source line vs sequential");
  ExpectHiddenTokenClose(reject_hidden, 0, verify_hidden, 1, hidden, 5e-3f,
                         "decode from overwritten source line vs prior verify step");

  constexpr int kAcceptedDrafts = 1;
  mtp_req.forwarding_tokens->push_back(decode_tokens[2]);
  mtp_req.num_accepted_tokens = 1 + kAcceptedDrafts;
  mtp_req.kv_cached_token_num = static_cast<int>(prompt.size() + kVerifyTokens - 1);
  mtp_req.prefix_cache_len = mtp_req.kv_cached_token_num;
  std::vector<float> selected_hidden;
  ASSERT_TRUE(test_model->RunKda({mtp_req}, &selected_hidden).OK());
  ASSERT_EQ(selected_hidden.size(), hidden);
  ExpectHiddenTokenClose(selected_hidden, 0, sequential[kAcceptedDrafts + 1], 0, hidden, 2e-2f,
                         "decode from committed line vs sequential");
  ExpectHiddenTokenClose(selected_hidden, 0, verify_hidden, kAcceptedDrafts + 1, hidden, 5e-3f,
                         "decode from committed line vs prior verify step");
}

// A split prefill whose tail is short enough to classify as a decode runs the chain in a paged
// bucket. Its tokens are all final, so the tail must leave the slot in the same state as a single
// flash prefill covering the whole prompt, which only holds if the chain's last checkpoint is
// committed to the group's canonical line.
TEST_F(KimiDeltaAttentionTest, PagedContextTailMatchesSingleFlashPrefill) {
  SetDevice(0);
  constexpr size_t kPromptTokens = 10;
  // One token runs packed decode, kVerifyTokens fills a whole state group, and the value between
  // them exercises a chain shorter than the group it checkpoints into.
  for (const size_t tail_tokens : {size_t{1}, size_t{2}, kVerifyTokens}) {
    SCOPED_TRACE("tail_tokens=" + std::to_string(tail_tokens));
    auto base_weight = std::make_shared<KimiDeltaAttentionWeight>(*model_config, runtime_config, 0, context);
    base_weight->AddKdaWeights();
    std::shared_ptr<BaseWeight> bs1 = base_weight;
    auto test_model =
        std::make_shared<KimiDeltaAttentionTestModel>(runtime_config, 0, context, bs1, block_cache_layout_);
    auto slot_bundle = AttachSlotResource(*test_model);
    auto slot_res = slot_bundle.slots;

    const size_t hidden = model_config->hidden_units;
    std::vector<int> prompt(kPromptTokens);
    for (size_t i = 0; i < kPromptTokens; ++i) {
      prompt[i] = static_cast<int>(400 + i);
    }
    std::vector<int> storage = prompt;
    storage.push_back(555);

    std::vector<int> whole_storage = storage;
    std::vector<FlexibleCachedCopyTask> whole_flex;
    EmbeddingSlice whole_embedding;
    ForwardRequest whole = MakeRequest(whole_storage, whole_flex, whole_embedding, /*req_id=*/1);
    whole.forwarding_tokens->assign(prompt.begin(), prompt.end());
    slot_res->Alloc(whole.req_id);
    ASSERT_TRUE(test_model->RunKda({whole}).OK());

    std::vector<int> split_storage = storage;
    std::vector<FlexibleCachedCopyTask> split_flex;
    EmbeddingSlice split_embedding;
    ForwardRequest split = MakeRequest(split_storage, split_flex, split_embedding, /*req_id=*/2);
    split.forwarding_tokens->assign(prompt.begin(), prompt.end() - tail_tokens);
    slot_res->Alloc(split.req_id);
    ASSERT_TRUE(test_model->RunKda({split}).OK());
    split.forwarding_tokens->assign(prompt.begin(), prompt.end());
    split.kv_cached_token_num = static_cast<int>(kPromptTokens - tail_tokens);
    split.prefix_cache_len = split.kv_cached_token_num;
    ASSERT_TRUE(test_model->RunKda({split}).OK());
    // The point of the test: the tail must really take the paged path. If routing ever sends it back
    // to flash, the commit under test stops running and the comparison below would pass vacuously.
    EXPECT_EQ(test_model->GetLastRouting().flash_tokens, 0u);
    EXPECT_EQ(test_model->GetLastRouting().paged_q_seq_lens, (std::vector<size_t>{tail_tokens}));

    std::vector<float> whole_decode, split_decode;
    for (auto* req : {&whole, &split}) {
      req->infer_stage = InferStage::kDecode;
      req->forwarding_tokens->push_back(555);
      req->kv_cached_token_num = static_cast<int>(kPromptTokens);
      req->prefix_cache_len = req->kv_cached_token_num;
    }
    ASSERT_TRUE(test_model->RunKda({whole}, &whole_decode).OK());
    ASSERT_TRUE(test_model->RunKda({split}, &split_decode).OK());
    ASSERT_EQ(whole_decode.size(), hidden);
    ASSERT_EQ(split_decode.size(), hidden);
    // The two decodes run the same kernel, but the states they read were produced by different ones,
    // so this needs the relative term.
    ExpectHiddenTokenClose(split_decode, 0, whole_decode, 0, hidden, /*atol=*/2e-2f,
                           "decode after paged context tail vs after single flash prefill", /*rtol=*/2e-2f);
  }
}

}  // namespace ksana_llm
