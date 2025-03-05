/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/batch_scheduler/batch_scheduler.h"

#include "ksana_llm/runtime/draft_generator/trie_generator.h"
#include "ksana_llm/utils/request.h"

#include "test.h"

using namespace ksana_llm;

class DraftGeneratorTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {}
  void CommonSetUp() {}
  void TearDown() override {}

 protected:
  void InitDefaultConfig() {}
};

TEST_F(DraftGeneratorTest, BasicTest) {
  std::shared_ptr<KsanaPythonInput> ksana_python_input = std::make_shared<KsanaPythonInput>();
  ksana_python_input->model_name = "schedule_output_test";
  ksana_python_input->input_tokens = {1001, 1003, 1005};
  std::shared_ptr<std::unordered_map<std::string, std::string>> req_ctx =
      std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(ksana_python_input, req_ctx);
  InferRequest infer_req(request, 0);
  infer_req.req_id = 123;
  infer_req.model_name = "schedule_output_test";
  infer_req.output_tokens = {1001, 1003, 1005};
  infer_req.infer_stage = InferStage::STAGE_CONTEXT;
  infer_req.step = 0;
  infer_req.kv_cache_blocks = {{101, 103, 105}, {101, 103, 105}};
  infer_req.is_use_prefix_cache = false;
  infer_req.prefix_cache_len = 10;
  infer_req.prefix_cache_blocks_number = 12;
  infer_req.forwarding_tokens_draft_num = 0;
  infer_req.suggested_draft_num = 16;
  infer_req.forwarding_tokens = {1001, 1003, 1005, 1, 2, 3};
  infer_req.generated_token = 2;

  TrieGenerator draft_generator;
  draft_generator.GenerateDraft(infer_req);
  EXPECT_EQ(2, infer_req.draft_tokens.size());
  EXPECT_EQ(3, infer_req.draft_tokens[0]);
  EXPECT_EQ(2, infer_req.draft_tokens[1]);
}
