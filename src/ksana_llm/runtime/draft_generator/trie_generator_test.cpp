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
  std::vector<int> input_tokens = {1001, 1003, 1005, 1, 2, 3, 2};
  int step = 0;
  int suggested_draft_num = 16;
  std::vector<int> draft_tokens;

  TrieGenerator draft_generator;
  draft_generator.GenerateDraft(input_tokens, step, suggested_draft_num, draft_tokens);
  EXPECT_EQ(2, draft_tokens.size());
  EXPECT_EQ(3, draft_tokens[0]);
  EXPECT_EQ(2, draft_tokens[1]);
}
