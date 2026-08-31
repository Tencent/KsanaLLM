/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/batch_shared/batch_shared_manager.h"

#include <gtest/gtest.h>

using namespace ksana_llm;

class BatchSharedTrieTest : public ::testing::Test {
 protected:
  BatchSharedTrie* trie;

  void SetUp() override { trie = new BatchSharedTrie(); }

  void TearDown() override { delete trie; }
};

// 测试基本构造和析构
TEST_F(BatchSharedTrieTest, ConstructorAndDestructor) {
  BatchSharedTrie localTrie;
  // 构造函数会创建root节点
  EXPECT_NE(nullptr, trie->root_);
  EXPECT_NE(nullptr, localTrie.root_);
}

// 测试清空功能
TEST_F(BatchSharedTrieTest, ClearFunction) {
  std::vector<int> tokens = {1, 2, 3};
  BatchSharedInput input(tokens, 1, 0, tokens.size());
  BatchSharedOutput output;

  trie->Insert(input, output);
  EXPECT_TRUE(output.shared_ids.empty());
  trie->Clear();

  // 再次插入应该能够正常工作
  BatchSharedOutput output2;
  trie->Insert(input, output2);
  EXPECT_TRUE(output2.shared_ids.empty());
}

// 测试基本插入功能
TEST_F(BatchSharedTrieTest, BasicInsertion) {
  std::vector<int> tokens = {1, 2, 3};
  BatchSharedInput input(tokens, 1, 0, tokens.size());
  BatchSharedOutput output;

  trie->Insert(input, output);
  // 第一次插入不应该有任何req_list输出
  EXPECT_TRUE(output.shared_ids.empty());
}

// 测试重复路径的插入
TEST_F(BatchSharedTrieTest, DuplicatePathInsertion) {
  std::vector<int> tokens = {1, 2, 3};
  BatchSharedInput input1(tokens, 1, 1, tokens.size());
  BatchSharedInput input2(tokens, 2, 1, tokens.size());
  BatchSharedOutput output1, output2;

  trie->Insert(input1, output1);
  trie->Insert(input2, output2);

  EXPECT_TRUE(output1.shared_ids.empty());
  // 第二次插入应该在output中包含之前的id
  EXPECT_EQ(output2.shared_ids.size(), 1);
  EXPECT_EQ(output2.shared_ids[0], 1);
}

// 测试不同长度序列的插入
TEST_F(BatchSharedTrieTest, DifferentLengthInsertion) {
  std::vector<int> tokens1 = {1, 2, 3, 4};
  std::vector<int> tokens2 = {1, 2, 3, 5};
  BatchSharedInput input1(tokens1, 1, 0, tokens1.size());
  BatchSharedInput input2(tokens2, 2, 2, tokens2.size());
  BatchSharedOutput output1, output2;

  trie->Insert(input1, output1);
  trie->Insert(input2, output2);

  EXPECT_TRUE(output1.shared_ids.empty());
  // 第二次插入应该在output中包含之前的id
  EXPECT_EQ(output2.shared_ids.size(), 1);
  EXPECT_EQ(output2.shared_ids[0], 1);
}

// 测试空序列
TEST_F(BatchSharedTrieTest, EmptySequence) {
  std::vector<int> tokens;
  BatchSharedInput input(tokens, 1, 0, tokens.size());
  BatchSharedOutput output;

  trie->Insert(input, output);
  EXPECT_TRUE(output.shared_ids.empty());
}

// 测试BatchSharedInput构造函数
TEST_F(BatchSharedTrieTest, InputConstructor) {
  std::vector<int> tokens = {1, 2, 3};

  // 正常情况
  BatchSharedInput input1(tokens, 1, 1, tokens.size());
  EXPECT_EQ(input1.tokens.size(), 3);
  EXPECT_EQ(input1.tokens[0], 1);
  EXPECT_EQ(input1.tokens[1], 2);
  EXPECT_EQ(input1.tokens[2], 3);
  EXPECT_EQ(input1.id, 1);
  EXPECT_EQ(input1.start, 1);

  // start为负数的情况
  BatchSharedInput input3(tokens, 1, -1, tokens.size());
  EXPECT_EQ(input3.start, -1);
}

// 测试复杂的插入场景
TEST_F(BatchSharedTrieTest, ComplexInsertion) {
  std::vector<int> tokens1 = {1, 2, 3, 4};
  std::vector<int> tokens2 = {1, 2, 5, 6};
  std::vector<int> tokens3 = {1, 2, 3, 4};

  BatchSharedInput input1(tokens1, 1, 0, tokens1.size());
  BatchSharedInput input2(tokens2, 2, 1, tokens2.size());
  BatchSharedInput input3(tokens3, 3, 1, tokens3.size());

  BatchSharedOutput output1, output2, output3;

  trie->Insert(input1, output1);
  trie->Insert(input2, output2);
  trie->Insert(input3, output3);

  EXPECT_TRUE(output1.shared_ids.empty());
  EXPECT_EQ(output2.shared_ids.size(), 1);
  EXPECT_EQ(output2.shared_ids[0], 1);
  EXPECT_EQ(output3.shared_ids.size(), 2);
  EXPECT_EQ(output3.shared_ids[0], 1);
  EXPECT_EQ(output3.shared_ids[1], 1);
}

// 测试涉及prefix cache的插入场景
TEST_F(BatchSharedTrieTest, PrefixCacheInsertion) {
  std::vector<int> tokens1 = {1, 2, 3, 4};
  std::vector<int> tokens2 = {1, 2, 3, 5};
  std::vector<int> tokens3 = {1, 2, 3, 4};

  BatchSharedInput input1(tokens1, 1, 3, tokens1.size());
  BatchSharedInput input2(tokens2, 2, 1, tokens2.size());
  BatchSharedInput input3(tokens3, 3, 1, tokens3.size());

  BatchSharedOutput output1, output2, output3;

  trie->Insert(input1, output1);
  trie->Insert(input2, output2);
  trie->Insert(input3, output3);

  EXPECT_TRUE(output1.shared_ids.empty());
  EXPECT_TRUE(output2.shared_ids.empty());
  EXPECT_EQ(output3.shared_ids.size(), 2);
  EXPECT_EQ(output3.shared_ids[0], 2);
  EXPECT_EQ(output3.shared_ids[1], 2);
}

TEST_F(BatchSharedTrieTest, PartialEndInsertion) {
  std::vector<int> tokens = {1, 2, 3, 4};
  BatchSharedInput input_a(tokens, 1, 0, 2);
  BatchSharedInput input_b(tokens, 2, 0, 2);
  BatchSharedOutput output_a, output_b;

  trie->Insert(input_a, output_a);
  trie->Insert(input_b, output_b);

  EXPECT_TRUE(output_a.shared_ids.empty());
  ASSERT_EQ(output_b.shared_ids.size(), 1);
  EXPECT_EQ(output_b.shared_ids[0], 1);
}

TEST_F(BatchSharedTrieTest, MultiLevelSharingChain) {
  std::vector<int> tokens_a = {1, 2, 3, 4};
  std::vector<int> tokens_b = {1, 2, 9, 9};
  std::vector<int> tokens_c = {1, 2, 9, 9};
  BatchSharedInput input_a(tokens_a, 1, 0, tokens_a.size());
  BatchSharedInput input_b(tokens_b, 2, 0, tokens_b.size());
  BatchSharedInput input_c(tokens_c, 3, 0, tokens_c.size());
  BatchSharedOutput output_a, output_b, output_c;

  trie->Insert(input_a, output_a);
  trie->Insert(input_b, output_b);
  trie->Insert(input_c, output_c);

  EXPECT_TRUE(output_a.shared_ids.empty());
  ASSERT_EQ(output_b.shared_ids.size(), 2);
  EXPECT_EQ(output_b.shared_ids[0], 1);
  EXPECT_EQ(output_b.shared_ids[1], 1);
  ASSERT_EQ(output_c.shared_ids.size(), 3);
  EXPECT_EQ(output_c.shared_ids[0], 1);
  EXPECT_EQ(output_c.shared_ids[1], 1);
  EXPECT_EQ(output_c.shared_ids[2], 2);
}

TEST_F(BatchSharedTrieTest, ClearRemovesResidualSharedIds) {
  std::vector<int> tokens = {1, 2, 3};
  BatchSharedOutput output_a, output_b, output_after_clear, output_refill_first, output_refill_second;

  trie->Insert(BatchSharedInput(tokens, 1, 0, tokens.size()), output_a);
  trie->Insert(BatchSharedInput(tokens, 2, 0, tokens.size()), output_b);
  ASSERT_EQ(output_b.shared_ids.size(), 2);
  EXPECT_EQ(output_b.shared_ids[0], 1);
  EXPECT_EQ(output_b.shared_ids[1], 1);

  trie->Clear();
  trie->Insert(BatchSharedInput(tokens, 2, 0, tokens.size()), output_after_clear);
  EXPECT_TRUE(output_after_clear.shared_ids.empty());

  trie->Clear();
  trie->Insert(BatchSharedInput(tokens, 1, 0, tokens.size()), output_refill_first);
  trie->Insert(BatchSharedInput(tokens, 2, 0, tokens.size()), output_refill_second);
  EXPECT_TRUE(output_refill_first.shared_ids.empty());
  ASSERT_EQ(output_refill_second.shared_ids.size(), 2);
  EXPECT_EQ(output_refill_second.shared_ids[0], 1);
  EXPECT_EQ(output_refill_second.shared_ids[1], 1);
}
