/* Copyright 2025 Tencent Inc.  All rights reserved.*/
/* ==============================================================================*/

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "utils/grammar_backend.h"
#include "utils/grammar_matcher.h"
#include "configure/environment.h"
#include "tests/test.h"

namespace ksana_llm {

class GrammarBackendTest : public testing::Test {
 protected:
  void SetUp() override {
    // 创建一个简单的词汇表
    vocab_info_.vocab = {
        "hello", "world", "test", "json", "name", "age", "value",
        "\"", ":", ",", "{", "}", "[", "]", " ", "\n", "\t",
        "true", "false", "null", "123", "456", "abc", "def"
    };
    vocab_info_.vocab_size = vocab_info_.vocab.size();
    vocab_info_.stop_token_ids = {0, 1, 2};  // 假设前几个token是停止token
    vocab_info_.initialized = true;
    vocab_info_.vocab_type = 0;  // RAW
    vocab_info_.add_prefix_space = false;

    grammar_backend_ = GrammarBackend::Create(vocab_info_);
    ASSERT_NE(grammar_backend_, nullptr);
  }

  void TearDown() override {
    grammar_backend_.reset();
  }

  VocabInfo vocab_info_;
  std::unique_ptr<GrammarBackend> grammar_backend_;
};

TEST_F(GrammarBackendTest, InitializationTest) {
  EXPECT_TRUE(grammar_backend_->IsInitialized());
  EXPECT_EQ(grammar_backend_->GetTokenizerInfo().GetVocabSize(), vocab_info_.vocab_size);
}

TEST_F(GrammarBackendTest, CompileJSONSchemaTest) {
  // 测试编译简单的JSON schema
  std::string simple_schema = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"},
      "age": {"type": "number"}
    },
    "required": ["name", "age"]
  })";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(simple_schema);
  EXPECT_NE(compiled_grammar, nullptr);

  if (compiled_grammar) {
    // 检查编译后的语法是否有效
    EXPECT_GT(compiled_grammar->MemorySizeBytes(), 0);

    // 测试TokenizerInfo
    const auto& tokenizer_info = compiled_grammar->GetTokenizerInfo();
    EXPECT_EQ(tokenizer_info.GetVocabSize(), vocab_info_.vocab_size);
  }
}

TEST_F(GrammarBackendTest, CompileAllConstraintTypesTest) {
  const auto regex = grammar_backend_->CompileRegex(R"([a-z]+)");
  const auto grammar = grammar_backend_->CompileGrammar(R"(root ::= "abc")");
  const auto structural_tag = grammar_backend_->CompileStructuralTag(
      R"({"type":"structural_tag","format":{"type":"const_string","value":"abc"}})");

  ASSERT_NE(regex, nullptr);
  ASSERT_NE(grammar, nullptr);
  ASSERT_NE(structural_tag, nullptr);
  EXPECT_GT(regex->MemorySizeBytes(), 0);
  EXPECT_GT(grammar->MemorySizeBytes(), 0);
  EXPECT_GT(structural_tag->MemorySizeBytes(), 0);
}

TEST_F(GrammarBackendTest, CompileModelToolStructuralTagTest) {
  // This is the same nested format emitted by XGrammar's glm_4_7 model
  // builder: model delimiters plus a per-tool JSON Schema using glm_xml style.
  const auto structural_tag = grammar_backend_->CompileStructuralTag(R"({
    "type": "structural_tag",
    "format": {
      "type": "triggered_tags",
      "triggers": ["<tool_call>"],
      "tags": [{
        "type": "tag",
        "begin": "<tool_call>get_weather",
        "content": {
          "type": "json_schema",
          "json_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
          },
          "style": "glm_xml",
          "any_order": false,
          "max_whitespace_cnt": null
        },
        "end": "</tool_call>"
      }],
      "at_least_one": false,
      "stop_after_first": false,
      "excludes": []
    }
  })");

  ASSERT_NE(structural_tag, nullptr);
  EXPECT_GT(structural_tag->MemorySizeBytes(), 0);
}

TEST_F(GrammarBackendTest, DeepSeekV41StructuralTagMasksTypedParametersTest) {
  const std::string begin = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n";
  const std::string city =
      "<｜DSML｜ parameter name=\"city\" string=\"true\">Beijing</｜DSML｜ parameter>\n";
  const std::string count =
      "<｜DSML｜ parameter name=\"count\" string=\"false\">2</｜DSML｜ parameter>\n";
  const std::string wrong_type =
      "<｜DSML｜ parameter name=\"count\" string=\"true\">2</｜DSML｜ parameter>\n";
  const std::string end = "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  VocabInfo vocab = vocab_info_;
  vocab.vocab = {"<eos>", begin, city, count, wrong_type, end};
  vocab.vocab_size = vocab.vocab.size();
  vocab.stop_token_ids = {0};
  auto backend = GrammarBackend::Create(vocab);
  auto grammar = backend->CompileStructuralTag(R"({
    "type": "structural_tag",
    "format": {"type": "sequence", "elements": [
      {"type": "const_string", "value": "\n\n<｜DSML｜ calls>\n"},
      {"type": "tag", "begin": "<｜DSML｜ invoke name=\"get_weather\">\n",
       "content": {"type": "json_schema", "style": "deepseek_v4_1_xml",
         "json_schema": {"type": "object", "properties": {
           "city": {"type": "string"}, "count": {"type": "integer"}},
           "required": ["city", "count"], "additionalProperties": false}},
       "end": "</｜DSML｜ invoke>\n"},
      {"type": "const_string", "value": "</｜DSML｜ calls>"}
    ]}
  })");
  auto matcher = backend->CreateMatcher(grammar);
  std::vector<int32_t> mask(xgrammar::GetBitmaskSize(vocab.vocab_size));
  for (int token : {1, 2, 3, 5, 0}) {
    matcher->FillNextTokenBitmask(mask.data());
    EXPECT_NE(static_cast<uint32_t>(mask[token / 32]) & (1u << (token % 32)), 0u);
    if (token == 3) {
      EXPECT_EQ(static_cast<uint32_t>(mask[0]) & (1u << 4), 0u);
      EXPECT_FALSE(matcher->AcceptToken(4));
      matcher->Rollback(1);
      ASSERT_TRUE(matcher->AcceptToken(2));
    }
    ASSERT_TRUE(matcher->AcceptToken(token));
  }
  EXPECT_TRUE(matcher->IsTerminated());
}

TEST_F(GrammarBackendTest, CreateMatcherTest) {
  // 首先编译一个JSON schema
  std::string schema = R"({
    "type": "object",
    "properties": {
      "message": {"type": "string"}
    }
  })";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(schema);
  ASSERT_NE(compiled_grammar, nullptr);

  // 创建matcher
  auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
  EXPECT_NE(matcher, nullptr);

  if (matcher) {
    EXPECT_TRUE(matcher->IsInitialized());
    EXPECT_FALSE(matcher->IsTerminated());
  }
}

TEST_F(GrammarBackendTest, MatcherTokenAcceptanceTest) {
  // 编译一个简单的JSON schema
  std::string schema = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"}
    }
  })";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(schema);
  ASSERT_NE(compiled_grammar, nullptr);

  auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
  ASSERT_NE(matcher, nullptr);
  ASSERT_TRUE(matcher->IsInitialized());

  EXPECT_TRUE(matcher->AcceptToken(10));  // "{"
  EXPECT_FALSE(matcher->AcceptToken(4));  // "name" needs an opening quote.
  EXPECT_FALSE(matcher->IsTerminated());
}

TEST_F(GrammarBackendTest, MatcherBitmaskTest) {
  // 编译JSON schema
  std::string schema = R"({
    "type": "object",
    "properties": {
      "value": {"type": "number"}
    }
  })";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(schema);
  ASSERT_NE(compiled_grammar, nullptr);

  auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
  ASSERT_NE(matcher, nullptr);
  ASSERT_TRUE(matcher->IsInitialized());

  // 创建bitmask缓冲区
  // bitmask大小通常是 (vocab_size + 31) / 32 * 4 字节
  int bitmask_size = (vocab_info_.vocab_size + 31) / 32;
  std::vector<int32_t> bitmask(bitmask_size, 0);

  ASSERT_TRUE(matcher->FillNextTokenBitmask(bitmask.data(), 0));
  EXPECT_NE(static_cast<uint32_t>(bitmask[0]) & (uint32_t{1} << 10), 0u);  // "{"
  EXPECT_EQ(static_cast<uint32_t>(bitmask[0]) & (uint32_t{1} << 23), 0u);  // "def"
}

TEST_F(GrammarBackendTest, ComplexJSONSchemaTest) {
  // 测试更复杂的JSON schema
  std::string complex_schema = R"({
    "type": "object",
    "properties": {
      "users": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "age": {"type": "number"},
            "active": {"type": "boolean"}
          },
          "required": ["name", "age"]
        }
      },
      "total": {"type": "number"}
    },
    "required": ["users"]
  })";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(complex_schema);
  EXPECT_NE(compiled_grammar, nullptr);

  if (compiled_grammar) {
    EXPECT_GT(compiled_grammar->MemorySizeBytes(), 0);

    auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
    EXPECT_NE(matcher, nullptr);

    if (matcher) {
      EXPECT_TRUE(matcher->IsInitialized());
      EXPECT_FALSE(matcher->IsTerminated());
    }
  }
}

TEST_F(GrammarBackendTest, InvalidSchemaTest) {
  // 测试无效的JSON schema
  std::string invalid_schema = "{ invalid json schema }";

  // 这应该抛出异常或返回nullptr
  EXPECT_THROW({
    auto compiled_grammar = grammar_backend_->CompileJSONSchema(invalid_schema);
  }, std::exception);
}

TEST_F(GrammarBackendTest, EmptySchemaTest) {
  // 测试空schema
  std::string empty_schema = "{}";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(empty_schema);
  EXPECT_NE(compiled_grammar, nullptr);

  if (compiled_grammar) {
    auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
    EXPECT_NE(matcher, nullptr);
  }
}

TEST_F(GrammarBackendTest, GrammarMatcherAcceptTokenExceptionHandlingTest) {
  // Create a valid compiled grammar and matcher first
  std::string schema = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"}
    }
  })";

  auto compiled_grammar = grammar_backend_->CompileJSONSchema(schema);
  ASSERT_NE(compiled_grammar, nullptr);

  auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
  ASSERT_NE(matcher, nullptr);
  ASSERT_TRUE(matcher->IsInitialized());

  // Test AcceptToken with potentially problematic token IDs
  // These should trigger the exception handling in AcceptToken

  // Test with extremely large token ID (likely to cause issues)
  bool result1 = matcher->AcceptToken(INT_MAX);
  EXPECT_FALSE(result1);  // Should return false due to exception handling

  // Test with negative token ID (invalid)
  bool result2 = matcher->AcceptToken(-1);
  EXPECT_FALSE(result2);  // Should return false due to exception handling

  // Test with token ID beyond vocab size
  int large_token_id = vocab_info_.vocab_size + 10000;
  bool result3 = matcher->AcceptToken(large_token_id);
  EXPECT_FALSE(result3);  // Should return false due to exception handling

  // Verify matcher is still functional after exception handling
  EXPECT_TRUE(matcher->IsInitialized());
}

TEST_F(GrammarBackendTest, SingleRowMaskRejectsNullDataAndRemainsUsable) {
  ASSERT_NE(grammar_backend_, nullptr);
  auto compiled_grammar = grammar_backend_->CompileRegex("abc");
  ASSERT_NE(compiled_grammar, nullptr);
  auto matcher = grammar_backend_->CreateMatcher(compiled_grammar);
  ASSERT_NE(matcher, nullptr);
  std::vector<int32_t> bitmask(xgrammar::GetBitmaskSize(vocab_info_.vocab_size), 0);
  ASSERT_TRUE(matcher->FillNextTokenBitmask(bitmask.data()));
  EXPECT_EQ(static_cast<uint32_t>(bitmask[0]) & ((uint32_t{1} << 24) - 1), uint32_t{1} << 22);
  EXPECT_THROW(matcher->FillNextTokenBitmask(nullptr), std::invalid_argument);
  EXPECT_THROW(matcher->FillNextTokenBitmask(bitmask.data(), 1), std::runtime_error);
  EXPECT_THROW(matcher->FillNextTokenBitmask(bitmask.data(), -1), std::runtime_error);
  ASSERT_TRUE(matcher->FillNextTokenBitmask(bitmask.data()));
  EXPECT_FALSE(matcher->AcceptToken(23));  // 'def' cannot replace 'abc'.
  ASSERT_TRUE(matcher->AcceptToken(22));
  EXPECT_TRUE(matcher->IsCompleted());
  ASSERT_TRUE(matcher->FillNextTokenBitmask(bitmask.data()));
  EXPECT_EQ(static_cast<uint32_t>(bitmask[0]) & ((uint32_t{1} << 24) - 1), 7u);  // Only stop tokens.
}

}  // namespace ksana_llm
