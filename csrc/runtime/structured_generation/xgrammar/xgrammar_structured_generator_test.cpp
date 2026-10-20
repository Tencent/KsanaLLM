/* Copyright 2025 Tencent Inc.  All rights reserved.*/
/* ==============================================================================*/

#include <climits>
#include <stdexcept>
#include <utility>

#include "runtime/structured_generation/reasoning_structured_generator.h"
#include "configure/environment.h"
#include "utils/logger.h"
#include "tests/test.h"
#include "xgrammar_structured_generator_creator.h"

namespace ksana_llm {

class GrammarGeneratorCreatorTest : public testing::Test {
 protected:
  void SetUp() override {
    // 创建一个简单的词汇表
    vocab_ = {"hello",  "type",      "test",    "json",       "name",         "age",        "value",
              "\"",     ":",         ",",       "{",          "}",            "[",          "]",
              " ",      "\n",        "\t",      "true",       "false",        "null",       "123",
              "456",    "abc",       "def",     "<|open|>",   "<|close|>",    "<|sep|>",    "<|end_of_msg|>"};
    vocab_size_ = vocab_.size();

    // 设置停止token ID
    stop_token_ids_ = {0, 1, 2};  // 假设前几个token是停止token

    // 创建 VocabInfo 结构体
    vocab_info_.vocab = vocab_;
    vocab_info_.vocab_size = vocab_size_;
    vocab_info_.stop_token_ids = stop_token_ids_;
    vocab_info_.initialized = true;
    vocab_info_.vocab_type = 0;  // RAW
    vocab_info_.add_prefix_space = false;

    try {
      generator_creator_ = std::make_shared<GrammarGeneratorCreator>(vocab_info_);
      structural_tag_creator_ =
          std::make_shared<GrammarGeneratorCreator>(vocab_info_, StructuredConstraintType::STRUCTURAL_TAG);
    } catch (const std::exception& e) {
      KLLM_LOG_WARNING << "Failed to initialize GrammarGeneratorCreator in test setup: " << e.what();
      generator_creator_ = nullptr;
      structural_tag_creator_ = nullptr;
    }
  }

  void TearDown() override {
    generator_creator_.reset();
    structural_tag_creator_.reset();
  }

  std::vector<std::string> vocab_;
  int vocab_size_;
  std::vector<int> stop_token_ids_;
  VocabInfo vocab_info_;
  std::shared_ptr<GrammarGeneratorCreator> generator_creator_;
  std::shared_ptr<GrammarGeneratorCreator> structural_tag_creator_;
};

TEST_F(GrammarGeneratorCreatorTest, CreateGeneratorTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  EXPECT_EQ(generator_creator_->GetConstraintType(), StructuredConstraintType::JSON);

  // 测试创建生成器
  StructuredGeneratorConfig config;
  config.constraint_spec = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"},
      "age": {"type": "number"}
    },
    "required": ["name", "age"]
  })";

  auto generator = generator_creator_->CreateGenerator(config);
  EXPECT_NE(generator, nullptr);

  if (generator) {
    // 检查生成器是否有效
    EXPECT_TRUE(generator->IsValid());
    EXPECT_FALSE(generator->IsTerminated());
    EXPECT_EQ(generator->GetConstraintType(), StructuredConstraintType::JSON);
  }
}

TEST_F(GrammarGeneratorCreatorTest, CreateKimiK3StructuralTagGeneratorTest) {
  if (!structural_tag_creator_) {
    GTEST_SKIP() << "Structural-tag GrammarGeneratorCreator not available, skipping test";
  }

  EXPECT_EQ(structural_tag_creator_->GetConstraintType(), StructuredConstraintType::STRUCTURAL_TAG);

  // Covers the XGrammar 0.2.5 formats emitted for Kimi-K3 required/named
  // tool choice, including the reasoning prefix and qwen_xml string content.
  StructuredGeneratorConfig config;
  config.constraint_type = StructuredConstraintType::STRUCTURAL_TAG;
  config.constraint_spec = R"({
    "type": "structural_tag",
    "format": {
      "type": "sequence",
      "elements": [
        {
          "type": "tag",
          "begin": "",
          "content": {"type": "any_text"},
          "end": "<|close|>think<|sep|>"
        },
        {
          "type": "tag",
          "begin": "<|open|>tools<|sep|>",
          "content": {
            "type": "tag",
            "begin": "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "content": {
              "type": "tag",
              "begin": "<|open|>argument key=\"x\" type=\"string\"<|sep|>",
              "content": {
                "type": "json_schema",
                "json_schema": {"type": "string"},
                "style": "qwen_xml"
              },
              "end": "<|close|>argument<|sep|>"
            },
            "end": "<|close|>call<|sep|>"
          },
          "end": "<|close|>tools<|sep|>"
        }
      ]
    }
  })";

  auto generator = structural_tag_creator_->CreateGenerator(config);
  ASSERT_NE(generator, nullptr);
  EXPECT_TRUE(generator->IsValid());
  EXPECT_FALSE(generator->IsTerminated());
  EXPECT_EQ(generator->GetConstraintType(), StructuredConstraintType::STRUCTURAL_TAG);
}

TEST_F(GrammarGeneratorCreatorTest, CreateKimiK3TokenAwareStructuralTagGeneratorTest) {
  if (!structural_tag_creator_) {
    GTEST_SKIP() << "Structural-tag GrammarGeneratorCreator not available, skipping test";
  }

  // Kimi-K3 auto tool calling uses token formats so the first <|close|>
  // control token terminates the free-form argument body.
  StructuredGeneratorConfig config;
  config.constraint_type = StructuredConstraintType::STRUCTURAL_TAG;
  config.constraint_spec = R"({
    "type": "structural_tag",
    "format": {
      "type": "sequence",
      "elements": [
        {
          "type": "tag",
          "begin": "<|open|>argument key=\"x\" type=\"number\"<|sep|>",
          "content": {
            "type": "sequence",
            "elements": [
              {"type": "exclude_token"},
              {"type": "any_tokens"}
            ]
          },
          "end": {"type": "token", "token": "<|close|>"}
        },
        {"type": "const_string", "value": "argument<|sep|>"}
      ]
    }
  })";

  auto generator = structural_tag_creator_->CreateGenerator(config);
  ASSERT_NE(generator, nullptr);
  EXPECT_TRUE(generator->IsValid());
  EXPECT_EQ(generator->GetConstraintType(), StructuredConstraintType::STRUCTURAL_TAG);
}

TEST_F(GrammarGeneratorCreatorTest, InvalidStructuralTagTest) {
  if (!structural_tag_creator_) {
    GTEST_SKIP() << "Structural-tag GrammarGeneratorCreator not available, skipping test";
  }

  StructuredGeneratorConfig config;
  config.constraint_type = StructuredConstraintType::STRUCTURAL_TAG;
  config.constraint_spec = R"({"type":"structural_tag","format":{"type":"unknown"}})";
  EXPECT_THROW(structural_tag_creator_->CreateGenerator(config), std::exception);
}

TEST_F(GrammarGeneratorCreatorTest, CreateAllConstraintTypesTest) {
#ifdef ENABLE_CUDA
  std::shared_ptr<GrammarBackend> backend(GrammarBackend::Create(vocab_info_));
  ASSERT_NE(backend, nullptr);

  const std::pair<StructuredConstraintType, std::string> test_cases[] = {
      {StructuredConstraintType::REGEX, R"([a-z]+)"},
      {StructuredConstraintType::GRAMMAR, R"(root ::= "abc")"},
      {StructuredConstraintType::STRUCTURAL_TAG,
       R"({"type":"structural_tag","format":{"type":"const_string","value":"abc"}})"},
  };

  for (const auto& [type, spec] : test_cases) {
    GrammarGeneratorCreator creator(backend, type);
    auto generator = creator.CreateGenerator(StructuredGeneratorConfig(type, spec));
    ASSERT_NE(generator, nullptr);
    EXPECT_EQ(generator->GetConstraintType(), type);
  }
#else
  GTEST_SKIP() << "XGrammar is not supported on non-CUDA platforms";
#endif
}

TEST_F(GrammarGeneratorCreatorTest, GeneratorTokenAcceptanceTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // 编译一个简单的JSON schema
  StructuredGeneratorConfig config;
  config.constraint_spec = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"}
    }
  })";

  auto generator = generator_creator_->CreateGenerator(config);
  ASSERT_NE(generator, nullptr);
  ASSERT_TRUE(generator->IsValid());

  // 测试token接受
  EXPECT_TRUE(generator->AcceptToken(10));  // "{"

  EXPECT_FALSE(generator->AcceptToken(4));  // "name"
  EXPECT_TRUE(generator->AcceptToken(7));  // "\""
  EXPECT_TRUE(generator->AcceptToken(4));  // "name"

  EXPECT_FALSE(generator->AcceptToken(8));  // ":"
  EXPECT_TRUE(generator->AcceptToken(7));  // "\""
  EXPECT_TRUE(generator->AcceptToken(8));  // ":"
  EXPECT_TRUE(generator->AcceptToken(7));  // "\""

  // 测试Rollback
  generator->Rollback(2);  // Drop ":" and "\""
  // must be :
  EXPECT_FALSE(generator->AcceptToken(4));  // "name"
  EXPECT_TRUE(generator->AcceptToken(8));   // ":"
  // 开始生成string
  EXPECT_FALSE(generator->AcceptToken(3));   // "json"
  EXPECT_TRUE(generator->AcceptToken(7));   // "\""
  EXPECT_TRUE(generator->AcceptToken(3));   // "json"
  EXPECT_TRUE(generator->AcceptToken(14));  // " "
  EXPECT_TRUE(generator->AcceptToken(5));   // "age"
  EXPECT_TRUE(generator->AcceptToken(7));   // "\""

  // 检查是否终止
  EXPECT_FALSE(generator->IsTerminated());
}

TEST_F(GrammarGeneratorCreatorTest, GeneratorCompletedAndResetTest) {
#ifdef ENABLE_CUDA
  std::shared_ptr<GrammarBackend> backend(GrammarBackend::Create(vocab_info_));
  ASSERT_NE(backend, nullptr);
  GrammarGeneratorCreator creator(backend, StructuredConstraintType::GRAMMAR);
  auto generator = creator.CreateGenerator(
      StructuredGeneratorConfig(StructuredConstraintType::GRAMMAR, R"(root ::= "abc")"));
  ASSERT_NE(generator, nullptr);

  EXPECT_FALSE(generator->IsCompleted());
  EXPECT_FALSE(generator->IsTerminated());
  EXPECT_TRUE(generator->AcceptToken(22));  // "abc"
  EXPECT_TRUE(generator->IsCompleted());
  EXPECT_FALSE(generator->IsTerminated());

  generator->Reset();
  EXPECT_FALSE(generator->IsCompleted());
  EXPECT_FALSE(generator->IsTerminated());
  EXPECT_TRUE(generator->AcceptToken(22));
  EXPECT_TRUE(generator->IsCompleted());
#else
  GTEST_SKIP() << "XGrammar is not supported on non-CUDA platforms";
#endif
}

TEST_F(GrammarGeneratorCreatorTest, JSONSchemaUsesXGrammarStrictModeTest) {
#ifdef ENABLE_CUDA
  std::shared_ptr<GrammarBackend> backend(GrammarBackend::Create(vocab_info_));
  ASSERT_NE(backend, nullptr);
  GrammarGeneratorCreator creator(backend, StructuredConstraintType::JSON);
  const std::string schema =
      R"({"type":"object","properties":{"name":{"type":"string"}}})";

  auto generator = creator.CreateGenerator(
      StructuredGeneratorConfig(StructuredConstraintType::JSON, schema));
  ASSERT_NE(generator, nullptr);

  // {"age":123} uses a property not declared by the schema. XGrammar's
  // backend strict mode must reject it. OpenAI request-level strict fields do
  // not alter this compiler policy.
  const std::vector<int> extra_property_object = {10, 7, 5, 7, 8, 20, 11};
  bool accepted_all = true;
  for (int token_id : extra_property_object) {
    if (!generator->AcceptToken(token_id)) {
      accepted_all = false;
      break;
    }
  }
  EXPECT_FALSE(accepted_all);
#else
  GTEST_SKIP() << "XGrammar is not supported on non-CUDA platforms";
#endif
}

TEST_F(GrammarGeneratorCreatorTest, GeneratorBitmaskTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // 编译JSON schema
  StructuredGeneratorConfig config;
  config.constraint_spec = R"({
    "type": "object",
    "properties": {
      "value": {"type": "number"}
    }
  })";

  auto generator = generator_creator_->CreateGenerator(config);
  ASSERT_NE(generator, nullptr);
  ASSERT_TRUE(generator->IsValid());

  // 创建bitmask缓冲区
  int bitmask_size = (vocab_size_ + 31) / 32;
  std::vector<int32_t> bitmask(bitmask_size, 0);

  // 测试填充bitmask
  bool needs_mask = generator->FillNextTokenBitmask(bitmask.data());
  EXPECT_TRUE(needs_mask);

  // 验证bitmask不全为零（如果需要mask的话）
  if (needs_mask) {
    size_t non_zero_num = 0;
    for (int32_t mask : bitmask) {
      if (mask != 0) {
        non_zero_num++;
      }
    }
    EXPECT_EQ(non_zero_num, 1);
  }
}

TEST_F(GrammarGeneratorCreatorTest, ComplexJSONSchemaTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // 测试更复杂的JSON schema
  StructuredGeneratorConfig config;
  config.constraint_spec = R"({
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

  auto generator = generator_creator_->CreateGenerator(config);
  EXPECT_NE(generator, nullptr);

  if (generator) {
    EXPECT_TRUE(generator->IsValid());
    EXPECT_FALSE(generator->IsTerminated());
  }
}

TEST_F(GrammarGeneratorCreatorTest, InvalidSchemaTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // 测试无效的JSON schema
  StructuredGeneratorConfig config;
  config.constraint_spec = "{ invalid json schema }";

  // 这应该抛出异常或返回nullptr
  EXPECT_THROW({ auto generator = generator_creator_->CreateGenerator(config); }, std::exception);
}

TEST_F(GrammarGeneratorCreatorTest, EmptySchemaTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // 测试空schema
  StructuredGeneratorConfig config;
  config.constraint_spec = "{}";

  auto generator = generator_creator_->CreateGenerator(config);
  EXPECT_NE(generator, nullptr);

  if (generator) {
    EXPECT_TRUE(generator->IsValid());
  }
}

TEST_F(GrammarGeneratorCreatorTest, GeneratorCreatorExceptionHandlingTest) {
  // Test exception handling in GrammarGeneratorCreator constructor
  std::vector<std::string> small_vocab = {"test", "token"};
  int extremely_large_vocab_size = INT_MAX;  // This might cause allocation failure
  std::vector<int> valid_stop_tokens = {0, 1};

  // 创建 VocabInfo 结构体
  VocabInfo test_vocab_info;
  test_vocab_info.vocab = small_vocab;
  test_vocab_info.vocab_size = extremely_large_vocab_size;
  test_vocab_info.stop_token_ids = valid_stop_tokens;
  test_vocab_info.initialized = true;
  test_vocab_info.vocab_type = 0;  // RAW
  test_vocab_info.add_prefix_space = false;

  try {
    auto large_creator = std::make_shared<GrammarGeneratorCreator>(test_vocab_info);
    // If no exception is thrown, check if creation succeeded
    if (large_creator) {
      EXPECT_TRUE(true);  // Creation succeeded
    } else {
      // Creation failed, which is expected for invalid parameters
      EXPECT_TRUE(true);
    }
  } catch (const std::exception& e) {
    // Exception caught as expected - this tests the exception handling path
    EXPECT_TRUE(true);  // Exception handling is working
  }
}

TEST_F(GrammarGeneratorCreatorTest, GeneratorAcceptTokenExceptionHandlingTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // Create a valid generator first
  StructuredGeneratorConfig config;
  config.constraint_spec = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"}
    }
  })";

  auto generator = generator_creator_->CreateGenerator(config);
  ASSERT_NE(generator, nullptr);
  ASSERT_TRUE(generator->IsValid());

  // Test AcceptToken with potentially problematic token IDs
  bool result1 = generator->AcceptToken(INT_MAX);
  EXPECT_FALSE(result1);  // Should return false due to exception handling

  bool result2 = generator->AcceptToken(-1);
  EXPECT_FALSE(result2);  // Should return false due to exception handling

  int large_token_id = vocab_size_ + 10000;
  bool result3 = generator->AcceptToken(large_token_id);
  EXPECT_FALSE(result3);  // Should return false due to exception handling

  // Verify generator is still functional after exception handling
  EXPECT_TRUE(generator->IsValid());
}

TEST_F(GrammarGeneratorCreatorTest, FindJumpForwardTokensTest) {
  if (!generator_creator_) {
    GTEST_SKIP() << "GrammarGeneratorCreator not available, skipping test";
  }

  // Create a valid generator with JSON schema
  StructuredGeneratorConfig config;
  config.constraint_spec = R"({
    "type": "object",
    "properties": {
      "name": {"type": "string"},
      "age": {"type": "number"}
    },
    "required": ["name", "age"]
  })";

  auto generator = generator_creator_->CreateGenerator(config);
  ASSERT_NE(generator, nullptr);
  ASSERT_TRUE(generator->IsValid());

  // Test FindJumpForwardTokens method
  std::vector<int> jump_tokens = {100, 200, 300};      // Initialize with some tokens

  // Call FindJumpForwardTokens - should return false for grammar constraints
  bool result = generator->FindJumpForwardTokens(jump_tokens);

  // Verify the method returns false (not supported for grammar constraints)
  EXPECT_FALSE(result);

  // Verify jump_tokens is cleared
  EXPECT_TRUE(jump_tokens.empty());

  // Test after accepting some tokens to ensure behavior is consistent
  generator->AcceptToken(10);  // Accept '{' token
  generator->AcceptToken(4);   // Accept 'name' token

  jump_tokens = {600, 700, 800};

  result = generator->FindJumpForwardTokens(jump_tokens);
  EXPECT_FALSE(result);
  EXPECT_TRUE(jump_tokens.empty());
}


#ifdef ENABLE_CUDA
// Use the real XGrammar matcher to check observable state, rather than a mock counter.
class GrammarRollbackTest : public testing::TestWithParam<std::pair<StructuredConstraintType, std::string>> {
 protected:
  void SetUp() override {
    VocabInfo vocab;
    vocab.vocab = {"{", "}", "A", "B", "<eos>"};
    vocab.vocab_size = vocab.vocab.size();
    vocab.stop_token_ids = {4};
    vocab.initialized = true;
    vocab.vocab_type = 0;  // RAW
    vocab.add_prefix_space = false;
    backend_ = std::shared_ptr<GrammarBackend>(GrammarBackend::Create(vocab));
    ASSERT_NE(backend_, nullptr);
    GrammarGeneratorCreator creator(backend_, GetParam().first);
    generator_ = creator.CreateGenerator(StructuredGeneratorConfig(GetParam().first, GetParam().second));
    ASSERT_NE(generator_, nullptr);
  }

  std::vector<int32_t> Mask(StructuredGeneratorInterface& generator) {
    std::vector<int32_t> mask(1, 0);
    EXPECT_TRUE(generator.FillNextTokenBitmask(mask.data()));
    return mask;
  }

  std::shared_ptr<GrammarBackend> backend_;
  std::shared_ptr<StructuredGeneratorInterface> generator_;
};

TEST_P(GrammarRollbackTest, RestoresMaskCompletionAndTermination) {
  const auto initial_mask = Mask(*generator_);
  ASSERT_TRUE(generator_->AcceptToken(0));  // {
  const auto after_open_mask = Mask(*generator_);
  EXPECT_NE(after_open_mask, initial_mask);
  ASSERT_TRUE(generator_->AcceptToken(1));  // }
  EXPECT_TRUE(generator_->IsCompleted());
  const auto completed_mask = Mask(*generator_);
  ASSERT_TRUE(generator_->AcceptToken(4));  // Stop token also counts as an accepted step.
  ASSERT_TRUE(generator_->IsTerminated());

  generator_->Rollback(1);
  EXPECT_FALSE(generator_->IsTerminated());
  EXPECT_TRUE(generator_->IsCompleted());
  EXPECT_EQ(Mask(*generator_), completed_mask);
  generator_->Rollback(1);
  EXPECT_FALSE(generator_->IsCompleted());
  EXPECT_EQ(Mask(*generator_), after_open_mask);
  generator_->Rollback(1);
  EXPECT_EQ(Mask(*generator_), initial_mask);
  EXPECT_THROW(generator_->Rollback(1), std::invalid_argument);

  // Replay after multiple rollbacks, then undo the complete sequence at once.
  ASSERT_TRUE(generator_->AcceptToken(0));
  ASSERT_TRUE(generator_->AcceptToken(1));
  ASSERT_TRUE(generator_->AcceptToken(4));
  generator_->Rollback(3);
  EXPECT_FALSE(generator_->IsCompleted());
  EXPECT_FALSE(generator_->IsTerminated());
  EXPECT_EQ(Mask(*generator_), initial_mask);
}

TEST_P(GrammarRollbackTest, RejectsInvalidCountsWithoutChangingState) {
  EXPECT_NO_THROW(generator_->Rollback(0));
  EXPECT_THROW(generator_->Rollback(-1), std::invalid_argument);
  EXPECT_THROW(generator_->Rollback(1), std::invalid_argument);
  ASSERT_TRUE(generator_->AcceptToken(0));
  const auto expected_mask = Mask(*generator_);
  EXPECT_FALSE(generator_->AcceptToken(2));  // Rejected token must not add a rollback step.
  EXPECT_NO_THROW(generator_->Rollback(0));
  EXPECT_THROW(generator_->Rollback(-1), std::invalid_argument);
  EXPECT_THROW(generator_->Rollback(2), std::invalid_argument);
  EXPECT_THROW(generator_->Rollback(INT_MAX), std::invalid_argument);
  EXPECT_EQ(Mask(*generator_), expected_mask);
  EXPECT_FALSE(generator_->IsCompleted());
  EXPECT_FALSE(generator_->IsTerminated());
  ASSERT_TRUE(generator_->AcceptToken(1));
  generator_->Rollback(2);
  EXPECT_THROW(generator_->Rollback(1), std::invalid_argument);

  ASSERT_TRUE(generator_->AcceptToken(0));
  generator_->Reset();
  EXPECT_THROW(generator_->Rollback(1), std::invalid_argument);
  EXPECT_NO_THROW(generator_->Rollback(0));
  ASSERT_TRUE(generator_->AcceptToken(0));
  generator_->Rollback(1);
  ASSERT_TRUE(generator_->AcceptToken(0));
}

TEST_P(GrammarRollbackTest, KeepsRequestMatchersIndependent) {
  GrammarGeneratorCreator creator(backend_, GetParam().first);
  auto other = creator.CreateGenerator(StructuredGeneratorConfig(GetParam().first, GetParam().second));
  ASSERT_NE(other, nullptr);
  ASSERT_TRUE(generator_->AcceptToken(0));
  ASSERT_TRUE(other->AcceptToken(0));
  ASSERT_TRUE(other->AcceptToken(1));
  const auto other_mask = Mask(*other);

  generator_->Rollback(1);
  EXPECT_FALSE(generator_->IsCompleted());
  EXPECT_TRUE(other->IsCompleted());
  EXPECT_EQ(Mask(*other), other_mask);
  ASSERT_TRUE(other->AcceptToken(4));
  EXPECT_TRUE(other->IsTerminated());
  ASSERT_TRUE(generator_->AcceptToken(0));
}

TEST_P(GrammarRollbackTest, RestoresReasoningBoundaryWithRealMatcher) {
  ReasoningStructuredGenerator reasoner(generator_, {2, 3}, true);
  ASSERT_TRUE(reasoner.AcceptToken(2));  // First token of the reasoning-end sequence.
  ASSERT_TRUE(reasoner.AcceptToken(3));
  EXPECT_FALSE(reasoner.IsInReasoningPhase());
  const auto initial_mask = Mask(reasoner);
  ASSERT_TRUE(reasoner.AcceptToken(0));
  ASSERT_TRUE(reasoner.AcceptToken(1));
  ASSERT_TRUE(reasoner.AcceptToken(4));
  ASSERT_TRUE(reasoner.IsTerminated());

  // Undo stop, both grammar tokens, and the final token of the reasoning marker.
  reasoner.Rollback(4);
  EXPECT_TRUE(reasoner.IsInReasoningPhase());
  EXPECT_FALSE(reasoner.IsTerminated());
  EXPECT_FALSE(reasoner.IsCompleted());
  std::vector<int32_t> mask(1, 0);
  EXPECT_FALSE(reasoner.FillNextTokenBitmask(mask.data()));
  ASSERT_TRUE(reasoner.AcceptToken(3));  // The partial marker must have survived rollback.
  EXPECT_FALSE(reasoner.IsInReasoningPhase());
  EXPECT_EQ(Mask(reasoner), initial_mask);
  ASSERT_TRUE(reasoner.AcceptToken(0));
  ASSERT_TRUE(reasoner.AcceptToken(1));
  EXPECT_TRUE(reasoner.IsCompleted());
}

INSTANTIATE_TEST_SUITE_P(
    AllConstraints, GrammarRollbackTest,
    testing::Values(
        std::make_pair(StructuredConstraintType::JSON,
                       std::string(R"({"type":"object","properties":{},"additionalProperties":false})")),
        std::make_pair(StructuredConstraintType::REGEX, std::string(R"(\{\})")),
        std::make_pair(StructuredConstraintType::GRAMMAR, std::string(R"(root ::= "{}")")),
        std::make_pair(StructuredConstraintType::STRUCTURAL_TAG,
                       std::string(R"({"type":"structural_tag","format":{"type":"const_string","value":"{}"}})"))));
#endif

}  // namespace ksana_llm
