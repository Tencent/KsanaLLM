/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "batch_scheduler/request_admission.h"

#include <memory>
#include <unordered_map>

#include "test.h"
#include "utils/request.h"

namespace ksana_llm {
namespace {

struct AdmissionTestRequest {
  std::shared_ptr<Request> request;
  std::shared_ptr<InferRequest> infer_request;
};

AdmissionTestRequest MakeAdmissionTestRequest(size_t input_len) {
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens.resize(input_len);
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  auto infer_request = std::make_shared<InferRequest>(request, 0);
  return {request, infer_request};
}

TEST(RequestAdmissionTest, AcceptsBoundaryValues) {
  BatchSchedulerConfig config;
  config.max_token_len = 16;
  config.max_batch_size = 8;
  auto req = MakeAdmissionTestRequest(config.max_token_len);
  req.infer_request->logits_custom_length = config.max_batch_size;

  EXPECT_TRUE(ValidateRequestAdmission(req.infer_request, config).OK());
}

TEST(RequestAdmissionTest, CompactCapacityUsesTheStepBudgetAndStillChecksTheInputLimit) {
  BatchSchedulerConfig config;
  config.max_batch_size = 2;
  config.max_token_len = config.max_step_token_num = 16;
  auto req = MakeAdmissionTestRequest(16);
  req.infer_request->logits_custom_length = 15;
  EXPECT_EQ(ValidateRequestAdmission(req.infer_request, config).GetCode(), RET_INPUT_LENGTH_EXCEEDED);
  EXPECT_TRUE(ValidateRequestAdmission(req.infer_request, config, true).OK());
  config.max_step_token_num = 14;
  EXPECT_EQ(ValidateRequestAdmission(req.infer_request, config, true).GetCode(), RET_INPUT_LENGTH_EXCEEDED);
  config.max_step_token_num = 16;
  config.max_token_len = 15;
  EXPECT_EQ(ValidateRequestAdmission(req.infer_request, config, true).GetCode(), RET_INPUT_LENGTH_EXCEEDED);
}

TEST(RequestAdmissionTest, RejectsInputLengthAboveLimit) {
  BatchSchedulerConfig config;
  config.max_token_len = 16;
  config.max_batch_size = 8;
  auto req = MakeAdmissionTestRequest(config.max_token_len + 1);

  EXPECT_EQ(ValidateRequestAdmission(req.infer_request, config).GetCode(), RET_INPUT_LENGTH_EXCEEDED);
}

TEST(RequestAdmissionTest, RejectsLogitsLengthAboveEffectiveLimit) {
  BatchSchedulerConfig config;
  config.max_token_len = 16;
  config.max_batch_size = 8;
  auto req = MakeAdmissionTestRequest(/*input_len=*/4);
  req.infer_request->logits_custom_length = 5;

  EXPECT_EQ(ValidateRequestAdmission(req.infer_request, config).GetCode(), RET_INPUT_LENGTH_EXCEEDED);
}

TEST(RequestAdmissionTest, StructuredConstraintsUseTheSharedAdmissionRules) {
  BatchSchedulerConfig config;
  config.max_token_len = 16;
  config.max_batch_size = 8;
  for (bool enable_xgrammar : {false, true}) {
    config.enable_xgrammar = enable_xgrammar;
    for (int constraint = 0; constraint < 4; ++constraint) {
      SCOPED_TRACE(constraint);
      SCOPED_TRACE(enable_xgrammar);
      auto input = std::make_shared<KsanaPythonInput>();
      input->input_tokens = {1, 2};
      auto& sampling = input->sampling_config;
      sampling.enable_structured_output = true;
      switch (constraint) {
        case 0:
          sampling.json_schema = "{}";
          break;
        case 1:
          sampling.regex = "[a-z]+";
          break;
        case 2:
          sampling.grammar = R"(root ::= "a")";
          break;
        case 3:
          sampling.structural_tag = R"({"type":"structural_tag","format":{"type":"const_string","value":"a"}})";
          break;
      }
      auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
      auto request = std::make_shared<Request>(input, req_ctx);
      auto infer_request = std::make_shared<InferRequest>(request, 0);
      ASSERT_TRUE(infer_request->structured_generator_config.HasConstraint());
      const auto status = ValidateRequestAdmission(infer_request, config);
      EXPECT_TRUE(status.OK()) << status.ToString();

      // A disabled constraint follows the existing unconstrained request contract.
      sampling.enable_structured_output = false;
      request = std::make_shared<Request>(input, req_ctx);
      infer_request = std::make_shared<InferRequest>(request, 0);
      ASSERT_FALSE(infer_request->structured_generator_config.HasConstraint());
      EXPECT_TRUE(ValidateRequestAdmission(infer_request, config).OK());
    }
  }
}

TEST(RequestAdmissionTest, AcceptsStructuredFlagWithoutConstraint) {
  BatchSchedulerConfig config;
  config.max_token_len = 16;
  config.max_batch_size = 8;
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {1, 2};
  input->sampling_config.enable_structured_output = true;
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  auto infer_request = std::make_shared<InferRequest>(request, 0);
  ASSERT_FALSE(infer_request->structured_generator_config.HasConstraint());
  EXPECT_TRUE(ValidateRequestAdmission(infer_request, config).OK());
}

TEST(RequestAdmissionTest, SanitizeUserDraftTokensTruncatesGracefullyToRemainingSequenceBudget) {
  BatchSchedulerConfig config;
  config.enable_speculative_decoding = true;
  config.max_vocab_size = 1000;
  config.max_token_len = 10;

  // Input has 8 tokens; max_token_len=10 leaves room for at most 2 valid draft tokens,
  // even when dp_max_logits_num=64 is much larger. Request is truncated in place without error.
  auto req = MakeAdmissionTestRequest(/*input_len=*/8);
  req.infer_request->draft_tokens.spec = {-1, 12, 1000, 34, 56, 78};
  SanitizeUserDraftTokens(*req.infer_request, config, /*dp_max_logits_num=*/64);
  EXPECT_EQ(req.infer_request->draft_tokens.spec, (std::vector<int>{12, 34}));

  // Input already at max_token_len=10: draft_tokens.spec is truncated to empty without failing admission.
  auto boundary_req = MakeAdmissionTestRequest(/*input_len=*/10);
  boundary_req.infer_request->draft_tokens.spec = {12, 34};
  EXPECT_TRUE(ValidateRequestAdmission(boundary_req.infer_request, config).OK());
  SanitizeUserDraftTokens(*boundary_req.infer_request, config, /*dp_max_logits_num=*/64);
  EXPECT_TRUE(boundary_req.infer_request->draft_tokens.spec.empty());

  // Restarted / recomputed request: input_tokens is still 5, but output_tokens / prefilling_tokens_
  // has grown to 9 tokens, leaving room for at most 1 draft token under max_token_len=10.
  auto recompute_req = MakeAdmissionTestRequest(/*input_len=*/5);
  recompute_req.infer_request->output_tokens.assign(9, 1);
  recompute_req.infer_request->ResetPrefillingTokens();
  recompute_req.infer_request->draft_tokens.spec = {21, 22, 23};
  SanitizeUserDraftTokens(*recompute_req.infer_request, config, /*dp_max_logits_num=*/64);
  EXPECT_EQ(recompute_req.infer_request->draft_tokens.spec, (std::vector<int>{21}));
}

}  // namespace
}  // namespace ksana_llm
