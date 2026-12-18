/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "utils/stop_checker.h"

#include "tests/test.h"
#include "utils/singleton.h"
#include "utils/tokenizer.h"

namespace ksana_llm {
namespace {

class StopCheckerStreamTest : public testing::Test {
 protected:
  void SetUp() override {
    py::gil_scoped_acquire acquire;
    auto tokenizer = Singleton<Tokenizer>::GetInstance();
    saved_tokenizer_ = tokenizer->tokenizer_;
    py::dict scope;
    py::exec(R"(
from types import SimpleNamespace
tokenizer = SimpleNamespace(
    encode=lambda text, **kwargs: list(text.encode('utf-8')),
    decode=lambda ids, **kwargs: bytes(ids).decode('utf-8', errors='replace'))
)",
             scope);
    tokenizer->tokenizer_ = scope["tokenizer"];
  }

  void TearDown() override {
    alive_requests_.clear();
    alive_inputs_.clear();
    py::gil_scoped_acquire acquire;
    Singleton<Tokenizer>::GetInstance()->tokenizer_ = saved_tokenizer_;
    saved_tokenizer_ = py::object();
  }

  std::shared_ptr<InferRequest> MakeRequest(const std::string& stop, int input_top_logprobs_num = 0) {
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens = {'P'};
    input->sampling_config.stop_strings = {stop};
    if (input_top_logprobs_num > 0) {
      TargetDescribe target;
      target.slice_pos = {{0, 0}};
      target.input_top_logprobs_num = input_top_logprobs_num;
      input->request_target["logits"] = target;
    }
    auto context = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto request = std::make_shared<Request>(input, context);
    alive_inputs_.push_back(input);
    alive_requests_.push_back(request);
    auto req = std::make_shared<InferRequest>(request, 0);
    req->output_tokens = req->input_tokens;
    return req;
  }

  void Append(std::shared_ptr<InferRequest> req, const std::string& text) {
    std::vector<int> tokens;
    ASSERT_TRUE(Singleton<Tokenizer>::GetInstance()->Encode(text, tokens, false).OK());
    req->output_tokens.insert(req->output_tokens.end(), tokens.begin(), tokens.end());
  }

  std::string Output(std::shared_ptr<InferRequest> req) {
    std::vector<int> tokens(req->output_tokens.begin() + req->input_tokens.size(), req->output_tokens.end());
    std::string text;
    Singleton<Tokenizer>::GetInstance()->Decode(tokens, text);
    return text;
  }

  std::vector<std::shared_ptr<KsanaPythonInput>> alive_inputs_;
  std::vector<std::shared_ptr<Request>> alive_requests_;
  StopChecker checker_;
  py::object saved_tokenizer_;
};

TEST_F(StopCheckerStreamTest, AcceptedTokensBeforeStopArePreserved) {
  auto req = MakeRequest("!");
  Append(req, "a");
  ASSERT_FALSE(checker_.CheckIncrementalStopStrings(req));
  Append(req, "bc!");
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(req));
  EXPECT_EQ(Output(req), "abc");
  // The stop string is dropped from both the text and the token list; the request is done at this point, so the
  // incremental counters are not consulted again.
  EXPECT_EQ(req->incremental_decoded_str, "abc");
}

TEST_F(StopCheckerStreamTest, StopInsideAcceptedTokensOrAcrossSteps) {
  for (const std::string& first : {std::string("a"), std::string("aST")}) {
    auto req = MakeRequest("STOP");
    Append(req, first);
    ASSERT_FALSE(checker_.CheckIncrementalStopStrings(req));
    Append(req, first == "a" ? "STOPx" : "OPx");
    ASSERT_TRUE(checker_.CheckIncrementalStopStrings(req));
    EXPECT_EQ(Output(req), "a");
  }
}

TEST_F(StopCheckerStreamTest, RepeatedChecksAndInterleavedRequestsKeepTheirOwnText) {
  auto a = MakeRequest("!");
  auto b = MakeRequest("!");
  Append(a, "a");
  Append(b, "X");
  ASSERT_FALSE(checker_.CheckIncrementalStopStrings(a));
  ASSERT_FALSE(checker_.CheckIncrementalStopStrings(a));
  ASSERT_FALSE(checker_.CheckIncrementalStopStrings(b));
  EXPECT_EQ(a->incremental_decoded_str, "a");
  Append(a, "bc!");
  Append(b, "YZ!");
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(a));
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(b));
  EXPECT_EQ(Output(a), "abc");
  EXPECT_EQ(Output(b), "XYZ");
}

TEST_F(StopCheckerStreamTest, MultibyteCharacterCanSpanStepsBeforeStop) {
  auto req = MakeRequest("!");
  req->output_tokens.insert(req->output_tokens.end(), {0xe4, 0xbd});
  ASSERT_FALSE(checker_.CheckIncrementalStopStrings(req));
  req->output_tokens.push_back(0xa0);
  Append(req, u8"好!");
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(req));
  EXPECT_EQ(Output(req), u8"你好");
}

TEST_F(StopCheckerStreamTest, MatchedStopAndLogprobsTrimmedByDefault) {
  auto req = MakeRequest("STOP");
  req->sampling_config.logprobs_num = 1;
  Append(req, "abSTOPcd");
  for (size_t i = 0; i < 8; ++i) {
    req->logprobs.push_back({{static_cast<int>(i), -0.1f}});
  }
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(req));
  EXPECT_EQ(req->finish_reason, "stop");
  ASSERT_TRUE(std::holds_alternative<std::string>(req->matched_stop));
  EXPECT_EQ(std::get<std::string>(req->matched_stop), "STOP");
  EXPECT_EQ(Output(req), "ab");
  EXPECT_EQ(req->logprobs.size(), 2u);
}

TEST_F(StopCheckerStreamTest, NoStopTrimAndIncludeStopStrKeepStopString) {
  for (const bool use_no_stop_trim : {true, false}) {
    // Exact stop at end: preserves original token ids and logprobs without re-encoding.
    auto exact = MakeRequest("STOP");
    exact->sampling_config.no_stop_trim = use_no_stop_trim;
    exact->sampling_config.include_stop_str_in_output = !use_no_stop_trim;
    exact->sampling_config.logprobs_num = 1;
    Append(exact, "abSTOP");
    for (size_t i = 0; i < 6; ++i) {
      exact->logprobs.push_back({{static_cast<int>(i), -0.1f}});
    }
    ASSERT_TRUE(checker_.CheckIncrementalStopStrings(exact));
    EXPECT_EQ(exact->finish_reason, "stop");
    ASSERT_TRUE(std::holds_alternative<std::string>(exact->matched_stop));
    EXPECT_EQ(std::get<std::string>(exact->matched_stop), "STOP");
    EXPECT_EQ(Output(exact), "abSTOP");
    EXPECT_EQ(exact->logprobs.size(), 6u);

    // Extra trailing text after stop string: keeps stop string, strips only suffix after stop.
    auto with_tail = MakeRequest("STOP");
    with_tail->sampling_config.no_stop_trim = use_no_stop_trim;
    with_tail->sampling_config.include_stop_str_in_output = !use_no_stop_trim;
    with_tail->sampling_config.logprobs_num = 1;
    Append(with_tail, "abSTOPcd");
    for (size_t i = 0; i < 8; ++i) {
      with_tail->logprobs.push_back({{static_cast<int>(i), -0.1f}});
    }
    ASSERT_TRUE(checker_.CheckIncrementalStopStrings(with_tail));
    EXPECT_EQ(with_tail->finish_reason, "stop");
    ASSERT_TRUE(std::holds_alternative<std::string>(with_tail->matched_stop));
    EXPECT_EQ(std::get<std::string>(with_tail->matched_stop), "STOP");
    EXPECT_EQ(Output(with_tail), "abSTOP");
    EXPECT_EQ(with_tail->logprobs.size(), 6u);
  }
}

TEST_F(StopCheckerStreamTest, EarliestStopStringWins) {
  auto req = MakeRequest("YZ");
  req->sampling_config.stop_strings.push_back("XY");
  Append(req, "abXYZ");
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(req));
  ASSERT_TRUE(std::holds_alternative<std::string>(req->matched_stop));
  EXPECT_EQ(std::get<std::string>(req->matched_stop), "XY");
  EXPECT_EQ(Output(req), "ab");
}

TEST_F(StopCheckerStreamTest, CheckCompleteStopStringsRespectsKeepFlags) {
  auto trimmed = MakeRequest("END");
  trimmed->sampling_config.logprobs_num = 1;
  Append(trimmed, "okENDtail");
  for (size_t i = 0; i < 9; ++i) {
    trimmed->logprobs.push_back({{static_cast<int>(i), -0.1f}});
  }
  checker_.CheckCompleteStopStrings(trimmed);
  EXPECT_EQ(trimmed->finish_reason, "stop");
  ASSERT_TRUE(std::holds_alternative<std::string>(trimmed->matched_stop));
  EXPECT_EQ(std::get<std::string>(trimmed->matched_stop), "END");
  EXPECT_EQ(Output(trimmed), "ok");
  EXPECT_EQ(trimmed->logprobs.size(), 2u);

  auto kept = MakeRequest("END");
  kept->sampling_config.no_stop_trim = true;
  kept->sampling_config.logprobs_num = 1;
  Append(kept, "okENDtail");
  for (size_t i = 0; i < 9; ++i) {
    kept->logprobs.push_back({{static_cast<int>(i), -0.1f}});
  }
  checker_.CheckCompleteStopStrings(kept);
  EXPECT_EQ(kept->finish_reason, "stop");
  ASSERT_TRUE(std::holds_alternative<std::string>(kept->matched_stop));
  EXPECT_EQ(std::get<std::string>(kept->matched_stop), "END");
  EXPECT_EQ(Output(kept), "okEND");
  EXPECT_EQ(kept->logprobs.size(), 5u);
}

TEST_F(StopCheckerStreamTest, PreservesInputTopLogprobsWhenTrimmingStopString) {
  auto req = MakeRequest("STOP", /*input_top_logprobs_num=*/1);
  req->sampling_config.logprobs_num = 1;
  Append(req, "abSTOP");
  for (size_t i = 0; i < 6; ++i) {
    req->logprobs.push_back({{static_cast<int>(i), -0.1f}});
  }
  ASSERT_TRUE(checker_.CheckIncrementalStopStrings(req));
  EXPECT_EQ(Output(req), "ab");
  EXPECT_EQ(req->logprobs.size(), 6u);
}

}  // namespace
}  // namespace ksana_llm
