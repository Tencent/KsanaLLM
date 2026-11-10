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
    py::gil_scoped_acquire acquire;
    Singleton<Tokenizer>::GetInstance()->tokenizer_ = saved_tokenizer_;
    saved_tokenizer_ = py::object();
  }

  std::shared_ptr<InferRequest> MakeRequest(const std::string& stop) {
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens = {'P'};
    input->sampling_config.stop_strings = {stop};
    auto context = std::make_shared<std::unordered_map<std::string, std::string>>();
    auto request = std::make_shared<Request>(input, context);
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

}  // namespace
}  // namespace ksana_llm
