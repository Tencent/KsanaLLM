/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "distributed/raw_packet.h"
#include "runtime/sampling_output.h"
#include "runtime/sampling_request.h"
#include "utils/request.h"

namespace ksana_llm {
namespace {

// ---------------------------------------------------------------------------
// GenerationResult
// ---------------------------------------------------------------------------

TEST(SamplingOutputTest, CompactBuildAheadTokenRoundTrip) {
  SamplingOutput src;
  src.schedule_id = 17;
  src.build_ahead_tokens = {{101, 7}, {202, 9}};
  src.sampling_result[101].generated_tokens = {123};  // Compact packets must not serialize the full payload.

  const size_t capacity = SamplingOutputParser::GetSerializedSize(&src);
  EXPECT_EQ(capacity, 2 * sizeof(size_t) + 2 * sizeof(std::pair<int64_t, int>));
  std::vector<uint8_t> buffer(capacity);
  size_t bytes = 0;
  ASSERT_TRUE(SamplingOutputParser::SerializeSamplingOutput(&src, buffer.data(), &bytes).OK());
  EXPECT_EQ(bytes, capacity);

  SamplingOutput dst;
  dst.sampling_result[999].generated_tokens = {1};
  ASSERT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(buffer.data(), &dst).OK());
  EXPECT_EQ(dst.schedule_id, src.schedule_id);
  EXPECT_EQ(dst.build_ahead_tokens, src.build_ahead_tokens);
  EXPECT_TRUE(dst.sampling_result.empty());
}

// 基本序列化/反序列化：所有字段非空
TEST(GenerationResultTest, SerializeAndDeserializeBasic) {
  GenerationResult src;
  src.accepted_tokens = {1, 2, 3};
  src.generated_tokens = {10, 20};
  src.draft_tokens.mtp = {100, 200, 300};
  src.draft_tokens.spec = {400, 500};
  src.draft_tokens.ptp = {600, 700};

  std::vector<int> encoded;
  src.SerializeToVector(encoded);

  // 预期编码长度: 5 个 size 字段 + 3 + 2 + 3 + 2 + 2 = 17
  EXPECT_EQ(encoded.size(), 17u);

  GenerationResult dst;
  dst.DeserializeFromVector(encoded);

  EXPECT_EQ(dst.accepted_tokens, src.accepted_tokens);
  EXPECT_EQ(dst.generated_tokens, src.generated_tokens);
  EXPECT_EQ(dst.draft_tokens.mtp, src.draft_tokens.mtp);
  EXPECT_EQ(dst.draft_tokens.spec, src.draft_tokens.spec);
  EXPECT_EQ(dst.draft_tokens.ptp, src.draft_tokens.ptp);
}

// 编码布局（字段序是引擎与 Executor 之间线协议的一部分）:
//   [accepted_tokens.size, accepted_tokens...,
//    generated_tokens.size, generated_tokens...,
//    draft_tokens.mtp.size, draft_tokens.mtp...,
//    draft_tokens.spec.size, draft_tokens.spec...,
//    draft_tokens.ptp.size, draft_tokens.ptp...]
TEST(GenerationResultTest, SerializeGoldenBytes) {
  GenerationResult src;
  src.accepted_tokens = {1};
  src.generated_tokens = {10, 20};
  src.draft_tokens.mtp = {100, 200, 300};
  src.draft_tokens.spec = {400, 500, 600, 700};
  src.draft_tokens.ptp = {800, 900, 1000, 1100, 1200};

  std::vector<int> encoded;
  src.SerializeToVector(encoded);

  const std::vector<int> golden = {
      1, 1,                           // accepted_tokens
      2, 10,  20,                     // generated_tokens
      3, 100, 200, 300,               // draft_tokens.mtp
      4, 400, 500, 600,  700,         // draft_tokens.spec
      5, 800, 900, 1000, 1100, 1200,  // draft_tokens.ptp
  };
  EXPECT_EQ(encoded, golden);

  // golden 序列本身必须是合法编码，可完整反序列化回源数据
  GenerationResult dst;
  dst.DeserializeFromVector(encoded);
  EXPECT_EQ(dst.accepted_tokens, src.accepted_tokens);
  EXPECT_EQ(dst.generated_tokens, src.generated_tokens);
  EXPECT_EQ(dst.draft_tokens.mtp, src.draft_tokens.mtp);
  EXPECT_EQ(dst.draft_tokens.spec, src.draft_tokens.spec);
  EXPECT_EQ(dst.draft_tokens.ptp, src.draft_tokens.ptp);
}

// 所有字段为空
TEST(GenerationResultTest, SerializeAndDeserializeEmpty) {
  GenerationResult src;

  std::vector<int> encoded;
  src.SerializeToVector(encoded);

  // 仅 5 个 size 字段，每个值为 0
  ASSERT_EQ(encoded.size(), 5u);
  for (int v : encoded) {
    EXPECT_EQ(v, 0);
  }

  GenerationResult dst;
  dst.DeserializeFromVector(encoded);

  EXPECT_TRUE(dst.accepted_tokens.empty());
  EXPECT_TRUE(dst.generated_tokens.empty());
  EXPECT_TRUE(dst.draft_tokens.mtp.empty());
  EXPECT_TRUE(dst.draft_tokens.spec.empty());
  EXPECT_TRUE(dst.draft_tokens.ptp.empty());
}

// 部分字段为空，部分非空
TEST(GenerationResultTest, SerializeAndDeserializePartialEmpty) {
  GenerationResult src;
  src.accepted_tokens = {7, 8, 9, 10, 11};
  // generated_tokens 为空
  src.draft_tokens.mtp = {42};
  // draft_tokens.spec 为空
  // draft_tokens.ptp 为空

  std::vector<int> encoded;
  src.SerializeToVector(encoded);

  // 5 个 size 字段 + 5 + 0 + 1 + 0 + 0 = 11
  EXPECT_EQ(encoded.size(), 11u);

  GenerationResult dst;
  dst.DeserializeFromVector(encoded);

  EXPECT_EQ(dst.accepted_tokens, src.accepted_tokens);
  EXPECT_TRUE(dst.generated_tokens.empty());
  EXPECT_EQ(dst.draft_tokens.mtp, src.draft_tokens.mtp);
  EXPECT_TRUE(dst.draft_tokens.spec.empty());
  EXPECT_TRUE(dst.draft_tokens.ptp.empty());
}

// 反序列化应覆盖已有数据
TEST(GenerationResultTest, DeserializeOverwritesExistingData) {
  GenerationResult src;
  src.accepted_tokens = {1};
  src.generated_tokens = {2};
  src.draft_tokens.mtp = {3};
  src.draft_tokens.spec = {4};
  src.draft_tokens.ptp = {5};

  std::vector<int> encoded;
  src.SerializeToVector(encoded);

  // dst 预先填充不同的数据
  GenerationResult dst;
  dst.accepted_tokens = {99, 98, 97};
  dst.generated_tokens = {88, 87};
  dst.draft_tokens.mtp = {77, 76, 75};
  dst.draft_tokens.spec = {66, 65, 64, 63};
  dst.draft_tokens.ptp = {55, 54};

  dst.DeserializeFromVector(encoded);

  EXPECT_EQ(dst.accepted_tokens, src.accepted_tokens);
  EXPECT_EQ(dst.generated_tokens, src.generated_tokens);
  EXPECT_EQ(dst.draft_tokens.mtp, src.draft_tokens.mtp);
  EXPECT_EQ(dst.draft_tokens.spec, src.draft_tokens.spec);
  EXPECT_EQ(dst.draft_tokens.ptp, src.draft_tokens.ptp);
}

// 单元素场景
TEST(GenerationResultTest, SerializeAndDeserializeSingleElement) {
  GenerationResult src;
  src.accepted_tokens = {42};
  src.generated_tokens = {0};
  src.draft_tokens.mtp = {-1};
  src.draft_tokens.spec = {INT32_MAX};
  src.draft_tokens.ptp = {0};

  std::vector<int> encoded;
  src.SerializeToVector(encoded);

  GenerationResult dst;
  dst.DeserializeFromVector(encoded);

  EXPECT_EQ(dst.accepted_tokens, src.accepted_tokens);
  EXPECT_EQ(dst.generated_tokens, src.generated_tokens);
  EXPECT_EQ(dst.draft_tokens.mtp, src.draft_tokens.mtp);
  EXPECT_EQ(dst.draft_tokens.spec, src.draft_tokens.spec);
  EXPECT_EQ(dst.draft_tokens.ptp, src.draft_tokens.ptp);
}

// 多次序列化/反序列化循环：确保幂等
TEST(GenerationResultTest, RoundTripMultipleTimes) {
  GenerationResult src;
  src.accepted_tokens = {5, 6, 7};
  src.generated_tokens = {15, 16};
  src.draft_tokens.mtp = {25};
  src.draft_tokens.spec = {35, 36};
  src.draft_tokens.ptp = {45, 46, 47};

  std::vector<int> encoded;
  for (int i = 0; i < 3; ++i) {
    src.SerializeToVector(encoded);

    GenerationResult dst;
    dst.DeserializeFromVector(encoded);

    EXPECT_EQ(dst.accepted_tokens, src.accepted_tokens);
    EXPECT_EQ(dst.generated_tokens, src.generated_tokens);
    EXPECT_EQ(dst.draft_tokens.mtp, src.draft_tokens.mtp);
    EXPECT_EQ(dst.draft_tokens.spec, src.draft_tokens.spec);
    EXPECT_EQ(dst.draft_tokens.ptp, src.draft_tokens.ptp);

    // 用 dst 作为下一轮的 src
    src = dst;
  }
}

// ---------------------------------------------------------------------------
// SamplingOutputParser
// ---------------------------------------------------------------------------

bool CheckGenerationResultEqual(const GenerationResult& lhs, const GenerationResult& rhs) {
  return lhs.accepted_tokens == rhs.accepted_tokens && lhs.generated_tokens == rhs.generated_tokens &&
         lhs.draft_tokens.mtp == rhs.draft_tokens.mtp && lhs.draft_tokens.spec == rhs.draft_tokens.spec &&
         lhs.draft_tokens.ptp == rhs.draft_tokens.ptp;
}

bool CheckPythonTensorEqual(const PythonTensor& lhs, const PythonTensor& rhs) {
  return lhs.data == rhs.data && lhs.shape == rhs.shape && lhs.dtype == rhs.dtype;
}

TEST(SamplingOutputParserTest, SerializeAndDeserializeEmpty) {
  SamplingOutput src;
  src.schedule_id = 1001;

  const size_t expected_bytes = SamplingOutputParser::GetSerializedSize(&src);
  std::vector<uint8_t> buffer(expected_bytes, 0);
  size_t serialized_bytes = 0;
  EXPECT_TRUE(SamplingOutputParser::SerializeSamplingOutput(&src, buffer.data(), &serialized_bytes).OK());
  // GetSerializedSize is the receive-side capacity (a fixed 64 MiB budget), not
  // the exact payload length, so the payload may be shorter but must never
  // overflow the buffer it was given.
  EXPECT_LE(serialized_bytes, expected_bytes);

  SamplingOutput dst;
  // Pre-fill dst to verify Deserialize clears existing state.
  dst.schedule_id = 9999;
  dst.sampling_result[123] = GenerationResult{};
  dst.target_responses[123] = {};
  dst.target_logprobs[123] = {};

  EXPECT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(buffer.data(), &dst).OK());
  EXPECT_EQ(dst.schedule_id, src.schedule_id);
  EXPECT_TRUE(dst.sampling_result.empty());
  EXPECT_TRUE(dst.target_responses.empty());
  EXPECT_TRUE(dst.target_logprobs.empty());
}

TEST(SamplingOutputParserTest, SerializeAndDeserializeAllFields) {
  SamplingOutput src;
  src.schedule_id = 5005;

  GenerationResult gen;
  gen.accepted_tokens = {11, 12, 13};
  gen.generated_tokens = {21, 22};
  gen.draft_tokens.mtp = {31};
  gen.draft_tokens.spec = {41, 42};
  gen.draft_tokens.ptp = {51};
  src.sampling_result.emplace(int64_t{1}, gen);

  // sampling_reqs drive which target_responses/target_logprobs entries get serialized:
  // response == nullptr or empty response map is skipped; logprobs->empty() is skipped.
  auto logprobs_ptr = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();
  logprobs_ptr->push_back({{1, -0.5f}});
  auto empty_logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();

  std::unordered_map<std::string, PythonTensor> response_map;
  PythonTensor tensor;
  tensor.data = {10, 20, 30};
  tensor.shape = {3};
  tensor.dtype = "int8";
  response_map.emplace("logits", tensor);

  std::unordered_map<std::string, PythonTensor> empty_response_map;

  SamplingRequest req1;
  req1.req_id = 1;
  req1.logprobs = logprobs_ptr;
  req1.response = &response_map;
  src.sampling_reqs.push_back(req1);

  SamplingRequest req2;
  req2.req_id = 2;
  req2.logprobs = empty_logprobs;
  req2.response = nullptr;
  src.sampling_reqs.push_back(req2);

  SamplingRequest req3;
  req3.req_id = 3;
  req3.logprobs = empty_logprobs;
  req3.response = &empty_response_map;
  src.sampling_reqs.push_back(req3);

  std::vector<std::vector<std::pair<int, float>>> logprobs = {{{1, -0.5f}, {2, -1.0f}}, {{3, -1.5f}}};
  src.target_logprobs.emplace(int64_t{1}, logprobs);
  // An empty logprobs entry should be skipped during serialization.
  src.target_logprobs.emplace(int64_t{2}, std::vector<std::vector<std::pair<int, float>>>{});

  const size_t expected_bytes = SamplingOutputParser::GetSerializedSize(&src);
  std::vector<uint8_t> buffer(expected_bytes, 0);
  size_t serialized_bytes = 0;
  EXPECT_TRUE(SamplingOutputParser::SerializeSamplingOutput(&src, buffer.data(), &serialized_bytes).OK());
  // GetSerializedSize is the receive-side capacity (a fixed 64 MiB budget), not
  // the exact payload length, so the payload may be shorter but must never
  // overflow the buffer it was given.
  EXPECT_LE(serialized_bytes, expected_bytes);

  SamplingOutput dst;
  EXPECT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(buffer.data(), &dst).OK());

  EXPECT_EQ(dst.schedule_id, src.schedule_id);
  ASSERT_EQ(dst.sampling_result.size(), 1u);
  EXPECT_TRUE(CheckGenerationResultEqual(dst.sampling_result[1], gen));

  ASSERT_EQ(dst.target_responses.size(), 1u);
  auto resp_it = dst.target_responses.find(1);
  ASSERT_NE(resp_it, dst.target_responses.end());
  ASSERT_EQ(resp_it->second.size(), 1u);
  EXPECT_TRUE(CheckPythonTensorEqual(resp_it->second["logits"], tensor));

  ASSERT_EQ(dst.target_logprobs.size(), 1u);
  const auto& decoded = dst.target_logprobs[1];
  ASSERT_EQ(decoded.size(), logprobs.size());
  for (size_t i = 0; i < logprobs.size(); ++i) {
    ASSERT_EQ(decoded[i].size(), logprobs[i].size());
    for (size_t j = 0; j < logprobs[i].size(); ++j) {
      EXPECT_EQ(decoded[i][j].first, logprobs[i][j].first);
      EXPECT_FLOAT_EQ(decoded[i][j].second, logprobs[i][j].second);
    }
  }
}

TEST(SamplingOutputParserTest, SamplingOutputPoolSendQueueRoundTrip) {
  SamplingOutputPool pool;

  std::unique_ptr<SamplingOutput> sampling_output = std::make_unique<SamplingOutput>();
  sampling_output->schedule_id = 8008;
  GenerationResult gen;
  gen.accepted_tokens = {1, 2};
  gen.generated_tokens = {3};
  gen.draft_tokens.mtp = {4};
  gen.draft_tokens.spec = {5};
  gen.draft_tokens.ptp = {6};
  sampling_output->sampling_result.emplace(int64_t{42}, gen);

  pool.PutSendSamplingOutput(sampling_output.get());
  Packet* packet = pool.GetSendSerializedPacket();
  ASSERT_NE(packet, nullptr);
  EXPECT_EQ(packet->type, PacketType::CONTROL_REQ_SAMPLING_OUTPUT);

  SamplingOutput decoded;
  EXPECT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(packet->body, &decoded).OK());
  EXPECT_EQ(decoded.schedule_id, sampling_output->schedule_id);
  ASSERT_EQ(decoded.sampling_result.size(), 1u);
  EXPECT_TRUE(CheckGenerationResultEqual(decoded.sampling_result[42], gen));

  free(packet);
  pool.Stop();
}

TEST(SamplingOutputTest, RequestErrorsRoundTrip) {
  SamplingOutput src;
  src.schedule_id = 42;
  src.request_errors.emplace(1001, Status(RET_INFER_FAILED, "forward failed"));
  src.request_errors.emplace(1002, Status(RET_RUNTIME_FAILED, "sampling failed"));

  std::vector<uint8_t> buffer(SamplingOutputParser::GetSerializedSize(&src));
  size_t bytes = buffer.size();
  ASSERT_TRUE(SamplingOutputParser::SerializeSamplingOutput(&src, buffer.data(), &bytes).OK());
  ASSERT_GT(bytes, 0u);

  SamplingOutput dst;
  ASSERT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(buffer.data(), &dst).OK());
  EXPECT_EQ(dst.schedule_id, src.schedule_id);
  ASSERT_EQ(dst.request_errors.size(), 2u);
  EXPECT_EQ(dst.request_errors.at(1001).GetCode(), RET_INFER_FAILED);
  EXPECT_EQ(dst.request_errors.at(1001).GetMessage(), "forward failed");
  EXPECT_EQ(dst.request_errors.at(1002).GetCode(), RET_RUNTIME_FAILED);
  EXPECT_EQ(dst.request_errors.at(1002).GetMessage(), "sampling failed");
}

TEST(SamplingOutputTest, ReusedOutputClearsErrorsForBuildAheadAndEmptyMessages) {
  SamplingOutput dst;
  dst.request_errors.emplace(7, Status(RET_INFER_FAILED, "old failure"));
  for (bool build_ahead : {true, false}) {
    SamplingOutput src;
    src.schedule_id = build_ahead ? 1 : 2;
    if (build_ahead) src.build_ahead_tokens.emplace_back(8, 9);
    std::vector<uint8_t> buffer(SamplingOutputParser::GetSerializedSize(&src));
    size_t bytes = buffer.size();
    ASSERT_TRUE(SamplingOutputParser::SerializeSamplingOutput(&src, buffer.data(), &bytes).OK());
    ASSERT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(buffer.data(), &dst).OK());
    EXPECT_TRUE(dst.request_errors.empty());
    EXPECT_EQ(dst.build_ahead_tokens, src.build_ahead_tokens);
    EXPECT_EQ(dst.schedule_id, src.schedule_id);
    dst.request_errors.emplace(7, Status(RET_INFER_FAILED, "old failure"));
  }
}

}  // namespace
}  // namespace ksana_llm
