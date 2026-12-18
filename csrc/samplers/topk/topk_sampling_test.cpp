/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "samplers/sampler.h"
#include "tests/test.h"

#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#  include "xpu/refactor/context/xpukernel_newcontext.h"
#endif

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)

namespace ksana_llm {

// Exercise the production sampler without requiring model weights/config files.
class TopkSamplingTest : public testing::Test {
 protected:
  static constexpr size_t kBatchSize = 64;
  size_t vocab_size_ = 128;
  size_t draft_vocab_size_ = 0;

  void SetUp() override {
    SetDevice(0);
    context_ = std::make_shared<Context>();
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, Singleton<Environment>::GetInstance());
    context_->device = std::make_shared<DeviceContext>(1);
    BatchSchedulerConfig config;
    config.max_batch_size = kBatchSize;
    config.max_vocab_size = vocab_size_;
    config.max_draft_vocab_size = draft_vocab_size_ == 0 ? vocab_size_ : draft_vocab_size_;
    sampler_ = std::make_unique<Sampler>(config, 0, context_);
    Malloc(reinterpret_cast<void**>(&logits_), kBatchSize * vocab_size_ * sizeof(float));
    StreamSynchronize(context_->device->GetH2DStream());

    for (size_t row = 0; row < kBatchSize; ++row) {
      SamplingRequest req;
      req.req_id = row;
      req.input_tokens = std::make_shared<std::vector<int>>(std::initializer_list<int>{0, 4});
      req.forwarding_tokens = req.input_tokens.get();
      req.sampling_config = &configs_[row];
      req.sampling_token_num = req.own_logits_row_num = 1;
      req.logits_offset = row;
      req.logits_buf = logits_;
      req.sampling_result_tokens = &tokens_[row];
      req.logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>();
      req.request_target = std::make_shared<const std::unordered_map<std::string, TargetDescribe>>();
      req.response = &responses_[row];
      requests_.push_back(req);
    }
  }

  void TearDown() override {
    sampler_.reset();
    Free(logits_);
  }

  void Sample(const std::array<float, 3>& values, bool secondary_stream = false) {
    std::vector<float> host_logits(kBatchSize * vocab_size_, -std::numeric_limits<float>::infinity());
    for (size_t row = 0; row < requests_.size(); ++row) {
      host_logits[row * vocab_size_ + 4] = values[0];
      host_logits[row * vocab_size_ + 7] = values[1];
      host_logits[row * vocab_size_ + 11] = values[2];
    }
    SampleLogits(host_logits, secondary_stream);
  }

  void SampleLogits(const std::vector<float>& host_logits, bool secondary_stream = false,
                    RunMode run_mode = RunMode::kMain) {
    ASSERT_LE(host_logits.size(), kBatchSize * vocab_size_);
    for (auto& req : requests_) {
      req.sampling_result_tokens->clear();
      req.logprobs->clear();
    }
    Memcpy(logits_, host_logits.data(), host_logits.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
    auto& stream =
        secondary_stream ? context_->device->GetSecondaryComputeStream() : context_->device->GetPrimaryComputeStream();
    const Status status = sampler_->Sampling(requests_, stream, 0, run_mode);
    ASSERT_TRUE(status.OK()) << status.ToString();
  }

  std::shared_ptr<Context> context_;
  std::unique_ptr<Sampler> sampler_;
  float* logits_ = nullptr;
  std::array<SamplingConfig, kBatchSize> configs_;
  std::array<std::vector<int>, kBatchSize> tokens_;
  std::array<std::unordered_map<std::string, PythonTensor>, kBatchSize> responses_;
  std::vector<SamplingRequest> requests_;
};

TEST_F(TopkSamplingTest, DeferredDSparkTokensSurviveDeviceBufferReuse) {
  constexpr size_t kSteps = 3;
  constexpr size_t kBatch = 2;
  ASSERT_GE(sampler_->GetOutputTokensCapacity(), kSteps * kBatch);
  Tensor step_logits(LOCATION_DEVICE, TYPE_FP32, {kSteps, kBatch, static_cast<size_t>(vocab_size_)});
  std::vector<float> logits(kSteps * kBatch * vocab_size_, -std::numeric_limits<float>::infinity());
  for (size_t row = 0; row < kSteps * kBatch; ++row) {
    logits[row * vocab_size_ + row + 1] = 0.0f;
  }

  for (int topk : {1, 2}) {
    configs_[0].topk = topk;
    configs_[0].topp = topk > 1 ? 0.9f : 1.0f;
    configs_[0].temperature = topk > 1 ? 0.7f : 1.0f;
    MemcpyAsync(step_logits.GetPtr<float>(), logits.data(), logits.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
    std::vector<std::vector<int>> results(kBatch);
    std::vector<SamplingRequest> sample_reqs(kBatch, requests_.front());
    for (size_t i = 0; i < kBatch; ++i) {
      sample_reqs[i].req_id = i;
      sample_reqs[i].logits_offset = i;
      sample_reqs[i].sampling_result_tokens = &results[i];
      sample_reqs[i].enable_mtp_sampler = true;
    }

    std::vector<std::vector<float>> probs_output;
    for (size_t step = 0; step < kSteps; ++step) {
      for (auto& req : sample_reqs) req.logits_buf = step_logits.GetPtr<float>() + step * kBatch * vocab_size_;
      if (step + 1 < kSteps) {
        ASSERT_TRUE(sampler_
                        ->LaunchSampling(sample_reqs, context_->device->GetPrimaryComputeStream(), probs_output, 0,
                                         RunMode::kDSpark, 0, (step + 1) * kBatch)
                        .OK());
        for (const auto& result : results) EXPECT_TRUE(result.empty());
      } else {
        ASSERT_TRUE(
            sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream(), 0, RunMode::kDSpark).OK());
      }
    }
    // One final wait must cover every earlier D2H, even though later launches
    // overwrite the device token buffer and re-record the completion event.
    const auto* host_tokens = sampler_->GetHostOutputTokensPtr();
    for (size_t i = 0; i < kBatch; ++i) {
      ASSERT_EQ(results[i].size(), 1u);
      EXPECT_EQ(results[i].back(), (kSteps - 1) * kBatch + i + 1);
      for (size_t step = 0; step + 1 < kSteps; ++step) {
        EXPECT_EQ(host_tokens[(step + 1) * kBatch + i], step * kBatch + i + 1);
      }
    }
  }
}

TEST_F(TopkSamplingTest, DeferredSamplingRejectsHostRangePastCapacity) {
  std::vector<float> logits(vocab_size_, 0.0f);
  Memcpy(logits_, logits.data(), logits.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
  std::vector<SamplingRequest> sample_reqs = {requests_.front()};
  sample_reqs[0].enable_mtp_sampler = true;
  std::vector<std::vector<float>> probs_output;
  EXPECT_FALSE(sampler_
                   ->LaunchSampling(sample_reqs, context_->device->GetPrimaryComputeStream(), probs_output, 0,
                                    RunMode::kDSpark, 0, sampler_->GetOutputTokensCapacity())
                   .OK());
  EXPECT_TRUE(sample_reqs[0].sampling_result_tokens->empty());
}

TEST_F(TopkSamplingTest, GreedyAndMixedTopk) {
  const std::array<float, 3> logits{std::log(0.6f), std::log(0.3f), std::log(0.1f)};
  Sample(logits);
  for (const auto& tokens : tokens_) ASSERT_EQ(tokens, std::vector<int>{4});

  for (size_t row = 0; row < kBatchSize; ++row) configs_[row].topk = row % 3 + 1;
  size_t second_count = 0;
  size_t third_count = 0;
  for (int step = 0; step < 32; ++step) {
    Sample(logits);  // top-k alone also exercises the raw-logits sampling branch.
    for (size_t row = 0; row < kBatchSize; ++row) {
      ASSERT_EQ(tokens_[row].size(), 1u);
      const int token = tokens_[row][0];
      if (configs_[row].topk == 1) {
        EXPECT_EQ(token, 4);
      } else if (configs_[row].topk == 2) {
        EXPECT_TRUE(token == 4 || token == 7);
      } else {
        EXPECT_TRUE(token == 4 || token == 7 || token == 11);
      }
      second_count += token == 7;
      third_count += token == 11;
    }
  }
  EXPECT_GT(second_count, 0u);
  EXPECT_GT(third_count, 0u);
}

TEST_F(TopkSamplingTest, PartialBatchTopkUsesActiveRows) {
  requests_.resize(3);  // bs = 3, while workspace capacity remains 64 rows.
  std::vector<float> host_logits(kBatchSize * vocab_size_, -std::numeric_limits<float>::infinity());
  // Distinct candidates per row, including the final vocabulary column in row 0.
  for (size_t row = 0; row < requests_.size(); ++row) {
    configs_[row].topk = 2;
    host_logits[row * vocab_size_ + vocab_size_ - 1 - 2 * row] = std::log(0.6f);
    host_logits[row * vocab_size_ + vocab_size_ - 2 - 2 * row] = std::log(0.4f);
  }
  // Inactive rows must not participate in sampling.
  for (size_t row = requests_.size(); row < kBatchSize; ++row) host_logits[row * vocab_size_] = 100.0f;

  std::array<size_t, 3> second_count{};
  for (int step = 0; step < 32; ++step) {
    ASSERT_NO_FATAL_FAILURE(SampleLogits(host_logits));  // Raw logits: topk_sampling performs softmax.
    for (size_t row = 0; row < requests_.size(); ++row) {
      ASSERT_EQ(tokens_[row].size(), 1u);
      const int first = vocab_size_ - 1 - 2 * row;
      const int second = first - 1;
      EXPECT_TRUE(tokens_[row][0] == first || tokens_[row][0] == second) << "row=" << row;
      second_count[row] += tokens_[row][0] == second;
    }
  }
  for (size_t count : second_count) EXPECT_GT(count, 0u);

  for (size_t row = 0; row < requests_.size(); ++row) {
    configs_[row].temperature = 0.5f;
    configs_[row].topp = 0.5f;
  }
  ASSERT_NO_FATAL_FAILURE(SampleLogits(host_logits));  // Reuse probabilities normalized by LaunchSampling.
  for (size_t row = 0; row < requests_.size(); ++row) {
    EXPECT_EQ(tokens_[row], std::vector<int>{static_cast<int>(vocab_size_ - 1 - 2 * row)});
  }
  for (size_t row = requests_.size(); row < kBatchSize; ++row) EXPECT_TRUE(tokens_[row].empty());
}

class TopkSamplingPrunedDraftTest : public TopkSamplingTest {
 protected:
  void SetUp() override {
    draft_vocab_size_ = 32;
    TopkSamplingTest::SetUp();
    requests_.resize(3);
    std::vector<int32_t> token_map(draft_vocab_size_);
    for (size_t token = 0; token < token_map.size(); ++token) token_map[token] = vocab_size_ - 1 - token;
    Malloc(reinterpret_cast<void**>(&device_token_map_), token_map.size() * sizeof(int32_t));
    Memcpy(device_token_map_, token_map.data(), token_map.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
    sampler_->SetDraftTokenMap(device_token_map_, token_map.size());
  }

  void TearDown() override {
    TopkSamplingTest::TearDown();
    Free(device_token_map_);
  }

  int32_t* device_token_map_ = nullptr;
};

TEST_F(TopkSamplingPrunedDraftTest, TopkUsesCompactVocabularyAndMapsBoundaryTokens) {
  ASSERT_LT(draft_vocab_size_, vocab_size_);
  // Workspace capacity is [64, 128], but the kernel must use the compact [3, 32] logits.
  std::vector<float> host_logits(kBatchSize * vocab_size_, 100.0f);
  std::fill_n(host_logits.begin(), requests_.size() * draft_vocab_size_, -std::numeric_limits<float>::infinity());
  for (size_t row = 0; row < requests_.size(); ++row) {
    configs_[row].topk = 2;
    host_logits[row * draft_vocab_size_ + draft_vocab_size_ - 1 - 2 * row] = std::log(0.6f);
    host_logits[row * draft_vocab_size_ + draft_vocab_size_ - 2 - 2 * row] = std::log(0.4f);
  }
  std::array<size_t, 3> second_count{};
  for (int step = 0; step < 32; ++step) {
    ASSERT_NO_FATAL_FAILURE(SampleLogits(host_logits, false, RunMode::kDSpark));
    for (size_t row = 0; row < requests_.size(); ++row) {
      ASSERT_EQ(tokens_[row].size(), 1u);
      const int first = vocab_size_ - draft_vocab_size_ + 2 * row;
      const int second = first + 1;
      EXPECT_TRUE(tokens_[row][0] == first || tokens_[row][0] == second) << "row=" << row;
      second_count[row] += tokens_[row][0] == second;
    }
  }
  for (size_t count : second_count) EXPECT_GT(count, 0u);

  for (size_t row = 0; row < requests_.size(); ++row) {
    configs_[row].temperature = 0.5f;
    configs_[row].topp = 0.5f;
  }
  ASSERT_NO_FATAL_FAILURE(SampleLogits(host_logits, false, RunMode::kDSpark));
  for (size_t row = 0; row < requests_.size(); ++row) {
    EXPECT_EQ(tokens_[row], std::vector<int>{static_cast<int>(vocab_size_ - draft_vocab_size_ + 2 * row)});
  }
}

TEST_F(TopkSamplingTest, MixedTopPRestrictsCandidates) {
  for (size_t row = 0; row < kBatchSize; ++row) {
    configs_[row].topk = 3;
    configs_[row].topp = row % 2 == 0 ? 0.5f : 0.8f;
  }
  size_t second_count = 0;
  for (int step = 0; step < 16; ++step) {
    Sample({std::log(0.6f), std::log(0.3f), std::log(0.1f)});
    for (size_t row = 0; row < kBatchSize; ++row) {
      ASSERT_EQ(tokens_[row].size(), 1u);
      const int token = tokens_[row][0];
      if (row % 2 == 0) {
        EXPECT_EQ(token, 4);
      } else {
        EXPECT_TRUE(token == 4 || token == 7);
      }
      second_count += token == 7;
    }
  }
  EXPECT_GT(second_count, 0u);
}

TEST_F(TopkSamplingTest, PerRowTemperatureChangesSamplingDistribution) {
  for (size_t row = 0; row < kBatchSize; ++row) {
    configs_[row].topk = 2;
    configs_[row].temperature = row % 2 == 0 ? 0.5f : 2.0f;
  }
  std::array<size_t, 2> first_count{};
  for (int step = 0; step < 32; ++step) {
    Sample({std::log(9.0f), 0.0f, -std::numeric_limits<float>::infinity()});
    for (size_t row = 0; row < kBatchSize; ++row) {
      ASSERT_EQ(tokens_[row].size(), 1u);
      EXPECT_TRUE(tokens_[row][0] == 4 || tokens_[row][0] == 7);
      first_count[row % 2] += tokens_[row][0] == 4;
    }
  }
  // 1024 draws per temperature: wide tolerances avoid flaky random tests.
  EXPECT_NEAR(first_count[0] / 1024.0, 81.0 / 82.0, 0.04);
  EXPECT_NEAR(first_count[1] / 1024.0, 3.0 / 4.0, 0.06);
}

TEST_F(TopkSamplingTest, TopPUsesTheTopkProbabilityMass) {
  for (auto& config : configs_) {
    config.topk = 2;
    config.topp = 0.5f;
  }
  Sample({std::log(0.4f), std::log(0.35f), std::log(0.25f)});
  for (const auto& tokens : tokens_) ASSERT_EQ(tokens, std::vector<int>{4});
}

TEST_F(TopkSamplingTest, TemperatureScalesGatheredProbabilities) {
  for (size_t row = 0; row < kBatchSize; ++row) {
    configs_[row].temperature = row % 2 == 0 ? 0.5f : 2.0f;
    requests_[row].logits_custom_length = 1;
    auto target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    (*target)["logits"].slice_pos = {{0, 0}};
    (*target)["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    requests_[row].request_target = target;
  }
  Sample({2.0f, 1.0f, 0.0f});
  for (size_t row = 0; row < kBatchSize; ++row) {
    const auto& result = responses_[row].at("logits");
    ASSERT_EQ(result.data.size(), sizeof(float));
    float probability;
    std::memcpy(&probability, result.data.data(), sizeof(float));
    const float temperature = configs_[row].temperature;
    const float expected = 1.0f / (1.0f + std::exp(-1.0f / temperature) + std::exp(-2.0f / temperature));
    EXPECT_NEAR(probability, expected, 1e-5f);
  }
}

TEST_F(TopkSamplingTest, OutputLogprobsUseTemperatureOnce) {
  for (auto& config : configs_) {
    config.topk = 2;
    config.temperature = 2.0f;
    config.logprobs_num = 3;
  }
  Sample({2.0f, 1.0f, 0.0f});
  const float log_denom = std::log(std::exp(1.0f) + std::exp(0.5f) + 1.0f);
  for (const auto& req : requests_) {
    ASSERT_EQ(req.logprobs->size(), 1u);
    ASSERT_GE(req.logprobs->front().size(), 3u);
    const auto& logprobs = req.logprobs->front();
    EXPECT_EQ(logprobs[0].first, 4);
    EXPECT_NEAR(logprobs[0].second, 1.0f - log_denom, 1e-5f);
    EXPECT_EQ(logprobs[1].first, 7);
    EXPECT_NEAR(logprobs[1].second, 0.5f - log_denom, 1e-5f);
  }
}

TEST_F(TopkSamplingTest, SamplingUsesTheSuppliedComputeStream) {
  // Alternate streams to catch a context accidentally retaining the previous stream binding.
  for (bool secondary : {true, false, true}) {
    SCOPED_TRACE(secondary);
    auto& stream =
        secondary ? context_->device->GetSecondaryComputeStream() : context_->device->GetPrimaryComputeStream();
#  ifdef ENABLE_KUNLUN
    auto* kernel_ctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
    auto* xdnn_ctx = static_cast<xdnn::Context*>(GetDeviceCtxPtr(context_->device.get(), stream));
    ASSERT_EQ(kernel_ctx->get_stream(), stream.Get());
    ASSERT_EQ(xdnn_ctx->xpu_stream, stream.Get());
    ASSERT_EQ(kernel_ctx->get_stream(), xdnn_ctx->xpu_stream);
#  endif
    // Cover both topk_sampling's softmax and LaunchSampling's temperature -> softmax path.
    for (bool use_temperature : {false, true}) {
      SCOPED_TRACE(use_temperature);
      for (auto& config : configs_) {
        config.topk = 2;
        config.temperature = use_temperature ? 2.0f : 1.0f;
      }
      ASSERT_NO_FATAL_FAILURE(Sample({2.0f, 1.0f, 0.0f}, secondary));
      for (const auto& tokens : tokens_) {
        ASSERT_EQ(tokens.size(), 1u);
        EXPECT_TRUE(tokens[0] == 4 || tokens[0] == 7);
      }
    }
  }
}

TEST_F(TopkSamplingTest, RepetitionPenaltyMatchesCudaAndXsglang) {
  std::vector<int> input_tokens{0, 4};
  std::vector<int> forwarding_tokens{0, 4, 7, 11, 7, 11, 12, -1, static_cast<int>(vocab_size_)};
  std::vector<float> original(vocab_size_, 3.0f);
  original[4] = 2.0f;
  original[7] = -2.0f;
  original[11] = 0.0f;
  original[12] = -std::numeric_limits<float>::infinity();
  for (float penalty : {1.0f, 2.0f, 0.5f, 1.05f}) {
    SCOPED_TRACE(penalty);
    for (bool secondary : {false, true}) {
      SCOPED_TRACE(secondary);
      auto& stream =
          secondary ? context_->device->GetSecondaryComputeStream() : context_->device->GetPrimaryComputeStream();
      Memcpy(logits_, original.data(), original.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
      sampler_->ApplyRepetitionPenalty(logits_, &input_tokens, &forwarding_tokens, vocab_size_, penalty, stream);
      StreamSynchronize(stream);
      std::vector<float> result(vocab_size_);
      Memcpy(result.data(), logits_, result.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
      for (size_t token = 0; token < vocab_size_; ++token) {
        const float factor = token == 4 || token == 7 || token == 11 || token == 12 ? penalty : 1.0f;
        const float expected = original[token] > 0.0f ? original[token] / factor : original[token] * factor;
        EXPECT_FLOAT_EQ(result[token], expected) << "token=" << token;
      }
    }
  }
}

TEST_F(TopkSamplingTest, RepetitionPenaltyPrecedesTemperatureAndProbabilityGather) {
  std::array<std::vector<int>, kBatchSize> forwarding_tokens;
  for (size_t row = 0; row < kBatchSize; ++row) {
    configs_[row].repetition_penalty = row % 2 == 0 ? 2.0f : 0.5f;
    configs_[row].temperature = 2.0f;
    forwarding_tokens[row] = {0, 4, 7, 11, 7, 11};
    requests_[row].forwarding_tokens = &forwarding_tokens[row];
    requests_[row].logits_custom_length = 1;
    auto target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    (*target)["logits"].slice_pos = {{0, 0}};
    (*target)["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
    requests_[row].request_target = target;
  }
  Sample({2.0f, -1.0f, 0.0f});
  for (size_t row = 0; row < kBatchSize; ++row) {
    const auto& result = responses_[row].at("logits");
    ASSERT_EQ(result.data.size(), sizeof(float));
    float probability;
    std::memcpy(&probability, result.data.data(), sizeof(float));
    const float penalty = configs_[row].repetition_penalty;
    const float positive = 1.0f / penalty;
    const float negative = -penalty / 2.0f;
    const float expected = 1.0f / (1.0f + std::exp(negative - positive) + std::exp(-positive));
    EXPECT_NEAR(probability, expected, 1e-5f);
  }
}

class TopkSamplingLargeVocabTest : public TopkSamplingTest {
 protected:
  void SetUp() override {
    vocab_size_ = 129280;
    TopkSamplingTest::SetUp();
  }
};

TEST_F(TopkSamplingLargeVocabTest, GreedyPreservesFirstIndexAcrossVocabularyAndStreams) {
  // Cover both sides of the batch 36 threshold, including SDK fallback at 48/60.
  const auto all_requests = requests_;
  for (size_t batch : {1u, 6u, 35u, 36u, 37u, 48u, 60u, 64u}) {
    SCOPED_TRACE(batch);
    requests_.assign(all_requests.begin(), all_requests.begin() + batch);
    std::vector<float> logits(batch * vocab_size_, -std::numeric_limits<float>::infinity());
    std::vector<int> expected(batch);
    for (size_t row = 0; row < batch; ++row) {
      auto* values = logits.data() + row * vocab_size_;
      switch (row % 4) {
        case 0:
          // Equal winners in different cores, including the end of the vocabulary.
          values[17] = values[vocab_size_ - 1] = 3.0f;
          expected[row] = 17;
          break;
        case 1:
          values[32] = values[vocab_size_ - 9] = std::numeric_limits<float>::infinity();
          expected[row] = 32;
          break;
        case 2:
          // All -inf must still choose the first real vocabulary column.
          expected[row] = 0;
          break;
        case 3:
          std::fill(values, values + vocab_size_, -0.0f);
          values[vocab_size_ - 1] = 0.0f;
          expected[row] = 0;
          break;
      }
    }
    for (bool secondary : {false, true, false}) {
      SCOPED_TRACE(secondary);
      if (batch == 6) {
        // Switch between random sampling and greedy on the same stream.
        for (size_t row = 0; row < batch; ++row) {
          configs_[row].topk = 2;
          configs_[row].topp = 0.5f;
        }
        ASSERT_NO_FATAL_FAILURE(Sample({2.0f, 1.0f, 0.0f}, secondary));
        for (size_t row = 0; row < batch; ++row) {
          EXPECT_EQ(tokens_[row], std::vector<int>{4});
          configs_[row].topk = 1;
          configs_[row].topp = 1.0f;
        }
      }
      ASSERT_NO_FATAL_FAILURE(SampleLogits(logits, secondary));
      for (size_t row = 0; row < batch; ++row) EXPECT_EQ(tokens_[row], std::vector<int>{expected[row]});
    }
  }
}

TEST_F(TopkSamplingLargeVocabTest, SupportsLargeVocabularyAndMaximumTopk) {
  for (auto& config : configs_) {
    config.topk = 1024;
    config.topp = 0.8f;
    config.temperature = 0.5f;
  }
  Sample({2.0f, 1.0f, 0.0f});
  for (const auto& tokens : tokens_) ASSERT_EQ(tokens, std::vector<int>{4});
}

}  // namespace ksana_llm

#endif
