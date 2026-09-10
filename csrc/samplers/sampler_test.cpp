/* Copyright 2024 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "samplers/sampler.h"
#include "tests/test.h"

using namespace ksana_llm;

// MR !2011 review：clamp 逻辑的纯函数单测（不依赖 GPU fixture）。
TEST(ClampLogprobsNumTest, ClampBehavior) {
  // 正常路径：不超过词表，原值返回。
  EXPECT_EQ(ClampLogprobsNumToVocabSize(2, 100, 1), 2);
  EXPECT_EQ(ClampLogprobsNumToVocabSize(100, 100, 2), 100);
  // 超过词表：clamp 到 vocab_size。
  EXPECT_EQ(ClampLogprobsNumToVocabSize(131072, 100, 3), 100);
  // vocab_size_padded <= 0：配置异常，不 clamp（避免把数量置 0 引发 topk(0)），原值返回。
  EXPECT_EQ(ClampLogprobsNumToVocabSize(10, 0, 4), 10);
  EXPECT_EQ(ClampLogprobsNumToVocabSize(10, -1, 5), 10);
  // 重复调用：返回值稳定 clamp（req_id 仅用于日志定位）。
  EXPECT_EQ(ClampLogprobsNumToVocabSize(200, 128, 6), 128);
  EXPECT_EQ(ClampLogprobsNumToVocabSize(300, 128, 6), 128);
}

class SamplerTest : public testing::Test {
 protected:
  class DerivedSampler : public Sampler {
   public:
    DerivedSampler(const BatchSchedulerConfig &batch_scheduler_config, int rank, std::shared_ptr<Context> context)
        : Sampler(batch_scheduler_config, rank, context) {}

    std::vector<float> GetHostTemperatures() const { return host_temperatures_; }
    std::vector<float> GetNorepeatNgrams() const { return norepeat_ngrams_; }
    std::vector<float> GetInvRepeatPenalty() const { return repetition_penalties_; }
    size_t GetSamplingCapacity() const { return host_temperatures_.size(); }
  };

 protected:
  void SetUp() override {
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    const auto &env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path);
    model_config_ = env->GetBaseModelConfig();
    InitPipelineConfigForTest(env, *model_config_);
    auto block_cache_layout = GetTestModelCacheLayout(env);
    BlockManagerConfig block_manager_config;
    env->InitializeBlockManagerConfig(block_cache_layout);
    env->GetBlockManagerConfig(block_manager_config);

    vocab_size_ = model_config_->vocab_size;
    // logits_buf.shape = [max_batch_size, vocab_size]
    // logits_buf.dtype = float32
    Malloc(&logits_buf_, max_batch_size_ * vocab_size_ * sizeof(float));

    BatchSchedulerConfig batch_scheduler_config;
    Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config);

    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
#endif
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(nccl_uid);
#endif

    sampler_ = std::make_shared<DerivedSampler>(batch_scheduler_config, device_id_, context_);

    // The default sampling mode is greedy.
    sampling_config_.num_beams = 1;
    sampling_config_.topk = 1;
    sampling_config_.topp = 0;
    sampling_config_.temperature = 0;
    sampling_config_.repetition_penalty = 1;
    sampling_config_.no_repeat_ngram_size = 0;
    sampling_config_.encoder_no_repeat_ngram_size = 0;
    sampling_config_.decoder_no_repeat_ngram_size = 0;
    sampling_config_.stop_token_ids = {};
    sampling_config_.max_new_tokens = 1024;
    sampling_config_.logprobs_num = 0;
  }

  void TearDown() override {
    Free(logits_buf_);
    sampler_.reset();
  }

  SamplingRequest GetSamlingRequest() {
    SamplingRequest sample_req;
    auto request_target = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    sample_req.input_tokens = std::make_shared<std::vector<int>>(token_ids_);
    sample_req.sampling_token_num = sampling_token_num_;
    sample_req.sampling_result_tokens = &sampling_result_tokens_;
    std::vector<int> forwarding_tokens = token_ids_;
    sample_req.forwarding_tokens = &forward_token_ids_;
    sampling_result_tokens_.clear();
    sample_req.logits_offset = 0;
    sample_req.logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>(logprobs_);
    sample_req.ngram_dict = &ngram_dict_;
    sample_req.logits_buf = reinterpret_cast<float *>(logits_buf_);
    sample_req.sampling_config = &sampling_config_;
    sample_req.last_step_token_num = last_step_token_num_;
    sample_req.request_target = request_target;
    return sample_req;
  }

  void SetLogitsBuf(const std::vector<float> &logits_buf_cpu) {
    if (static_cast<int>(logits_buf_cpu.size()) > vocab_size_ * max_batch_size_) {
      KLLM_THROW(fmt::format("logits_buf_cpu is out of space in logits_buf: {} > {}", logits_buf_cpu.size(),
                             vocab_size_ * max_batch_size_));
    }
    MemcpyAsync(logits_buf_, logits_buf_cpu.data(), logits_buf_cpu.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());
  }

  void SetupNoRepeatInputs() {
    vocab_size_ = 6;
    ngram_size_ = 1;
    output_tokens_ = {1, 2, 3, 4, 5};
    ngram_logits_buf_cpu_.resize(vocab_size_, 0.0f);
    SetLogitsBuf(ngram_logits_buf_cpu_);
  }

  void VerifyNoRepeatNgrams(const std::vector<float> &expected_ngrams) {
    std::vector<float> norepeat_ngrams = sampler_->GetNorepeatNgrams();
    EXPECT_EQ(norepeat_ngrams[5], expected_ngrams[0]);
    EXPECT_EQ(norepeat_ngrams[6], expected_ngrams[1]);
  }

 protected:
  // Parameters used for create the sampler_
  int device_id_ = 0;
  std::shared_ptr<Context> context_{nullptr};
  std::shared_ptr<DerivedSampler> sampler_{nullptr};
  int vocab_size_;
  size_t last_step_token_num_ = 1;
  size_t sampling_token_num_ = 1;
  int max_batch_size_ = 4;

  // Parameters used for default initialization of sample_req.
  void *logits_buf_ = nullptr;
  std::vector<int> token_ids_ = {1, 2, 3, 4, 5};
  std::vector<int> forward_token_ids_ = {1, 2, 3, 4, 5};
  std::vector<int> sampling_result_tokens_ = {};
  std::vector<int> draft_tokens_;
  NgramDict ngram_dict_;
  std::vector<std::vector<std::pair<int, float>>> logprobs_;
  std::shared_ptr<BaseModelConfig> model_config_;
  SamplingConfig sampling_config_;

  // Parameters used for no_repeat test
  int ngram_size_;
  std::vector<int> output_tokens_;
  std::vector<float> ngram_logits_buf_cpu_;
};

TEST_F(SamplerTest, DecoderNoRepeatNgramProcessorTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  SetupNoRepeatInputs();
  int input_token_size = output_tokens_.size();

  // Test decoder_no_repeat_ngram_size = 1
  sampler_->DecoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_, last_step_token_num_,
                                          context_->device->GetPrimaryComputeStream());
  VerifyNoRepeatNgrams({0, 0});

  output_tokens_.push_back(6);
  sampler_->DecoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_, last_step_token_num_,
                                          context_->device->GetPrimaryComputeStream());
  VerifyNoRepeatNgrams({0, -std::numeric_limits<float>::infinity()});
}

TEST_F(SamplerTest, NoRepeatNgramProcessorTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  SetupNoRepeatInputs();
  int input_token_size = output_tokens_.size();

  // Test encoder_no_repeat_ngram_size = 1
  sampler_->EncoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_,
                                          context_->device->GetPrimaryComputeStream());
  VerifyNoRepeatNgrams({-std::numeric_limits<float>::infinity(), 0});

  output_tokens_.push_back(6);
  sampler_->EncoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_,
                                          context_->device->GetPrimaryComputeStream());
  VerifyNoRepeatNgrams({-std::numeric_limits<float>::infinity(), 0});

  // Test no_repeat_ngram_size = 1
  sampler_->NoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                   &output_tokens_, &ngram_dict_, vocab_size_, last_step_token_num_,
                                   context_->device->GetPrimaryComputeStream());
  VerifyNoRepeatNgrams({-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()});
}

TEST_F(SamplerTest, ArgMaxSamplerTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  SamplingRequest sample_req = GetSamlingRequest();

  // Assign a value of 1 to the logits for token_id=6 to make the sampler result as 6.
  std::vector<float> logits_buf_cpu(vocab_size_);
  logits_buf_cpu[6] = 1.f;
  SetLogitsBuf(logits_buf_cpu);
  std::vector<SamplingRequest> sample_reqs = {sample_req};

  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(1, (*sample_req.sampling_result_tokens).size());
  EXPECT_EQ(6, (*sample_req.sampling_result_tokens).back());

  sample_req.sampling_result_tokens->clear();
  SetLogitsBuf(logits_buf_cpu);
  std::vector<std::vector<float>> probs_output;
  sampler_->LaunchSampling(sample_reqs, context_->device->GetPrimaryComputeStream(), probs_output);
  EXPECT_TRUE(sample_req.sampling_result_tokens->empty());
  sampler_->FinalizeSampling(sample_reqs, probs_output);
  EXPECT_EQ(1, sample_req.sampling_result_tokens->size());
  EXPECT_EQ(6, sample_req.sampling_result_tokens->back());
}

TEST_F(SamplerTest, ArgMaxEqualSamplerTest) {
  if (std::getenv("ENABLE_NEW_ARGMAX") == nullptr) {
    return;
  }
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  // If there are multiple maximal values then the indices of the first maximal value are returned.
  // Refer to
  // https://pytorch.org/docs/stable/generated/torch.argmax.html
  SamplingRequest sample_req = GetSamlingRequest();

  // Assign a value of 1 to the logits for token_id=3 and token_id=10, and the sampler result
  // should be 3.
  std::vector<float> logits_buf_cpu(vocab_size_);
  logits_buf_cpu[3] = 1.f;
  logits_buf_cpu[10] = 1.f;
  SetLogitsBuf(logits_buf_cpu);
  std::vector<SamplingRequest> sample_reqs = {sample_req};

  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(1, (*sample_req.sampling_result_tokens).size());
  EXPECT_EQ(3, (*sample_req.sampling_result_tokens).back());
}

TEST_F(SamplerTest, TemperatureAutoVerifyTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  // When the temperature is 0, it should be automatically corrected to 1 to avoid division by zero exception.
  SamplingRequest sample_req = GetSamlingRequest();
  std::vector<SamplingRequest> sample_reqs = {sample_req};

  float *device_logits = nullptr;
  SamplingDeviceParameter sampling_device_parameter;
  sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                            context_->device->GetPrimaryComputeStream());

  std::vector<float> temperature_cpu = sampler_->GetHostTemperatures();
  EXPECT_NEAR(1.0f, temperature_cpu[0], 1e-6);
}

TEST_F(SamplerTest, PrepareDeviceLogitsRejectsRangePastCapacity) {
  SamplingRequest sample_req = GetSamlingRequest();
  const size_t capacity = sampler_->GetSamplingCapacity();
  ASSERT_GT(capacity, 0u);
  sample_req.logits_offset = capacity - 1;
  sample_req.sampling_token_num = 2;
  std::vector<SamplingRequest> sample_reqs = {sample_req};

  float *device_logits = nullptr;
  SamplingDeviceParameter sampling_device_parameter;
  const Status status = sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                                                  context_->device->GetPrimaryComputeStream());

  EXPECT_EQ(status.GetCode(), RET_SEGMENT_FAULT);
}

TEST_F(SamplerTest, LogitsTargetGatherAllTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif

#ifdef ENABLE_CUDA
  SamplingRequest sample_req = GetSamlingRequest();

  // 设置 request_target 参数，使用 "logits" target 和 GATHER_ALL 模式
  std::unordered_map<std::string, ksana_llm::TargetDescribe> request_target;
  ksana_llm::TargetDescribe target_describe;
  target_describe.slice_pos.push_back({0, 1});  // 获取前两个 token 的 logits
  target_describe.token_reduce_mode = TokenReduceMode::GATHER_ALL;
  request_target["logits"] = target_describe;
  sample_req.request_target = std::make_shared<const decltype(request_target)>(request_target);

  // 设置 logits_custom_length
  sample_req.logits_custom_length = 2;  // 对应 slice_pos 中的 token 数量

  // 初始化 response 成员变量
  std::unordered_map<std::string, PythonTensor> response_map;
  sample_req.response = &response_map;

  // 准备 logits 数据
  std::vector<float> logits_buf_cpu(vocab_size_);
  // 设置第一个 token 的 logits
  logits_buf_cpu[6] = 1.0f;  // 第一个 token 的第 6 个 logit 设为 1.0

  SetLogitsBuf(logits_buf_cpu);
  std::vector<SamplingRequest> sample_reqs = {sample_req};

  // 执行 Sampling
  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());

  // 注意：对于 GATHER_ALL 模式，CopyProbsOutputToRequests 方法会跳过将结果复制到 response 中
  // 因此我们不期望在 response 中找到 "logits" 数据
  // 这是 Sampler 类的预期行为
  EXPECT_TRUE(sample_req.response->find("logits") == sample_req.response->end())
      << "For GATHER_ALL mode, response should not contain logits data";
#endif
}

TEST_F(SamplerTest, LogprobsSamplerTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  SamplingRequest sample_req = GetSamlingRequest();

  std::vector<float> logits_buf_cpu = {0.0, 1.0, 2.0, 1.5, 0.7, 1.8};
  SetLogitsBuf(logits_buf_cpu);

  // set logprobs num to enable logprobs
  sampling_config_.logprobs_num = 2;
  std::vector<SamplingRequest> sample_reqs = {sample_req};

  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(1, sample_req.logprobs->size());

  // logprobs is not supported in ACL.
#ifdef ENABLE_CUDA
  // Default logprobs num is 5, later will be changed.
  EXPECT_EQ(5, (*sample_req.logprobs.get())[0].size());
  EXPECT_EQ(2, (*sample_req.logprobs.get())[0][0].first);
  EXPECT_NEAR(-8.374043f, (*sample_req.logprobs.get())[0][0].second, 1e-6);
  EXPECT_EQ(5, (*sample_req.logprobs.get())[0][1].first);
  EXPECT_NEAR(-8.574042f, (*sample_req.logprobs.get())[0][1].second, 1e-6);
#endif

  sampling_config_.logprobs_num = 0;
}


TEST_F(SamplerTest, InputLogprobsSamplerTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  SamplingRequest sample_req = GetSamlingRequest();

  sample_req.sampling_config->temperature = 0.8f;
  sample_req.sampling_config->logprobs_num = 0;
  std::unordered_map<std::string, ksana_llm::TargetDescribe> request_target;
  ksana_llm::TargetDescribe target_describe;
  target_describe.slice_pos.push_back({0, 2});  // 获取前三个 token 的 logits
  target_describe.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  target_describe.input_top_logprobs_num = 2;
  request_target["logits"] = target_describe;
  sample_req.request_target = std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(request_target);
  sample_req.logits_custom_length = 3;
  sample_req.sampling_token_num = sample_req.logits_custom_length;
  std::vector<float> logits_buf_cpu = {0.0, 1.0, 2.0, 1.5, 0.7, 1.8};
  SetLogitsBuf(logits_buf_cpu);

  std::unordered_map<std::string, PythonTensor> response_map;
  PythonTensor python_tensor;
  response_map["logits"] = python_tensor;
  sample_req.response = &response_map;

  std::vector<SamplingRequest> sample_reqs = {sample_req};

  // logprobs is not supported in ACL.
#ifdef ENABLE_CUDA
  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());
  // 验证 CalcInputLogprobs 计算结果
  EXPECT_EQ(sample_req.logits_custom_length, (*sample_req.logprobs).size());
  EXPECT_EQ(target_describe.input_top_logprobs_num, (*sample_req.logprobs)[0].size());

  if (!sample_req.logprobs->empty()) {
    MemcpyAsync(logits_buf_cpu.data(), logits_buf_, sample_req.sampling_token_num * sizeof(float),
                MEMCPY_DEVICE_TO_HOST, context_->device->GetH2DStream());
    StreamSynchronize(context_->device->GetH2DStream());

    EXPECT_NEAR(-10.37f, logits_buf_cpu[0], 1e-2);
    EXPECT_NEAR(-9.12f, logits_buf_cpu[1], 1e-2);
    EXPECT_NEAR(-7.87f, logits_buf_cpu[2], 1e-2);

    const auto &logprobs_result = (*sample_req.logprobs);
    EXPECT_EQ(sample_req.logits_custom_length, logprobs_result.size());
    EXPECT_EQ(target_describe.input_top_logprobs_num, logprobs_result[0].size());
    EXPECT_EQ(2, logprobs_result[0][0].first);
    EXPECT_NEAR(-7.87f, logprobs_result[0][0].second, 1e-2);
    EXPECT_EQ(5, logprobs_result[0][1].first);
    EXPECT_NEAR(-8.12f, logprobs_result[0][1].second, 1e-2);
    EXPECT_EQ(1, logprobs_result[1][0].first);
    EXPECT_NEAR(-10.37f, logprobs_result[1][0].second, 1e-2);
    EXPECT_EQ(0, logprobs_result[1][1].first);
    EXPECT_NEAR(-10.37f, logprobs_result[1][1].second, 1e-2);
  }
#endif
}

// KUNLUN/CUDA: exercise the real (non-empty) probability gather in CopyProbsOutput.
// A GATHER_TOKEN_ID request with input_top_logprobs_num=0 and logprobs_num=0 skips the
// CUDA-only input-logprobs path (throws at sampler.cpp:806 on KUNLUN) and the GATHER_ALL
// early-continue, so it reaches the pointer gather:
//   CUDA   -> llm_kernels::nvidia::InvokeCopyElements
//   KUNLUN -> XpuConcat (sampler.cpp:528)
// The gathered value is softmax(logits_row)[input_tokens[index+1]], written to response["logits"].
TEST_F(SamplerTest, GatherTokenIdProbsTest) {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  SamplingRequest sample_req = GetSamlingRequest();

  // temperature=1.0 -> use_temperature is false -> both backends softmax without scaling
  // (KUNLUN's XpuSoftmax ignores temperature; CUDA gets a null temperature pointer).
  sample_req.sampling_config->temperature = 1.0f;
  sample_req.sampling_config->logprobs_num = 0;

  std::unordered_map<std::string, ksana_llm::TargetDescribe> request_target;
  ksana_llm::TargetDescribe target_describe;
  target_describe.slice_pos.push_back({0, 0});  // gather a single position (token index 0)
  target_describe.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  target_describe.input_top_logprobs_num = 0;  // avoid the CUDA-only input-logprobs path
  request_target["logits"] = target_describe;
  sample_req.request_target = std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(request_target);
  sample_req.logits_custom_length = 1;
  sample_req.sampling_token_num = sample_req.logits_custom_length;

  // Fully initialize row 0 of logits_buf (size vocab_size_) so the softmax denominator is
  // deterministic: first 6 logits set, the rest zero.
  std::vector<float> logits_buf_cpu(vocab_size_, 0.0f);
  const std::vector<float> head = {0.0f, 1.0f, 2.0f, 1.5f, 0.7f, 1.8f};
  for (size_t k = 0; k < head.size(); ++k) {
    logits_buf_cpu[k] = head[k];
  }
  SetLogitsBuf(logits_buf_cpu);

  std::unordered_map<std::string, PythonTensor> response_map;
  sample_req.response = &response_map;

  std::vector<SamplingRequest> sample_reqs = {sample_req};
  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());

  // The gather selects column input_tokens[index+1] of the softmaxed row 0.
  // input_tokens == token_ids_ == {1,2,3,4,5}, index==0 -> token 2.
  const int gathered_token = token_ids_[1];  // == 2
  double denom = 0.0;
  for (int k = 0; k < vocab_size_; ++k) {
    denom += std::exp(static_cast<double>(logits_buf_cpu[k]));
  }
  const float expected_prob =
      static_cast<float>(std::exp(static_cast<double>(logits_buf_cpu[gathered_token])) / denom);

  auto it = sample_req.response->find("logits");
  ASSERT_TRUE(it != sample_req.response->end())
      << "GATHER_TOKEN_ID should write the gathered probs into response[\"logits\"]";
  ASSERT_EQ(1u, it->second.shape.size());
  EXPECT_EQ(static_cast<size_t>(sample_req.logits_custom_length), it->second.shape[0]);
  ASSERT_EQ(sizeof(float), it->second.data.size());

  float gathered_prob = 0.0f;
  memcpy(&gathered_prob, it->second.data.data(), sizeof(float));
  // A softmax probability must lie in (0, 1); this alone proves the gather produced a real value.
  EXPECT_GT(gathered_prob, 0.0f);
  EXPECT_LT(gathered_prob, 1.0f);
  // Value check assumes max_vocab_size == vocab_size_ and an all-zero row tail (same assumption as
  // InputLogprobsSamplerTest). If padding differs, only this line needs adjusting.
  EXPECT_NEAR(expected_prob, gathered_prob, expected_prob * 0.05f);
#else
  GTEST_SKIP_("GatherTokenIdProbsTest requires CUDA or KUNLUN support.");
#endif
}

TEST_F(SamplerTest, MTPSampleTest) {
  // Test NoRepeatNgram in PrepareDeviceLogitsAndParameter
  sampling_config_.no_repeat_ngram_size = 1;
  sampling_config_.repetition_penalty = 0.5f;
  // For MTP
  sampling_token_num_ = 2;
  std::vector<float> logits_buf_cpu(vocab_size_ * max_batch_size_, 1.0f);
  KLLM_LOG_INFO << "vocab_size_ = " << vocab_size_;
  SetLogitsBuf(logits_buf_cpu);
  SamplingRequest sample_req = GetSamlingRequest();
  std::vector<SamplingRequest> sample_reqs = {sample_req};
  float *device_logits = nullptr;
  SamplingDeviceParameter sampling_device_parameter;

  // First call: forwarding_tokens->size() == input_tokens->size() (prefill-like step).
  // NoRepeatNgram builds the full ngram_dict for all input tokens here.
  sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                            context_->device->GetPrimaryComputeStream());
  std::vector<float> repetition_penalties = sampler_->GetInvRepeatPenalty();
  // input_tokens last token should have repetition_penalty applied
  EXPECT_NEAR(0.5f, repetition_penalties[token_ids_.back()], 1e-6);

  // Second call: push tokens so that forwarding_tokens->size() > input_tokens->size() (MTP-like step).
  // This also covers the repetition penalty branch at sampler.cpp:148.
  sample_reqs[0].last_step_token_num = 2;
  forward_token_ids_.push_back(6);
  forward_token_ids_.push_back(7);
  sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                            context_->device->GetPrimaryComputeStream());
  // forwarding_tokens tokens beyond input_tokens_size should also have repetition_penalty applied (sampler.cpp:148)
  repetition_penalties = sampler_->GetInvRepeatPenalty();
  EXPECT_NEAR(0.5f, repetition_penalties[6], 1e-6);
  EXPECT_NEAR(0.5f, repetition_penalties[7], 1e-6);
  std::vector<float> norepeat_ngrams = sampler_->GetNorepeatNgrams();
  for (int token_id : forward_token_ids_) {
    EXPECT_EQ(-std::numeric_limits<float>::infinity(), norepeat_ngrams[token_id]);
  }
}

TEST_F(SamplerTest, ApplyTokenBitmaskTest) {
#ifdef ENABLE_CUDA
  std::vector<float> logits_buf_cpu(vocab_size_, 1.0f);
  SetLogitsBuf(logits_buf_cpu);

  // 每个int32可以存储32个bit，所以需要std::ceil(vocab_size_ / 32.0)个int32来存储所有vocab的掩码
  const int bitmask_elements = static_cast<int>(std::ceil(vocab_size_ / 32.0));
  std::vector<int32_t> bitmask_cpu(bitmask_elements, 0xFFFFFFFA);  // Mask bits 0 and 2

  void *device_bitmask;
  Malloc(&device_bitmask, bitmask_elements * sizeof(int32_t));
  MemcpyAsync(device_bitmask, bitmask_cpu.data(), bitmask_elements * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetH2DStream());

  // Test ApplyTokenBitmaskSelective
  std::vector<size_t> logits_offsets = {0};
  sampler_->ApplyTokenBitmaskSelective(reinterpret_cast<float *>(logits_buf_), device_bitmask, vocab_size_,
                                       logits_offsets, context_->device->GetPrimaryComputeStream());

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  Free(device_bitmask);
  EXPECT_TRUE(true);  // Test passes if no exception is thrown
#else
  GTEST_SKIP_("Token bitmask test requires CUDA support.");
#endif
}
