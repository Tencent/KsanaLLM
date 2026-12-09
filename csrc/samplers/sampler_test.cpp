/* Copyright 2024 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "helpers/block_cache_layout_helper.h"
#include "helpers/model_test_helper.h"
#include "samplers/sampler.h"
#include "tests/test.h"
#ifdef ENABLE_DCU
#  include "kernels/hygon/kernel_wrapper.h"
#endif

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
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
#endif
    context_->device = std::make_shared<DeviceContext>(1);
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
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
    // 字段拆分后（own_logits_row_num 是 device logits buffer 的物理行数，采样按它逐行索引），
    // 单测直构请求需显式设置；普通生成 own == sampling_token_num。custom-logits 用例在下方覆盖。
    sample_req.own_logits_row_num = sampling_token_num_;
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
    // 用例会 push token 6，再检查 norepeat_ngrams[6]。BanRepeatTokens 会跳过
    // id >= vocab_size（图像 pad 不在 logits 列里），所以词表必须盖住 6。
    vocab_size_ = 7;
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

TEST_F(SamplerTest, InvalidLaterRequestIsRejectedBeforePreparingTheBatch) {
  auto first = GetSamlingRequest();
  for (int choice = 0; choice != 3; ++choice) {
    SCOPED_TRACE(choice);
    auto second = first;
    SamplingConfig invalid = sampling_config_;
    if (choice == 0) invalid.topk = 0;
    if (choice == 1) {
      invalid.no_repeat_ngram_size = 1;
      invalid.encoder_no_repeat_ngram_size = 1;
    }
    second.sampling_config = choice == 2 ? nullptr : &invalid;
    std::vector<SamplingRequest> requests{first, second};
    SamplingDeviceParameter parameters{};
    float *device_logits = nullptr;

    const Status status = sampler_->PrepareDeviceLogitsAndParameter(requests, parameters, device_logits,
                                                                    context_->device->GetPrimaryComputeStream());

    EXPECT_EQ(status.GetCode(), RET_INVALID_ARGUMENT);
    EXPECT_EQ(device_logits, nullptr);
    EXPECT_EQ(parameters.bs, 0);
    EXPECT_TRUE(sampling_result_tokens_.empty());
  }
}

#ifdef ENABLE_DCU
TEST_F(SamplerTest, MissingSamplingTransformsFailAtTheirActualOperations) {
  std::vector<float> logits(vocab_size_, 0.0f);
  logits[6] = 1.0f;
  for (int choice = 0; choice != 3; ++choice) {
    SCOPED_TRACE(choice);
    SetLogitsBuf(logits);
    auto config = sampling_config_;
    if (choice == 0) {
      config.topk = 2;
      config.temperature = 1.0f;
    }
    if (choice == 1) {
      config.topp = 0.9f;
      config.temperature = 1.0f;
    }
    if (choice == 2) config.temperature = 0.8f;
    auto req = GetSamlingRequest();
    req.sampling_config = &config;
    std::vector<SamplingRequest> requests{req};
    if (choice == 0) {
      EXPECT_THROW(sampler_->Sampling(requests, context_->device->GetPrimaryComputeStream()), std::runtime_error);
    } else {
      EXPECT_EQ(sampler_->Sampling(requests, context_->device->GetPrimaryComputeStream()).GetCode(),
                RET_NOT_IMPLEMENTED);
    }
    EXPECT_TRUE(req.sampling_result_tokens->empty());
    EXPECT_TRUE(req.logprobs->empty());
  }
}

TEST_F(SamplerTest, ScoreOnlySoftmaxDoesNotIgnoreTopPOrTemperature) {
  for (bool use_temperature : {false, true}) {
    SCOPED_TRACE(use_temperature);
    SetLogitsBuf(std::vector<float>(vocab_size_, 0.0f));
    auto config = sampling_config_;
    if (use_temperature) {
      config.temperature = 0.8f;
    } else {
      config.topp = 0.9f;
      config.temperature = 1.0f;
    }
    auto req = GetSamlingRequest();
    req.sampling_config = &config;
    req.logits_custom_length = 1;
    auto targets = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
    (*targets)["logits"].slice_pos = {{0, 0}};
    (*targets)["logits"].token_reduce_mode = TokenReduceMode::GATHER_ALL;
    req.request_target = targets;
    std::unordered_map<std::string, PythonTensor> response;
    req.response = &response;
    std::vector<SamplingRequest> requests{req};
    EXPECT_EQ(sampler_->Sampling(requests, context_->device->GetPrimaryComputeStream()).GetCode(), RET_NOT_IMPLEMENTED);
    EXPECT_TRUE(response.empty());
    EXPECT_TRUE(req.sampling_result_tokens->empty());
  }
}

TEST_F(SamplerTest, MissingRepetitionOperationFailsAfterPreparingItsActualPenalty) {
  SetLogitsBuf(std::vector<float>(vocab_size_, 0.0f));
  EXPECT_THROW(sampler_->ApplyRepetitionPenalty(static_cast<float *>(logits_buf_), &token_ids_, &forward_token_ids_,
                                                vocab_size_, 1.1f, context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
  EXPECT_FLOAT_EQ(sampler_->GetInvRepeatPenalty()[token_ids_.back()], 1.1f);
}

TEST_F(SamplerTest, FullySharedLogicalOutputLogprobsStillReachTheMissingOperation) {
  SetLogitsBuf(std::vector<float>(vocab_size_, 0.0f));
  auto producer_config = sampling_config_;
  auto consumer_config = sampling_config_;
  consumer_config.logprobs_num = 1;
  auto targets = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
  (*targets)["logits"].slice_pos = {{0, 0}};
  (*targets)["logits"].token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  std::unordered_map<std::string, PythonTensor> producer_response, consumer_response;
  auto producer = GetSamlingRequest();
  producer.req_id = 10;
  producer.sampling_config = &producer_config;
  producer.logits_custom_length = 1;
  producer.request_target = targets;
  producer.response = &producer_response;
  auto consumer = GetSamlingRequest();
  consumer.req_id = 11;
  consumer.sampling_config = &consumer_config;
  consumer.logits_custom_length = 1;
  consumer.sampling_token_num = 1;  // logical output remains required
  consumer.own_logits_row_num = 0;  // the producer owns its only logits row
  consumer.logits_offset = 1;
  consumer.request_target = targets;
  consumer.response = &consumer_response;
  const std::vector<int64_t> shared_ids{producer.req_id};
  consumer.shared_req_ids = &shared_ids;
  std::vector<SamplingRequest> requests{producer, consumer};
  const Status status = sampler_->Sampling(requests, context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(status.GetCode(), RET_NOT_IMPLEMENTED);
  EXPECT_NE(status.GetMessage().find("output logprobs"), std::string::npos);
  EXPECT_TRUE(consumer.logprobs->empty());
  EXPECT_TRUE(consumer_response.empty());
  EXPECT_TRUE(consumer.sampling_result_tokens->empty());
}

TEST_F(SamplerTest, NgramWithoutAnEffectiveForbiddenTokenKeepsTheOptionalNoOp) {
  SetupNoRepeatInputs();
  NgramDict empty;
  EXPECT_NO_THROW(sampler_->BanRepeatTokens(static_cast<float *>(logits_buf_), 1, output_tokens_.size(),
                                            &output_tokens_, &empty, vocab_size_,
                                            context_->device->GetPrimaryComputeStream()));
  empty[{}] = {-1, vocab_size_};
  EXPECT_NO_THROW(sampler_->BanRepeatTokens(static_cast<float *>(logits_buf_), 1, output_tokens_.size(),
                                            &output_tokens_, &empty, vocab_size_,
                                            context_->device->GetPrimaryComputeStream()));
  empty[{}] = {1};
  EXPECT_THROW(sampler_->BanRepeatTokens(static_cast<float *>(logits_buf_), 1, output_tokens_.size(), &output_tokens_,
                                         &empty, vocab_size_, context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
}
#endif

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
#ifdef ENABLE_DCU
  EXPECT_THROW(sampler_->DecoderNoRepeatNgramProcessor(
                   reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size, &output_tokens_, &ngram_dict_,
                   vocab_size_, last_step_token_num_, context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
#else
  sampler_->DecoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_, last_step_token_num_,
                                          context_->device->GetPrimaryComputeStream());
#endif
  VerifyNoRepeatNgrams({0, -std::numeric_limits<float>::infinity()});
}

TEST_F(SamplerTest, NoRepeatNgramProcessorTest) {
#ifdef ENABLE_TOPS
  GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
  SetupNoRepeatInputs();
  int input_token_size = output_tokens_.size();

  // Test encoder_no_repeat_ngram_size = 1
#ifdef ENABLE_DCU
  EXPECT_THROW(sampler_->EncoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_,
                                                       input_token_size, &output_tokens_, &ngram_dict_, vocab_size_,
                                                       context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
#else
  sampler_->EncoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_,
                                          context_->device->GetPrimaryComputeStream());
#endif
  VerifyNoRepeatNgrams({-std::numeric_limits<float>::infinity(), 0});

  output_tokens_.push_back(6);
#ifdef ENABLE_DCU
  EXPECT_THROW(sampler_->EncoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_,
                                                       input_token_size, &output_tokens_, &ngram_dict_, vocab_size_,
                                                       context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
#else
  sampler_->EncoderNoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                          &output_tokens_, &ngram_dict_, vocab_size_,
                                          context_->device->GetPrimaryComputeStream());
#endif
  VerifyNoRepeatNgrams({-std::numeric_limits<float>::infinity(), 0});

  // Test no_repeat_ngram_size = 1
#ifdef ENABLE_DCU
  EXPECT_THROW(sampler_->NoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                                &output_tokens_, &ngram_dict_, vocab_size_, last_step_token_num_,
                                                context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
#else
  sampler_->NoRepeatNgramProcessor(reinterpret_cast<float *>(logits_buf_), ngram_size_, input_token_size,
                                   &output_tokens_, &ngram_dict_, vocab_size_, last_step_token_num_,
                                   context_->device->GetPrimaryComputeStream());
#endif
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
  // 容量检查针对物理 device buffer 行数 own_logits_row_num（logits_offset 按它累加），而非逻辑
  // 输出位置数 sampling_token_num。字段拆分后需显式让物理行数越界。
  sample_req.own_logits_row_num = 2;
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
  // 打分请求自有 logits 行数 == custom_length（无共享前缀），采样按物理行索引 device buffer。
  sample_req.own_logits_row_num = sample_req.logits_custom_length;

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

#ifdef ENABLE_DCU
  const Status status = sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());
  EXPECT_EQ(status.GetCode(), RetCode::RET_NOT_IMPLEMENTED);
  EXPECT_TRUE(sample_req.logprobs->empty());
#else
  ASSERT_TRUE(sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream()).OK());
  EXPECT_EQ(1, sample_req.logprobs->size());
#endif

  // logprobs is not supported in ACL.
#ifdef ENABLE_CUDA
  // Default logprobs num is 5, later will be changed.
  EXPECT_EQ(5, (*sample_req.logprobs.get())[0].size());
  EXPECT_EQ(2, (*sample_req.logprobs.get())[0][0].first);
  EXPECT_NEAR(-8.374043f, (*sample_req.logprobs.get())[0][0].second, 1e-6);
  EXPECT_EQ(5, (*sample_req.logprobs.get())[0][1].first);
  EXPECT_NEAR(-8.574042f, (*sample_req.logprobs.get())[0][1].second, 1e-6);
#endif

  // logprobs off: no placeholder entries are appended at all (the report path
  // gates on logprobs_num, so nothing consumes them).
  sampling_config_.logprobs_num = 0;
  sample_req.logprobs->clear();
  ASSERT_TRUE(sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream()).OK());
  EXPECT_TRUE(sample_req.logprobs->empty());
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
  sample_req.own_logits_row_num = sample_req.logits_custom_length;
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
#elif defined(ENABLE_DCU)
  EXPECT_EQ(sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream()).GetCode(),
            RET_NOT_IMPLEMENTED);
  EXPECT_TRUE(sample_req.logprobs->empty());
  EXPECT_TRUE(sample_req.sampling_result_tokens->empty());
#endif
}

// 混合批次：req1 走 input_top_logprobs 路径，req2 只开 output logprobs（无 request_target，
// input_top_logprobs_num 保持 0）。input-logprobs 回写循环必须跳过 req2，不得 clear 掉
// SamplingAndCalcLogprobs 刚写入的 output logprobs 条目。
TEST_F(SamplerTest, MixedInputTopLogprobsKeepsOutputLogprobs) {
#ifdef ENABLE_CUDA
  // req1: input_top_logprobs path（形状同 InputLogprobsSamplerTest）。
  SamplingRequest input_top_req = GetSamlingRequest();
  input_top_req.sampling_config->temperature = 0.8f;
  input_top_req.sampling_config->logprobs_num = 0;
  std::unordered_map<std::string, ksana_llm::TargetDescribe> request_target;
  ksana_llm::TargetDescribe target_describe;
  target_describe.slice_pos.push_back({0, 2});
  target_describe.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  target_describe.input_top_logprobs_num = 2;
  request_target["logits"] = target_describe;
  input_top_req.request_target =
      std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(request_target);
  input_top_req.logits_custom_length = 3;
  input_top_req.sampling_token_num = input_top_req.logits_custom_length;
  input_top_req.own_logits_row_num = input_top_req.logits_custom_length;
  std::unordered_map<std::string, PythonTensor> response_map;
  input_top_req.response = &response_map;

  // req2: 仅 output logprobs，无 target（response 保持 nullptr，走默认请求路径）。
  SamplingRequest output_logprobs_req = GetSamlingRequest();
  SamplingConfig output_cfg = sampling_config_;
  output_cfg.logprobs_num = 2;
  output_logprobs_req.sampling_config = &output_cfg;
  output_logprobs_req.logits_offset = 3;  // 独占 logits 行（行 0-2 归 req1）
  output_logprobs_req.sampling_token_num = 1;

  // 全量初始化 4 行 logits（行 0 头部复用 InputLogprobsSamplerTest 的取值），尾部清零保证确定性。
  std::vector<float> logits_buf_cpu(static_cast<size_t>(vocab_size_) * max_batch_size_, 0.0f);
  const std::vector<float> head = {0.0f, 1.0f, 2.0f, 1.5f, 0.7f, 1.8f};
  for (size_t k = 0; k < head.size(); ++k) {
    logits_buf_cpu[k] = head[k];
  }
  SetLogitsBuf(logits_buf_cpu);

  std::vector<SamplingRequest> sample_reqs = {input_top_req, output_logprobs_req};
  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());

  // req1：input logprobs 照常回填。
  EXPECT_EQ(input_top_req.logits_custom_length, input_top_req.logprobs->size());
  EXPECT_EQ(target_describe.input_top_logprobs_num, (*input_top_req.logprobs)[0].size());

  // req2：output logprobs 条目存活（旧实现会对无 input_top 的请求无条件 clear，此处为 0 条即回归）。
  ASSERT_EQ(1u, output_logprobs_req.logprobs->size());
  EXPECT_EQ(kMinLogprobsNum, (*output_logprobs_req.logprobs)[0].size());
#endif
}

// 回归：input-top 回写循环的行号必须取 logits_offset。仅开 output logprobs 的请求同样占用
// device logits 行；若行号按「已回填的 input-top 请求」累加，排在其后的 input-top 请求会读到
// 别人的行（旧行为：静默拿到 req2 行的 top-k）。
TEST_F(SamplerTest, InputTopLogprobsRowBaseSkipsOutputLogprobsRequests) {
#ifdef ENABLE_CUDA
  // req1: input-top，占行 0。
  SamplingRequest req1 = GetSamlingRequest();
  req1.sampling_config->temperature = 1.0f;
  req1.sampling_config->logprobs_num = 0;
  std::unordered_map<std::string, ksana_llm::TargetDescribe> target1;
  ksana_llm::TargetDescribe describe1;
  describe1.slice_pos.push_back({0, 1});
  describe1.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  describe1.input_top_logprobs_num = 2;
  target1["logits"] = describe1;
  req1.request_target = std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(target1);
  req1.logits_custom_length = 1;
  req1.sampling_token_num = 1;
  req1.own_logits_row_num = 1;
  std::unordered_map<std::string, PythonTensor> response1;
  req1.response = &response1;

  // req2: 仅 output logprobs，占行 1（回写循环跳过它，但行号必须越过它）。
  SamplingRequest req2 = GetSamlingRequest();
  SamplingConfig cfg2 = sampling_config_;
  cfg2.temperature = 1.0f;
  cfg2.logprobs_num = 2;
  req2.sampling_config = &cfg2;
  req2.logits_offset = 1;
  req2.sampling_token_num = 1;

  // req3: input-top，占行 2。
  SamplingRequest req3 = GetSamlingRequest();
  req3.sampling_config->temperature = 1.0f;
  req3.sampling_config->logprobs_num = 0;
  std::unordered_map<std::string, ksana_llm::TargetDescribe> target3;
  ksana_llm::TargetDescribe describe3;
  describe3.slice_pos.push_back({0, 1});
  describe3.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  describe3.input_top_logprobs_num = 2;
  target3["logits"] = describe3;
  req3.request_target = std::make_shared<const std::unordered_map<std::string, TargetDescribe>>(target3);
  req3.logits_custom_length = 1;
  req3.sampling_token_num = 1;
  req3.own_logits_row_num = 1;
  req3.logits_offset = 2;
  std::unordered_map<std::string, PythonTensor> response3;
  req3.response = &response3;

  // 每行峰值 token 唯一（行 0→4，行 1→3，行 2→5）：top-1 的 token id 即可判断读的是哪一行。
  std::vector<float> logits_buf_cpu(static_cast<size_t>(vocab_size_) * max_batch_size_, 0.0f);
  logits_buf_cpu[0 * vocab_size_ + 4] = 10.0f;
  logits_buf_cpu[1 * vocab_size_ + 3] = 10.0f;
  logits_buf_cpu[2 * vocab_size_ + 5] = 10.0f;
  SetLogitsBuf(logits_buf_cpu);

  std::vector<SamplingRequest> sample_reqs = {req1, req2, req3};
  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());

  ASSERT_EQ(1u, req1.logprobs->size());
  EXPECT_EQ(4, (*req1.logprobs)[0][0].first);
  // 累加行号的旧行为在此会读到行 1（top-1 = 3）。
  ASSERT_EQ(1u, req3.logprobs->size());
  EXPECT_EQ(5, (*req3.logprobs)[0][0].first);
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
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU) || defined(ENABLE_KUNLUN)
  SamplingRequest sample_req = GetSamlingRequest();

  // temperature=1.0 -> use_temperature is false -> both backends softmax without scaling.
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
  sample_req.own_logits_row_num = sample_req.logits_custom_length;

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
  const float expected_prob = static_cast<float>(std::exp(static_cast<double>(logits_buf_cpu[gathered_token])) / denom);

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
  GTEST_SKIP_("GatherTokenIdProbsTest requires CUDA, DCU, or KUNLUN support.");
#endif
}

#ifdef ENABLE_DCU
TEST(SamplerPromptScoreTest, DoublePinnedHostSlotsPreserveInflightResults) {
  BatchSchedulerConfig scheduler_config;
  scheduler_config.enable_async = true;
  scheduler_config.max_batch_size = 2;
  scheduler_config.max_step_token_num = 2;
  scheduler_config.max_token_len = 2;
  scheduler_config.max_vocab_size = 8;
  scheduler_config.max_draft_vocab_size = 8;
  scheduler_config.max_decode_tokens_per_req = 1;
  scheduler_config.split_fuse_token_num = 0;
  auto context = std::make_shared<Context>();
  context->device = std::make_shared<DeviceContext>(1);
  auto async_sampler = std::make_shared<Sampler>(scheduler_config, 0, context);

  void *device_scores_slot0 = nullptr;
  void *device_scores_slot1 = nullptr;
  Malloc(&device_scores_slot0, sizeof(float));
  Malloc(&device_scores_slot1, sizeof(float));
  const float score_slot0 = 0.125f;
  const float score_slot1 = 0.875f;
  MemcpyAsync(device_scores_slot0, &score_slot0, sizeof(float), MEMCPY_HOST_TO_DEVICE, context->device->GetH2DStream());
  MemcpyAsync(device_scores_slot1, &score_slot1, sizeof(float), MEMCPY_HOST_TO_DEVICE, context->device->GetH2DStream());
  StreamSynchronize(context->device->GetH2DStream());

  std::unordered_map<std::string, PythonTensor> response_slot0;
  std::unordered_map<std::string, PythonTensor> response_slot1;
  std::vector<int> result_tokens_slot0;
  std::vector<int> result_tokens_slot1;

  SamplingRequest request_slot0;
  request_slot0.response = &response_slot0;
  request_slot0.sampling_result_tokens = &result_tokens_slot0;
  request_slot0.prompt_scores_buf = static_cast<float *>(device_scores_slot0);
  request_slot0.prompt_scores_capacity = 1;
  request_slot0.logits_custom_length = 1;
  request_slot0.logits_offset = 0;

  SamplingRequest request_slot1;
  request_slot1.response = &response_slot1;
  request_slot1.sampling_result_tokens = &result_tokens_slot1;
  request_slot1.prompt_scores_buf = static_cast<float *>(device_scores_slot1);
  request_slot1.prompt_scores_capacity = 1;
  request_slot1.logits_custom_length = 1;
  request_slot1.logits_offset = 0;

  std::vector<SamplingRequest> requests_slot0{request_slot0};
  std::vector<SamplingRequest> requests_slot1{request_slot1};
  auto status_slot0 = async_sampler->LaunchPromptScores(requests_slot0, context->device->GetPrimaryComputeStream(), 0);
  auto status_slot1 = async_sampler->LaunchPromptScores(requests_slot1, context->device->GetPrimaryComputeStream(), 1);
  ASSERT_TRUE(status_slot0.OK()) << status_slot0.ToString();
  ASSERT_TRUE(status_slot1.OK()) << status_slot1.ToString();

  bool callback_slot0 = false;
  bool callback_slot1 = false;
  status_slot0 = async_sampler->FinalizePromptScores(requests_slot0, [&]() { callback_slot0 = true; }, 0);
  status_slot1 = async_sampler->FinalizePromptScores(requests_slot1, [&]() { callback_slot1 = true; }, 1);
  EXPECT_TRUE(status_slot0.OK()) << status_slot0.ToString();
  EXPECT_TRUE(status_slot1.OK()) << status_slot1.ToString();
  EXPECT_TRUE(callback_slot0);
  EXPECT_TRUE(callback_slot1);

  float actual_slot0 = 0.0f;
  float actual_slot1 = 0.0f;
  ASSERT_EQ(response_slot0["logits"].data.size(), sizeof(float));
  ASSERT_EQ(response_slot1["logits"].data.size(), sizeof(float));
  std::memcpy(&actual_slot0, response_slot0["logits"].data.data(), sizeof(float));
  std::memcpy(&actual_slot1, response_slot1["logits"].data.data(), sizeof(float));
  EXPECT_FLOAT_EQ(actual_slot0, score_slot0);
  EXPECT_FLOAT_EQ(actual_slot1, score_slot1);

  // The output-ready callback may let the next forward overwrite the shared
  // device scores while this batch still needs its retained host contents.
  response_slot0.clear();
  response_slot1.clear();
  requests_slot1[0].prompt_scores_buf = static_cast<float *>(device_scores_slot0);
  ASSERT_TRUE(async_sampler->LaunchPromptScores(requests_slot0, context->device->GetPrimaryComputeStream(), 0).OK());
  bool reused_device_output = false;
  status_slot0 = async_sampler->FinalizePromptScores(
      requests_slot0,
      [&]() {
        EXPECT_TRUE(EventQuery(async_sampler->prompt_score_d2h_done_event_slot0_));
        EXPECT_TRUE(response_slot0.empty());
        MemcpyAsync(device_scores_slot0, &score_slot1, sizeof(float), MEMCPY_HOST_TO_DEVICE,
                    context->device->GetPrimaryComputeStream());
        const auto launch =
            async_sampler->LaunchPromptScores(requests_slot1, context->device->GetPrimaryComputeStream(), 1);
        EXPECT_TRUE(launch.OK()) << launch.ToString();
        reused_device_output = launch.OK();
      },
      0);
  ASSERT_TRUE(status_slot0.OK()) << status_slot0.ToString();
  ASSERT_TRUE(reused_device_output);
  ASSERT_TRUE(async_sampler->FinalizePromptScores(requests_slot1, {}, 1).OK());
  ASSERT_EQ(response_slot0["logits"].data.size(), sizeof(float));
  ASSERT_EQ(response_slot1["logits"].data.size(), sizeof(float));
  std::memcpy(&actual_slot0, response_slot0["logits"].data.data(), sizeof(float));
  std::memcpy(&actual_slot1, response_slot1["logits"].data.data(), sizeof(float));
  EXPECT_FLOAT_EQ(actual_slot0, score_slot0);
  EXPECT_FLOAT_EQ(actual_slot1, score_slot1);

  Free(device_scores_slot0);
  Free(device_scores_slot1);
}
#endif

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
#ifdef ENABLE_DCU
  EXPECT_THROW(sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                                         context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
  EXPECT_NE(device_logits, nullptr);
#else
  sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                            context_->device->GetPrimaryComputeStream());
#endif
  std::vector<float> repetition_penalties = sampler_->GetInvRepeatPenalty();
  // input_tokens last token should have repetition_penalty applied
  EXPECT_NEAR(0.5f, repetition_penalties[token_ids_.back()], 1e-6);

  // Second call: push tokens so that forwarding_tokens->size() > input_tokens->size() (MTP-like step).
  // This also covers the repetition penalty branch at sampler.cpp:148.
  sample_reqs[0].last_step_token_num = 2;
  forward_token_ids_.push_back(6);
  forward_token_ids_.push_back(7);
#ifdef ENABLE_DCU
  EXPECT_THROW(sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                                         context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
#else
  sampler_->PrepareDeviceLogitsAndParameter(sample_reqs, sampling_device_parameter, device_logits,
                                            context_->device->GetPrimaryComputeStream());
#endif
  // forwarding_tokens tokens beyond input_tokens_size should also have repetition_penalty applied (sampler.cpp:148)
  repetition_penalties = sampler_->GetInvRepeatPenalty();
  EXPECT_NEAR(0.5f, repetition_penalties[6], 1e-6);
  EXPECT_NEAR(0.5f, repetition_penalties[7], 1e-6);
#ifndef ENABLE_DCU
  // DCU has already failed at the preceding penalty operation. The later
  // n-gram operation is covered separately at its actual invocation.
  std::vector<float> norepeat_ngrams = sampler_->GetNorepeatNgrams();
  for (int token_id : forward_token_ids_) {
    EXPECT_EQ(-std::numeric_limits<float>::infinity(), norepeat_ngrams[token_id]);
  }
#endif
}

// BatchShared 概率 gather：两个 GATHER_TOKEN_ID 打分请求，消费端通过 shared_req_ids 从源请求
// gather 共享前缀的概率行。验证 CopyProbsOutput + CopyProbsOutputToRequests 的跨请求 gather 逻辑。
//
// 全打分批 do_sampling=false，argmax 不运行、sampling_result_tokens 全为 0（by design）。
// 真正有意义的输出是 response["logits"] 中的概率值——这是 BatchShared 去重后 gather 恢复的核心路径。
TEST_F(SamplerTest, CopyProbsOutputToRequestsBatchSharedGatherTest) {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  // --- Request A (source): 3 own rows, no shared prefix ---
  SamplingRequest req_a = GetSamlingRequest();
  req_a.req_id = 100;
  req_a.sampling_config->temperature = 1.0f;
  req_a.sampling_config->logprobs_num = 0;

  auto target_a = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
  TargetDescribe desc_a;
  desc_a.slice_pos = {{0, 2}};
  desc_a.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  desc_a.input_top_logprobs_num = 0;
  (*target_a)["logits"] = desc_a;
  req_a.request_target = target_a;
  req_a.logits_custom_length = 3;
  req_a.sampling_token_num = 3;
  req_a.own_logits_row_num = 3;
  req_a.logits_offset = 0;
  req_a.shared_req_ids = nullptr;

  std::unordered_map<std::string, PythonTensor> response_a;
  req_a.response = &response_a;

  std::vector<int> result_tokens_a;
  req_a.sampling_result_tokens = &result_tokens_a;

  // --- Request B (consumer): 1 own row, 2 shared from A ---
  SamplingRequest req_b = GetSamlingRequest();
  req_b.req_id = 200;
  req_b.sampling_config->temperature = 1.0f;
  req_b.sampling_config->logprobs_num = 0;

  auto target_b = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
  TargetDescribe desc_b;
  desc_b.slice_pos = {{0, 2}};
  desc_b.token_reduce_mode = TokenReduceMode::GATHER_TOKEN_ID;
  desc_b.input_top_logprobs_num = 0;
  (*target_b)["logits"] = desc_b;
  req_b.request_target = target_b;
  req_b.logits_custom_length = 3;
  req_b.sampling_token_num = 3;
  req_b.own_logits_row_num = 1;
  req_b.logits_offset = 3;

  std::vector<int64_t> b_shared_ids = {100, 100};
  req_b.shared_req_ids = &b_shared_ids;

  std::unordered_map<std::string, PythonTensor> response_b;
  req_b.response = &response_b;

  std::vector<int> result_tokens_b;
  req_b.sampling_result_tokens = &result_tokens_b;

  // --- Set up logits: 4 rows (3 for A + 1 for B) ---
  // input_tokens = {1,2,3,4,5}. GATHER_TOKEN_ID takes softmax(row)[input_tokens[index+1]]:
  //   index 0 → column input_tokens[1]=2
  //   index 1 → column input_tokens[2]=3
  //   index 2 → column input_tokens[3]=4
  //
  // Row 0: peak at token 3  → softmax(row0)[col 2] = exp(0)/sum (small)
  // Row 1: peak at token 5  → softmax(row1)[col 3] = exp(0)/sum (small)
  // Row 2: peak at token 2  → softmax(row2)[col 4] = exp(0)/sum (small)
  // Row 3: peak at token 4  → softmax(row3)[col 4] = exp(10)/sum (large)
  std::vector<float> logits_buf_cpu(vocab_size_ * max_batch_size_, 0.0f);
  logits_buf_cpu[0 * vocab_size_ + 3] = 10.0f;
  logits_buf_cpu[1 * vocab_size_ + 5] = 10.0f;
  logits_buf_cpu[2 * vocab_size_ + 2] = 10.0f;
  logits_buf_cpu[3 * vocab_size_ + 4] = 10.0f;
  SetLogitsBuf(logits_buf_cpu);

  std::vector<SamplingRequest> sample_reqs = {req_a, req_b};
  sampler_->Sampling(sample_reqs, context_->device->GetPrimaryComputeStream());

  // --- 验证 sampling_result_tokens 数量（全打分批 do_sampling=false → token 值均为 0）---
  ASSERT_EQ(3u, result_tokens_a.size());
  ASSERT_EQ(3u, result_tokens_b.size());

  // --- 验证概率 gather：response["logits"] 是 CopyProbsOutputToRequests 的核心输出 ---
  auto it_a = response_a.find("logits");
  ASSERT_TRUE(it_a != response_a.end());
  ASSERT_EQ(3u, it_a->second.shape[0]);
  ASSERT_EQ(3u * sizeof(float), it_a->second.data.size());

  auto it_b = response_b.find("logits");
  ASSERT_TRUE(it_b != response_b.end());
  ASSERT_EQ(3u, it_b->second.shape[0]);
  ASSERT_EQ(3u * sizeof(float), it_b->second.data.size());

  std::vector<float> probs_a(3), probs_b(3);
  memcpy(probs_a.data(), it_a->second.data.data(), 3 * sizeof(float));
  memcpy(probs_b.data(), it_b->second.data.data(), 3 * sizeof(float));

  // B 的共享位置 0,1 应从 A 的 row 0,1 gather，概率值与 A 完全一致。
  EXPECT_FLOAT_EQ(probs_a[0], probs_b[0]);
  EXPECT_FLOAT_EQ(probs_a[1], probs_b[1]);

  // B 的自有位置 2 (row 3) gather 的列是 input_tokens[3]=4，恰好命中 row 3 的 peak (token 4)，
  // 概率远大于 A 位置 2 (row 2, 非 peak 列)。差异至少 1000× 以上。
  EXPECT_GT(probs_b[2], probs_a[2] * 100.0f);

  // 基本合理性：所有概率都在 (0, 1) 区间。
  for (int k = 0; k < 3; k++) {
    EXPECT_GT(probs_a[k], 0.0f);
    EXPECT_LT(probs_a[k], 1.0f);
    EXPECT_GT(probs_b[k], 0.0f);
    EXPECT_LT(probs_b[k], 1.0f);
  }
#else
  GTEST_SKIP_("CopyProbsOutputToRequestsBatchSharedGatherTest requires CUDA or KUNLUN support.");
#endif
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
#elif defined(ENABLE_DCU)
  Tensor bitmask(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>((vocab_size_ + 31) / 32)});
  EXPECT_THROW(sampler_->ApplyTokenBitmaskSelective(reinterpret_cast<float *>(logits_buf_), bitmask.GetPtr<int32_t>(),
                                                    vocab_size_, {0}, context_->device->GetPrimaryComputeStream()),
               std::runtime_error);
  EXPECT_NO_THROW(sampler_->ApplyTokenBitmaskSelective(nullptr, nullptr, vocab_size_, {},
                                                       context_->device->GetPrimaryComputeStream()));
#else
  GTEST_SKIP_("Token bitmask test requires CUDA support.");
#endif
}
