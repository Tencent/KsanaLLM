/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_sampler.h"

#include <stdexcept>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "runtime/executor_infer_request.h"
#include "runtime/structured_generation/xgrammar/xgrammar_structured_generator_creator.h"
#include "tests/test.h"

namespace ksana_llm {

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
// Test adapter: exercise a real XGrammar error at a selected mask call.
class MaskFailureGenerator : public StructuredGeneratorInterface {
 public:
  explicit MaskFailureGenerator(const CompiledGrammar& grammar)
      : matcher_(grammar), bitmask_size_(xgrammar::GetBitmaskSize(grammar.GetTokenizerInfo().GetVocabSize())) {}

  bool AcceptToken(int token) override {
    ++accept_calls;
    return matcher_.AcceptToken(token);
  }
  bool FillNextTokenBitmask(void* data) override {
    DLTensor mask{};
    mask.data = data;
    mask.device = {kDLCPU, 0};
    mask.ndim = 1;
    mask.dtype = xgrammar::GetBitmaskDLType();
    mask.shape = &bitmask_size_;
    if (++mask_calls == fail_on_mask_call) {
      mask.dtype.bits = 16;  // XGrammar requires int32 and throws before changing parser state.
    }
    return matcher_.FillNextTokenBitmask(&mask);
  }
  void Rollback(int count) override { matcher_.Rollback(count); }
  void Reset() override { matcher_.Reset(); }
  bool FindJumpForwardTokens(std::vector<int>& tokens) override {
    tokens.clear();
    return false;
  }
  bool IsTerminated() const override { return matcher_.IsTerminated(); }
  bool IsCompleted() const override { return matcher_.IsCompleted(); }
  bool IsValid() const override { return !matcher_.IsTerminated(); }
  StructuredConstraintType GetConstraintType() const override { return StructuredConstraintType::REGEX; }

  int accept_calls = 0;
  int mask_calls = 0;
  int fail_on_mask_call = 0;

 private:
  xgrammar::GrammarMatcher matcher_;
  int64_t bitmask_size_;
};

class ModelSamplerBitmaskTest : public testing::Test {
 protected:
  void SetUp() override {
    VocabInfo vocab;
    vocab.vocab = {"{", "}", "A", "B", "<eos>"};
    vocab.vocab_size = vocab.vocab.size();
    vocab.stop_token_ids = {4};
    vocab.initialized = true;
    vocab.vocab_type = 0;
    vocab.add_prefix_space = false;
    backend_ = std::shared_ptr<GrammarBackend>(GrammarBackend::Create(vocab));
    ASSERT_NE(backend_, nullptr);
  }

  std::unique_ptr<ModelSampler> DeviceSampler() {
    SetDevice(0);
    auto env = std::make_shared<Environment>();
    auto model_config = std::make_shared<BaseModelConfig>();
    model_config->vocab_size = 5;
    env->SetBaseModelConfig(model_config);
    BatchSchedulerConfig config;
    config.max_batch_size = 2;
    config.max_decode_tokens_per_req = 4;
    config.mtp_step_num = 3;
    config.max_vocab_size = config.max_draft_vocab_size = 5;
    config.enable_xgrammar = true;
    env->SetBatchSchedulerConfig(config);
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    return std::make_unique<ModelSampler>(env, context_);
  }

  bool HasDevice() {
    int count = 0;
    GetDeviceCount(&count);
    return count > 0;
  }

  std::shared_ptr<Context> context_;
  std::shared_ptr<GrammarBackend> backend_;
};

TEST_F(ModelSamplerBitmaskTest, LaunchSamplingMasksOnlyMainRunMode) {
  if (!HasDevice()) GTEST_SKIP() << "Sampling entry tests require an accelerator";
  auto sampler = DeviceSampler();
  for (auto mode : {RunMode::kMain, RunMode::kNextN, RunMode::kDSpark}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto fault = std::make_shared<MaskFailureGenerator>(*backend_->CompileRegex(R"(\{\})"));
    fault->fail_on_mask_call = 1;
    auto req = std::make_shared<ExecutorInferRequest>();
    req->req_id = 1;
    req->structured_generator = fault;
    req->sampling_token_num = req->own_logits_row_num = 1;
    // Stop inside the real sampler's argument validation before it uses model logits.
    req->sampling_config.topk = -1;
    auto output = std::make_shared<NewModelOutput>();
    output->run_mode = mode;
    output->schedule_output = std::make_shared<ScheduleOutput>();
    output->schedule_output->executor_running_reqs = {req};
    if (mode == RunMode::kMain) {
      EXPECT_THROW(sampler->LaunchSampling(output), std::runtime_error);
      EXPECT_EQ(fault->mask_calls, 1);
    } else {
      const auto result = sampler->LaunchSampling(output);
      EXPECT_FALSE(result.OK());
      EXPECT_NE(result.ToString().find("topk"), std::string::npos);
      EXPECT_EQ(fault->mask_calls, 0);
    }
    EXPECT_EQ(fault->accept_calls, 0);
  }
}
#endif

}  // namespace ksana_llm
