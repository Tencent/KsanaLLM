/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "runtime/executor_infer_request.h"
#include "runtime/structured_generation/xgrammar/xgrammar_structured_generator_creator.h"
#include "tests/test.h"

namespace ksana_llm {

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
// Test adapter: skip a selected mask or exercise a real XGrammar error.
class MaskFailureGenerator : public StructuredGeneratorInterface {
 public:
  explicit MaskFailureGenerator(const CompiledGrammar& grammar)
      : matcher_(grammar), bitmask_size_(xgrammar::GetBitmaskSize(grammar.GetTokenizerInfo().GetVocabSize())) {}

  bool AcceptToken(int token) override {
    ++accept_calls;
    return matcher_.AcceptToken(token);
  }
  bool FillNextTokenBitmask(void* data) override {
    if (++mask_calls == skip_on_mask_call) return false;
    DLTensor mask{};
    mask.data = data;
    mask.device = {kDLCPU, 0};
    mask.ndim = 1;
    mask.dtype = xgrammar::GetBitmaskDLType();
    mask.shape = &bitmask_size_;
    if (mask_calls == fail_on_mask_call) {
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
  int skip_on_mask_call = 0;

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

TEST_F(ModelSamplerBitmaskTest, VerifyChainMasksUploadAndReuseHostBuffer) {
  if (!HasDevice()) GTEST_SKIP() << "Mask upload tests require an accelerator";
  auto sampler = DeviceSampler();
  Tensor logits(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8, 5});
  Tensor logits_host(MemoryLocation::LOCATION_HOST, TYPE_FP32, {8, 5});
  auto& stream = context_->device->GetPrimaryComputeStream();
  const auto* host_mask = sampler->host_bitmask_.GetPtr<int32_t>();
  auto request = std::make_shared<ExecutorInferRequest>();
  std::vector<std::shared_ptr<ExecutorInferRequest>> requests{request};
  const std::vector<int> tokens{2, 0, 1};  // Committed prefix, then the draft "{}".
  std::vector<SamplingRequest> sampling_reqs(1);
  sampling_reqs[0].logits_buf = logits.GetPtr<float>();
  sampling_reqs[0].logits_offset = 1;
  sampling_reqs[0].own_logits_row_num = 3;
  sampling_reqs[0].forwarding_tokens = &tokens;

  for (int pass = 0; pass < 3; ++pass) {
    SCOPED_TRACE(pass);
    auto generator = std::make_shared<MaskFailureGenerator>(*backend_->CompileRegex(pass < 2 ? R"(\{\})" : "A"));
    if (pass == 1) generator->skip_on_mask_call = 1;
    request->structured_generator = generator;
    sampling_reqs[0].own_logits_row_num = pass < 2 ? 3 : 1;
    std::fill_n(logits_host.GetPtr<float>(), 40, 0.f);
    MemcpyAsync(logits.GetPtr<void>(), logits_host.GetPtr<void>(), logits.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                stream);
    ASSERT_TRUE(sampler->GenerateAndApplyBitmask(requests, sampling_reqs).OK());
    MemcpyAsync(logits_host.GetPtr<void>(), logits.GetPtr<void>(), logits.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                stream);
    // Wait for the pinned-host readback before inspecting logits.
    StreamSynchronize(stream);
    EXPECT_EQ(sampler->host_bitmask_.GetPtr<int32_t>(), host_mask);
    for (size_t row = 0; row < 8; ++row) {
      for (size_t token = 0; token < 5; ++token) {
        const bool masked = row >= 1 && row < 1 + sampling_reqs[0].own_logits_row_num && !(pass == 1 && row == 1);
        const size_t allowed_token = pass < 2 ? (row == 1 ? 0 : row == 2 ? 1 : 4) : 2;
        const float value = logits_host.GetPtr<float>()[row * 5 + token];
        if (masked && token != allowed_token) {
          EXPECT_TRUE(std::isinf(value) && value < 0) << "row=" << row << " token=" << token;
        } else {
          EXPECT_EQ(value, 0.f) << "row=" << row << " token=" << token;
        }
      }
    }
    int32_t root_mask = 0;
    ASSERT_TRUE(generator->FillNextTokenBitmask(&root_mask));
    EXPECT_EQ(static_cast<uint32_t>(root_mask) & 31u, pass < 2 ? 1u : 4u);
  }
}

TEST_F(ModelSamplerBitmaskTest, CapacityAndMaskFailuresRestoreGeneratorState) {
  if (!HasDevice()) GTEST_SKIP() << "Pinned mask tests require an accelerator";
  auto sampler = DeviceSampler();
  auto generator = std::make_shared<MaskFailureGenerator>(*backend_->CompileRegex(R"(\{\})"));
  const std::vector<int> tokens{2, 0, 1};
  SamplingRequest req;
  req.own_logits_row_num = 3;
  req.forwarding_tokens = &tokens;
  std::vector<size_t> offsets(sampler->max_mask_rows_ - 1, 0);
  const auto initial_offsets = offsets;
  const auto result =
      ModelSampler::AppendTokenBitmasks(*generator, req, sampler->bitmask_stride_, sampler->max_mask_rows_, offsets,
                                        sampler->host_bitmask_.GetPtr<int32_t>());
  EXPECT_FALSE(result.OK());
  EXPECT_NE(result.ToString().find("capacity"), std::string::npos);
  EXPECT_EQ(offsets, initial_offsets);
  int32_t root_mask = 0;
  ASSERT_TRUE(generator->FillNextTokenBitmask(&root_mask));
  EXPECT_EQ(static_cast<uint32_t>(root_mask) & 31u, 1u);

  offsets.clear();
  generator->fail_on_mask_call = generator->mask_calls + 2;
  EXPECT_THROW(ModelSampler::AppendTokenBitmasks(*generator, req, sampler->bitmask_stride_, sampler->max_mask_rows_,
                                                 offsets, sampler->host_bitmask_.GetPtr<int32_t>()),
               std::runtime_error);
  EXPECT_TRUE(offsets.empty());
  ASSERT_TRUE(generator->FillNextTokenBitmask(&root_mask));
  EXPECT_EQ(static_cast<uint32_t>(root_mask) & 31u, 1u);
}
#endif

}  // namespace ksana_llm
