/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "executor/model_runner.h"

#include <unistd.h>

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "executor/execution_failure_guard.h"
#include "executor/executor_runtime.h"
#include "executor/model_executor.h"
#include "executor/model_sampler.h"
#include "kernels/prompt_score.h"
#include "models/base/base_model_config.h"
#include "runtime/fast_path_controller.h"
#include "runtime/model_instance.h"
#include "runtime/sampling_output.h"
#include "runtime/structured_generation/structured_generator_factory.h"
#include "test.h"
#include "utils/singleton.h"

#ifdef ENABLE_DCU
#  include "kernels/hygon/kernel_wrapper.h"
#endif

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif

namespace ksana_llm {
namespace {

// The handler is process-global; cases using this guard must be serial within this process.
class ScopedThrowingFatalHandler {
 public:
  ScopedThrowingFatalHandler() : previous_(loguru::get_fatal_handler()) {
    loguru::set_fatal_handler([](const loguru::Message& message) { throw std::runtime_error(message.message); });
  }
  ~ScopedThrowingFatalHandler() { loguru::set_fatal_handler(previous_); }

 private:
  loguru::fatal_handler_t previous_;
};

constexpr std::pair<const char*, const char*> kFailureOperations[] = {
    {"model input", "Model input preparation"},
    {"model GPU input", "Model GPU input preparation"},
    {"model forward", "Model forward"}};

TEST(ModelRunnerFailurePolicyTest, HealthyOperationsRunExactlyOnce) {
  for (const auto& operation : kFailureOperations) {
    for (bool allow_request_failure : {false, true}) {
      int calls = 0;
      const Status status = model_runner_detail::ExecuteWithFailurePolicy(
          operation.first, operation.second, allow_request_failure, [&]() {
            ++calls;
            return Status();
          });
      EXPECT_TRUE(status.OK());
      EXPECT_EQ(calls, 1);
    }
  }
}

TEST(ModelRunnerFailurePolicyTest, RecoverableFailuresPreserveCodesAndConvertSynchronousExceptions) {
  for (const auto& operation : kFailureOperations) {
    const Status returned = model_runner_detail::ExecuteWithFailurePolicy(
        operation.first, operation.second, true, []() { return Status(RET_INVALID_ARGUMENT, "injected status"); });
    EXPECT_EQ(returned.GetCode(), RET_INVALID_ARGUMENT);
    EXPECT_EQ(returned.GetMessage(), "injected status");
    const Status thrown = model_runner_detail::ExecuteWithFailurePolicy(
        operation.first, operation.second, true, []() -> Status { throw std::runtime_error("injected exception"); });
    EXPECT_EQ(thrown.GetCode(), RET_RUNTIME_FAILED);
    EXPECT_EQ(thrown.GetMessage(), std::string(operation.first) + ": injected exception");
  }
}

TEST(ModelRunnerFailurePolicyTest, UnsupportedRecoveryStopsBeforeCallerContinuation) {
  ScopedThrowingFatalHandler fatal_handler;
  for (const auto& operation : kFailureOperations) {
    for (bool throw_failure : {false, true}) {
      SCOPED_TRACE(::testing::Message() << operation.first << " throw=" << throw_failure);
      bool continued = false;
      bool stopped = false;
      int calls = 0;
      try {
        model_runner_detail::ExecuteWithFailurePolicy(operation.first, operation.second, false, [&]() -> Status {
          ++calls;
          if (throw_failure) throw std::runtime_error("injected exception");
          return Status(RET_INVALID_ARGUMENT, "injected status");
        });
        continued = true;
      } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        stopped = message.find(std::string(operation.second) + " failed without coordinated request recovery") !=
                      std::string::npos &&
                  message.find(throw_failure ? "injected exception" : "injected status") != std::string::npos;
      }
      EXPECT_TRUE(stopped);
      EXPECT_FALSE(continued);
      EXPECT_EQ(calls, 1);
    }
  }
}

class UnfinishedStructuredGenerator : public StructuredGeneratorInterface {
 public:
  bool AcceptToken(int) override { return true; }
  bool FillNextTokenBitmask(void*) override { return true; }
  void Rollback(int) override {}
  void Reset() override {}
  bool FindJumpForwardTokens(std::vector<int>&) override { return false; }
  bool IsTerminated() const override { return false; }
  bool IsCompleted() const override { return false; }
  bool IsValid() const override { return true; }
  StructuredConstraintType GetConstraintType() const override { return StructuredConstraintType::REGEX; }
};

class UnfinishedGeneratorCreator : public GeneratorCreator {
 public:
  std::shared_ptr<StructuredGeneratorInterface> CreateGenerator(const StructuredGeneratorConfig&) override {
    return std::make_shared<UnfinishedStructuredGenerator>();
  }
  StructuredConstraintType GetConstraintType() const override { return StructuredConstraintType::REGEX; }
};

class ForwardContextTestModel : public BaseModel {
 public:
  Status Forward(std::shared_ptr<BaseWeight>&, std::vector<ForwardRequest>& requests, HiddenUnitDeviceBuffer*, RunMode,
                 size_t, const int64_t*, bool) override {
    saw_profile = profile != nullptr && current != nullptr;
    forwarded_batch_sizes.push_back(requests.size());
    saw_tensor_save = tensor_save.enabled;
    if (throw_forward) throw std::runtime_error("injected model exception");
    return fail_forward ? Status(RET_INFER_FAILED, "injected model failure") : Status();
  }
  float* GetLogitsPtr() override { return nullptr; }
  void SetForwardProfileMetrics(ProfileMetrics* value, ForwardPerfMetrics* child) override {
    profile = value;
    current = child;
  }
  void SetModelPerfTensorSaveContext(const ModelPerfTensorSaveContext& value) override { tensor_save = value; }

  bool throw_forward = false;
  bool fail_forward = false;
  bool saw_profile = false;
  bool saw_tensor_save = false;
  ProfileMetrics* profile = nullptr;
  ForwardPerfMetrics* current = nullptr;
  ModelPerfTensorSaveContext tensor_save;
  std::vector<size_t> forwarded_batch_sizes;
};

TEST(ModelExecutorContextTest, RuntimeLayoutKeepsMixedRequestsInOneForward) {
  FastPathController::GetInstance().ResetForTesting();
  auto env = Singleton<Environment>::GetInstance();
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 1, env);
  auto config = std::make_shared<BaseModelConfig>();
  config->hidden_units = 8;
  RuntimeConfig runtime;
  runtime.requires_unified_forward = true;
  auto instance = std::make_shared<ModelInstance>(runtime, context, config);
  auto model = std::make_shared<ForwardContextTestModel>();
  instance->model_instance_ = model;
  ModelExecutor executor;
  executor.SetModelInstance(instance);
  auto input = std::make_shared<NewModelInput>();
  input->schedule_output = std::make_shared<ScheduleOutput>();
  input->reqs.resize(2);
  input->reqs[0].infer_stage = InferStage::kContext;
  input->reqs[1].infer_stage = InferStage::kDecode;
  auto output = std::make_shared<NewModelOutput>();
  ASSERT_TRUE(executor.Forward(input, nullptr, output).OK());
  EXPECT_EQ(model->forwarded_batch_sizes, (std::vector<size_t>{2}));
  EXPECT_FALSE(input->reqs[0].allow_bf16_greedy_logits);
  EXPECT_FALSE(input->reqs[1].allow_bf16_greedy_logits);
}

TEST(ModelExecutorContextTest, ClearsTemporaryContextOnExceptionStatusAndHealthySuccess) {
  FastPathController::GetInstance().ResetForTesting();
  auto env = Singleton<Environment>::GetInstance();
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 1, env);
  auto config = std::make_shared<BaseModelConfig>();
  config->hidden_units = 8;
  auto instance = std::make_shared<ModelInstance>(RuntimeConfig{}, context, config);
  auto model = std::make_shared<ForwardContextTestModel>();
  instance->model_instance_ = model;
  ModelExecutor executor;
  executor.SetModelInstance(instance);
  auto input = std::make_shared<NewModelInput>();
  input->schedule_output = std::make_shared<ScheduleOutput>();
  ForwardRequest request{};
  request.req_id = 1;
  input->reqs.push_back(request);
  auto output = std::make_shared<NewModelOutput>();

  input->schedule_output->enable_profile_metrics = true;
  input->schedule_output->model_perf_config.tensor_save.enabled = true;
  model->throw_forward = true;
  EXPECT_THROW(executor.Forward(input, nullptr, output), std::runtime_error);
  EXPECT_TRUE(model->saw_profile);
  EXPECT_TRUE(model->saw_tensor_save);
  EXPECT_EQ(model->profile, nullptr);
  EXPECT_EQ(model->current, nullptr);
  EXPECT_FALSE(model->tensor_save.enabled);

  // No device synchronization is needed: the remaining calls disable profiling.
  // A later ordinary batch must never observe pointers into the failed output.
  input->schedule_output->enable_profile_metrics = false;
  model->throw_forward = false;
  model->fail_forward = true;
  EXPECT_EQ(executor.Forward(input, nullptr, output).GetCode(), RET_INFER_FAILED);
  EXPECT_FALSE(model->saw_profile);
  EXPECT_TRUE(model->saw_tensor_save);
  EXPECT_FALSE(model->tensor_save.enabled);

  model->fail_forward = false;
  EXPECT_TRUE(executor.Forward(input, nullptr, output).OK());
  EXPECT_TRUE(model->saw_tensor_save);
  EXPECT_FALSE(model->tensor_save.enabled);
  input->schedule_output->model_perf_config.tensor_save.enabled = false;
  EXPECT_TRUE(executor.Forward(input, nullptr, output).OK());
  EXPECT_FALSE(model->saw_profile);
  EXPECT_FALSE(model->saw_tensor_save);
}

class ModelRunnerBuildAheadTest : public testing::Test {
 protected:
  void SetUp() override {
    SetDevice(0);
    FastPathController::GetInstance().ResetForTesting();

    env_ = Singleton<Environment>::GetInstance();
    base_config_ = std::make_shared<BaseModelConfig>();
    base_config_->type = "qwen2";
    base_config_->vocab_size = 32;
    base_config_->hidden_units = 8;
    base_config_->weight_data_type = DataType::TYPE_FP16;
    base_config_->is_embedding_model = true;
    env_->SetBaseModelConfig(base_config_);

    batch_config_.max_batch_size = 4;
    batch_config_.max_vocab_size = base_config_->vocab_size;
    batch_config_.max_decode_tokens_per_req = 1;
    batch_config_.enable_async = true;
    batch_config_.enable_xgrammar = false;
    batch_config_.max_pp_batch_num = 2;
    env_->SetBatchSchedulerConfig(batch_config_);

    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.parallel_basic_config.attn_data_parallel_size = 1;
    runtime_config_.parallel_basic_config.expert_parallel_size = 1;
    runtime_config_.max_pp_batch_num = 2;
    runtime_config_.max_batch_size = batch_config_.max_batch_size;
    runtime_config_.max_seq_len = 32;
    runtime_config_.max_step_token_num = 16;

    context_ = std::make_shared<Context>();
    ConfigurePipeline(/*world_size=*/1, /*node_rank=*/0);
    context_->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_CUDA
    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context_->device->ext->InitNcclParam(nccl_uid);
#endif
  }

  void TearDown() override { FastPathController::GetInstance().ResetForTesting(); }

  void ConfigurePipeline(size_t world_size, size_t node_rank) {
    PipelineConfig pipeline_config;
    pipeline_config.world_size = world_size;
    pipeline_config.node_rank = node_rank;
    pipeline_config.lower_layer_idx = 0;
    pipeline_config.upper_layer_idx = 0;
    env_->SetPipelineConfig(pipeline_config);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env_);
    context_->global->InitDistributedConfig();
  }

  void EnableFastPath() {
    batch_config_.enable_executor_build_ahead = true;
    env_->SetBatchSchedulerConfig(batch_config_);
    FastPathController::GetInstance().InitializeAtStartup(batch_config_, runtime_config_, base_config_->type);
    ASSERT_TRUE(FastPathController::GetInstance().IsEnabledAtStartup());
  }

  std::shared_ptr<ExecutorRuntime> AttachSampler(ModelRunner& runner, std::shared_ptr<ModelSampler>* model_sampler) {
    auto sampler = std::make_shared<ModelSampler>(env_, context_);
    auto runtime = std::make_shared<ExecutorRuntime>(env_, context_);
    runtime->model_sampler_ = sampler;
    runner.SetExecutorRuntime(runtime);
    if (model_sampler != nullptr) {
      *model_sampler = std::move(sampler);
    }
    return runtime;
  }

  static void JoinPoolThreads(const std::shared_ptr<HiddenUnitBufferPool>& pool) {
    pool->send_device_buffer_queue_.Put(HiddenUnitBufferPool::HiddenUnitSendTask{});
    pool->free_device_buffer_queue_.Put(nullptr);
    pool->send_buffer_thread_->join();
    pool->recv_buffer_thread_->join();
    while (!pool->send_device_buffer_queue_.Empty()) {
      pool->send_device_buffer_queue_.NonBlockingGet();
    }
    while (!pool->free_device_buffer_queue_.Empty()) {
      pool->free_device_buffer_queue_.NonBlockingGet();
    }
  }

  std::shared_ptr<Environment> env_;
  std::shared_ptr<BaseModelConfig> base_config_;
  std::shared_ptr<Context> context_;
  BatchSchedulerConfig batch_config_;
  RuntimeConfig runtime_config_{};
};

TEST_F(ModelRunnerBuildAheadTest, ClassifiesOnlySamplingDecodeOrLastPrefillRequests) {
  ForwardRequest request;
  request.sampling_token_num = 0;
  request.infer_stage = InferStage::kDecode;
  EXPECT_FALSE(ModelRunner::ProducesBuildAheadToken(request));

  request.sampling_token_num = 1;
  request.infer_stage = InferStage::kContext;
  request.is_last_prefill_step = false;
  EXPECT_FALSE(ModelRunner::ProducesBuildAheadToken(request));

  request.is_last_prefill_step = true;
  EXPECT_TRUE(ModelRunner::ProducesBuildAheadToken(request));
  request.is_last_prefill_step = false;
  request.infer_stage = InferStage::kDecode;
  EXPECT_TRUE(ModelRunner::ProducesBuildAheadToken(request));

  EXPECT_FALSE(ModelRunner::HasBuildAheadTokenOutput({}));
  EXPECT_TRUE(ModelRunner::HasBuildAheadTokenOutput({ForwardRequest{}, request}));
}

TEST_F(ModelRunnerBuildAheadTest, RequestFailurePropagationExcludesPpAndSpeculativeExecution) {
  ModelRunner runner(context_);
  EXPECT_TRUE(runner.ShouldPropagateRequestFailure());
  FastPathController::GetInstance().enabled_at_startup_.store(true);
  EXPECT_FALSE(runner.ShouldPropagateRequestFailure());
  FastPathController::GetInstance().ResetForTesting();
  auto decoder = std::make_shared<CompositeSpeculativeDecoder>();
  runner.SetCompositeSpeculativeDecoder(decoder);
  EXPECT_TRUE(runner.ShouldPropagateRequestFailure());
  decoder->decoders_.emplace_back(nullptr);
  EXPECT_FALSE(runner.ShouldPropagateRequestFailure());
  decoder->decoders_.clear();

  ConfigurePipeline(/*world_size=*/2, /*node_rank=*/1);
  EXPECT_FALSE(runner.ShouldPropagateRequestFailure());
  ConfigurePipeline(/*world_size=*/1, /*node_rank=*/0);
  context_->global = std::make_shared<GlobalContext>(2, 1, 1, env_);
  context_->global->InitDistributedConfig();
  // Multi-rank execution remains supported, but per-request recovery needs a
  // coordinated cross-rank failure protocol on every backend.
  EXPECT_FALSE(runner.ShouldPropagateRequestFailure());
}

TEST_F(ModelRunnerBuildAheadTest, PromptScorePipelineRejectsPpBeforeAllocatingRuntimeBuffers) {
  batch_config_.enable_prompt_score_pipeline = true;
  batch_config_.max_token_len = 16;
  batch_config_.max_step_token_num = 16;
  env_->SetBatchSchedulerConfig(batch_config_);
  const RuntimeConfig saved_runtime = env_->schedule_config_parser_.runtime_config_;
  env_->schedule_config_parser_.runtime_config_ = runtime_config_;
  for (size_t rank = 0; rank < 2; ++rank) {
    ConfigurePipeline(/*world_size=*/2, rank);
    ExecutorRuntime runtime(env_, context_);
    EXPECT_EQ(runtime.hidden_unit_buffer_pool_, nullptr);
    const Status status = runtime.Initialize();
    EXPECT_EQ(status.GetCode(), GetPromptScoreKernels() != nullptr ? RET_INVALID_ARGUMENT : RET_NOT_IMPLEMENTED);
    EXPECT_EQ(runtime.hidden_unit_buffer_pool_, nullptr);
    EXPECT_EQ(runtime.model_builder_, nullptr);
    EXPECT_EQ(runtime.model_executor_, nullptr);
  }
  env_->schedule_config_parser_.runtime_config_ = saved_runtime;
}

TEST_F(ModelRunnerBuildAheadTest, NonRecoveryForwardPreservesHealthyExecution) {
  context_->global = std::make_shared<GlobalContext>(2, 1, 1, env_);
  context_->global->InitDistributedConfig();
  ModelRunner runner(context_);
  ASSERT_FALSE(runner.ShouldPropagateRequestFailure());
  auto runtime = AttachSampler(runner, nullptr);
  auto pool = std::make_shared<HiddenUnitBufferPool>(nullptr, env_, context_);
  JoinPoolThreads(pool);
  runner.SetHiddenUnitBufferPool(pool);
  auto instance = std::make_shared<ModelInstance>(runtime_config_, context_, base_config_);
  auto model = std::make_shared<ForwardContextTestModel>();
  model->fail_forward = false;
  instance->model_instance_ = model;
  runner.SetModelInstance(instance);
  runtime->model_executor_ = std::make_shared<ModelExecutor>();
  runtime->model_executor_->SetModelInstance(instance);
  auto input = std::make_shared<NewModelInput>();
  input->schedule_output = std::make_shared<ScheduleOutput>();
  ForwardRequest req{};
  req.forwarding_tokens = std::make_shared<std::vector<int>>(1, 1);
  input->reqs = {req};
  HiddenUnitDeviceBuffer hidden;
  pool->ready_device_buffer_queue_.Put(&hidden);
  runner.model_input_queue_->Put(input);
  runner.model_input_queue_->Put(nullptr);
  // Successful multi-rank execution keeps its existing publication path.
  EXPECT_NO_THROW(EXPECT_TRUE(runner.HandleExecute().OK()));
  ASSERT_NE(runner.model_output_queue_->Get(/*timeout_ms=*/2000), nullptr);
}

TEST_F(ModelRunnerBuildAheadTest, UnsupportedRecoveryStopsFailedForwardBeforePublishingOutput) {
  // TP=4 selects the recovery policy; the fake model does not launch four-device collectives.
  context_->global = std::make_shared<GlobalContext>(4, 1, 1, env_);
  context_->global->InitDistributedConfig();
  for (bool throw_failure : {false, true}) {
    SCOPED_TRACE(throw_failure);
    ModelRunner runner(context_);
    auto runtime = AttachSampler(runner, nullptr);
    auto pool = std::make_shared<HiddenUnitBufferPool>(nullptr, env_, context_);
    JoinPoolThreads(pool);
    runner.SetHiddenUnitBufferPool(pool);
    auto instance = std::make_shared<ModelInstance>(runtime_config_, context_, base_config_);
    auto model = std::make_shared<ForwardContextTestModel>();
    model->fail_forward = !throw_failure;
    model->throw_forward = throw_failure;
    instance->model_instance_ = model;
    runner.SetModelInstance(instance);
    runtime->model_executor_ = std::make_shared<ModelExecutor>();
    runtime->model_executor_->SetModelInstance(instance);
    auto input = std::make_shared<NewModelInput>();
    input->schedule_output = std::make_shared<ScheduleOutput>();
    ForwardRequest request{};
    request.req_id = 101;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(1, 1);
    input->reqs.push_back(request);
    HiddenUnitDeviceBuffer hidden;
    pool->ready_device_buffer_queue_.Put(&hidden);
    runner.model_input_queue_->Put(input);
    runner.model_input_queue_->Put(nullptr);

    // Observe the real fatal boundary without forking an initialized CUDA/Python test runtime.
    // The handler is process-global: do not overlap this case with other handler users in this process.
    // Separate test processes have independent handlers; the guard restores this process's state on exit.
    ScopedThrowingFatalHandler fatal_handler;
    bool rejected = false;
    try {
      runner.HandleExecute();
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      const char* expected_failure = throw_failure ? "injected model exception" : "injected model failure";
      rejected = message.find("Model forward failed without coordinated request recovery") != std::string::npos &&
                 message.find(expected_failure) != std::string::npos;
    }
    EXPECT_TRUE(rejected);
    EXPECT_TRUE(runner.model_output_queue_->Empty());
  }
}

TEST_F(ModelRunnerBuildAheadTest, FailedPromptScoreReleasesHiddenBufferAndReportsOnlyErrors) {
  const char* old_name = std::getenv("KSANA_IPC_NAME");
  const bool had_old_name = old_name != nullptr;
  const std::string saved_name = old_name ? old_name : "";
  const std::string ipc_name = "ksana_runner_failure_" + std::to_string(getpid());
  setenv("KSANA_IPC_NAME", ipc_name.c_str(), 1);
  auto engine_ipc = std::make_shared<IpcFuncWrapper>(1, true, -1, false, 1);
  auto executor_ipc = std::make_shared<IpcFuncWrapper>(1, false, 0, false, 1);
  if (had_old_name) {
    setenv("KSANA_IPC_NAME", saved_name.c_str(), 1);
  } else {
    unsetenv("KSANA_IPC_NAME");
  }
  auto results = std::make_shared<BlockingQueue<std::shared_ptr<SamplingOutput>>>();
  ASSERT_TRUE(engine_ipc->SetSamplingOutputRecvQueue(results).OK());

  ModelRunner runner(context_);
  auto runtime = AttachSampler(runner, nullptr);
  runner.SetIpcFuncWrapper(executor_ipc);
  auto pool = std::make_shared<HiddenUnitBufferPool>(nullptr, env_, context_);
  JoinPoolThreads(pool);
  runner.SetHiddenUnitBufferPool(pool);
  HiddenUnitDeviceBuffer hidden;

  // Exercise the real worker boundary, not a direct call to its private
  // exception conversion helper. No model kernels are needed for this failure.
  auto instance = std::make_shared<ModelInstance>(runtime_config_, context_, base_config_);
  auto model = std::make_shared<ForwardContextTestModel>();
  model->throw_forward = true;
  instance->model_instance_ = model;
  runner.SetModelInstance(instance);
  runtime->model_executor_ = std::make_shared<ModelExecutor>();
  runtime->model_executor_->SetModelInstance(instance);
  auto input = std::make_shared<NewModelInput>();
  input->schedule_output = std::make_shared<ScheduleOutput>();
  input->schedule_output->schedule_id = 19;
  auto scheduled_request = std::make_shared<ExecutorInferRequest>();
  scheduled_request->req_id = 101;
  scheduled_request->generated_tokens = {77};
  input->schedule_output->executor_running_reqs = {scheduled_request};
  auto factory = std::make_shared<StructuredGeneratorFactory>();
  factory->RegisterCreator(StructuredConstraintType::REGEX, std::make_unique<UnfinishedGeneratorCreator>());
  auto controller = runtime->GetGenerationController();
  controller->SetStructuredGeneratorFactory(factory);
  scheduled_request->structured_generator_config = StructuredGeneratorConfig(StructuredConstraintType::REGEX, "a");
  input->schedule_output->need_create_generator_req_ids.insert(scheduled_request->req_id);
  controller->CreateGenerators(input->schedule_output);
  ASSERT_NE(scheduled_request->structured_generator, nullptr);
  std::weak_ptr<StructuredGeneratorInterface> created_generator = scheduled_request->structured_generator;
  ForwardRequest forward{};
  forward.req_id = 101;
  forward.forwarding_tokens = std::make_shared<std::vector<int>>(1, 1);
  input->reqs.push_back(forward);
  pool->ready_device_buffer_queue_.Put(&hidden);
  runner.model_input_queue_->Put(input);
  runner.model_input_queue_->Put(nullptr);
  ASSERT_TRUE(runner.HandleExecute().OK());
  auto failed_forward = runner.model_output_queue_->Get(/*timeout_ms=*/2000);
  ASSERT_NE(failed_forward, nullptr);
  EXPECT_EQ(failed_forward->execution_status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_EQ(failed_forward->execution_status.GetMessage(), "model forward: injected model exception");

  std::vector<std::shared_ptr<SamplingOutput>> reports;
  std::vector<std::shared_ptr<NewModelOutput>> outputs;
  Status postprocess_status;
  std::thread consumer([&]() { postprocess_status = runner.HandlePostprocess(); });
  for (size_t round = 0; round < 3; ++round) {
    auto output = round == 0 ? failed_forward : std::make_shared<NewModelOutput>();
    if (round != 0) output->schedule_output = std::make_shared<ScheduleOutput>();
    output->schedule_output->schedule_id = 19 + round;
    auto req = round == 0 ? scheduled_request : std::make_shared<ExecutorInferRequest>();
    req->req_id = 101 + round;
    req->generated_tokens = {77};
    output->schedule_output->executor_running_reqs = {req};
    if (round != 0) output->execution_status = Status(RET_INFER_FAILED, "injected forward failure");
    output->prompt_score_pipeline_batch = round != 0;
    output->hidden_unit = &hidden;
    outputs.push_back(output);
    runner.model_output_queue_->Put(output);
    reports.push_back(results->Get(/*timeout_ms=*/2000));
    if (!reports.back()) {
      break;
    }
    EXPECT_EQ(pool->ready_device_buffer_queue_.NonBlockingGet(), &hidden);
    EXPECT_TRUE(pool->ready_device_buffer_queue_.Empty());
  }
  auto healthy = std::make_shared<NewModelOutput>();
  healthy->schedule_output = std::make_shared<ScheduleOutput>();
  healthy->schedule_output->schedule_id = 22;
  runner.model_output_queue_->Put(healthy);
  auto healthy_report = results->Get(/*timeout_ms=*/2000);
  runner.model_output_queue_->Put(std::shared_ptr<NewModelOutput>{});
  consumer.join();

  ASSERT_EQ(reports.size(), 3u);
  for (size_t i = 0; i < reports.size(); ++i) {
    ASSERT_NE(reports[i], nullptr);
    EXPECT_EQ(reports[i]->request_errors.at(101 + i).GetCode(), RET_INFER_FAILED);
    if (i == 0) {
      EXPECT_EQ(reports[i]->request_errors.at(101).GetMessage(), "model forward: injected model exception");
    }
    EXPECT_TRUE(reports[i]->sampling_result.empty());
    EXPECT_TRUE(reports[i]->build_ahead_tokens.empty());
    EXPECT_EQ(outputs[i]->prompt_score_output_ready, i != 0);
    EXPECT_EQ(outputs[i]->hidden_unit, i == 0 ? &hidden : nullptr);
  }
  ASSERT_NE(healthy_report, nullptr);
  EXPECT_TRUE(healthy_report->request_errors.empty());
  EXPECT_EQ(healthy_report->schedule_id, 22u);
  EXPECT_TRUE(postprocess_status.OK());
  EXPECT_EQ(scheduled_request->structured_generator, nullptr);
  EXPECT_TRUE(created_generator.expired());
  EXPECT_TRUE(controller->structured_generators_.empty());
}

TEST_F(ModelRunnerBuildAheadTest, FastPathLifecycleStartsAndStopsAllWorkerResources) {
  EnableFastPath();
  ModelRunner runner(context_);
  auto runtime = AttachSampler(runner, nullptr);
  auto model_instance = std::make_shared<ModelInstance>(runtime_config_, context_, base_config_);
  runner.SetModelInstance(model_instance);

  // HandlePreprocess only installs its local receive queues in this test. An
  // engine-side wrapper is sufficient and avoids starting a peer process.
  auto ipc_wrapper = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true,
                                                      /*executor_id=*/-1, /*initialize_device=*/false,
                                                      /*long_task_thread_num=*/1);
  runner.SetIpcFuncWrapper(ipc_wrapper);

  ASSERT_TRUE(runner.Start().OK());
  EXPECT_EQ(runner.inflight_resource_mgr_, runtime->GetInflightResourceManager().get());
  EXPECT_TRUE(runner.gate_hidden_recv_);
#ifdef ENABLE_CUDA
  EXPECT_TRUE(runner.model_input_consumed_events_initialized_);
#endif

  EXPECT_TRUE(runner.Stop().OK());
#ifdef ENABLE_CUDA
  EXPECT_FALSE(runner.model_input_consumed_events_initialized_);
#endif
}

TEST_F(ModelRunnerBuildAheadTest, BuildsSamplingRequestsFromLiveAndFrozenForwardState) {
  auto model_sampler = std::make_shared<ModelSampler>(env_, context_);
  auto request = std::make_shared<ExecutorInferRequest>();
  request->req_id = 101;
  request->forwarding_tokens = {1, 2, 3};
  request->sampling_token_num = 1;
  request->last_step_token_num = 1;
  request->logits_offset = 4;

  std::vector<std::shared_ptr<ExecutorInferRequest>> requests = {request};
  // An empty frozen snapshot makes BuildSamplingRequest read the live request;
  // a populated snapshot below verifies that launch-time state takes priority.
  std::vector<ForwardRequest> frozen_forward_requests;
  std::vector<SamplingRequest> sampling_requests;
  model_sampler->BuildSamplingRequest(requests, frozen_forward_requests, sampling_requests,
                                      /*enable_main_layers_sampler=*/true);

  ASSERT_EQ(sampling_requests.size(), 1u);
  EXPECT_EQ(sampling_requests[0].req_id, request->req_id);
  EXPECT_EQ(sampling_requests[0].forwarding_tokens, &request->forwarding_tokens);
  EXPECT_EQ(sampling_requests[0].logits_offset, 4u);
  EXPECT_FALSE(sampling_requests[0].enable_mtp_sampler);

  ForwardRequest frozen_forward_request;
  frozen_forward_request.req_id = request->req_id;
  frozen_forward_request.forwarding_tokens =
      std::make_shared<std::vector<int>>(std::initializer_list<int>{8, 9});
  frozen_forward_request.response = &request->response;
  frozen_forward_request.request_target =
      std::make_shared<const decltype(request->request_target)>(request->request_target);
  frozen_forward_request.logits_offset = 12;
  frozen_forward_request.sampling_token_num = 2;
  frozen_forward_request.last_step_token_num = 3;
  frozen_forward_requests.push_back(frozen_forward_request);
  sampling_requests.clear();

  model_sampler->BuildSamplingRequest(requests, frozen_forward_requests, sampling_requests,
                                      /*enable_main_layers_sampler=*/false);

  ASSERT_EQ(sampling_requests.size(), 1u);
  EXPECT_EQ(sampling_requests[0].forwarding_tokens, frozen_forward_request.forwarding_tokens.get());
  EXPECT_EQ(sampling_requests[0].logits_offset, 12u);
  EXPECT_EQ(sampling_requests[0].sampling_token_num, 2u);
  EXPECT_EQ(sampling_requests[0].last_step_token_num, 3u);
  EXPECT_TRUE(sampling_requests[0].enable_mtp_sampler);
}

TEST_F(ModelRunnerBuildAheadTest, HiddenRecvGateRespectsPreviousStageAndLastStageReadiness) {
  ModelRunner runner(context_);
  auto model_input = std::make_shared<NewModelInput>();

  runner.OpenHiddenRecvGate(model_input, /*previous_step_published_feedback=*/false);

  ConfigurePipeline(/*world_size=*/3, /*node_rank=*/1);
  model_input->hidden_recv_waiter = std::make_shared<Waiter>(1);
  runner.OpenHiddenRecvGate(model_input, /*previous_step_published_feedback=*/false);
  EXPECT_EQ(model_input->hidden_recv_waiter->Cnt(), 0);

  ConfigurePipeline(/*world_size=*/2, /*node_rank=*/1);
  model_input->hidden_recv_waiter = std::make_shared<Waiter>(1);
  runner.OpenHiddenRecvGate(model_input, /*previous_step_published_feedback=*/true);
  EXPECT_EQ(model_input->hidden_recv_waiter->Cnt(), 0);
}

TEST_F(ModelRunnerBuildAheadTest, HiddenRecvGateDoesNotOpenAfterPreviousSendStops) {
  ConfigurePipeline(/*world_size=*/3, /*node_rank=*/1);
  ModelRunner runner(context_);
  runner.hidden_send_done_waiter_->Stop();
  auto model_input = std::make_shared<NewModelInput>();
  model_input->hidden_recv_waiter = std::make_shared<Waiter>(1);

  runner.OpenHiddenRecvGate(model_input, /*previous_step_published_feedback=*/false);

  EXPECT_EQ(model_input->hidden_recv_waiter->Cnt(), 1);
}

TEST_F(ModelRunnerBuildAheadTest, TracksLiveWaitersAndStopsLateWaitersImmediately) {
  ModelRunner runner(context_);
  runner.hidden_recv_waiters_.emplace_back(std::weak_ptr<Waiter>{});
  auto waiter = std::make_shared<Waiter>(1);
  runner.TrackHiddenRecvWaiter(waiter);
  ASSERT_EQ(runner.hidden_recv_waiters_.size(), 1u);

  runner.StopHiddenRecvWaiters();
  EXPECT_FALSE(waiter->Wait());
  EXPECT_TRUE(runner.hidden_recv_waiters_.empty());

  runner.terminated_.store(true, std::memory_order_relaxed);
  auto late_waiter = std::make_shared<Waiter>(1);
  runner.TrackHiddenRecvWaiter(late_waiter);
  EXPECT_FALSE(late_waiter->Wait());
  EXPECT_TRUE(runner.hidden_recv_waiters_.empty());
}

TEST_F(ModelRunnerBuildAheadTest, ReleasesTheExactModelInputSlot) {
  ModelRunner runner(context_);
  runner.ReleaseModelInputSlot(1);
  EXPECT_EQ(runner.free_model_input_slots_.Get(), 1u);
}

TEST_F(ModelRunnerBuildAheadTest, PreparesGatedHiddenTransferMetadataForIntermediateStage) {
  ConfigurePipeline(/*world_size=*/3, /*node_rank=*/1);
  auto pool = std::make_shared<HiddenUnitBufferPool>(nullptr, env_, context_);
  JoinPoolThreads(pool);

  ModelRunner runner(context_);
  runner.hidden_unit_buffer_pool_ = pool;
  runner.model_instance_ = std::make_shared<ModelInstance>(runtime_config_, context_, base_config_);

  auto request = std::make_shared<ExecutorInferRequest>();
  request->req_id = 17;
  request->forwarding_tokens = {1, 2, 3, 4, 5};
  request->kv_cached_token_num = 2;
  request->prefix_cache_len = 1;
  auto schedule_output = std::make_shared<ScheduleOutput>();
  schedule_output->executor_running_reqs = {request};

  auto recv_waiter = runner.PrepareHiddenUnitTransfer(schedule_output, /*gate_hidden_recv=*/true);

  ASSERT_NE(recv_waiter, nullptr);
  EXPECT_EQ(recv_waiter->Cnt(), 1);
  auto receive_metadata = pool->recv_device_buffer_meta_queue_.Get();
  auto send_metadata = pool->send_device_buffer_meta_queue_.Get();
  EXPECT_EQ(receive_metadata.shape, (std::vector<size_t>{3, 8}));
  EXPECT_EQ(send_metadata.shape, receive_metadata.shape);
  EXPECT_EQ(receive_metadata.data_type, DataType::TYPE_FP16);
  EXPECT_EQ(receive_metadata.recv_waiter, recv_waiter);
  runner.StopHiddenRecvWaiters();
}

TEST_F(ModelRunnerBuildAheadTest, StandaloneHiddenTransferNeedsNoMetadata) {
  ModelRunner runner(context_);
  EXPECT_EQ(runner.PrepareHiddenUnitTransfer(std::make_shared<ScheduleOutput>(), true), nullptr);
}

TEST_F(ModelRunnerBuildAheadTest, PrepareBuildAheadTokenCoversEarlyExitContracts) {
  ModelRunner runner(context_);
  auto model_input = std::make_shared<NewModelInput>();
  model_input->schedule_output = std::make_shared<ScheduleOutput>();
  model_input->schedule_output->build_ahead_dependencies = {{11, 7}};

  EXPECT_TRUE(runner.PrepareBuildAheadToken(model_input).OK());
  EXPECT_EQ(model_input->prev_ring_dev, nullptr);

  EnableFastPath();
  model_input->schedule_output->build_ahead_dependencies.clear();
  EXPECT_TRUE(runner.PrepareBuildAheadToken(model_input).OK());

  ConfigurePipeline(/*world_size=*/3, /*node_rank=*/1);
  model_input->schedule_output->build_ahead_dependencies = {{11, 7}};
  EXPECT_TRUE(runner.PrepareBuildAheadToken(model_input).OK());
  EXPECT_EQ(model_input->prev_ring_dev, nullptr);
}

TEST_F(ModelRunnerBuildAheadTest, PrepareBuildAheadTokenUsesLocalPreviousSlotAndRemoteHandoffs) {
  EnableFastPath();
  ModelRunner runner(context_);
  std::shared_ptr<ModelSampler> model_sampler;
  auto runtime = AttachSampler(runner, &model_sampler);
  auto sampler = model_sampler->GetSampler();

  auto standalone_model_input = std::make_shared<NewModelInput>();
  standalone_model_input->slot_index = 1;
  standalone_model_input->schedule_output = std::make_shared<ScheduleOutput>();
  standalone_model_input->schedule_output->build_ahead_dependencies = {{101, 7}};
  ASSERT_TRUE(runner.PrepareBuildAheadToken(standalone_model_input).OK());
  EXPECT_EQ(standalone_model_input->prev_ring_dev, sampler->GetRingSlot(0));

  ConfigurePipeline(/*world_size=*/2, /*node_rank=*/0);
  auto first_stage_model_input = std::make_shared<NewModelInput>();
  first_stage_model_input->slot_index = 1;
  first_stage_model_input->schedule_output = std::make_shared<ScheduleOutput>();
  first_stage_model_input->schedule_output->build_ahead_dependencies = {{101, 7}, {202, 8}};

  auto schedule_7_token_handoff = std::make_shared<ScheduleOutput>();
  schedule_7_token_handoff->schedule_id = 7;
  schedule_7_token_handoff->build_ahead_tokens = {{101, 11}, {999, 99}};
  auto schedule_8_token_handoff = std::make_shared<ScheduleOutput>();
  schedule_8_token_handoff->schedule_id = 8;
  schedule_8_token_handoff->build_ahead_tokens = {{202, 22}};
  runner.token_handoff_queue_->Put(schedule_7_token_handoff);
  runner.token_handoff_queue_->Put(schedule_8_token_handoff);

  ASSERT_TRUE(runner.PrepareBuildAheadToken(first_stage_model_input).OK());
  EXPECT_EQ(first_stage_model_input->prev_ring_dev, sampler->GetRingSlot(1));
  // Host copy of [entry_count, request_id, token, ...].
  std::vector<int64_t> token_ring_host(5);
  Memcpy(token_ring_host.data(), first_stage_model_input->prev_ring_dev,
         token_ring_host.size() * sizeof(int64_t), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(token_ring_host, (std::vector<int64_t>{2, 101, 11, 202, 22}));
  ASSERT_EQ(runner.pending_build_ahead_tokens_.size(), 1u);
  EXPECT_EQ(runner.pending_build_ahead_tokens_.at(7).at(999), 99);

  ModelRunner stopped_runner(context_);
  stopped_runner.SetExecutorRuntime(runtime);
  stopped_runner.token_handoff_queue_->Stop();
  auto stopped_input = std::make_shared<NewModelInput>();
  stopped_input->schedule_output = std::make_shared<ScheduleOutput>();
  stopped_input->schedule_output->build_ahead_dependencies = {{303, 9}};
  EXPECT_TRUE(stopped_runner.PrepareBuildAheadToken(stopped_input).OK());
  EXPECT_EQ(stopped_input->prev_ring_dev, nullptr);

  runner.BroadcastBuildAheadRingSlot(0);
}

TEST_F(ModelRunnerBuildAheadTest, WritesSampledTokenOrRejectsMissingRingOperation) {
  EnableFastPath();
  ModelRunner runner(context_);
  std::shared_ptr<ModelSampler> model_sampler;
  AttachSampler(runner, &model_sampler);
  auto sampler = model_sampler->GetSampler();

  // Each pair is [request_id, sampled-token offset].
  const std::vector<int64_t> request_offset_pairs_host = {123, 0};
  const uint32_t sampled_token = 77;
  int64_t* request_offset_pairs_device = nullptr;
  Malloc(reinterpret_cast<void**>(&request_offset_pairs_device),
         request_offset_pairs_host.size() * sizeof(int64_t));
  Memcpy(request_offset_pairs_device, request_offset_pairs_host.data(),
         request_offset_pairs_host.size() * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(sampler->GetDeviceOutputTokensPtr(0), &sampled_token, sizeof(sampled_token), MEMCPY_HOST_TO_DEVICE);

  auto model_output = std::make_shared<NewModelOutput>();
  auto request = std::make_shared<ExecutorInferRequest>();
  request->req_id = request_offset_pairs_host[0];
  model_output->schedule_output = std::make_shared<ScheduleOutput>();
  model_output->schedule_output->executor_running_reqs = {request};
  model_output->slot_index = 0;
  model_output->cur_pairs_dev = request_offset_pairs_device;
  model_output->B_cur = 1;
#ifdef ENABLE_DCU
  EXPECT_THROW(runner.WriteBuildAheadRingAfterSampling(model_output), std::runtime_error);
  // TP1 has no broadcast operation. A logical TP2 context must fail at the
  // missing operation without initializing or entering a TP2 collective.
  EXPECT_NO_THROW(runner.BroadcastBuildAheadRingSlot(0));
  context_->global = std::make_shared<GlobalContext>(2, 1, 1, env_);
  context_->global->InitDistributedConfig();
  EXPECT_THROW(runner.BroadcastBuildAheadRingSlot(0), std::runtime_error);
#else
  runner.WriteBuildAheadRingAfterSampling(model_output);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // Host copy of [entry_count, request_id, token].
  std::vector<int64_t> token_ring_host(3);
  Memcpy(token_ring_host.data(), sampler->GetRingSlot(0), token_ring_host.size() * sizeof(int64_t),
         MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(token_ring_host, (std::vector<int64_t>{1, 123, 77}));
#endif
  Free(request_offset_pairs_device);
}

#ifdef ENABLE_DCU
TEST_F(ModelRunnerBuildAheadTest, MissingInputBackfillFailsWithoutReplacingThePlaceholder) {
  Tensor input_ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
  Tensor pairs(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {2});
  Tensor ring(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {3});
  int placeholder = -1;
  const int64_t host_pairs[] = {101, 0};
  const int64_t host_ring[] = {1, 101, 7};
  Memcpy(input_ids.GetPtr<int32_t>(), &placeholder, sizeof(placeholder), MEMCPY_HOST_TO_DEVICE);
  Memcpy(pairs.GetPtr<int64_t>(), host_pairs, sizeof(host_pairs), MEMCPY_HOST_TO_DEVICE);
  Memcpy(ring.GetPtr<int64_t>(), host_ring, sizeof(host_ring), MEMCPY_HOST_TO_DEVICE);
  EXPECT_EQ(ReplaceLastToken(input_ids.GetPtr<int32_t>(), pairs.GetPtr<int64_t>(), ring.GetPtr<int64_t>(), 1,
                             context_->device->GetPrimaryComputeStream().Get())
                .GetCode(),
            RET_NOT_IMPLEMENTED);
  Memcpy(&placeholder, input_ids.GetPtr<int32_t>(), sizeof(placeholder), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(placeholder, -1);
  EXPECT_TRUE(ReplaceLastToken(nullptr, nullptr, nullptr, 0, nullptr).OK());
  EXPECT_TRUE(WriteTokenRing(nullptr, nullptr, nullptr, 0, nullptr).OK());
  EXPECT_TRUE(BroadcastTokenRing(nullptr, 0, nullptr).OK());
}
#endif

TEST_F(ModelRunnerBuildAheadTest, FastPostprocessReportsCompactTokenBeforeFullResult) {
  EnableFastPath();
  ConfigurePipeline(/*world_size=*/2, /*node_rank=*/1);
  ModelRunner runner(context_);
  AttachSampler(runner, nullptr);
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  runner.SetSamplingOutputPool(sampling_output_pool);

  auto request = std::make_shared<ExecutorInferRequest>();
  request->req_id = 101;
  request->sampling_result_tokens = {77};
  request->generated_tokens = {77};
  request->spec_state.accepted_tokens = {75, 76};
  request->spec_state.draft_tokens.mtp = {78};

  auto schedule_output = std::make_shared<ScheduleOutput>();
  schedule_output->schedule_id = 9;
  schedule_output->enable_profile_metrics = true;
  schedule_output->executor_running_reqs = {request};
  auto model_output = std::make_shared<NewModelOutput>();
  model_output->schedule_output = schedule_output;
  model_output->sampling_output = std::make_shared<SamplingOutput>();
  ForwardRequest frozen_forward_request;
  frozen_forward_request.req_id = request->req_id;
  frozen_forward_request.infer_stage = InferStage::kDecode;
  frozen_forward_request.sampling_token_num = 1;
  model_output->frozen_forward_reqs = {frozen_forward_request};

  Status postprocess_status;
  std::thread postprocess([&]() { postprocess_status = runner.HandlePostprocess(); });
  runner.model_output_queue_->Put(model_output);

  Packet* compact_packet = sampling_output_pool->GetSendSerializedPacket();
  Packet* full_packet = sampling_output_pool->GetSendSerializedPacket();
  runner.terminated_.store(true, std::memory_order_relaxed);
  runner.model_output_queue_->Stop();
  postprocess.join();

  SamplingOutput compact_output;
  SamplingOutput full_output;
  ASSERT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(compact_packet->body, &compact_output).OK());
  ASSERT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(full_packet->body, &full_output).OK());
  EXPECT_EQ(compact_output.schedule_id, 9u);
  EXPECT_EQ(compact_output.build_ahead_tokens, (std::vector<std::pair<int64_t, int>>{{101, 77}}));
  ASSERT_EQ(full_output.sampling_result.size(), 1u);
  EXPECT_EQ(full_output.sampling_result.at(101).generated_tokens, (std::vector<int>{77}));
  EXPECT_TRUE(full_output.has_profile_metrics);
  EXPECT_TRUE(postprocess_status.OK());
  free(compact_packet);
  free(full_packet);
  sampling_output_pool->Stop();
}

TEST_F(ModelRunnerBuildAheadTest, SlowPostprocessUsesSamplingPathAndReportsFullResult) {
  ConfigurePipeline(/*world_size=*/2, /*node_rank=*/1);
  ModelRunner runner(context_);
  ASSERT_FALSE(runner.ShouldPropagateRequestFailure());
  AttachSampler(runner, nullptr);
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  runner.SetSamplingOutputPool(sampling_output_pool);

  auto schedule_output = std::make_shared<ScheduleOutput>();
  schedule_output->schedule_id = 10;
  auto model_output = std::make_shared<NewModelOutput>();
  model_output->schedule_output = schedule_output;

  Status postprocess_status;
  std::thread postprocess([&]() { postprocess_status = runner.HandlePostprocess(); });
  runner.model_output_queue_->Put(model_output);
  Packet* packet = sampling_output_pool->GetSendSerializedPacket();
  runner.terminated_.store(true, std::memory_order_relaxed);
  runner.model_output_queue_->Stop();
  postprocess.join();

  SamplingOutput decoded_sampling_output;
  ASSERT_TRUE(SamplingOutputParser::DeserializeSamplingOutput(packet->body, &decoded_sampling_output).OK());
  EXPECT_EQ(decoded_sampling_output.schedule_id, 10u);
  EXPECT_TRUE(decoded_sampling_output.build_ahead_tokens.empty());
  EXPECT_TRUE(decoded_sampling_output.request_errors.empty());
  EXPECT_TRUE(postprocess_status.OK());
  free(packet);
  sampling_output_pool->Stop();
}

TEST_F(ModelRunnerBuildAheadTest, HiddenBufferQueuesPreserveWaitersAndCancelStoppedRecv) {
  ConfigurePipeline(/*world_size=*/2, /*node_rank=*/0);
  auto pool = std::make_shared<HiddenUnitBufferPool>(nullptr, env_, context_);
  JoinPoolThreads(pool);

  HiddenUnitDeviceBuffer first_stage_buffer;
  auto first_stage_send_waiter = std::make_shared<Waiter>(1);
  pool->FreeBuffer(&first_stage_buffer, first_stage_send_waiter);
  auto first_stage_send_task = pool->send_device_buffer_queue_.Get();
  EXPECT_EQ(first_stage_send_task.dev_buffer, &first_stage_buffer);
  EXPECT_EQ(first_stage_send_task.send_done_waiter, first_stage_send_waiter);
  first_stage_send_task.cb(first_stage_send_task.dev_buffer);
  EXPECT_EQ(pool->GetBuffer(), &first_stage_buffer);

  ConfigurePipeline(/*world_size=*/3, /*node_rank=*/1);
  HiddenUnitDeviceBuffer intermediate_stage_buffer;
  auto intermediate_stage_send_waiter = std::make_shared<Waiter>(1);
  pool->FreeBuffer(&intermediate_stage_buffer, intermediate_stage_send_waiter);
  auto intermediate_stage_send_task = pool->send_device_buffer_queue_.Get();
  EXPECT_EQ(intermediate_stage_send_task.dev_buffer, &intermediate_stage_buffer);
  EXPECT_EQ(intermediate_stage_send_task.send_done_waiter, intermediate_stage_send_waiter);
  intermediate_stage_send_task.cb(intermediate_stage_send_task.dev_buffer);
  EXPECT_EQ(pool->free_device_buffer_queue_.Get(), &intermediate_stage_buffer);

  HiddenUnitDeviceBuffer recv_buffer;
  auto stopped_receive_waiter = std::make_shared<Waiter>(1);
  stopped_receive_waiter->Stop();
  pool->free_device_buffer_queue_.Put(&recv_buffer);
  pool->AddHiddenUnitRecvMeta({1, 8}, DataType::TYPE_FP16, stopped_receive_waiter);
  pool->terminated_ = false;
  pool->ProcessBufferRecvLoop();
  EXPECT_EQ(pool->GetBuffer(), nullptr);
  EXPECT_EQ(pool->free_device_buffer_queue_.Get(), &recv_buffer);
}

}  // namespace
}  // namespace ksana_llm
