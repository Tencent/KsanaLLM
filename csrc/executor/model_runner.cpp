/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_runner.h"

#include <mutex>
#include <string>
#include <utility>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "executor/execution_failure_guard.h"
#include "executor/global_cache_put_worker.h"
#include "executor/layer_progress_tracker.h"
#include "executor/model_sampler.h"
#include "models/base/model_delegate.h"
#include "pd_v2/prefill/pd_v2_layer_event_tracker.h"
#include "profiler/profile_event.h"
#include "runtime/fast_path_controller.h"
#include "runtime/profile_metrics.h"
#include "runtime/prompt_score.h"
#include "runtime/structured_generation/structured_generator_interface.h"
#include "utils/singleton.h"
#include "utils/waiter.h"

namespace ksana_llm {
using model_runner_detail::ExecuteWithFailurePolicy;
using model_runner_detail::ExecuteWithStatus;
namespace {

bool RequiresSuccessfulMtpForward(const Context& context, ModelInstance& model) {
  if (context.global->GetMtpStepNum() == 0) return false;
  auto* delegate = dynamic_cast<ModelDelegate*>(model.GetBaseModel().get());
  return delegate != nullptr && delegate->RequiresSuccessfulMtpForward();
}

}  // namespace

ModelRunner::ModelRunner(std::shared_ptr<Context> context) {
  context_ = context;

  schedule_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  token_handoff_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  model_input_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<NewModelInput>>>();
  model_output_queue_ = std::make_shared<BlockingQueue<std::shared_ptr<NewModelOutput>>>();
}

void ModelRunner::SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper) {
  ipc_func_wrapper_ = ipc_func_wrapper;
}

void ModelRunner::SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime) {
  executor_runtime_ = executor_runtime;
}

void ModelRunner::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) {
  model_instance_ = model_instance;
  executor_runtime_->SetModelInstance(model_instance_);
}

void ModelRunner::SetModelWeight(std::shared_ptr<BaseWeight> model_weight) {
  model_weight_ = model_weight;
  executor_runtime_->SetModelWeight(model_weight_);
}

void ModelRunner::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
  executor_runtime_->SetBlockAllocatorManager(block_allocator_manager_);
}

void ModelRunner::SetDraftBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManager> draft_block_allocator_manager) {
  executor_runtime_->SetDraftBlockAllocatorManager(draft_block_allocator_manager);
}

void ModelRunner::SetSwaBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> swa_block_allocator_manager) {
  executor_runtime_->SetSwaBlockAllocatorManager(swa_block_allocator_manager);
}

void ModelRunner::SetHiddenUnitBufferPool(std::shared_ptr<HiddenUnitBufferPool> hidden_unit_buffer_pool) {
  hidden_unit_buffer_pool_ = hidden_unit_buffer_pool;
  executor_runtime_->SetHiddenUnitBufferPool(hidden_unit_buffer_pool);
}

void ModelRunner::SetSamplingOutputPool(std::shared_ptr<SamplingOutputPool> sampling_output_pool) {
  sampling_output_pool_ = sampling_output_pool;
}

void ModelRunner::SetCompositeSpeculativeDecoder(std::shared_ptr<CompositeSpeculativeDecoder> decoder) {
  composite_decoder_ = std::move(decoder);
}

void ModelRunner::SetGlobalCachePutWorker(std::shared_ptr<GlobalCachePutWorker> global_cache_put_worker) {
  global_cache_put_worker_ = global_cache_put_worker;
}

void ModelRunner::SetEpochReqCapture(
    std::function<void(uint64_t, const std::vector<std::shared_ptr<ExecutorInferRequest>>&)> cb) {
  epoch_req_capture_ = std::move(cb);
}

Status ModelRunner::Start() {
  // Store the inflight resource manager pointer in ModelInstance so that Load()
  // can register resources once the base model is available. Both fields must
  // be ready at this point: executor_runtime_ is constructed in Initialize()
  // (which always runs before Start()), and model_instance_ is set via
  // SetModelInstance() before Start() is called.
  KLLM_CHECK_WITH_INFO(executor_runtime_ != nullptr, "executor_runtime_ must be set before Start()");
  KLLM_CHECK_WITH_INFO(model_instance_ != nullptr, "model_instance_ must be set before Start()");
  model_instance_->SetInflightResourceManager(executor_runtime_->GetInflightResourceManager().get());

  // Cache raw pointer to avoid a shared_ptr copy (atomic refcount) on the hot preprocess path.
  // Safe: executor_runtime_ outlives all worker threads started below.
  inflight_resource_mgr_ = executor_runtime_->GetInflightResourceManager().get();
  const bool fast_path_enabled = FastPathController::GetInstance().IsEnabledAtStartup();
  BatchSchedulerConfig batch_scheduler_config;
  STATUS_CHECK_RETURN(Singleton<Environment>::GetInstance()->GetBatchSchedulerConfig(batch_scheduler_config));
  RuntimeConfig runtime_config;
  STATUS_CHECK_RETURN(Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config));
  prompt_score_pipeline_available_ = batch_scheduler_config.enable_prompt_score_pipeline &&
                                     batch_scheduler_config.enable_async && context_->global->IsSamplingNode() &&
                                     CanUseCompactTokenId(batch_scheduler_config, runtime_config) && !fast_path_enabled;
  KLLM_LOG_INFO << "Prompt-score async pipeline enabled=" << prompt_score_pipeline_available_;

  const bool is_intermediate_stage =
      context_->global->IsDistributedWorker() && !context_->global->IsDistributedLastWorker();
  const bool event_driven_intermediate_stage =
      batch_scheduler_config.scheduler_type == SchedulerType::EVENT_DRIVEN && is_intermediate_stage;
  gate_hidden_recv_ = fast_path_enabled || event_driven_intermediate_stage;
  if (fast_path_enabled) {
    free_model_input_slots_.Put(1u);
    free_model_input_slots_.Put(0u);
  }

#ifdef ENABLE_CUDA
  if (fast_path_enabled) {
    SetDevice(context_->device->GetDeviceId());
    for (auto& event : model_input_consumed_events_) {
      EventCreateWithFlags(&event, EVENT_DISABLE_TIMING);
      EventRecord(event, context_->device->GetPrimaryComputeStream());
    }
    model_input_consumed_events_initialized_ = true;
  }
#endif

  preprocess_thread_ = std::thread(&ModelRunner::HandlePreprocess, this);
  execute_thread_ = std::thread(&ModelRunner::HandleExecute, this);

  if (context_->global->IsSamplingNode()) {
    postprocess_thread_ = std::thread(&ModelRunner::HandlePostprocess, this);
  }

  return Status();
}

Status ModelRunner::Stop() {
  terminated_.store(true, std::memory_order_relaxed);

  schedule_output_queue_->Stop();
  token_handoff_queue_->Stop();
  model_input_queue_->Stop();
  model_output_queue_->Stop();
  free_model_input_slots_.Stop();

  preprocess_drain_waiter_->Stop();
  hidden_send_done_waiter_->Stop();
  StopHiddenRecvWaiters();

  // Wake the execute thread if it is currently parked inside ExecutorRuntime::Forward()'s wait for
  // the previous MtpForward Notify(); without this the join below could hang on a Notify that
  // HandlePostprocess will never deliver after the queues have been stopped.
  if (executor_runtime_) {
    executor_runtime_->Shutdown();
  }

  if (preprocess_thread_.joinable()) {
    preprocess_thread_.join();
  }
  if (execute_thread_.joinable()) {
    execute_thread_.join();
  }
  if (postprocess_thread_.joinable()) {
    postprocess_thread_.join();
  }

#ifdef ENABLE_CUDA
  if (model_input_consumed_events_initialized_) {
    SetDevice(context_->device->GetDeviceId());
    for (auto& event : model_input_consumed_events_) {
      EventDestroy(event);
    }
    model_input_consumed_events_initialized_ = false;
  }
#endif

  return Status();
}

void ModelRunner::GetHiddenShape(size_t total_forward_token_count, std::vector<size_t>& hidden_unit_shape) {
  const auto* base_cfg = model_instance_->GetBaseModelConfig().get();
  size_t per_token_width = base_cfg->hidden_units * (base_cfg->mhc ? base_cfg->mhc->hc_mult : 1);
  const uint32_t attn_res_block_size = base_cfg->attn_res ? base_cfg->attn_res->attn_res_block_size : 0;
  if (attn_res_block_size > 0) {
    PipelineConfig pipeline_config;
    Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config);
    per_token_width *= static_cast<size_t>(DivRoundUp(pipeline_config.upper_layer_idx + 1, attn_res_block_size));
  }
  hidden_unit_shape = {total_forward_token_count, per_token_width};
}

DataType ModelRunner::GetHiddenDataType() { return model_instance_->GetBaseModelConfig()->weight_data_type; }

bool ModelRunner::IsPromptScoreBatch(const std::shared_ptr<ScheduleOutput>& schedule_output) const {
  if (!prompt_score_pipeline_available_ || !schedule_output || schedule_output->executor_running_reqs.empty()) {
    return false;
  }
  return std::all_of(schedule_output->executor_running_reqs.begin(), schedule_output->executor_running_reqs.end(),
                     [this](const auto& req) {
                       return req->req_id >= 0 && req->internal_warmup == InternalWarmupType::NONE &&
                              req->is_last_prefill_step && req->sampling_token_num > 0 &&
                              CanUseCompactPromptScore(req->request_target, &req->sampling_config,
                                                       prompt_score_pipeline_available_, &req->input_refit_embedding);
                     });
}

void ModelRunner::NotifyPromptScoreOutputReady(const std::shared_ptr<NewModelOutput>& model_output) {
  if (!model_output || !model_output->prompt_score_pipeline_batch || model_output->prompt_score_output_ready) {
    return;
  }
  if (model_output->hidden_unit != nullptr) {
    hidden_unit_buffer_pool_->FreeBuffer(model_output->hidden_unit);
    model_output->hidden_unit = nullptr;
  }
  model_output->prompt_score_output_ready = true;
}

Status ModelRunner::HandlePreprocess() {
  SetDevice(context_->device->GetDeviceId());

  ipc_func_wrapper_->SetScheduleOutputRecvQueue(schedule_output_queue_, token_handoff_queue_);

  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<ScheduleOutput> schedule_output;
    {
      PROFILE_EVENT_SCOPE(preprocess_queue_get, "Exec.HandlePreprocess.QueueGet");
      schedule_output = schedule_output_queue_->Get();
    }
    if (!schedule_output) {
      KLLM_LOG_INFO << "HandlePreprocess stopped.";
      break;
    }
    const bool fast_path_enabled = FastPathController::GetInstance().IsEnabledAtStartup();
    size_t model_input_slot_id = 0;
    if (fast_path_enabled) {
      model_input_slot_id = free_model_input_slots_.Get();
      if (terminated_.load(std::memory_order_relaxed)) {
        break;
      }
    } else {
      {
        PROFILE_EVENT_SCOPE(preprocess_drain_wait, "Exec.HandlePreprocess.DrainWait");
        preprocess_drain_waiter_->Wait();
      }
      preprocess_drain_waiter_->Reset(1);
    }

    PROFILE_EVENT_SCOPE(preprocess_iter, "Exec.HandlePreprocess.iter");

    {
      PROFILE_EVENT_SCOPE(preprocess_update_cached, "Exec.HandlePreprocess.UpdateCachedRequests");
      executor_runtime_->UpdateCachedRequests(schedule_output);
    }
    {
      PROFILE_EVENT_SCOPE(preprocess_rebuild, "Exec.HandlePreprocess.RebuildScheduleOutput");
      executor_runtime_->RebuildScheduleOutput(schedule_output);
    }

    const bool release_preprocess_after_enqueue = !fast_path_enabled && IsPromptScoreBatch(schedule_output);

    std::shared_ptr<Waiter> hidden_recv_waiter;
    {
      PROFILE_EVENT_SCOPE(preprocess_hidden_meta, "Exec.HandlePreprocess.HiddenMeta");
      hidden_recv_waiter = PrepareHiddenUnitTransfer(schedule_output, gate_hidden_recv_);
    }

    {
      // Compressor slot alloc/free is now handled by InflightResourceManager::ProcessScheduleOutput,
      // which must be called before BuildModelInput so that new running_reqs have their slots
      // allocated and finished/recomputed reqs have their slots freed before PrepareCompressor runs.
      PROFILE_EVENT_SCOPE(preprocess_inflight_resource, "Exec.HandlePreprocess.InflightResource");
      inflight_resource_mgr_->ProcessScheduleOutput(*schedule_output);
    }

    std::shared_ptr<NewModelInput> model_input = std::make_shared<NewModelInput>();
    {
      PROFILE_EVENT_SCOPE(preprocess_build_model_input, "Exec.HandlePreprocess.BuildModelInput");
      model_input->schedule_output = schedule_output;
      auto prepare_model_input = [&]() -> Status {
        auto generation_controller = executor_runtime_->GetGenerationController();
        if (generation_controller) {
          PROFILE_EVENT_SCOPE(preprocess_generator, "Exec.HandlePreprocess.RestoreGenerators");
          generation_controller->CreateGenerators(schedule_output);
          generation_controller->RestoreGenerators(schedule_output);
        }
        return executor_runtime_->BuildModelInput(schedule_output, model_input);
      };
      model_input->preparation_status = ExecuteWithFailurePolicy(
          "model input", "Model input preparation", ShouldPropagateRequestFailure(), prepare_model_input);
    }

    model_input->slot_index = model_input_slot_id;
    model_input->hidden_recv_waiter = std::move(hidden_recv_waiter);

    // FastPath 在 Preprocess 线程完成 GPU input；双 slot 让下一拍 MM 与本拍 Forward 重叠。
    model_input->gpu_input_ready = false;
    if (fast_path_enabled && model_input->preparation_status.OK()) {
      auto prepare_gpu_input = [&]() -> Status {
#ifdef ENABLE_CUDA
        if (model_input_consumed_events_initialized_) {
          StreamWaitEvent(context_->device->GetH2DStreamForSlot(model_input_slot_id),
                          model_input_consumed_events_[model_input_slot_id]);
          // Attention/KV metadata still uses the shared H2D stream. Gate both
          // writers before either can overwrite this slot.
          StreamWaitEvent(context_->device->GetH2DStream(), model_input_consumed_events_[model_input_slot_id]);
        }
#endif
        return executor_runtime_->PrepareModelInputGpu(model_input);
      };
      model_input->preparation_status = ExecuteWithFailurePolicy(
          "model GPU input", "Model GPU input preparation", ShouldPropagateRequestFailure(), prepare_gpu_input);
    }

    model_input_queue_->Put(model_input);
    if (release_preprocess_after_enqueue) {
      preprocess_drain_waiter_->Notify();
    }
  }
  return Status();
}

bool ModelRunner::ShouldPropagateRequestFailure() const {
  if (!context_->global->IsStandalone() || FastPathController::GetInstance().IsEnabledAtStartup() ||
      (composite_decoder_ && composite_decoder_->GetDecoderCount() != 0)) {
    return false;
  }
  // Request-level recovery needs one owner of execution and completion. Multi-rank
  // failures need a coordinated failure/cancellation protocol before opting in.
  return context_->global->GetTensorParallelSize() == 1;
}

Status ModelRunner::HandleExecute() {
  SetDevice(context_->device->GetDeviceId());
  bool previous_step_published_feedback = false;

  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<NewModelInput> model_input;
    {
      PROFILE_EVENT_SCOPE(execute_input_get, "Exec.HandleExecute.InputQueueGet");
      model_input = model_input_queue_->Get();
    }
    if (!model_input) {
      KLLM_LOG_INFO << "HandleExecute stopped.";
      break;
    }

    std::string execute_step_event_name = "Exec.HandleExecute.iter";
    std::string execute_forward_event_name = "Exec.HandleExecute.ForwardLaunch";
    if (ProfileEvent::IsEnabled()) {
      // Count actual sequences and tokens, excluding Graph bucket padding.
      const size_t actual_batch_size = model_input->reqs.size();
      size_t forwarding_token_num = 0;
      for (const auto& req : model_input->reqs) {
        const size_t skip_token_num =
            std::max(static_cast<size_t>(req.kv_cached_token_num), static_cast<size_t>(req.prefix_cache_len));
        const size_t input_size = req.forwarding_tokens ? req.forwarding_tokens->size() : 0;
        forwarding_token_num += input_size - std::min(skip_token_num, input_size);
      }
      execute_step_event_name =
          fmt::format("Exec.HandleExecute.iter_bs={}_tokens={}", actual_batch_size, forwarding_token_num);
      execute_forward_event_name =
          fmt::format("Exec.HandleExecute.ForwardLaunch_bs={}_tokens={}", actual_batch_size, forwarding_token_num);
    }

    PROFILE_EVENT_SCOPE(execute_iter, execute_step_event_name);

    OpenHiddenRecvGate(model_input, previous_step_published_feedback);

    STATUS_CHECK_RETURN(PrepareBuildAheadToken(model_input));
    if (terminated_.load(std::memory_order_relaxed)) {
      break;
    }

    std::shared_ptr<NewModelOutput> model_output = std::make_shared<NewModelOutput>();
    model_output->schedule_output = model_input->schedule_output;
    model_output->slot_index = model_input->slot_index;
    model_output->prompt_score_pipeline_batch = IsPromptScoreBatch(model_input->schedule_output);
    if (model_output->prompt_score_pipeline_batch) {
      model_output->prompt_score_host_slot = next_prompt_score_host_slot_;
      next_prompt_score_host_slot_ ^= 1u;
      std::weak_ptr<NewModelOutput> weak_output = model_output;
      model_output->prompt_score_output_ready_callback = [this, weak_output]() {
        if (auto output = weak_output.lock()) {
          NotifyPromptScoreOutputReady(output);
        }
      };
    }
    HiddenUnitDeviceBuffer* hidden_unit = nullptr;
    {
      PROFILE_EVENT_SCOPE(execute_get_buffer, "Exec.HandleExecute.GetHiddenBuffer");
      hidden_unit = hidden_unit_buffer_pool_->GetBuffer();
    }
    if (hidden_unit == nullptr) {
      break;
    }
    size_t total_forward_token_count = 0;
    for (const auto& req : model_input->reqs) {
      total_forward_token_count += req.GetInputIdsLength();
    }
    GetHiddenShape(total_forward_token_count, hidden_unit->tensor.shape);
    hidden_unit->tensor.dtype = GetHiddenDataType();
    const bool propagate_request_failure = ShouldPropagateRequestFailure();
    if (propagate_request_failure) {
      model_output->execution_status = model_input->preparation_status;
    }

    // pd_v2: open a fresh epoch slot for this batch BEFORE Forward kicks off
    // any RecordLayerProgress. The epoch_id rides on model_output to
    // HandlePostprocess so ResetState targets this batch's slot only —
    // never racing with the next batch's writes. No-op (returns 0) on
    // non-pd_v2 / non-Prefill processes.
    model_output->pd_v2_epoch_id = Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance()->BeginBatch();

    // pd_v2: CaptureEpochReqs before Forward.
    if (epoch_req_capture_ && model_output->pd_v2_epoch_id != 0) {
      epoch_req_capture_(model_output->pd_v2_epoch_id, model_input->schedule_output->executor_running_reqs);
    }

    if (model_input->schedule_output->model_perf_config.capture_start) {
      ProfileEvent::StartModelPerfCapture(context_->device->GetDeviceId());
      // CUPTI activation can take seconds on first use. It is instrumentation
      // setup, not scheduler latency, so start this round's interval afterward.
      model_input->schedule_output->schedule_dispatch_time_ns = ModelPerfNowNs();
    }

    if (model_output->execution_status.OK()) {
      PROFILE_EVENT_SCOPE(execute_forward_launch, execute_forward_event_name);
      bool forward_cancelled = false;
      model_output->execution_status =
          ExecuteWithFailurePolicy("model forward", "Model forward", propagate_request_failure, [&]() {
            const Status status = executor_runtime_->Forward(model_input, hidden_unit, model_output);
            // Shutdown wakes an MTP serialization wait; stop before publishing its cancelled output.
            forward_cancelled = !propagate_request_failure && status.GetCode() == RET_SERVICE_TERMINATED &&
                                terminated_.load(std::memory_order_relaxed);
            return forward_cancelled ? Status() : status;
          });
      if (forward_cancelled) break;
    }
    if (!model_output->execution_status.OK()) {
      DeviceSynchronize();
    }

    if (model_input->schedule_output->model_perf_config.capture_stop) {
      // Run N remains asynchronous for all measured ops. Synchronize only once,
      // after the final stat forward, so every launched kernel is inside the range.
      DeviceSynchronize();
      ProfileEvent::StopModelPerfCapture();
    }

    if (model_output->execution_status.OK() && global_cache_put_worker_) {
      // 全局 cache Put 与计算流无关：先等本步计算流写完 KV，再提交独立 put 线程做 D2H。
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      global_cache_put_worker_->SubmitBatchPut(model_input->schedule_output->executor_running_reqs);
      model_output->cache_put_submitted = true;
    }

    if (context_->global->IsSamplingNode()) {
      model_output->hidden_unit = hidden_unit;
      if (FastPathController::GetInstance().IsEnabledAtStartup()) {
        const bool use_local_device_ring = context_->global->IsStandalone();
        const bool has_build_ahead_token_output = HasBuildAheadTokenOutput(model_output->frozen_forward_reqs);
        {
          // Host finalize(N) protects the single-flight sampling buffers. ModelInput(N+1)
          // and Forward(N+1) may proceed; only Sampling(N+1) waits here.
          PROFILE_EVENT_SCOPE(execute_sampling_drain_wait, "Exec.HandleExecute.SamplingDrainWait");
          preprocess_drain_waiter_->Wait();
        }
        {
          PROFILE_EVENT_SCOPE(execute_sampling_launch, "Exec.HandleExecute.SamplingLaunch");
          executor_runtime_->GetModelSampler()->LaunchSampling(model_output);
        }
        if (use_local_device_ring) {
          WriteBuildAheadRingAfterSampling(model_output);
          BroadcastBuildAheadRingSlot(model_output->slot_index);
        }
        ReleaseModelInputSlot(model_input->slot_index);

        // Standalone reuses its only hidden buffer on the same primary stream,
        // so the next Forward remains ordered after this Sampling/WriteRing.
        // A PP last stage hands the buffer to its recv thread; keep it until
        // FinalizeSampling has observed device completion.
        if (context_->global->IsStandalone()) {
          hidden_unit_buffer_pool_->FreeBuffer(hidden_unit);
          model_output->hidden_unit = nullptr;
        }

        // Reset before publishing the output, avoiding notify-before-reset.
        preprocess_drain_waiter_->Reset(1);
        model_output_queue_->Put(model_output);
        previous_step_published_feedback = has_build_ahead_token_output;
      } else {
        model_output_queue_->Put(model_output);
      }
    } else {
      {
        PROFILE_EVENT_SCOPE(execute_stream_sync, "Exec.HandleExecute.NonSamplingStreamSync");
        StreamSynchronize(context_->device->GetPrimaryComputeStream());
      }
      std::shared_ptr<Waiter> send_done_waiter;
      const bool must_signal_hidden_send_completion = gate_hidden_recv_ &&
                                                      context_->global->IsDistributedWorker() &&
                                                      !context_->global->IsDistributedLastWorker();
      if (must_signal_hidden_send_completion) {
        hidden_send_done_waiter_->Reset(1);
        send_done_waiter = hidden_send_done_waiter_;
      }
      hidden_unit_buffer_pool_->FreeBuffer(hidden_unit, std::move(send_done_waiter));
      // Non-sampling node: model_output never reaches HandlePostprocess, so
      // we must seal the pd_v2 epoch slot here to avoid leaking it from the
      // tracker's free pool.
      Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance()->ResetState(model_output->pd_v2_epoch_id);
      if (FastPathController::GetInstance().IsEnabledAtStartup()) {
        ReleaseModelInputSlot(model_input->slot_index);
      } else {
        preprocess_drain_waiter_->Notify();
      }
    }
  }
  return Status();
}

Status ModelRunner::HandlePostprocess() {
  SetDevice(context_->device->GetDeviceId());

  while (!terminated_.load(std::memory_order_relaxed)) {
    std::shared_ptr<NewModelOutput> model_output;
    {
      PROFILE_EVENT_SCOPE(postprocess_output_get, "Exec.HandlePostprocess.OutputQueueGet");
      model_output = model_output_queue_->Get();
    }
    if (!model_output) {
      KLLM_LOG_INFO << "HandlePostprocess stopped.";
      break;
    }

    PROFILE_EVENT_SCOPE(postprocess_iter, "Exec.HandlePostprocess.iter");
    std::shared_ptr<SamplingOutput> sampling_output;
    const bool propagate_request_failure = ShouldPropagateRequestFailure();
    Status batch_status = propagate_request_failure ? model_output->execution_status : Status();
    if (FastPathController::GetInstance().IsEnabledAtStartup()) {
      {
        PROFILE_EVENT_SCOPE(postprocess_finalize_sampling, "Exec.HandlePostprocess.FinalizeSampling");
        executor_runtime_->GetModelSampler()->FinalizeSampling(model_output);
      }
      if (context_->device->GetDeviceId() == 0 && context_->global->IsDistributedResultReporter()) {
        SamplingOutput build_ahead_output;
        build_ahead_output.schedule_id = model_output->schedule_output->schedule_id;
        const auto& running_reqs = model_output->schedule_output->executor_running_reqs;
        KLLM_CHECK(running_reqs.size() == model_output->frozen_forward_reqs.size());
        for (size_t i = 0; i < running_reqs.size(); ++i) {
          const auto& req = running_reqs[i];
          // PP>1 build-ahead head waits on (req_id, source_schedule_id). Any
          // sampled token must be handed off — including the finishing step
          // (EOS / max_tokens). Requiring size==1 dropped rare multi-token
          // results and left head blocked forever.
          const bool produces_handoff_token = ProducesBuildAheadToken(model_output->frozen_forward_reqs[i]);
          const bool sampled_token_is_available = !req->sampling_result_tokens.empty();
          if (produces_handoff_token && sampled_token_is_available) {
            build_ahead_output.build_ahead_tokens.emplace_back(req->req_id, req->sampling_result_tokens[0]);
          }
        }
        if (!build_ahead_output.build_ahead_tokens.empty()) {
          PROFILE_EVENT_SCOPE(postprocess_fast_token_report, "Exec.HandlePostprocess.FastTokenReport");
          sampling_output_pool_->PutSendSamplingOutput(&build_ahead_output);
        }
      }
      sampling_output = model_output->sampling_output;
    } else {
      sampling_output = std::make_shared<SamplingOutput>();
      if (batch_status.OK()) {
        PROFILE_EVENT_SCOPE(postprocess_sampling, "Exec.HandlePostprocess.Sampling");
        if (propagate_request_failure) {
          batch_status = ExecuteWithStatus(
              "sampling", [&]() { return executor_runtime_->Sampling(model_output, sampling_output); });
        } else {
          const Status status = executor_runtime_->Sampling(model_output, sampling_output);
          if (RequiresSuccessfulMtpForward(*context_, *model_instance_)) STATUS_CHECK_FAILURE(status);
        }
      }
    }

    if (!sampling_output) {
      sampling_output = std::make_shared<SamplingOutput>();
    }
    sampling_output->schedule_id = model_output->schedule_output->schedule_id;
    sampling_output->schedule_output = model_output->schedule_output;
    if (!batch_status.OK()) {
      // A failed launch may still have queued work using this batch's buffers.
      DeviceSynchronize();
      if (global_cache_put_worker_ && !model_output->cache_put_submitted) {
        global_cache_put_worker_->CancelBatchPut(model_output->schedule_output->executor_running_reqs);
      }
      sampling_output->sampling_reqs.clear();
      sampling_output->sampling_result.clear();
      sampling_output->target_responses.clear();
      sampling_output->target_logprobs.clear();
      sampling_output->build_ahead_tokens.clear();
      const Status request_status = IsRecoverableGraphCaptureError(batch_status.GetCode())
                                        ? batch_status
                                        : Status(RET_INFER_FAILED, batch_status.GetMessage());
      KLLM_LOG_ERROR << "ModelRunner batch failed: " << batch_status.ToString()
                     << ", schedule_id=" << model_output->schedule_output->schedule_id;
      for (const auto& req : model_output->schedule_output->executor_running_reqs) {
        sampling_output->request_errors.emplace(req->req_id, request_status);
      }
      NotifyPromptScoreOutputReady(model_output);
    }

    auto generation_controller = executor_runtime_->GetGenerationController();

    // Speculative decoding post-processing is encapsulated in
    // CompositeSpeculativeDecoder::HandlePostprocess.
    if (batch_status.OK() && composite_decoder_) {
      std::unique_lock<std::mutex> infer_req_lock(executor_runtime_->GetInferReqMutex(), std::defer_lock);
      if (FastPathController::GetInstance().IsEnabledAtStartup()) {
        infer_req_lock.lock();
      }
      const auto* middle_ids = model_output->frozen_middle_prefill_req_ids.empty()
                                   ? nullptr
                                   : &model_output->frozen_middle_prefill_req_ids;
      composite_decoder_->HandlePostprocess(model_output->schedule_output->executor_running_reqs,
                                            model_output->hidden_unit, model_output->schedule_output,
                                            generation_controller.get(), middle_ids);
    }

    std::unordered_map<int64_t, GenerationResult> generation_results;
    for (auto& req : model_output->schedule_output->executor_running_reqs) {
      if (!batch_status.OK()) {
        generation_controller->RemoveGenerator(req);
        continue;
      }
      auto& result = generation_results[req->req_id];
      result.generated_tokens = req->generated_tokens;
      result.accepted_tokens = req->spec_state.accepted_tokens;
      result.draft_tokens = req->spec_state.draft_tokens;
      if (!req->logprobs.empty()) {
        sampling_output->target_logprobs[req->req_id] = req->logprobs;
      }
      // Check if request is finished (has structured generator and is terminated)
      if (req->structured_generator && req->structured_generator->IsTerminated()) {
        generation_controller->RemoveGenerator(req);
      }
    }
    const bool has_profile = model_output->schedule_output && model_output->schedule_output->enable_profile_metrics;
    // Batch-level profile metrics: write once to SamplingOutput, not per-request.
    if (has_profile) {
      sampling_output->has_profile_metrics = true;
      sampling_output->profile_metrics = model_output->profile_metrics;
    }

    HiddenUnitDeviceBuffer* const hidden_unit = model_output->hidden_unit;

    if (hidden_unit != nullptr) {
      PROFILE_EVENT_SCOPE(postprocess_free_buffer, "Exec.HandlePostprocess.FreeHiddenBuffer");
      hidden_unit_buffer_pool_->FreeBuffer(hidden_unit);
    }
    Singleton<LayerProgressTracker>::GetInstance()->ResetState();
    // pd_v2 tracker: seal this batch's epoch slot. Force-fires any pending
    // layer callback the monitor thread hasn't observed yet, then returns
    // the slot to the free pool. epoch_id was assigned at HandleExecute
    // time via BeginBatch and rides on model_output. No-op when 0 (pd_v2
    // not active on this process).
    Singleton<pd_v2::PdV2LayerEventTracker>::GetInstance()->ResetState(model_output->pd_v2_epoch_id);

    if (batch_status.OK() && global_cache_put_worker_) {
      KLLM_LOG_DEBUG << "ModelRunner::HandlePostprocess: calling SubmitFirstTokensPut, req_count="
                     << model_output->schedule_output->executor_running_reqs.size();
      global_cache_put_worker_->SubmitFirstTokensPut(model_output->schedule_output->executor_running_reqs);
    }

    {
      PROFILE_EVENT_SCOPE(postprocess_serialize_gen, "Exec.HandlePostprocess.SerializeGenerationResult");
      sampling_output->sampling_result = std::move(generation_results);
    }

    if (context_->device->GetDeviceId() == 0) {
      PROFILE_EVENT_SCOPE(postprocess_report, "Exec.HandlePostprocess.Report");
      if (context_->global->IsStandalone()) {
        ipc_func_wrapper_->ReportSamplingOutput(sampling_output);
      } else if (context_->global->IsDistributedResultReporter()) {
        sampling_output_pool_->PutSendSamplingOutput(sampling_output.get());
      }
    }

    if (context_->global->IsSamplingNode()) {
      if (!model_output->prompt_score_pipeline_batch) {
        preprocess_drain_waiter_->Notify();
      }
    }
  }
  return Status();
}

}  // namespace ksana_llm
