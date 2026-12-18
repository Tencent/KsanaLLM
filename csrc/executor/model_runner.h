/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "device/device_context.h"
#include "device/device_utils.h"
#include "executor/executor_runtime.h"
#include "ipc/ipc_func_wrapper.h"
#include "runtime/model_input.h"
#include "runtime/model_instance.h"
#include "runtime/model_output.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "runtime/speculative/orchestration/composite_speculative_decoder.h"
#include "utils/blocking_queue.h"

namespace ksana_llm {

class GlobalCachePutWorker;
// Used to execute really inference calculation on the device.
class ModelRunner {
 public:
  explicit ModelRunner(std::shared_ptr<Context> context);

  void SetIpcFuncWrapper(std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper);
  void SetExecutorRuntime(std::shared_ptr<ExecutorRuntime> executor_runtime);
  void SetModelInstance(std::shared_ptr<ModelInstance> model_instance);
  void SetModelWeight(std::shared_ptr<BaseWeight> model_weight);
  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager);
  void SetDraftBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> draft_block_allocator_manager);
  void SetSwaBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> swa_block_allocator_manager);
  void SetHiddenUnitBufferPool(std::shared_ptr<HiddenUnitBufferPool> hidden_unit_buffer_pool);
  void SetSamplingOutputPool(std::shared_ptr<SamplingOutputPool> sampling_output_pool);
  void SetCompositeSpeculativeDecoder(std::shared_ptr<CompositeSpeculativeDecoder> decoder);
  void SetGlobalCachePutWorker(std::shared_ptr<GlobalCachePutWorker> global_cache_put_worker);

  // pd_v2: BeginBatch → CaptureEpochReqs; no-op if unset.
  void SetEpochReqCapture(std::function<void(uint64_t, const std::vector<std::shared_ptr<ExecutorInferRequest>>&)> cb);

  // Start runner, all worker threads should be ready.
  Status Start();

  // Stop runner, all thread must exit gracefully.
  Status Stop();

 private:
  friend class ModelRunnerStopTest_WakesTrackedHiddenRecvWaiter_Test;

  Status HandlePreprocess();
  Status HandleExecute();
  Status HandlePostprocess();
  Status HandleDistributedScheduleOutput();
  bool ShouldPropagateRequestFailure() const;

  static bool ProducesBuildAheadToken(const ForwardRequest& req);
  static bool HasBuildAheadTokenOutput(const std::vector<ForwardRequest>& reqs);
  void GetHiddenShape(size_t total_forward_token_count, std::vector<size_t>& hidden_unit_shape);
  DataType GetHiddenDataType();
  std::shared_ptr<Waiter> PrepareHiddenUnitTransfer(const std::shared_ptr<ScheduleOutput>& schedule_output,
                                                    bool gate_hidden_recv);
  Status PrepareBuildAheadToken(const std::shared_ptr<NewModelInput>& model_input);
  void OpenHiddenRecvGate(const std::shared_ptr<NewModelInput>& model_input, bool previous_step_published_feedback);
  void TrackHiddenRecvWaiter(const std::shared_ptr<Waiter>& waiter);
  void StopHiddenRecvWaiters();
  void ReleaseModelInputSlot(size_t slot);
  bool IsPromptScoreBatch(const std::shared_ptr<ScheduleOutput>& schedule_output) const;
  void NotifyPromptScoreOutputReady(const std::shared_ptr<NewModelOutput>& model_output);

  // Standalone build-ahead + TP: rank 0 WriteRing 后，所有 TP rank 集体广播 ring slot。
  void BroadcastBuildAheadRingSlot(size_t slot);

  // Standalone build-ahead: device sampling launch 后将本步 token 写入 ring slot。
  void WriteBuildAheadRingAfterSampling(const std::shared_ptr<NewModelOutput>& model_output);

 private:
  std::shared_ptr<Context> context_ = nullptr;

  // The ipc func wrapper, used to invoke functions between processes.
  std::shared_ptr<IpcFuncWrapper> ipc_func_wrapper_ = nullptr;

  std::shared_ptr<ModelInstance> model_instance_ = nullptr;
  std::shared_ptr<BaseWeight> model_weight_ = nullptr;
  std::shared_ptr<BlockAllocatorManager> block_allocator_manager_ = nullptr;

  // The really executor runtime.
  std::shared_ptr<ExecutorRuntime> executor_runtime_ = nullptr;

  // Raw pointer to the InflightResourceManager owned by executor_runtime_.
  // Cached here to avoid a shared_ptr copy (and its atomic refcount operations)
  // on the hot preprocess path. Lifetime: executor_runtime_ outlives all
  // worker threads, so this pointer is valid throughout HandlePreprocess.
  InflightResourceManager* inflight_resource_mgr_ = nullptr;

  std::shared_ptr<HiddenUnitBufferPool> hidden_unit_buffer_pool_ = nullptr;

  // Read schedule_output and build model input.
  std::thread preprocess_thread_;
  std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> schedule_output_queue_ = nullptr;
  // Dedicated queue for compact sampled-token messages. Keeping these messages
  // off schedule_output_queue_ prevents them from entering normal preprocessing.
  std::shared_ptr<BlockingQueue<std::shared_ptr<ScheduleOutput>>> token_handoff_queue_ = nullptr;
  // Tokens buffered on the first pipeline stage until its next ModelInput names
  // the dependency: source schedule_id -> request_id -> sampled token.
  std::unordered_map<size_t, std::unordered_map<int64_t, int>> pending_build_ahead_tokens_;

  std::thread execute_thread_;
  std::shared_ptr<BlockingQueue<std::shared_ptr<NewModelInput>>> model_input_queue_ = nullptr;
  // IDs of the two reusable ModelInput buffers whose previous device reads have
  // completed far enough for preprocessing to claim the slot again.
  BlockingQueue<size_t> free_model_input_slots_;

#ifdef ENABLE_CUDA
  // Per-slot CUDA completion events. H2D streams wait on the corresponding
  // event before overwriting tensors still consumed by an earlier forward.
  std::array<Event, 2> model_input_consumed_events_{};
  // Event handles are created during Start(); Stop() consults this flag before destruction.
  bool model_input_consumed_events_initialized_ = false;
#endif

  // slow path queues Forward output; build-ahead queues device-sampling output.
  std::thread postprocess_thread_;
  std::shared_ptr<BlockingQueue<std::shared_ptr<NewModelOutput>>> model_output_queue_ = nullptr;

  // slow path gates Preprocess; build-ahead gates only the next Sampling launch.
  std::shared_ptr<Waiter> preprocess_drain_waiter_ = std::make_shared<Waiter>(0);

  // On an intermediate PP stage, recv(N+1) may open only after send(N) completes.
  // EDS can enqueue consecutive chunks even when executor build-ahead is off,
  // so its intermediate stages also use this gate. The default scheduler is unchanged.
  bool gate_hidden_recv_ = false;
  // Completion signal for the immediately preceding hidden-state send from this stage.
  std::shared_ptr<Waiter> hidden_send_done_waiter_ = std::make_shared<Waiter>(0);
  // Weak references to gated recv operations let Stop() wake every live waiter
  // without extending their normal per-ModelInput lifetime.
  std::mutex hidden_recv_waiters_mutex_;
  std::vector<std::weak_ptr<Waiter>> hidden_recv_waiters_;

  std::shared_ptr<SamplingOutputPool> sampling_output_pool_ = nullptr;

  std::atomic<bool> terminated_ = false;

  bool prompt_score_pipeline_available_ = false;
  size_t next_prompt_score_host_slot_ = 0;

  // 全局 cache put 工作器（Forward 完成后异步上传 KV cache）
  std::shared_ptr<GlobalCachePutWorker> global_cache_put_worker_ = nullptr;

  // pd_v2: see SetEpochReqCapture.
  std::function<void(uint64_t, const std::vector<std::shared_ptr<ExecutorInferRequest>>&)> epoch_req_capture_ = nullptr;

  // Composite speculative decoder (unified interface for all speculative methods).
  std::shared_ptr<CompositeSpeculativeDecoder> composite_decoder_ = nullptr;
};

}  // namespace ksana_llm
