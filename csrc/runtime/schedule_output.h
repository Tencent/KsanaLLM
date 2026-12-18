/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "device/device_types.h"
#include "distributed/raw_packet.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_request.h"
#include "runtime/profile_metrics.h"
#include "runtime/model_perf_tensor_saver.h"
#include "utils/blocking_queue.h"
#include "utils/request.h"
#include "utils/status.h"

namespace ksana_llm {

// The serialized ScheduleOutput is an IPC ABI.  Keep an explicit envelope so
// an engine/executor built from different revisions fails fast instead of
// interpreting newly inserted fields with the old layout.
inline constexpr uint32_t kScheduleOutputIpcMagic = 0x4B534F32;  // "KSO2"
// Bump whenever a field is added to, removed from, or reordered in the serialized stream below. The
// deserializer only compares this constant, so two builds that claim the same version but lay the fields
// out differently silently shift every following field. v6: added the executor live-request set; v5 was
// already taken upstream by the EmbeddingStore change, so reusing it here would let a mixed
// master/executor deployment pass the check and misparse the whole tail of the stream.
inline constexpr uint32_t kScheduleOutputIpcVersion = 6;

struct ModelPerfScheduleConfig {
  bool capture_start = false;
  bool capture_stop = false;
  bool sync_ops = true;
  ModelPerfTensorSaveContext tensor_save;

  void Reset() {
    capture_start = false;
    capture_stop = false;
    sync_ops = true;
    tensor_save = ModelPerfTensorSaveContext();
  }
};

// Launch 时刻的 req 字段快照, 用于消除 LaunchPlanningTask 与异步 IPC 序列化之间的竞争.
//
// 背景: max_depth=2 时 schedule N+1 可在 N 的 IPC 发出前 launch, N+1 会修改 req->forwarding_tokens 等字段;
//       若序列化仍读 live req->*, Executor 收到的 step N 数据会被 N+1 污染 (末位 placeholder/长度错位).
// 用法: LaunchScheduleOutput 在持有 schedule_mutex_ 时深拷贝; SerializeScheduleOutput 优先读 snapshot.
// slow path (max_depth=1) 虽无并发 launch, 同样走 snapshot 以保持路径统一且结果等价.
struct InferRequestSerializationSnapshot {
  std::vector<int> forwarding_tokens;
  size_t kv_cached_token_num = 0;
  size_t fa_cached_token_num = 0;
  size_t forwarding_tokens_draft_num = 0;
  size_t sampling_token_num = 0;
  std::vector<int> kv_cache_blocks;
  std::vector<int> swa_kv_cache_blocks;
  std::vector<size_t> swa_kv_cache_block_idx_offsets;
  int mamba_kv_cache_block_id = -1;
  int prefix_cache_len = 0;
  int nextn_boundary_src_block = -1;
  int step = 0;
  InferStage infer_stage = InferStage::kContext;
  bool is_last_prefill_step = true;
  bool patch_transfer = false;
  bool patch_transfer_populated = false;
};

// The scheduler output of every step.
struct ScheduleOutput {
  // Make it empty again, but keep runing reqs, called only on master node.
  void ResetDataForWorkers() {
    finish_req_ids.clear();
    recompute_req_ids.clear();
    structured_generator_configs.clear();
    need_create_generator_req_ids.clear();
    req_serialization_snapshots.clear();
    running_reqs_full.clear();
    running_req_patches.clear();
    build_ahead_tokens.clear();
    build_ahead_dependencies.clear();
    live_req_ids.clear();
  }

  // 检查 batch 内每个活跃 req 是否还能再 push 一个 inflight task.
  // max_depth=1: 要求 inflight_count_==0 (slow path); max_depth=2: 允许 inflight_count_<=1 (fast path).
  bool IsLaunchable(size_t max_depth = 1) const {
    for (const auto& req : running_reqs) {
      if (req->IsStopped() || !req->finish_status.OK()) {
        continue;
      }
      if (!req->HasInflightCapacity(max_depth)) {
        return false;
      }
    }
    return true;
  }

  void SetPlanningTask() {
    for (auto req : running_reqs) {
      req->SetPlanningTask();
    }
  }

  // 将 planning_task 推入各 req 的 inflight 队列并构造 forwarding_tokens.
  // 若 req 已有在飞 step (HasInflightTask), 末位写 placeholder, 真实 token 由 Executor ReplaceKernel 回填;
  // 否则直接 append generated_tokens (slow path 或 fast path 首步).
  void LaunchScheduleOutput(size_t max_depth = 1) {
    if (!IsLaunchable(max_depth)) {
      return;
    }
    for (const auto& req : running_reqs) {
      if (req->IsStopped()) continue;  // request may be finished in async mode.
      const bool is_decode = req->GetPlanningTask().workload.generated_token_num > 0;
      const bool use_placeholder_for_last_token = is_decode && req->HasInflightTask();
      if (use_placeholder_for_last_token) {
        build_ahead_dependencies.emplace_back(req->req_id, req->GetInflightTask().schedule_id);
      }
      req->LaunchPlanningTask(use_placeholder_for_last_token, schedule_id);
      // 在 schedule_mutex_ 保护下固化易竞态字段, 供后续异步 IPC 序列化使用 (见 InferRequestSerializationSnapshot).
      auto& snap = req_serialization_snapshots[req->req_id];
      snap.forwarding_tokens = req->forwarding_tokens;
      snap.kv_cached_token_num = req->kv_cached_token_num;
      snap.fa_cached_token_num = req->fa_cached_token_num;
      snap.forwarding_tokens_draft_num = req->forwarding_tokens_draft_num;
      snap.sampling_token_num = req->sampling_token_num;
      snap.kv_cache_blocks = req->kv_cache_blocks;
      snap.swa_kv_cache_blocks = req->swa_kv_cache_blocks;
      snap.swa_kv_cache_block_idx_offsets = req->swa_kv_cache_block_idx_offsets;
      snap.mamba_kv_cache_block_id = req->mamba_kv_cache_block_id;
      snap.prefix_cache_len = req->prefix_cache_len;
      snap.nextn_boundary_src_block = req->nextn_boundary_src_block;
      snap.step = req->step;
      snap.infer_stage = is_decode ? InferStage::kDecode : req->infer_stage;
      snap.is_last_prefill_step = req->is_last_prefill_step;
    }
  }

  // Make it empty again, called only on worker node.
  void Clear() {
    ResetDataForWorkers();
    running_reqs.clear();
    executor_running_reqs.clear();
  }

  void ClearRunningReqs() {
    running_reqs.clear();
    executor_running_reqs.clear();
    running_reqs_full.clear();
    running_req_patches.clear();
  }

  size_t schedule_id = DEFAULT_SCHEDULE_ID;

  // Compact Host fallback from Engine to the first-stage Executor. IPC routes
  // this control message away from the normal preprocess queue.
  std::vector<std::pair<int64_t, int>> build_ahead_tokens;

  // Placeholder request -> exact schedule that produces its input token.
  // Metadata only; it does not change scheduler selection or ordering.
  std::vector<std::pair<int64_t, size_t>> build_ahead_dependencies;

  // 当激活 ModelPerfBackend 时置为 true，通知 Executor 采集并回传 ProfileMetrics。
  // 仅 Engine 主进程填充；Executor 反序列化后的 ScheduleOutput 中该字段也会保留。
  bool enable_profile_metrics = false;

  // Engine 侧在 DispatchScheduleOutput 前记录的 CPU 时间戳（纳秒）。
  // 仅 enable_profile_metrics=true 时有意义；Executor 在首次 forward 开始时读取，
  // 计算 profile_metrics.schedule_forward_interval_ns。
  int64_t schedule_dispatch_time_ns = 0;

  // ModelPerf control for profiler capture and selected-round tensor saving.
  // It is serialized to the executor; its default state is fully disabled.
  ModelPerfScheduleConfig model_perf_config;

  // step 级 ProfileMetrics 聚合区指针（Executor 本地设置，不参与 IPC 序列化）。
  // 主 forward 为 nullptr，MTP postprocess 指向 sampling_output->profile_metrics，供多次 forward 累加 speculative
  // 子项。
  ProfileMetrics* step_metrics = nullptr;

  // NOTE(karlluo): finished req ids, outer vector is for attention data parallelism.
  std::vector<std::vector<int64_t>> finish_req_ids;

  // recompute requests, should transfer the full struct.
  std::vector<std::vector<int64_t>> recompute_req_ids;

  // 引擎侧全量存活请求集合（已准入未 Stop 的 req_id），executor 槽位对账的唯一判据。
  // 每个下发的 schedule output 都必须填写；空集合代表引擎确实没有存活请求。
  std::vector<int64_t> live_req_ids;

  // running, for master node.
  std::vector<std::shared_ptr<InferRequest>> running_reqs;

  // running, for executor process.
  std::vector<std::shared_ptr<ExecutorInferRequest>> executor_running_reqs;

  // running_reqs is partitioned into running_reqs_full (transferred in full) and
  // running_req_patches (transferred as deltas).
  std::vector<std::shared_ptr<InferRequest>> running_reqs_full;
  std::vector<std::shared_ptr<InferRequestPatch>> running_req_patches;

  // Structured generator configs for creating generators on Executor side
  // Only transmitted on first inference or after preemption recovery
  std::unordered_map<int64_t, StructuredGeneratorConfig> structured_generator_configs;

  // Request IDs that need to create generators on Executor side
  std::unordered_set<int64_t> need_create_generator_req_ids;

  // req_id → Launch 时刻快照 (见 InferRequestSerializationSnapshot).
  // 仅 Engine 主进程填充; Executor 反序列化得到的 ScheduleOutput 中此 map 为空.
  std::unordered_map<int64_t, InferRequestSerializationSnapshot> req_serialization_snapshots;
};

struct ScheduleOutputGroup {
 public:
  size_t schedule_id = DEFAULT_SCHEDULE_ID;
  std::vector<ScheduleOutput*> outputs;

 public:
  explicit ScheduleOutputGroup(size_t dp_num = 1) : schedule_id(DEFAULT_SCHEDULE_ID) {
    outputs.resize(dp_num, nullptr);
    owned_outputs_.resize(dp_num);
  }

  // Transfer the transient running-request lists into storage owned by this
  // group. The scheduler calls this while holding schedule_mutex_, so callers
  // receive a stable snapshot without clearing BatchState queues concurrently
  // with generation-result updates.
  void TakeRunningReqs(size_t output_index, ScheduleOutput& source) {
    auto snapshot = std::make_shared<ScheduleOutput>();
    snapshot->schedule_id = source.schedule_id;
    snapshot->running_reqs.swap(source.running_reqs);
    snapshot->executor_running_reqs.swap(source.executor_running_reqs);
    owned_outputs_.at(output_index) = std::move(snapshot);
    outputs.at(output_index) = owned_outputs_.at(output_index).get();
  }

  size_t RunningSize() const {
    size_t size = 0;
    for (auto& output : outputs) {
      if (output == nullptr) {
        continue;
      }
      size += output->running_reqs.size();
    }
    return size;
  }

 private:
  std::vector<std::shared_ptr<ScheduleOutput>> owned_outputs_;
};

// Forward declare.
class ScheduleProcessorInterface;

class ScheduleOutputParser {
 public:
  // We just assume the data memory is large enough, and do not check it.
  static Status SerializeScheduleOutput(const ScheduleOutput* schedule_output, void* ptr, size_t* bytes,
                                        bool local_shared_memory = true);
  static Status DeserializeScheduleOutput(const void* ptr, ScheduleOutput* schedule_output);

  // Partition running_reqs into running_reqs_full / running_req_patches and advance
  // forwarding_tokens_synced_num. Must be called exactly once before SerializeScheduleOutput.
  static Status SnapshotTransferState(ScheduleOutput* schedule_output);

  // Get the serialized byte of a ScheduleOutput object.
  static size_t GetSerializedSize(const ScheduleOutput* schedule_output);

  // Set schedule processor.
  static void SetScheduleProcessor(const std::shared_ptr<ScheduleProcessorInterface> schedule_processor);

 private:
  static std::shared_ptr<ScheduleProcessorInterface> schedule_processor_;
};

// An object pool for schedule output.
class ScheduleOutputPool {
 public:
  // Get a schedule output object.
  ScheduleOutput* GetFreeScheduleOutput();

  // Free the schedule output to object pool.
  Status FreeScheduleOutput(ScheduleOutput* schedule_output);

  // Put and get send buffer.
  void PutSendScheduleOutput(ScheduleOutput* schedule_output);
  Packet* GetSendSerializedPacket();

  // Put and get serialized packet.
  void PutRecvSerializedPacket(Packet* packet);
  Packet* GetRecvSerializedPacket();

  // All blocked queue will be returned immediately.
  Status Stop();

 private:
  BlockingQueue<ScheduleOutput*> free_queue_;

  // The serialized packet that ready to send.
  BlockingQueue<Packet*> serialized_send_queue_;

  // The serialized packet from master node.
  BlockingQueue<Packet*> serialized_recv_queue_;
};

struct GenerationOutputGroup {
  size_t multi_batch_id = DEFAULT_MULTI_BATCH_ID;

  std::vector<std::vector<std::shared_ptr<InferRequest>>> reqs;
  size_t schedule_id = DEFAULT_SCHEDULE_ID;
  bool prompt_score_pipeline_batch = false;

  // Sampling payload captured before a later build-ahead launch mutates the
  // shared InferRequest. EDS consumes these results in event FIFO order.
  std::unordered_map<int64_t, std::vector<int>> serialized_results;

  // Batch-level performance metrics forwarded from SamplingOutput.
  bool has_profile_metrics = false;
  ProfileMetrics profile_metrics;

  void Reset() {
    reqs.clear();
    schedule_id = DEFAULT_SCHEDULE_ID;
    prompt_score_pipeline_batch = false;
    serialized_results.clear();
    has_profile_metrics = false;
    profile_metrics = ProfileMetrics{};
  }

  void BuildFromScheduleOutputGroup(const ScheduleOutputGroup& schedule_output_group) {
    serialized_results.clear();
    schedule_id = schedule_output_group.schedule_id;
    reqs.resize(schedule_output_group.outputs.size());
    for (size_t i = 0; i < schedule_output_group.outputs.size(); ++i) {
      auto& output = schedule_output_group.outputs[i];
      if (output == nullptr) {
        continue;
      }
      reqs[i] = output->running_reqs;
    }
  }
};

inline bool RemoveRequestFromQueue(std::vector<std::shared_ptr<InferRequest>>& req_queue,
                                   const std::shared_ptr<InferRequest>& req) {
  auto it = std::find(req_queue.begin(), req_queue.end(), req);
  if (it != req_queue.end()) {
    req_queue.erase(it);
    return true;
  }
  return false;
}

}  // namespace ksana_llm
