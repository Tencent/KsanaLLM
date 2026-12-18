/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "device/hygon/graph/graph_executor.h"

#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "utils/logger.h"

namespace ksana_llm {
namespace {

struct GraphKey {
  size_t bucket_tokens;
  size_t input_slot;
  GraphExecutionStage stage;
  GraphExecutionMode mode;
  GraphWorkload workload;
  size_t sequence_bucket;
  size_t batch_size;
  std::vector<size_t> query_shape;
  bool operator==(const GraphKey& other) const {
    return bucket_tokens == other.bucket_tokens && input_slot == other.input_slot && stage == other.stage &&
           mode == other.mode && workload == other.workload && sequence_bucket == other.sequence_bucket &&
           batch_size == other.batch_size && query_shape == other.query_shape;
  }
};

GraphKey MakeGraphKey(const GraphExecuteRequest& request) {
  const bool full = request.mode == GraphExecutionMode::FULL;
  // GDN decode launches depend on request count, including piecewise programs.
  const bool retain_batch = full || request.stage == GraphExecutionStage::DECODE;
  return {request.bucket_tokens,
          request.input_slot,
          request.stage,
          request.mode,
          request.workload,
          full ? request.sequence_bucket : 0,
          retain_batch ? request.batch_size : 0,
          full ? request.query_shape : std::vector<size_t>{}};
}

struct GraphKeyHash {
  size_t operator()(const GraphKey& key) const {
    size_t value = key.bucket_tokens * 131 + key.input_slot;
    for (size_t item : {static_cast<size_t>(key.stage), static_cast<size_t>(key.mode),
                        static_cast<size_t>(key.workload), key.sequence_bucket, key.batch_size})
      value = value * 131 + item;
    for (size_t item : key.query_shape) value = value * 131 + item;
    return value;
  }
};

const char* StageName(GraphExecutionStage stage) { return stage == GraphExecutionStage::DECODE ? "decode" : "prefill"; }
const char* WorkloadName(GraphWorkload workload) {
  if (workload == GraphWorkload::MTP_DRAFT) return "mtp_draft";
  if (workload == GraphWorkload::MTP_TARGET_VERIFY) return "mtp_target_verify";
  if (workload == GraphWorkload::DFLASH_TARGET_VERIFY) return "dflash_target_verify";
  return "main";
}

class GraphProgram {
 public:
  void AddGraph(std::unique_ptr<DeviceGraphSegment> segment) {
    instructions_.push_back({true, graphs_.size()});
    graphs_.push_back(std::move(segment));
  }
  void AddEager(std::unique_ptr<GraphEagerRunner> runner) {
    instructions_.push_back({false, eager_runners_.size()});
    eager_runners_.push_back(std::move(runner));
  }
  Status Replay(const GraphRuntimeContext& context) {
    for (const auto& instruction : instructions_) {
      if (instruction.graph) {
        STATUS_CHECK_RETURN(graphs_[instruction.index]->Replay(GraphReplayConfig{context.native_stream}));
      } else {
        STATUS_CHECK_RETURN(eager_runners_[instruction.index]->Run(context));
      }
    }
    return Status();
  }
  size_t GraphCount() const { return graphs_.size(); }
  size_t EagerCount() const { return eager_runners_.size(); }

 private:
  struct Instruction {
    bool graph;
    size_t index;
  };
  std::vector<std::unique_ptr<DeviceGraphSegment>> graphs_;
  std::vector<std::unique_ptr<GraphEagerRunner>> eager_runners_;
  std::vector<Instruction> instructions_;
};

enum class SessionPhase { INACTIVE, WARMUP, CAPTURE };
// HIP/ATen capture has process-wide interactions even on separate streams.
std::mutex g_graph_capture_mutex;
thread_local void* g_capture_executor = nullptr;

class ScopedCaptureState {
 public:
  explicit ScopedCaptureState(void* executor) : previous_(g_capture_executor) { g_capture_executor = executor; }
  ~ScopedCaptureState() { g_capture_executor = previous_; }

 private:
  void* previous_;
};

}  // namespace

class GraphExecutor::Impl {
 public:
  Impl(GraphExecutionConfig config, std::unique_ptr<DeviceGraphBackend> backend)
      : config_(std::move(config)), backend_(std::move(backend)) {}

  Status Execute(const GraphExecuteRequest& request, const std::function<Status()>& workload,
                 const std::function<Status()>& fallback) {
    const GraphKey key = MakeGraphKey(request);
    const GraphRuntimeContext context{request.actual_tokens, request.bucket_tokens, request.native_stream};
    auto found = programs_.find(key);
    if (found != programs_.end()) {
      const Status status = found->second->Replay(context);
      const unsigned bit =
          1u << (static_cast<unsigned>(request.workload) * 2 + (request.mode == GraphExecutionMode::FULL ? 1 : 0));
      if (status.OK() && (logged_replay_workloads_ & bit) == 0) {
        logged_replay_workloads_ |= bit;
        KLLM_LOG_INFO << "HIP graph cache replay: stage=" << StageName(request.stage)
                      << ", mode=" << (request.mode == GraphExecutionMode::FULL ? "full" : "piecewise")
                      << ", workload=" << WorkloadName(request.workload) << ", tokens=" << request.actual_tokens;
      }
      return status;
    }

    // Startup-only cache misses retain actual dimensions through the fallback.
    // Lazy policy warms/captures a shape on subsequent real requests.
    if (config_.capture_policy == GraphCapturePolicy::STARTUP && !request.startup_capture) {
      if (miss_keys_.size() < config_.max_cached_programs && miss_keys_.insert(key).second) {
        KLLM_LOG_INFO << "HIP graph startup-cache miss; using eager: bucket=" << request.bucket_tokens
                      << ", actual_tokens=" << request.actual_tokens << ", slot=" << request.input_slot;
      }
      return fallback();
    }
    if (programs_.size() >= config_.max_cached_programs ||
        (warmups_.count(key) == 0 && warmups_.size() >= config_.max_cached_programs)) {
      if (request.startup_capture)
        return Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED, "HIP graph startup program capacity is exhausted.");
      return fallback();
    }

    active_request_ = request;
    ScopedCaptureState capture_state(this);
    size_t& warmup_count = warmups_[key];
    if (warmup_count < config_.warmup_steps) {
      phase_ = SessionPhase::WARMUP;
      Status status;
      try {
        status = workload();
      } catch (...) {
        warmups_.erase(key);
        ResetSession();
        throw;
      }
      ResetSession();
      if (status.OK())
        ++warmup_count;
      else
        warmups_.erase(key);
      return status;
    }

    std::lock_guard<std::mutex> capture_lock(g_graph_capture_mutex);
    if (!pool_) pool_ = backend_->CreatePool();
    if (!pool_) {
      warmups_.erase(key);
      return Status(RET_GRAPH_CAPTURE_FAILED, "HIP graph backend returned no allocator pool.");
    }
    auto program = std::make_unique<GraphProgram>();
    active_program_ = program.get();
    phase_ = SessionPhase::CAPTURE;
    Status status;
    try {
      status = StartSegment();
      if (status.OK()) status = workload();
      if (status.OK()) {
        status = FinishSegment();
      } else if (capture_active_) {
        Status cleanup = AbortActiveCapture();
        if (!cleanup.OK()) status = poison_status_;
      }
    } catch (...) {
      warmups_.erase(key);
      AbortActiveCapture();
      ResetSession();
      if (poisoned_) return poison_status_;
      throw;
    }
    ResetSession();
    warmups_.erase(key);
    if (!status.OK()) return poisoned_ ? poison_status_ : status;
    status = backend_->Synchronize(request.native_stream);
    if (!status.OK()) return Poison(status);

    KLLM_LOG_INFO << "HIP graph capture complete: backend=" << backend_->Name()
                  << ", stage=" << StageName(request.stage)
                  << ", mode=" << (request.mode == GraphExecutionMode::FULL ? "full" : "piecewise")
                  << ", workload=" << WorkloadName(request.workload) << ", bucket=" << request.bucket_tokens
                  << ", padding_tokens=" << request.bucket_tokens - request.actual_tokens
                  << ", segments=" << program->GraphCount() << ", eager_runners=" << program->EagerCount();
    // Capture records work without producing output. Complete this startup
    // request by replaying once, including every eager attention instruction.
    STATUS_CHECK_RETURN(program->Replay(context));
    programs_.emplace(key, std::move(program));
    return Status();
  }

  Status RunEager(std::unique_ptr<GraphEagerRunner> runner) {
    if (!runner) return Status(RET_INVALID_ARGUMENT, "Graph eager runner must not be null.");
    if (active_request_.mode != GraphExecutionMode::PIECEWISE)
      return Status(RET_INVALID_ARGUMENT, "Eager graph instructions require piecewise execution.");
    if (phase_ == SessionPhase::WARMUP) {
      return runner->Run({active_request_.actual_tokens, active_request_.bucket_tokens, active_request_.native_stream});
    }
    if (phase_ != SessionPhase::CAPTURE || !active_program_) {
      return Status(RET_INVALID_ARGUMENT, "Graph eager runner requires an active startup session.");
    }
    STATUS_CHECK_RETURN(FinishSegment());
    active_program_->AddEager(std::move(runner));
    return StartSegment();
  }

  friend class GraphExecutor;
  friend class GraphCaptureContext;

 private:
  Status Poison(const Status& cause) {
    poisoned_ = true;
    // This code is deliberately outside recoverable capture errors: startup
    // must fail rather than expose an unusable context as a healthy eager service.
    poison_status_ = Status(RET_RUNTIME_FAILED, "HIP graph context is unusable: " + cause.GetMessage());
    return poison_status_;
  }
  Status StartSegment() {
    Status status = backend_->BeginCapture({active_request_.native_stream, pool_.get(), config_.capture_mode});
    capture_active_ = status.OK();
    if (!status.OK() && !backend_->CaptureContextUsable()) return Poison(status);
    return status;
  }
  Status FinishSegment() {
    std::unique_ptr<DeviceGraphSegment> segment;
    Status status = backend_->EndCapture(&segment);
    capture_active_ = false;
    if (!status.OK()) {
      if (!backend_->CaptureContextUsable()) return Poison(status);
      return status;
    }
    // Adjacent eager boundaries can leave an accepted empty segment.
    if (segment) active_program_->AddGraph(std::move(segment));
    return Status();
  }
  Status AbortActiveCapture() {
    if (!capture_active_) return Status();
    Status status = backend_->AbortCapture();
    capture_active_ = false;
    if (!status.OK() || !backend_->CaptureContextUsable()) return Poison(status);
    return status;
  }
  void ResetSession() {
    capture_active_ = false;
    phase_ = SessionPhase::INACTIVE;
    active_program_ = nullptr;
  }

  GraphExecutionConfig config_;
  std::unique_ptr<DeviceGraphBackend> backend_;
  // Programs are replayed serially by CommonModel and die before their shared pool.
  std::unique_ptr<DeviceGraphPool> pool_;
  std::unordered_map<GraphKey, std::unique_ptr<GraphProgram>, GraphKeyHash> programs_;
  std::unordered_map<GraphKey, size_t, GraphKeyHash> warmups_;
  std::unordered_set<GraphKey, GraphKeyHash> miss_keys_;
  SessionPhase phase_ = SessionPhase::INACTIVE;
  GraphExecuteRequest active_request_;
  GraphProgram* active_program_ = nullptr;
  bool capture_active_ = false;
  bool poisoned_ = false;
  unsigned logged_replay_workloads_ = 0;
  Status poison_status_;
};

GraphExecutor::GraphExecutor(GraphExecutionConfig config, std::unique_ptr<DeviceGraphBackend> backend)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(backend))) {}
GraphExecutor::~GraphExecutor() = default;

bool GraphExecutor::Available() const {
  return impl_->backend_ && (impl_->config_.prefill_mode == GraphExecutionMode::PIECEWISE ||
                             impl_->config_.decode_mode != GraphExecutionMode::DISABLED);
}
Status GraphExecutor::CheckUsable() const { return impl_->poisoned_ ? impl_->poison_status_ : Status(); }
bool GraphExecutor::EnabledFor(size_t actual_tokens) const {
  return EnabledFor(GraphExecutionStage::PREFILL, actual_tokens, 0);
}
bool GraphExecutor::EnabledFor(GraphExecutionStage stage, size_t actual_tokens, size_t batch_size) const {
  if (!Available() || actual_tokens == 0) return false;
  if (stage == GraphExecutionStage::DECODE)
    return impl_->config_.decode_mode != GraphExecutionMode::DISABLED && batch_size > 0 &&
           batch_size <= impl_->config_.max_decode_batch_size;
  return impl_->config_.prefill_mode == GraphExecutionMode::PIECEWISE &&
         actual_tokens <= impl_->config_.max_prefill_tokens;
}
bool GraphExecutor::HasProgram(const GraphExecuteRequest& request) const {
  return Available() && !impl_->poisoned_ && impl_->programs_.count(MakeGraphKey(request)) != 0;
}
Status GraphExecutor::Execute(const GraphExecuteRequest& request, const std::function<Status()>& workload,
                              const std::function<Status()>& fallback) {
  STATUS_CHECK_RETURN(CheckUsable());
  if (!workload || !fallback) return Status(RET_INVALID_ARGUMENT, "HIP graph execution requires both callbacks.");
  if (!EnabledFor(request.stage, request.actual_tokens, request.batch_size)) return fallback();
  if (request.bucket_tokens == 0 || request.actual_tokens > request.bucket_tokens ||
      (request.stage == GraphExecutionStage::PREFILL && request.bucket_tokens > impl_->config_.max_prefill_tokens)) {
    return Status(RET_INVALID_ARGUMENT, "HIP graph token bucket exceeds its input or configured capacity.");
  }
  if (request.mode != GraphExecutionMode::FULL && request.mode != GraphExecutionMode::PIECEWISE)
    return Status(RET_INVALID_ARGUMENT, "Graph execution requires a concrete full or piecewise mode.");
  if (request.mode == GraphExecutionMode::FULL && request.bucket_tokens != request.actual_tokens)
    return Status(RET_INVALID_ARGUMENT, "Full decode graphs require exact token rows.");
  return impl_->Execute(request, workload, fallback);
}

bool GraphCaptureContext::IsPiecewiseActive() {
  auto* executor = static_cast<GraphExecutor::Impl*>(g_capture_executor);
  return executor && executor->phase_ != SessionPhase::INACTIVE &&
         executor->active_request_.mode == GraphExecutionMode::PIECEWISE;
}
bool GraphCaptureContext::IsCapturing() {
  auto* executor = static_cast<GraphExecutor::Impl*>(g_capture_executor);
  return executor != nullptr && executor->capture_active_;
}

bool GraphCaptureContext::IsFullActive() {
  auto* executor = static_cast<GraphExecutor::Impl*>(g_capture_executor);
  return executor && executor->phase_ != SessionPhase::INACTIVE &&
         executor->active_request_.mode == GraphExecutionMode::FULL;
}

size_t GraphCaptureContext::BucketTokens() {
  auto* executor = static_cast<GraphExecutor::Impl*>(g_capture_executor);
  return executor ? executor->active_request_.bucket_tokens : 0;
}
Status GraphCaptureContext::RunEager(std::unique_ptr<GraphEagerRunner> runner) {
  auto* executor = static_cast<GraphExecutor::Impl*>(g_capture_executor);
  if (!executor) return Status(RET_INVALID_ARGUMENT, "Graph eager runner requires an active startup session.");
  return executor->RunEager(std::move(runner));
}

}  // namespace ksana_llm
