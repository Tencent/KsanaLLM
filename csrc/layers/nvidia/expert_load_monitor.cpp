/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/nvidia/expert_load_monitor.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "device/nvidia/cuda_utils.h"
#include "fmt/format.h"
#include "layers/nvidia/expert_load_monitor_stats.h"
#include "profiler/reporter.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {
constexpr size_t kCountBytes = sizeof(uint64_t);

// Restores the calling thread's current device on scope exit.
class ScopedDevice {
 public:
  explicit ScopedDevice(int device_id) {
    if (cudaGetDevice(&previous_) != cudaSuccess) previous_ = -1;
    cudaSetDevice(device_id);
  }
  ~ScopedDevice() {
    if (previous_ >= 0) cudaSetDevice(previous_);
  }
  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;

 private:
  int previous_ = -1;
};
}  // namespace

std::shared_ptr<ExpertLoadMonitor> ExpertLoadMonitor::GetInstance() {
  // Intentionally leaked: the monitor must outlive layers and other static destructors.
  static std::shared_ptr<ExpertLoadMonitor> instance(new ExpertLoadMonitor(), [](ExpertLoadMonitor*) {});
  return instance;
}

void ExpertLoadMonitor::Configure(const ExpertLoadMonitorConfig& config, ncclComm_t tp_comm, bool reporter, int rank,
                                  bool is_token_parallel) {
  std::lock_guard<std::mutex> lock(register_mutex_);
  if (configured_) return;
  configured_ = true;
  config_ = config;
  tp_comm_ = tp_comm;
  reporter_ = reporter;
  rank_ = rank;
  if (config_.report_interval_ms < 100) config_.report_interval_ms = 100;
  if (config_.top_n < 1) config_.top_n = 1;

  // Armed on the first Record: layer init finishes at different times per rank,
  // so a deadline set now would misalign the first report.
  next_report_ = std::chrono::steady_clock::time_point::max();
  KLLM_LOG_INFO << fmt::format(
      "ExpertLoadMonitor enabled: interval={}ms top_n={} layer_details={} aggregate={} reporter={} rank={}",
      config_.report_interval_ms, config_.top_n, config_.report_layer_details, tp_comm_ != nullptr ? "tp" : "none",
      reporter_, rank_);
  if (is_token_parallel && tp_comm_ == nullptr) {
    KLLM_LOG_WARNING << fmt::format(
        "ExpertLoadMonitor (rank={}): token-parallel MoE is enabled, but tp_comm is null "
        "(e.g., node_device_num == 1); TP aggregation is disabled and metrics reflect local rank counts only.",
        rank_);
  }
}

void ExpertLoadMonitor::RegisterLayer(int layer_idx, int experts, int ranks, int device_id) {
  if (!configured_) return;
  if (layer_idx < 0 || layer_idx >= kMaxLayers || experts <= 0 || ranks <= 0) {
    KLLM_LOG_WARNING << fmt::format("ExpertLoadMonitor: skip layer {} (experts={}, ranks={})", layer_idx, experts,
                                    ranks);
    return;
  }
  if (layers_[layer_idx].load(std::memory_order_acquire) != nullptr) return;

  std::lock_guard<std::mutex> lock(register_mutex_);
  if (sealed_.load(std::memory_order_acquire)) {
    KLLM_LOG_WARNING << fmt::format(
        "ExpertLoadMonitor: ignoring late RegisterLayer({}) after forward has started.", layer_idx);
    return;
  }
  if (layers_[layer_idx].load(std::memory_order_relaxed) != nullptr) return;
  if (!registered_.empty() && registered_.front()->device_id != device_id) {
    KLLM_LOG_WARNING << fmt::format("ExpertLoadMonitor: layer {} is on device {}, only device {} is monitored",
                                    layer_idx, device_id, registered_.front()->device_id);
    return;
  }

  ScopedDevice guard(device_id);
  auto state = std::make_unique<LayerState>();
  state->layer_idx = layer_idx;
  state->experts = experts;
  state->ranks = ranks;
  state->device_id = device_id;

  uint64_t* counts = nullptr;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&counts), kCountBytes * experts));
  CUDA_CHECK(cudaMemset(counts, 0, kCountBytes * experts));
  state->device_counts.reset(counts);
  if (tp_comm_ != nullptr) {
    uint64_t* sum = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&sum), kCountBytes * experts));
    CUDA_CHECK(cudaMemset(sum, 0, kCountBytes * experts));
    state->device_sum.reset(sum);
  }
  uint64_t* host_counts = nullptr;
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_counts), kCountBytes * experts, cudaHostAllocDefault));
  memset(host_counts, 0, kCountBytes * experts);
  state->host_counts.reset(host_counts);
  state->previous = std::make_unique<int64_t[]>(experts);
  state->rank_load.assign(ranks, 0);

  if (snapshot_stream_ == nullptr) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&snapshot_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&snapshot_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&snapshot_done_, cudaEventDisableTiming));
    if (tp_comm_ != nullptr) {
      CUDA_CHECK(cudaEventCreateWithFlags(&aggregate_ready_, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&aggregate_done_, cudaEventDisableTiming));
    }
  }

  // The lowest layer is reached first every step, so it issues the per-step collective.
  if (trigger_layer_idx_ < 0 || layer_idx < trigger_layer_idx_) trigger_layer_idx_ = layer_idx;
  max_ranks_ = std::max(max_ranks_, ranks);
  registered_.push_back(state.get());
  layers_[layer_idx].store(state.release(), std::memory_order_release);
}

void ExpertLoadMonitor::BeginForward(int layer_idx, Stream& compute_stream, Stream& aggregate_stream) {
  sealed_.store(true, std::memory_order_release);
  // Every rank that records must issue the same collectives in the same order,
  // including ranks whose chunk holds no real token in this forward and even if disabled_ is set.
  if (tp_comm_ == nullptr) return;
  if (layer_idx != trigger_layer_idx_) return;
  RotateAggregate(compute_stream, aggregate_stream);
}

void ExpertLoadMonitor::Record(int layer_idx, const int32_t* ids, int routes, Stream& stream) {
  sealed_.store(true, std::memory_order_release);
  if (disabled_.load(std::memory_order_relaxed) || layer_idx < 0 || layer_idx >= kMaxLayers) return;
  LayerState* state = layers_[layer_idx].load(std::memory_order_acquire);
  if (state == nullptr) return;

  // The only forward-path cost: one atomicAdd per route, nothing synchronized.
  if (ids != nullptr && routes > 0) {
    CudaOk(InvokeExpertLoadCount(ids, routes, state->experts, state->device_counts.get(), stream.Get()),
           "ExpertLoadCountKernel launch");
  }

  if (!reporter_) return;

  std::lock_guard<std::mutex> lock(state_mutex_);
  if (disabled_.load(std::memory_order_relaxed)) return;
  const auto now = std::chrono::steady_clock::now();
  if (first_record_) {
    first_record_ = false;
    next_report_ = now + std::chrono::milliseconds(config_.report_interval_ms);
    return;
  }
  if (now < next_report_) return;
  next_report_ = now + std::chrono::milliseconds(config_.report_interval_ms);
  Report(stream);
}

void ExpertLoadMonitor::RotateAggregate(Stream& compute_stream, Stream& aggregate_stream) {
  if (registered_.empty()) return;
  LayerState* state = registered_[rotate_seq_.fetch_add(1, std::memory_order_relaxed) % registered_.size()];
  ScopedDevice guard(state->device_id);
  const cudaStream_t compute = compute_stream.Get();
  const cudaStream_t aggregate = aggregate_stream.Get();

  // The counting kernels are on the compute stream, the collective on the
  // communicator's TP all-reduce stream, so order them explicitly.
  // Keep issuing ncclAllReduce even if an event call fails (disabled_ becomes true) so
  // collective participation stays aligned across all ranks on tp_comm_.
  if (CudaOk(cudaEventRecord(aggregate_ready_, compute), "cudaEventRecord(aggregate_ready)")) {
    CudaOk(cudaStreamWaitEvent(aggregate, aggregate_ready_, 0), "cudaStreamWaitEvent(aggregate_ready)");
  }

  const ncclResult_t status =
      ncclAllReduce(state->device_counts.get(), state->device_sum.get(), state->experts, ncclUint64, ncclSum,
                    tp_comm_, aggregate);
  if (status != ncclSuccess) {
    // Never throw from the forward path; this layer stays local-only until the next rotation.
    KLLM_LOG_ERROR << fmt::format("ExpertLoadMonitor: ncclAllReduce failed for layer {}: {}", state->layer_idx,
                                  ncclGetErrorString(status));
    return;
  }
  CudaOk(cudaEventRecord(aggregate_done_, aggregate), "cudaEventRecord(aggregate_done)");
}

void ExpertLoadMonitor::Report(Stream& stream) {
  if (registered_.empty()) return;
  ScopedDevice guard(registered_.front()->device_id);

  if (snapshot_pending_) {
    const cudaError_t status = cudaEventQuery(snapshot_done_);
    if (status == cudaErrorNotReady) {
      // The previous copy has not finished; drop this sample rather than wait.
      return;
    }
    if (!CudaOk(status, "cudaEventQuery(snapshot_done)")) return;
    ConsumeSnapshot();
    snapshot_pending_ = false;
  }
  IssueSnapshot(stream);
}

void ExpertLoadMonitor::IssueSnapshot(Stream& stream) {
  // Order the copy after this forward's counting kernel and the rotations issued
  // so far; otherwise the snapshot stream could read the histogram mid-update.
  if (!CudaOk(cudaEventRecord(snapshot_ready_, stream.Get()), "cudaEventRecord(snapshot_ready)")) return;
  if (!CudaOk(cudaStreamWaitEvent(snapshot_stream_, snapshot_ready_, 0), "cudaStreamWaitEvent(snapshot_ready)")) {
    return;
  }
  if (tp_comm_ != nullptr) {
    // The TP-group sum may be running on the communicator's own stream.
    if (!CudaOk(cudaStreamWaitEvent(snapshot_stream_, aggregate_done_, 0),
                "cudaStreamWaitEvent(aggregate_done)")) {
      return;
    }
  }
  for (LayerState* state : registered_) {
    const uint64_t* source = state->device_sum != nullptr ? state->device_sum.get() : state->device_counts.get();
    if (!CudaOk(cudaMemcpyAsync(state->host_counts.get(), source, kCountBytes * state->experts,
                                cudaMemcpyDeviceToHost, snapshot_stream_),
                "cudaMemcpyAsync(host_counts)")) {
      return;
    }
  }
  if (!CudaOk(cudaEventRecord(snapshot_done_, snapshot_stream_), "cudaEventRecord(snapshot_done)")) return;
  snapshot_pending_ = true;
}

void ExpertLoadMonitor::ConsumeSnapshot() {
  rank_total_.assign(max_ranks_, 0);
  int64_t routes_all = 0;
  double topn_share_weighted = 0.0;
  double worst_max_rank_share = 0.0;
  int worst_layer = -1;

  for (LayerState* state : registered_) {
    const int experts = state->experts;
    const int ranks = state->ranks;
    std::fill(state->rank_load.begin(), state->rank_load.end(), 0);

    const ExpertLoadLayerStats stats =
        ComputeExpertLoadLayerStats(state->host_counts.get(), state->previous.get(), experts, ranks, config_.top_n,
                                    state->rank_load.data(), experts_sorted_);
    if (stats.total <= 0) continue;
    // The first non-zero snapshot establishes the baseline so startup accumulation is not
    // reported as a single-period spike.
    if (!state->baseline_done) {
      state->baseline_done = true;
      continue;
    }

    for (int r = 0; r < ranks; ++r) rank_total_[r] += state->rank_load[r];
    if (stats.max_rank_share > worst_max_rank_share) {
      worst_max_rank_share = stats.max_rank_share;
      worst_layer = state->layer_idx;
    }
    topn_share_weighted += stats.topn_share * static_cast<double>(stats.total);
    routes_all += stats.total;

    // One instrument per layer: series count is bounded by the model, not experts x layers.
    if (config_.report_layer_details && max_ranks_ > 1) {
      REPORT_METRIC("ep_layer_max_rank_share_" + std::to_string(state->layer_idx), stats.max_rank_share);
    }
  }

  if (routes_all <= 0 || max_ranks_ <= 0) return;

  double max_rank_share = 1.0;
  if (max_ranks_ > 1) {
    int64_t max_rank = 0;
    for (int r = 0; r < max_ranks_; ++r) max_rank = std::max(max_rank, rank_total_[r]);
    const double mean_rank = static_cast<double>(routes_all) / max_ranks_;
    for (int r = 0; r < max_ranks_; ++r) {
      REPORT_METRIC("ep_rank_load_ratio_" + std::to_string(r),
                    mean_rank > 0.0 ? static_cast<double>(rank_total_[r]) / mean_rank : 0.0);
    }
    max_rank_share = static_cast<double>(max_rank) / static_cast<double>(routes_all);
    REPORT_METRIC("ep_max_rank_share", max_rank_share);
    REPORT_METRIC("ep_worst_layer_max_rank_share", worst_max_rank_share);
  }
  // Expert-level, independent of how experts are sharded across ranks.
  REPORT_METRIC("ep_hot_experts_share", topn_share_weighted / static_cast<double>(routes_all));
  REPORT_COUNTER("moe_routes_total", routes_all);

  KLLM_LOG_DEBUG << fmt::format(
      "ExpertLoadMonitor: routes={} max_rank_share={:.4f} hot_share={:.4f} worst_layer={} (share={:.4f})",
      routes_all, max_rank_share, topn_share_weighted / static_cast<double>(routes_all), worst_layer,
      worst_max_rank_share);
}

bool ExpertLoadMonitor::CudaOk(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return true;
  bool expected = false;
  if (disabled_.compare_exchange_strong(expected, true)) {
    KLLM_LOG_WARNING << fmt::format("ExpertLoadMonitor disabled after {} failed: {} ({}); no further metrics "
                                    "will be reported.",
                                    what, cudaGetErrorString(status), static_cast<int>(status));
  }
  return false;
}

}  // namespace ksana_llm
