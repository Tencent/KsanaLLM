/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>
#include <nccl.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "device/device_utils.h"

namespace ksana_llm {

// Only constructed when setting.expert_load_monitor.enable is true.
struct ExpertLoadMonitorConfig {
  // A slow snapshot copy drops that sample instead of stalling the forward path.
  uint64_t report_interval_ms = 1000;
  // Hottest logical experts in the skew metric; clamped to the expert count.
  int32_t top_n = 32;
  // Emit per-layer ep_layer_max_rank_share_<layer> series; off by default to keep series count small.
  bool report_layer_details = false;
};

// Lets LayerState own its buffers with unique_ptr.
struct CudaFreeDeleter {
  void operator()(void* ptr) const {
    if (ptr != nullptr) cudaFree(ptr);
  }
};

struct CudaFreeHostDeleter {
  void operator()(void* ptr) const {
    if (ptr != nullptr) cudaFreeHost(ptr);
  }
};

// Counts logical routes per expert and layer in global expert space (before any
// EPLB remap or DeepEP dispatch) and exports EP metrics via the profiler.
// Token-parallel MoE: each TP rank counts its slice, the node sums one layer per
// forward with a rotating ncclAllReduce, and each node reports its own series.
// Forward-path cost is one atomicAdd per route; state_mutex_ guards reporting.
class ExpertLoadMonitor {
 public:
  // Shared because layers hold it as a member; the instance lives for the process lifetime.
  static std::shared_ptr<ExpertLoadMonitor> GetInstance();

  // Idempotent; first call wins. tp_comm is the node-local communicator used to
  // sum token-parallel shards (nullptr disables aggregation).
  void Configure(const ExpertLoadMonitorConfig& config, ncclComm_t tp_comm, bool reporter, int rank,
                 bool is_token_parallel = false);

  // Allocates layer_idx's histogram on device_id. Every recording rank must
  // register the same layer set and order before the first BeginForward() / Record().
  void RegisterLayer(int layer_idx, int experts, int ranks, int device_id);

  // Once per MoE forward. Only the lowest registered layer issues the rotating
  // TP-group sum, so it costs one all-reduce per step, not per layer. It must run
  // on the stream tp_comm's TP all-reduce uses (NCCL needs one collective order).
  void BeginForward(int layer_idx, Stream& compute_stream, Stream& aggregate_stream);

  // Adds this forward's routes to layer_idx's cumulative histogram. `routes` must
  // exclude padding tokens.
  void Record(int layer_idx, const int32_t* ids, int routes, Stream& stream);

 private:
  static constexpr int kMaxLayers = 512;

  struct LayerState {
    int layer_idx = -1;
    int experts = 0;
    int ranks = 0;
    int device_id = 0;
    std::unique_ptr<uint64_t, CudaFreeDeleter> device_counts;  // [experts], this rank's cumulative counts
    std::unique_ptr<uint64_t, CudaFreeDeleter> device_sum;     // [experts], TP-group sum (null without aggregation)
    std::unique_ptr<uint64_t, CudaFreeHostDeleter> host_counts;  // pinned, last snapshot
    std::unique_ptr<int64_t[]> previous;                         // [experts], host
    std::vector<int64_t> rank_load;                              // [ranks], host
    bool baseline_done = false;                                  // first non-zero snapshot establishes baseline
  };

  ExpertLoadMonitor() = default;

  void Report(Stream& stream);
  // Sums one layer's histogram across the node's TP group, round-robin over
  // layers; the layer choice depends only on the step count, keeping ranks aligned.
  void RotateAggregate(Stream& compute_stream, Stream& aggregate_stream);
  void ConsumeSnapshot();
  void IssueSnapshot(Stream& stream);

  // Forward-path CUDA calls must never abort inference: on the first failure the
  // monitor logs once and disables itself.
  bool CudaOk(cudaError_t status, const char* what);

  std::mutex register_mutex_;  // init only
  std::mutex state_mutex_;     // guards the report path below
  ExpertLoadMonitorConfig config_;
  bool configured_ = false;
  ncclComm_t tp_comm_ = nullptr;
  bool reporter_ = true;
  int rank_ = 0;
  std::atomic<size_t> rotate_seq_{0};
  bool first_record_ = true;
  std::atomic<bool> sealed_{false};
  std::atomic<bool> disabled_{false};
  std::atomic<LayerState*> layers_[kMaxLayers] = {};
  std::vector<LayerState*> registered_;
  // Lowest registered layer: the only one that issues the per-step collective.
  int trigger_layer_idx_ = -1;
  // Largest EP group size across registered layers, sizes the per-rank totals.
  int max_ranks_ = 0;
  std::chrono::steady_clock::time_point next_report_;

  cudaStream_t snapshot_stream_ = nullptr;
  cudaEvent_t snapshot_ready_ = nullptr;
  cudaEvent_t snapshot_done_ = nullptr;
  cudaEvent_t aggregate_ready_ = nullptr;
  cudaEvent_t aggregate_done_ = nullptr;
  bool snapshot_pending_ = false;
  std::vector<int64_t> rank_total_;
  std::vector<std::pair<int64_t, int>> experts_sorted_;
};

// Launches the counting kernel and returns its status; exposed for the CUDA TU.
cudaError_t InvokeExpertLoadCount(const int32_t* ids, int routes, int experts, uint64_t* counts,
                                  cudaStream_t stream);

}  // namespace ksana_llm
