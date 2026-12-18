/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "batch_scheduler/schedule_processor_interface.h"
#include "configure/environment.h"
#include "runtime/cost_table.h"
#include "utils/status.h"

namespace ksana_llm {

// Profiles fixed batches with a shared cached prefix + one prompt query and fresh MTP drafts, using median wall time
// of five runs after a separate untimed prefix warmup. Includes scheduling, target sampling, and the fixed draft pass.
// With SWA encoder replay, a zero-length prefix avoids replay and provides a short-context cost proxy.
// The measured (B, X) surface approximates workload cost; it is not a kernel-only timer.
class WarmupCostProfiler {
 public:
  void Init(std::shared_ptr<ScheduleProcessorInterface> schedule_processor, std::shared_ptr<Environment> env);

  Status Profile();

  const CostTable& GetCostTable() const { return cost_table_; }

 private:
  struct BatchRunResult {
    int64_t elapsed_ns = 0;
    bool prefix_cached = false;
  };

  std::vector<size_t> BuildBatchSizes() const;

  Status RunBatch(size_t batch_size, size_t total_decode_tokens, bool warmup, BatchRunResult& result);

  Status WarmupPrefix();

  Status ProfileOnePoint(size_t batch_size, size_t total_decode_tokens);

  // Only recover a majority-slow median after five independent steady-band
  // observations. Never substitute a single fast sample for a measured cost.
  static bool NeedsTimingRecovery(const std::vector<int64_t>& samples);
  static bool SteadyTimingMedian(const std::vector<int64_t>& samples, size_t rounds, int64_t& median);
  bool timing_recovery_enabled_ = false;

  std::shared_ptr<ScheduleProcessorInterface> schedule_processor_;
  std::shared_ptr<Environment> env_;
  size_t prefix_token_len_ = 0;
  size_t expected_prefix_hit_tokens_ = 0;
  size_t max_batch_size_ = 0;
  size_t max_step_token_num_ = 0;
  size_t max_decode_tokens_per_req_ = 0;
  size_t block_token_num_ = 0;
  size_t next_tail_id_ = 10000;
  CostTable cost_table_;
};

}  // namespace ksana_llm
