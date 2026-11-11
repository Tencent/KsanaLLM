/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "utils/status.h"

namespace ksana_llm {

// Startup-profiled step latency. Batch-conditioned rows keep the draft-pass
// cost fixed while comparing target-query budgets. Legacy X-only tables remain
// usable by old callers and tests.
class CostTable {
 public:
  Status PutEncoded(size_t key, int64_t elapsed_ns) {
    const size_t batch = key >> kBatchShift;
    const size_t tokens = key & UINT32_MAX;
    if (batch > UINT32_MAX || tokens == 0 || tokens < batch) {
      return Status(RET_INVALID_ARGUMENT, "Invalid DSpark cost batch/query shape");
    }
    if (elapsed_ns <= 0) {
      return Status(RET_INVALID_ARGUMENT, "DSpark cost latency must be positive");
    }
    values_[key] = elapsed_ns;
    if (batch != 0) batch_curves_[batch][tokens] = elapsed_ns;
    return Status();
  }
  Status Put(size_t batch, size_t tokens, int64_t elapsed_ns) {
    if (batch == 0 || batch > UINT32_MAX || tokens > UINT32_MAX || tokens < batch) {
      return Status(RET_INVALID_ARGUMENT, "Invalid DSpark cost batch/query shape");
    }
    return PutEncoded((batch << kBatchShift) | tokens, elapsed_ns);
  }
  bool Get(size_t tokens, int64_t& elapsed_ns) const {
    auto it = values_.find(tokens);
    if (it == values_.end()) return false;
    elapsed_ns = it->second;
    return true;
  }
  bool Empty() const { return values_.empty(); }
  const std::map<size_t, int64_t>& Values() const { return values_; }

  bool Get(size_t batch, size_t tokens, int64_t& elapsed_ns) const {
    if (batch == 0 || batch > UINT32_MAX || tokens > UINT32_MAX || tokens < batch) return false;
    if (batch_curves_.empty()) return Get(tokens, elapsed_ns);
    auto upper = batch_curves_.lower_bound(batch);
    if (upper == batch_curves_.end()) return false;
    if (upper->first == batch) return Interpolate(upper->second, tokens, 1, elapsed_ns);
    if (upper == batch_curves_.begin()) return false;
    const auto lower = std::prev(upper);
    // Preserve queries/request while interpolating between profiled batch rows.
    int64_t lo_ns = 0, hi_ns = 0;
    if (!Interpolate(lower->second, static_cast<uint64_t>(lower->first) * tokens, batch, lo_ns) ||
        !Interpolate(upper->second, static_cast<uint64_t>(upper->first) * tokens, batch, hi_ns))
      return false;
    elapsed_ns = lo_ns + std::llround(static_cast<long double>(hi_ns - lo_ns) * (batch - lower->first) /
                                      (upper->first - lower->first));
    return elapsed_ns > 0;
  }

 private:
  static_assert(sizeof(size_t) >= 8, "DSpark cost shapes require 64-bit size_t");
  // Retain the existing IPC key/value wire format; batch=0 denotes a legacy key.
  static constexpr size_t kBatchShift = 32;
  // Keep token coordinates as numerator/denominator so rounding cannot move an
  // exact endpoint outside the curve. Products of validated 32-bit shapes fit uint64_t.
  static bool Interpolate(const std::map<size_t, int64_t>& curve, uint64_t numerator, size_t denominator, int64_t& ns) {
    const uint64_t tokens = numerator / denominator;
    const uint64_t remainder = numerator % denominator;
    auto upper = curve.lower_bound(static_cast<size_t>(tokens + (remainder != 0)));
    if (upper == curve.end()) return false;
    if (remainder == 0 && upper->first == tokens) {
      ns = upper->second;
      return ns > 0;
    }
    if (upper == curve.begin()) return false;
    const auto lower = std::prev(upper);
    const uint64_t offset = numerator - static_cast<uint64_t>(lower->first) * denominator;
    const uint64_t span = static_cast<uint64_t>(upper->first - lower->first) * denominator;
    ns = lower->second + std::llround(static_cast<long double>(upper->second - lower->second) * offset / span);
    return ns > 0;
  }
  std::map<size_t, int64_t> values_;
  std::map<size_t, std::map<size_t, int64_t>> batch_curves_;
};

// Publish a complete immutable snapshot. IPC may deliver while postprocess runs.
class DSparkCostTableStore {
 public:
  static void Publish(CostTable table) {
    auto snapshot = std::make_shared<const CostTable>(std::move(table));
    {
      std::lock_guard<std::mutex> lock(mutex_);
      table_.swap(snapshot);
    }
    // Release the old snapshot after unlocking, since destroying a large table can be expensive.
  }
  static std::shared_ptr<const CostTable> Get() {
    std::lock_guard<std::mutex> lock(mutex_);
    return table_;
  }

 private:
  inline static std::mutex mutex_;
  inline static std::shared_ptr<const CostTable> table_ = std::make_shared<const CostTable>();
};

}  // namespace ksana_llm
