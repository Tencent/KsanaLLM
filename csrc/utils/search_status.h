// Copyright 2025 Tencent Inc.  All rights reserved.
#pragma once

#include <fmt/format.h>
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Forward declaration — KernelMeta is defined in humming launcher headers.
// Declared at global scope (NOT inside namespace ksana_llm) so it resolves to
// ::llm_kernels::nvidia::humming::KernelMeta. Placing it inside ksana_llm would
// create ksana_llm::llm_kernels, shadowing the global llm_kernels namespace and
// breaking all existing references to llm_kernels::nvidia::... within ksana_llm.
namespace llm_kernels {
namespace nvidia {
namespace humming {
struct KernelMeta;
}  // namespace humming
}  // namespace nvidia
}  // namespace llm_kernels

namespace ksana_llm {

class CutlassSearchStatus {
 public:
  bool IsCutlassScheduleContain(size_t n, size_t k) {
    auto it1 = cutlass_schedule_cache.find(n);
    if (it1 != cutlass_schedule_cache.end()) {
      auto it2 = it1->second.find(k);
      if (it2 != it1->second.end()) {
        return true;
      }
    }
    return false;
  }

  bool IsCutlassWorkspaceContain(size_t m, size_t n, size_t k) {
    std::string index_str = fmt::format("({},{},{})", m, n, k);
    auto it = cutlass_workspace_cache.find(index_str);
    if (it != cutlass_workspace_cache.end()) {
      return true;
    }
    return false;
  }

  void AddCutlassSchedule(size_t n, size_t k, std::vector<size_t> best) { cutlass_schedule_cache[n][k] = best; }

  void AddCutlassWorkspace(size_t m, size_t n, size_t k, size_t ws) {
    std::string index_str = fmt::format("({},{},{})", m, n, k);
    cutlass_workspace_cache[index_str] = ws;
  }

  std::vector<size_t>& GetCutlassSchedule(size_t n, size_t k) { return cutlass_schedule_cache[n][k]; }

  size_t GetCutlassWorkspace(size_t m, size_t n, size_t k) {
    std::string index_str = fmt::format("({},{},{})", m, n, k);
    return cutlass_workspace_cache[index_str];
  }

  void ClearCutlassSchedule() { cutlass_schedule_cache.clear(); }

  void ClearCutlassWorkspace() { cutlass_workspace_cache.clear(); }

 private:
  std::unordered_map<size_t, std::unordered_map<size_t, std::vector<size_t>>> cutlass_schedule_cache;
  std::unordered_map<std::string, size_t> cutlass_workspace_cache;
};

class MacheteSearchStatus {
 public:
  bool IsMacheteScheduleContain(size_t n, size_t k) {
    auto it1 = machete_schedule_cache.find(n);
    if (it1 != machete_schedule_cache.end()) {
      auto it2 = it1->second.find(k);
      if (it2 != it1->second.end()) {
        return true;
      }
    }
    return false;
  }

  bool IsMacheteWorkspaceContain(size_t m, size_t n, size_t k) {
    std::string index_str = fmt::format("({},{},{})", m, n, k);
    auto it = machete_workspace_cache.find(index_str);
    if (it != machete_workspace_cache.end()) {
      return true;
    }
    return false;
  }

  void AddMacheteSchedule(size_t n, size_t k, std::vector<std::string> best) { machete_schedule_cache[n][k] = best; }

  void AddMacheteWorkspace(size_t m, size_t n, size_t k, size_t ws) {
    std::string index_str = fmt::format("({},{},{})", m, n, k);
    machete_workspace_cache[index_str] = ws;
  }

  std::vector<std::string>& GetMacheteSchedule(size_t n, size_t k) { return machete_schedule_cache[n][k]; }

  size_t GetMacheteWorkspace(size_t m, size_t n, size_t k) {
    std::string index_str = fmt::format("({},{},{})", m, n, k);
    return machete_workspace_cache[index_str];
  }

  void ClearMacheteSchedule() { machete_schedule_cache.clear(); }

  void ClearMacheteWorkspace() { machete_workspace_cache.clear(); }

 private:
  std::unordered_map<size_t, std::unordered_map<size_t, std::vector<std::string>>> machete_schedule_cache;
  std::unordered_map<std::string, size_t> machete_workspace_cache;
};

class CutlassMoeSearchStatus {
 public:
  bool IsCutlassMoeScheduleContain(size_t s1, size_t s2, size_t s3, size_t s4) {
    std::string key = fmt::format("({},{},{},{})", s1, s2, s3, s4);
    auto it = cutlass_moe_schedule_cache.find(key);
    return it != cutlass_moe_schedule_cache.end();
  }

  void AddCutlassMoeSchedule(size_t s1, size_t s2, size_t s3, size_t s4, std::vector<std::vector<int64_t>> val) {
    std::string key = fmt::format("({},{},{},{})", s1, s2, s3, s4);
    cutlass_moe_schedule_cache[key] = val;
  }

  std::vector<std::vector<int64_t>>& GetCutlassMoeSchedule(size_t s1, size_t s2, size_t s3, size_t s4) {
    std::string key = fmt::format("({},{},{},{})", s1, s2, s3, s4);
    auto it = cutlass_moe_schedule_cache.find(key);
    return it->second;
  }

  void ClearCutlassMoeSchedule() { cutlass_moe_schedule_cache.clear(); }

 private:
  std::unordered_map<std::string, std::vector<std::vector<int64_t>>> cutlass_moe_schedule_cache;
};

class HummingMoeSearchStatus {
 public:
  // A profiled schedule: parallel arrays of size_m → best KernelMeta*.
  // size_ms is sorted ascending. To add search points, just push to both vectors.
  // attempted_buckets records the raw bucket size_m values that were actually
  // profiled (regardless of whether a kernel was selected), used to verify
  // search completeness — a self-consistent but partial schedule must not be
  // treated as a complete search result.
  struct ProfiledSchedule {
    std::vector<int64_t> size_ms;
    std::vector<const llm_kernels::nvidia::humming::KernelMeta*> metas;
    std::vector<int> block_ms;  // parallel to metas: block_m of each profiled kernel (for tile-waste calc)
    std::vector<int64_t> attempted_buckets;  // raw bucket values attempted (completeness evidence)
  };

  using Schedule = std::shared_ptr<const ProfiledSchedule>;

  // The caller supplies the SAME canonical identity used by the file cache.
  // Handles held by layers remain valid across regeneration/clear.
  Schedule Find(const std::string& key, bool regenerate = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    ObserveRegenerate(regenerate);
    auto it = humming_moe_schedule_cache_.find(key);
    return it == humming_moe_schedule_cache_.end() ? nullptr : it->second;
  }

  Schedule Store(const std::string& key, ProfiledSchedule schedule, bool regenerate = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    ObserveRegenerate(regenerate);
    auto handle = std::make_shared<const ProfiledSchedule>(std::move(schedule));
    humming_moe_schedule_cache_[key] = handle;
    return handle;
  }

  uint64_t RegenerationEpoch(bool regenerate) {
    std::lock_guard<std::mutex> lock(mutex_);
    ObserveRegenerate(regenerate);
    return regeneration_epoch_;
  }

  // Lookup on an immutable, layer-bound table: no hashing or global lock in Forward.
  static const llm_kernels::nvidia::humming::KernelMeta* GetProfiledMeta(const Schedule& schedule, int64_t size_m) {
    if (!schedule) return nullptr;
    const auto& sched = *schedule;
    if (sched.size_ms.empty()) return nullptr;
    // Right-align: find smallest profiled size_m >= requested
    auto idx_it = std::lower_bound(sched.size_ms.begin(), sched.size_ms.end(), size_m);
    size_t idx;
    if (idx_it != sched.size_ms.end()) {
      idx = static_cast<size_t>(std::distance(sched.size_ms.begin(), idx_it));
    } else {
      return sched.metas.back();  // requested > max → use largest
    }
    // Tile-waste-aware: if right-aligned kernel has >25% padding waste at actual M,
    // check the next-lower bucket. Pick whichever has less waste.
    // This corrects the right-align bias toward larger block_m kernels that waste
    // more on padding at the actual (smaller) M.
    if (idx < sched.block_ms.size() && sched.block_ms[idx] > 0 && size_m > 0) {
      int64_t block_m_right = sched.block_ms[idx];
      int64_t padded_right = ((size_m + block_m_right - 1) / block_m_right) * block_m_right;
      double waste_right = static_cast<double>(padded_right - size_m) / static_cast<double>(size_m);
      if (waste_right > 0.25 && idx > 0 && (idx - 1) < sched.block_ms.size() && sched.block_ms[idx - 1] > 0) {
        int64_t block_m_left = sched.block_ms[idx - 1];
        int64_t padded_left = ((size_m + block_m_left - 1) / block_m_left) * block_m_left;
        double waste_left = static_cast<double>(padded_left - size_m) / static_cast<double>(size_m);
        // Prefer left only if it has meaningfully less waste (>5pp difference)
        if (waste_left < waste_right - 0.05) {
          return sched.metas[idx - 1];
        }
      }
    }
    return sched.metas[idx];
  }

  void ClearHummingMoeSchedule() {
    std::lock_guard<std::mutex> lock(mutex_);
    humming_moe_schedule_cache_.clear();
  }

 private:
  void ObserveRegenerate(bool regenerate) {
    // Regenerate once per problem in each enabled epoch, then reuse the new
    // result across layers. A later off->on transition starts another epoch.
    if (regenerate && !regenerate_) {
      ++regeneration_epoch_;
      humming_moe_schedule_cache_.clear();
    }
    regenerate_ = regenerate;
  }
  std::mutex mutex_;
  bool regenerate_ = false;
  uint64_t regeneration_epoch_ = 0;
  std::unordered_map<std::string, Schedule> humming_moe_schedule_cache_;
};

}  // namespace ksana_llm
