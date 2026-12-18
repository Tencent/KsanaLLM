/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#include "csrc/utils/search_status.h"

namespace ksana_llm {

// Parameters identifying one humming MoE GEMM search problem.
// Key-identity fields (n/k/e/dt/gt/top_k/size_m_multiplier/ep_size/using_deepep/
// gpu_name/sm_count + the candidate kernel set passed alongside) determine the
// cache key.
// Measurement policy/settings and the canonical bucket set also participate.
// Rank, cc (display only) and parallel_group_key are excluded from persistent identity.
struct HummingSearchIdentity {
  // Key identity
  int64_t n = 0;
  int64_t k = 0;
  int64_t e = 0;
  int dt = 0;  // llm_kernels::nvidia::humming::ComputeDtype as int
  int gt = 0;  // llm_kernels::nvidia::humming::GemmType as int
  int64_t top_k = 1;
  int64_t size_m_multiplier = 1;
  int64_t ep_size = 1;  // global_expert_para_size_
  bool using_deepep = false;
  // Hardware identity (heuristic class is chosen by GPU name; stream-K scheduling
  // scales with SM count — same-name-candidates GPUs with different SM counts must
  // not share a cache entry)
  std::string gpu_name;
  int sm_count = 0;
  // Versioned measurement policy. Quantities below also participate in identity.
  std::string measurement_policy;

  size_t profile_iters = 0;
  size_t warmup_iters = 0;
  size_t m_thresh1 = 0;
  // Diagnostics / coordination only, deliberately excluded from persistent identity.
  int rank = 0;
  std::string cc;
  // Existing NCCL unique ID bytes, supplied internally by the device context.
  std::string parallel_group_key;
};

using HummingSearchCacheKeyParams = HummingSearchIdentity;

// Launch-scoped filesystem rendezvous for one cooperative search.
// Files below this directory are transient coordination artifacts; the final
// schedules are still written through HummingMoeSearchCache::Save using the
// existing persistent-cache format and paths.
struct HummingMultirankSessionLease;

struct HummingMultirankSearchSession {
  std::string generation;
  std::string directory;
  int world_size = 1;
  // Shared copies keep the rank active until its last session handle is released.
  std::shared_ptr<HummingMultirankSessionLease> lease;
};

// File-level cross-process cache for humming MoE operator-search results.
// Pure logic, no CUDA runtime dependency (candidates passed in by caller, e.g.
// from GetHummingKernelCandidates). Any failure degrades to a miss / skipped
// save — never affects correctness.
class HummingMoeSearchCache {
 public:
  using KernelCandidates = std::vector<const llm_kernels::nvidia::humming::KernelMeta*>;

  // v4 includes the actual JIT source key in each variant. Search policy /
  // bucket / measurement changes are independently versioned in cache identity.
  // Bump when schedule serialization changes. v3: payload now carries attempted_buckets (the raw
  // bucket size_m values that were profiled) so that a self-consistent but
  // partial schedule is rejected as incomplete rather than silently adopted.
  // v2: schedule entries carry the full kernel variant identity (block shape
  // + num_stages + num_ctas_per_sm + tma/stream-K/warp-spec flags). v1 stored
  // only the mangled symbol, which is SHARED by all tuning variants of a kernel
  // (those parameters are not part of the symbol), so a loaded schedule
  // silently swapped the profiled-best variant for an arbitrary sibling — a
  // pure-perf corruption that passed every consistency check. v1/v2/v3 files must
  // never load under v4 (v3 lacks compiled-source identity).
  static constexpr int kSearchCacheFormatVersion = 4;

  // cache_dir empty → $KSANA_HUMMING_KERNEL_PATH (or ~/.cache/KsanaLLM/humming_kernel_files)
  // + "/humming_search_cache". Explicit dir is used by unit tests.
  explicit HummingMoeSearchCache(const std::string& cache_dir = "");

  // Deterministic cache key: sha256 hex over canonical key material built from
  // key-identity params plus the sorted full-variant-identity list of
  // candidates (symbol + tuning parameters — the symbol alone is ambiguous
  // across variants). Candidates must be the filtered set for THIS problem
  // (see GetHummingKernelCandidates) — this class does not filter by shape
  // itself.
  static std::string ComputeCacheKey(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates);

  // File path: {cache_dir}/humming_search_{key16}_n{n}_k{k}_rank{rank}.json
  std::string CacheFilePath(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates) const;

  // Load + full validation chain. On success fills out_schedule (metas resolved
  // by EXACT variant identity among candidates — symbol + tuning parameters —
  // never an arbitrary same-symbol sibling; valid as long as the underlying
  // kernel table lives). Returns false on any failure; never throws.
  bool TryLoad(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
               HummingMoeSearchStatus::ProfiledSchedule& out_schedule) const;

  // Read a complete persistent schedule before starting multirank rendezvous.
  // Prefer this rank's file, then try peers' files in the same cache directory.
  // Only nonempty schedules count as hits; no coordination files are written.
  bool TryLoadAnyRank(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates, int world_size,
                      HummingMoeSearchStatus::ProfiledSchedule& out_schedule, int& source_rank) const;

  // Atomically write the cache file (unique mkstemp + fsync + rename).
  // Returns false on any failure (disabled / unwritable dir / io error).
  bool Save(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
            const HummingMoeSearchStatus::ProfiledSchedule& schedule) const;

  // Reuse the existing node communication group's opaque key for rendezvous.
  // No extra launch ID or environment configuration. Advisory locks protect
  // live participants; the last completed rank reclaims transient files.
  // An uninitialized communication group uses safe local-search fallback.
  // Completed persistent tables remain reusable across communication groups.
  bool StartOrJoinMultirankSession(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                   int world_size, std::chrono::milliseconds timeout,
                                   HummingMultirankSearchSession& out_session) const;

  // Publish this cold rank's arrival marker. Warm ranks publish a complete
  // session result instead; waits consume that result without requiring arrival.
  bool PublishMultirankCacheStatus(const HummingMultirankSearchSession& session,
                                   const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates) const;
  // Wait until every rank has published its arrival marker. Returns true when
  // all status files are present or a completed result is found, false on timeout.
  bool WaitForMultirankCacheStatuses(const HummingMultirankSearchSession& session,
                                     const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                     std::chrono::milliseconds timeout,
                                     HummingMoeSearchStatus::ProfiledSchedule* completed = nullptr) const;

  // Publish/load the partial schedules produced by snake-distributed bucket
  // search. Collect returns false on timeout but preserves every valid shard
  // already loaded so the caller can profile only the missing owners.
  bool PublishMultirankShard(const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
                             const KernelCandidates& candidates,
                             const HummingMoeSearchStatus::ProfiledSchedule& shard) const;
  bool CollectMultirankShards(const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
                              const KernelCandidates& candidates, std::chrono::milliseconds timeout,
                              std::vector<HummingMoeSearchStatus::ProfiledSchedule>& shards, std::vector<bool>& present,
                              HummingMoeSearchStatus::ProfiledSchedule* completed = nullptr) const;

  // Publish/consume a COMPLETE result in this launch only. Ignore regenerate
  // for these files: they are results generated/adopted in the current epoch.
  bool PublishSessionResult(const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
                            const KernelCandidates& candidates,
                            const HummingMoeSearchStatus::ProfiledSchedule& schedule) const;
  bool TryLoadSessionResult(const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
                            const KernelCandidates& candidates,
                            HummingMoeSearchStatus::ProfiledSchedule& schedule) const;

  // HUMMING_SEARCH_CACHE=0 → TryLoad and Save are no-ops. Read per call (not cached).
  static bool Enabled();
  // HUMMING_SEARCH_REGENERATE=1 → TryLoad is a no-op (always re-search); Save overwrites.
  static bool Regenerate();

  // SHA256 of a byte string as 64-char lowercase hex. Public for tests.
  static std::string Sha256Hex(const std::string& data);

 private:
  bool TryLoadImpl(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                   HummingMoeSearchStatus::ProfiledSchedule& out_schedule, bool honor_regenerate) const;
  std::string cache_dir_;
};

}  // namespace ksana_llm
