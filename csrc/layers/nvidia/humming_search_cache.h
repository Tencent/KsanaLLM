/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#include "csrc/utils/search_status.h"

namespace ksana_llm {

// Parameters identifying one humming MoE GEMM search problem.
// Key-identity fields (n/k/e/dt/gt/top_k/size_m_multiplier/ep_size/using_deepep/
// gpu_name/sm_count + the candidate kernel set passed alongside) determine the
// cache key.
// The remaining fields are diagnostics stored in the file for human inspection only.
struct HummingSearchCacheKeyParams {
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
  // Diagnostics (not part of key)
  int rank = 0;
  size_t profile_iters = 0;
  size_t warmup_iters = 0;
  size_t m_thresh1 = 0;
  std::string cc;
};

// Opaque filesystem rendezvous selected by rank 0 for one cooperative search.
// Files below this directory are transient coordination artifacts; the final
// schedules are still written through HummingMoeSearchCache::Save using the
// existing persistent-cache format and paths.
struct HummingMultirankSearchSession {
  std::string generation;
  std::string directory;
  int world_size = 1;
};

// File-level cross-process cache for humming MoE operator-search results.
// Pure logic, no CUDA runtime dependency (candidates passed in by caller, e.g.
// from GetHummingKernelCandidates). Any failure degrades to a miss / skipped
// save — never affects correctness.
class HummingMoeSearchCache {
 public:
  using KernelCandidates = std::vector<const llm_kernels::nvidia::humming::KernelMeta*>;

  // Bump when search logic, measurement method, bucket list, or schedule
  // serialization changes. v3: payload now carries attempted_buckets (the raw
  // bucket size_m values that were profiled) so that a self-consistent but
  // partial schedule is rejected as incomplete rather than silently adopted.
  // v2: schedule entries carry the full kernel variant identity (block shape
  // + num_stages + num_ctas_per_sm + tma/stream-K/warp-spec flags). v1 stored
  // only the mangled symbol, which is SHARED by all tuning variants of a kernel
  // (those parameters are not part of the symbol), so a loaded schedule
  // silently swapped the profiled-best variant for an arbitrary sibling — a
  // pure-perf corruption that passed every consistency check. v1/v2 files must
  // never load (v2 lacks attempted_buckets and cannot be completeness-checked).
  static constexpr int kSearchCacheFormatVersion = 3;

  // cache_dir empty → $KSANA_HUMMING_KERNEL_PATH (or ~/.cache/KsanaLLM/humming_kernel_files)
  // + "/humming_search_cache". Explicit dir is used by unit tests.
  explicit HummingMoeSearchCache(const std::string& cache_dir = "");

  // Deterministic cache key: sha256 hex over canonical key material built from
  // key-identity params plus the sorted full-variant-identity list of
  // candidates (symbol + tuning parameters — the symbol alone is ambiguous
  // across variants). Candidates must be the filtered set for THIS problem
  // (see GetHummingKernelCandidates) — this class does not filter by shape
  // itself.
  std::string ComputeCacheKey(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates) const;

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

  // Atomically write the cache file ({path}.tmp.{pid} + rename).
  // Returns false on any failure (disabled / unwritable dir / io error).
  bool Save(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
            const HummingMoeSearchStatus::ProfiledSchedule& schedule) const;

  // File-only cooperative-search protocol. No device collective is used.
  // Rank 0 (identified by params.rank == 0) publishes a fresh automatic
  // generation; peers wait for that manifest. The coordination namespace is
  // separate from the persistent cache, preserving backward and forward
  // compatibility with existing files.
  //
  // Concurrency precondition: all ranks in one cooperative search must use
  // identical params (except the rank field) and candidate sets — this is the
  // precondition for cache_key matching. The caller (SearchOrLoadSchedule) is
  // responsible for ensuring this.
  bool StartOrJoinMultirankSession(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                   int world_size, std::chrono::milliseconds timeout,
                                   HummingMultirankSearchSession& out_session) const;

  // Publish this rank's arrival marker (status_rank{N}.json). The persistent
  // cache hit/miss is handled earlier by TryLoadAnyRank — this is purely an
  // arrival barrier so all ranks synchronize before starting shard profiling.
  bool PublishMultirankCacheStatus(const HummingMultirankSearchSession& session,
                                   const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates) const;
  // Wait until every rank has published its arrival marker. Returns true when
  // all status files are present, false on timeout.
  bool WaitForMultirankCacheStatuses(const HummingMultirankSearchSession& session,
                                     const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                     std::chrono::milliseconds timeout) const;

  // Publish/load the partial schedules produced by snake-distributed bucket
  // search. Collect returns false on timeout but preserves every valid shard
  // already loaded so the caller can profile only the missing owners.
  bool PublishMultirankShard(const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
                             const KernelCandidates& candidates,
                             const HummingMoeSearchStatus::ProfiledSchedule& shard) const;
  bool CollectMultirankShards(const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
                              const KernelCandidates& candidates, std::chrono::milliseconds timeout,
                              std::vector<HummingMoeSearchStatus::ProfiledSchedule>& shards,
                              std::vector<bool>& present) const;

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
