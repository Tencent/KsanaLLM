/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include "layers/nvidia/humming_search_schedule.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <map>
#include <set>
#include <string>

#include "fmt/format.h"

#include "utils/logger.h"

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
#  include "device/nvidia/cuda_utils.h"
#endif

namespace ksana_llm {
#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
namespace {
struct Events {
  cudaEvent_t begin{}, end{};
  Events() {
    CUDA_CHECK(cudaEventCreate(&begin));
    const auto status = cudaEventCreate(&end);
    if (status != cudaSuccess) {
      cudaEventDestroy(begin);
      CUDA_CHECK(status);
    }
  }
  ~Events() {
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
  }
};
float Median(std::vector<float> times) {
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}
}  // namespace

float MeasureHummingMedian(const std::function<void()>& run, cudaStream_t stream, int warmup, int iterations) {
  Events events;
  for (int i = 0; i < warmup; ++i) run();
  std::vector<float> times;
  for (int i = 0; i < std::max(1, iterations); ++i) {
    CUDA_CHECK(cudaEventRecord(events.begin, stream));
    run();
    CUDA_CHECK(cudaEventRecord(events.end, stream));
    CUDA_CHECK(cudaEventSynchronize(events.end));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, events.begin, events.end));
    times.push_back(ms);
  }
  return Median(std::move(times));
}

#endif

// Total budget for the entire multirank search (all three rendezvous stages
// share this single deadline, not 3×). Configurable via env for debugging.
std::chrono::milliseconds humming_search_internal::GetMultirankSearchWait() {
  const char* v = std::getenv("HUMMING_MULTIRANK_SEARCH_WAIT_SEC");
  if (v) {
    try {
      int sec = std::stoi(v);
      if (sec > 0) return std::chrono::seconds(sec);
    } catch (...) {
    }
  }
  return std::chrono::minutes(10);
}

namespace humming_search_internal {

int GetBucketOwner(int bucket_index, int num_buckets, int shard_world_size) {
  assert(shard_world_size > 0);
  const int descending_index = num_buckets - 1 - bucket_index;
  const int snake_pos = descending_index % (2 * shard_world_size);
  return snake_pos < shard_world_size ? snake_pos : 2 * shard_world_size - 1 - snake_pos;
}

HummingMoeSearchStatus::ProfiledSchedule MergeProfiledSchedules(
    const std::vector<HummingMoeSearchStatus::ProfiledSchedule>& shards) {
  std::map<int64_t, const llm_kernels::nvidia::humming::KernelMeta*> entries;
  std::set<int64_t> attempted_union;
  for (const auto& shard : shards) {
    if (shard.size_ms.size() != shard.metas.size()) return {};
    for (size_t i = 0; i < shard.size_ms.size(); ++i) {
      auto [it, inserted] = entries.emplace(shard.size_ms[i], shard.metas[i]);
      if (!inserted && it->second != shard.metas[i]) return {};
    }
    for (int64_t b : shard.attempted_buckets) attempted_union.insert(b);
  }

  // Completeness: the union of all shards' attempted_buckets must cover the
  // full kSearchBuckets set. A partial merge (missing owners) returns empty
  // so the caller falls back to a local full search.
  for (auto b : kSearchBuckets) {
    if (attempted_union.find(b) == attempted_union.end()) return {};
  }

  HummingMoeSearchStatus::ProfiledSchedule merged;
  merged.size_ms.reserve(entries.size());
  merged.metas.reserve(entries.size());
  merged.block_ms.reserve(entries.size());
  merged.attempted_buckets.assign(kSearchBuckets.begin(), kSearchBuckets.end());
  for (const auto& [size_m, meta] : entries) {
    if (meta == nullptr) continue;
    merged.size_ms.push_back(size_m);
    merged.metas.push_back(meta);
    merged.block_ms.push_back(meta->block_m);
  }
  return merged;
}

bool IsCompleteSchedule(const HummingMoeSearchStatus::ProfiledSchedule& schedule) {
  if (schedule.size_ms.empty() || schedule.size_ms.size() != schedule.metas.size() ||
      schedule.attempted_buckets.size() != kSearchBuckets.size())
    return false;
  if (std::any_of(schedule.metas.begin(), schedule.metas.end(), [](const auto* meta) { return meta == nullptr; }))
    return false;
  auto sorted = schedule.attempted_buckets;
  std::sort(sorted.begin(), sorted.end());
  return std::equal(sorted.begin(), sorted.end(), kSearchBuckets.begin());
}

HummingMoeSearchStatus::ProfiledSchedule SearchOrLoadSchedule(HummingMoeSearchCache& cache,
                                                              const HummingSearchCacheKeyParams& params,
                                                              const HummingMoeSearchCache::KernelCandidates& candidates,
                                                              int world_size, std::chrono::milliseconds wait,
                                                              const ProfileBuckets& profile, const char* tag,
                                                              HummingMoeSearchStatus::Schedule memory) {
  const int rank = params.rank;
  HummingMultirankSearchSession session;
  const bool use_multirank =
      cache.Enabled() && !candidates.empty() && world_size > 1 &&
      cache.StartOrJoinMultirankSession(params, candidates, world_size, std::chrono::milliseconds(0), session);
  auto publish_result = [&](const auto& schedule) {
    if (!use_multirank || !IsCompleteSchedule(schedule)) return;
    HummingMoeSearchStatus::ProfiledSchedule existing;
    if (!cache.TryLoadSessionResult(session, params, candidates, existing))
      cache.PublishSessionResult(session, params, candidates, schedule);
  };
  if (memory && IsCompleteSchedule(*memory)) {
    publish_result(*memory);
    return *memory;
  }
  HummingMoeSearchStatus::ProfiledSchedule completed;
  if (use_multirank && cache.TryLoadSessionResult(session, params, candidates, completed)) return completed;

  // Log bucket count and save only non-empty schedules — never persist an
  // empty schedule, it would poison the cache for all future loads.
  auto save_profiled = [&](const HummingMoeSearchStatus::ProfiledSchedule& schedule) {
    if (schedule.size_ms.empty()) {
      KLLM_LOG_WARNING << fmt::format("Rank[{}] {} profiled 0 buckets (N={},K={}), skipping cache save", rank, tag,
                                      params.n, params.k);
    } else {
      KLLM_LOG_INFO << fmt::format("Rank[{}] {} profiled {} buckets (N={},K={})", rank, tag, schedule.size_ms.size(),
                                   params.n, params.k);
      if (IsCompleteSchedule(schedule) && !candidates.empty() && cache.Enabled())
        cache.Save(params, candidates, schedule);
      publish_result(schedule);
    }
  };

  // 1. Try persistent cache (this rank first, then peers).
  HummingMoeSearchStatus::ProfiledSchedule cached_schedule;
  int cached_rank = -1;
  if (cache.TryLoadAnyRank(params, candidates, world_size, cached_schedule, cached_rank)) {
    if (IsCompleteSchedule(cached_schedule)) {
      if (cached_rank != rank) cache.Save(params, candidates, cached_schedule);
      KLLM_LOG_INFO << fmt::format("Rank[{}] {} search cache hit from rank {} (N={},K={})", rank, tag, cached_rank,
                                   params.n, params.k);
      publish_result(cached_schedule);
      return cached_schedule;
    }
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} incomplete cache ({} of {} buckets), re-searching (N={},K={})", rank,
                                    tag, cached_schedule.attempted_buckets.size(), kSearchBuckets.size(), params.n,
                                    params.k);
  }

  if (!use_multirank) {
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  // Total budget shared across all three rendezvous stages (not 3× wait).
  const auto start = std::chrono::steady_clock::now();
  auto remaining = [&]() {
    const auto used =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    return std::max(std::chrono::milliseconds(0), wait - used);
  };

  KLLM_LOG_INFO << fmt::format("Rank[{}] {} multirank rendezvous: key_prefix={} candidates={} (N={},K={})", rank, tag,
                               cache.ComputeCacheKey(params, candidates).substr(0, 16), candidates.size(), params.n,
                               params.k);

  if (!cache.PublishMultirankCacheStatus(session, params, candidates)) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} multirank rendezvous failed; falling back to local search", rank, tag);
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  // Arrival barrier: wait for all ranks to publish their status.
  if (!cache.WaitForMultirankCacheStatuses(session, params, candidates, remaining(), &completed)) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} cache-status wait failed; falling back to local search", rank, tag);
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  if (!completed.size_ms.empty()) return completed;

  auto local_shard = profile(rank, world_size);
  if (!cache.PublishMultirankShard(session, params, candidates, local_shard)) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} failed to publish shard; falling back to local search", rank, tag);
    auto schedule = profile(-1, 1);
    save_profiled(schedule);
    return schedule;
  }

  std::vector<HummingMoeSearchStatus::ProfiledSchedule> shards;
  std::vector<bool> present;
  const bool all_shards =
      cache.CollectMultirankShards(session, params, candidates, remaining(), shards, present, &completed);
  if (!completed.size_ms.empty()) return completed;
  if (!all_shards) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} shard wait timed out; profiling missing owners locally", rank, tag);
    for (int owner = 0; owner < world_size; ++owner) {
      if (!present[owner]) shards[owner] = profile(owner, world_size);
    }
  }
  auto schedule = MergeProfiledSchedules(shards);
  if (schedule.size_ms.empty()) {
    KLLM_LOG_WARNING << fmt::format("Rank[{}] {} shard merge failed; falling back to local search", rank, tag);
    schedule = profile(-1, 1);
  }
  save_profiled(schedule);
  return schedule;
}

HummingMoeSearchStatus::Schedule LoadHummingSearchSchedule(HummingMoeSearchStatus& memory_cache,
                                                           HummingMoeSearchCache& file_cache,
                                                           HummingSearchCacheKeyParams params,
                                                           const HummingMoeSearchCache::KernelCandidates& candidates,
                                                           int world_size, std::chrono::milliseconds wait,
                                                           const ProfileBuckets& profile, const char* tag) {
  const bool regenerate = file_cache.Regenerate();
  const auto epoch = memory_cache.RegenerationEpoch(regenerate);
  const auto key = file_cache.ComputeCacheKey(params, candidates);
  auto memory = memory_cache.Find(key, regenerate);
  // Epoch is coordination-only: persistent results can be shared across launches.
  if (!params.parallel_group_key.empty()) params.parallel_group_key += "|epoch=" + std::to_string(epoch);
  auto schedule = SearchOrLoadSchedule(file_cache, params, candidates, world_size, wait, profile, tag, memory);
  if (!IsCompleteSchedule(schedule)) return nullptr;
  if (memory) return memory;
  return memory_cache.Store(key, std::move(schedule), regenerate);
}

}  // namespace humming_search_internal

}  // namespace ksana_llm
