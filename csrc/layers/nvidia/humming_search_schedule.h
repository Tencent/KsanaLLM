/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <vector>

#include "csrc/utils/search_status.h"
#include "layers/nvidia/humming_search_cache.h"

namespace ksana_llm::humming_search_internal {

// The canonical set of token-count buckets profiled for each GEMM shape.
// Shared by the W4A8 layer (ProfileAllBuckets) and the schedule merge/load
// logic (MergeProfiledSchedules, SearchOrLoadSchedule) so that completeness
// checks can compare attempted_buckets against a single source of truth.
// When this list changes, kSearchCacheFormatVersion must be bumped so that
// caches written against an old bucket set are invalidated.
inline constexpr std::array<int64_t, 30> kSearchBuckets = {
    1,    2,    3,    4,    6,    8,    12,    16,    24,    32,
    48,   64,   96,   128,  192,  256,  384,   512,   768,   1024,
    1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 14336, 16384};

// Computes the owning rank for a bucket under the descending snake distribution
// (0,1,…,R-1,R-1,…,1,0). The return value is always in [0, shard_world_size-1].
// Requires shard_world_size > 0.
int GetBucketOwner(int bucket_index, int num_buckets, int shard_world_size);

// Merges per-shard schedules into one complete schedule sorted by size_m.
// Also verifies that the union of all shards' attempted_buckets covers the
// full kSearchBuckets set — a partial merge (missing owners) returns an empty
// schedule so the caller can fall back to a local full search.
HummingMoeSearchStatus::ProfiledSchedule MergeProfiledSchedules(
    const std::vector<HummingMoeSearchStatus::ProfiledSchedule>& shards);

// Profiling callback signature: profiles the buckets assigned to shard_rank
// under the snake distribution. shard_rank < 0 means "no sharding — profile
// all buckets" (used by every local full-search fallback path).
// shard_world_size is the number of cooperating ranks (1 for local search).
using ProfileBuckets = std::function<HummingMoeSearchStatus::ProfiledSchedule(int shard_rank, int shard_world_size)>;

// Orchestrates the three-level search lookup:
//   1. TryLoadAnyRank — check this rank's and peers' persistent cache files
//   2. Multirank file rendezvous — rank 0 publishes a generation, each rank
//      profiles its snake-assigned shard, shards are exchanged and merged
//   3. Local full search — any failure degrades to profiling all buckets
//
// Filesystem coordination is real; only the expensive GPU profiler is
// replaceable in tests (via the profile callback).
// Callers must ensure all ranks in one search use identical params (except
// rank) and candidate sets — this is the precondition for cache_key matching.
HummingMoeSearchStatus::ProfiledSchedule SearchOrLoadSchedule(HummingMoeSearchCache& cache,
                                                              const HummingSearchCacheKeyParams& params,
                                                              const HummingMoeSearchCache::KernelCandidates& candidates,
                                                              int world_size, std::chrono::milliseconds wait,
                                                              const ProfileBuckets& profile, const char* tag);

}  // namespace ksana_llm::humming_search_internal
