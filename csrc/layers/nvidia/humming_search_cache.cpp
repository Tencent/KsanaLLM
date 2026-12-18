/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/nvidia/humming_search_cache.h"
#include "layers/nvidia/humming_search_schedule.h"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <signal.h>
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unordered_map>

#include "csrc/kernels/nvidia/others/humming/jit/humming_jit_compiler.h"
#include "global_cache_connector/sha256_lite.h"
#include "nlohmann/json.hpp"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// Sorted candidate kernel_names (cache key material — order-independent).
std::vector<std::string> CandidateNames(const HummingMoeSearchCache::KernelCandidates& candidates) {
  std::vector<std::string> names;
  names.reserve(candidates.size());
  for (const auto* meta : candidates) names.push_back(meta->kernel_name);
  std::sort(names.begin(), names.end());
  return names;
}

std::string JoinNames(const std::vector<std::string>& names) {
  std::string joined;
  for (const auto& n : names) {
    if (!joined.empty()) joined += ",";
    joined += n;
  }
  return joined;
}

// ── Kernel variant identity ──────────────────────────────────────────────────
// The mangled ELF symbol (KernelMeta::kernel_name) does NOT encode the tuning
// parameters: num_stages, num_ctas_per_sm and the TMA / warp-spec / stream-K
// flags live only in the cubin's __constant__ symbols, so up to ~10 variants
// of one GEMM problem share the same symbol. Identifying a schedule entry by
// kernel_name alone therefore silently resolves to an ARBITRARY sibling
// variant on load — the profiled-best kernel gets swapped for a much slower
// one with an identical block shape (observed as a ~2.6x prefill / ~8x decode
// serving regression). Every serialized schedule entry must carry the FULL
// variant identity below, and TryLoad resolves entries by exact match
// (fail-closed).
struct KernelVariantId {
  std::string kernel_name;
  std::string source_cache_key;
  int block_m = 0;
  int block_n = 0;
  int block_k = 0;
  int num_stages = 0;
  int num_ctas_per_sm = 0;
  bool use_stream_k = false;
  bool use_tma_a = false;
  bool use_tma_b = false;
  bool use_tma_c = false;
  bool use_tma_bs = false;
  bool use_warp_spec = false;
};

KernelVariantId MakeVariantId(const llm_kernels::nvidia::humming::KernelMeta* meta) {
  return KernelVariantId{meta->kernel_name,  meta->source_cache_key, meta->block_m,         meta->block_n,
                         meta->block_k,      meta->num_stages,       meta->num_ctas_per_sm, meta->use_stream_k,
                         meta->use_tma_a,    meta->use_tma_b,        meta->use_tma_c,       meta->use_tma_bs,
                         meta->use_warp_spec};
}

// Canonical one-line identity. Also the per-candidate cache-key material:
// two machines whose JIT tables compiled different variant subsets (e.g.
// shared-memory-overflow variants that never compile) must not share caches.
std::string VariantKey(const KernelVariantId& v) {
  return fmt::format("{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}", v.kernel_name, v.source_cache_key, v.block_m, v.block_n,
                     v.block_k, v.num_stages, v.num_ctas_per_sm, v.use_stream_k, v.use_tma_a, v.use_tma_b, v.use_tma_c,
                     v.use_tma_bs, v.use_warp_spec);
}

nlohmann::json VariantToJson(const KernelVariantId& v) {
  return nlohmann::json{{"kernel_name", v.kernel_name},
                        {"source_cache_key", v.source_cache_key},
                        {"block_m", v.block_m},
                        {"block_n", v.block_n},
                        {"block_k", v.block_k},
                        {"num_stages", v.num_stages},
                        {"num_ctas_per_sm", v.num_ctas_per_sm},
                        {"use_stream_k", v.use_stream_k},
                        {"use_tma_a", v.use_tma_a},
                        {"use_tma_b", v.use_tma_b},
                        {"use_tma_c", v.use_tma_c},
                        {"use_tma_bs", v.use_tma_bs},
                        {"use_warp_spec", v.use_warp_spec}};
}

// Strict: every field must be present and type-correct; a missing/mistyped
// field throws and the caller degrades to a cache miss.
void VariantFromJson(const nlohmann::json& j, KernelVariantId* out) {
  out->kernel_name = j.at("kernel_name").get<std::string>();
  out->source_cache_key = j.at("source_cache_key").get<std::string>();
  out->block_m = j.at("block_m").get<int>();
  out->block_n = j.at("block_n").get<int>();
  out->block_k = j.at("block_k").get<int>();
  out->num_stages = j.at("num_stages").get<int>();
  out->num_ctas_per_sm = j.at("num_ctas_per_sm").get<int>();
  out->use_stream_k = j.at("use_stream_k").get<bool>();
  out->use_tma_a = j.at("use_tma_a").get<bool>();
  out->use_tma_b = j.at("use_tma_b").get<bool>();
  out->use_tma_c = j.at("use_tma_c").get<bool>();
  out->use_tma_bs = j.at("use_tma_bs").get<bool>();
  out->use_warp_spec = j.at("use_warp_spec").get<bool>();
}

// Sorted variant keys of the candidate set (cache-key material —
// order-independent, mirrors CandidateNames for the diagnostics JSON).
std::vector<std::string> CandidateVariantKeys(const HummingMoeSearchCache::KernelCandidates& candidates) {
  std::vector<std::string> keys;
  keys.reserve(candidates.size());
  for (const auto* meta : candidates) keys.push_back(VariantKey(MakeVariantId(meta)));
  std::sort(keys.begin(), keys.end());
  return keys;
}

std::string IsoNowUtc() {
  std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buf;
}

nlohmann::json ParamsToJson(const HummingSearchCacheKeyParams& p, const std::vector<std::string>& kernel_names) {
  return nlohmann::json{{"n", p.n},
                        {"k", p.k},
                        {"E", p.e},
                        {"dt", p.dt},
                        {"gt", p.gt},
                        {"top_k", p.top_k},
                        {"size_m_multiplier", p.size_m_multiplier},
                        {"ep_size", p.ep_size},
                        {"using_deepep", p.using_deepep},
                        {"rank", p.rank},
                        {"profile_iters", p.profile_iters},
                        {"warmup_iters", p.warmup_iters},
                        {"m_thresh1", p.m_thresh1},
                        {"gpu_name", p.gpu_name},
                        {"sm_count", p.sm_count},
                        {"measurement_policy", p.measurement_policy},
                        {"cc", p.cc},
                        {"kernel_names", kernel_names}};
}

nlohmann::json ScheduleToJson(const HummingMoeSearchStatus::ProfiledSchedule& schedule) {
  nlohmann::json arr = nlohmann::json::array();
  for (size_t i = 0; i < schedule.size_ms.size(); ++i) {
    // Full variant identity per entry — the mangled symbol alone is ambiguous
    // across tuning variants (see KernelVariantId).
    arr.push_back({{"size_m", schedule.size_ms[i]}, {"variant", VariantToJson(MakeVariantId(schedule.metas[i]))}});
  }
  return arr;
}

// Atomic write with fsync: creates parent dirs, writes to a temp file,
// fsyncs the fd (so cross-process readers never see a half-written file),
// then renames. Returns false on any failure and logs a WARNING with
// log_context for diagnosis. Does not throw.
bool AtomicWriteFile(const std::filesystem::path& path, const std::string& contents,
                     const std::string& log_context) {
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: {}: cannot create dir '{}': {}", log_context,
                                    path.parent_path().string(), ec.message());
    return false;
  }
  // Unique per write, including concurrent services/ranks in one process.
  std::string tmp = path.string() + ".tmp.XXXXXX";
  const int fd = ::mkstemp(tmp.data());
  if (fd < 0) {
    KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: {}: cannot create tmp for '{}': {}", log_context,
                                    path.string(), std::strerror(errno));
    return false;
  }
  size_t offset = 0;
  bool ok = true;
  while (offset < contents.size()) {
    const auto written = ::write(fd, contents.data() + offset, contents.size() - offset);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) {
      ok = false;
      break;
    }
    offset += static_cast<size_t>(written);
  }
  if (ok) ok = ::fsync(fd) == 0;
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: {}: write/fsync failed '{}'", log_context, tmp);
    std::filesystem::remove(tmp, ec);
    return false;
  }
  std::filesystem::rename(tmp, path, ec);
  if (!ec) return true;
  const auto rename_error = ec.message();
  std::filesystem::remove(tmp, ec);
  KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: {}: rename failed '{}': {}", log_context, tmp, rename_error);
  return false;
}

// Registration and removal share one stable lock inode outside session dirs.
// Session locks stay shared for the entire search, including local fallback.
class SessionFileLock {
 public:
  SessionFileLock(const std::filesystem::path& path, int operation) {
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd_ >= 0 && !Lock(operation)) {
      ::close(fd_);
      fd_ = -1;
    }
  }
  ~SessionFileLock() {
    if (fd_ >= 0) ::close(fd_);
  }
  SessionFileLock(const SessionFileLock&) = delete;
  SessionFileLock& operator=(const SessionFileLock&) = delete;
  bool Valid() const { return fd_ >= 0; }
  bool Lock(int operation) {
    int result;
    do {
      result = ::flock(fd_, operation);
    } while (result != 0 && errno == EINTR);
    return result == 0;
  }

 private:
  int fd_ = -1;
};

void RemoveSessionDirectory(const std::filesystem::path& directory) {
  std::error_code ec;
  std::filesystem::remove_all(directory, ec);
  if (!ec) std::filesystem::remove(directory.parent_path(), ec);  // only if the generation is empty
}

// Crashed processes automatically release flock. Age alone never permits
// deleting a live session, even if profiling takes longer than the expiry.
void CleanupExpiredSessions(const std::filesystem::path& root) {
  const auto cutoff = std::filesystem::file_time_type::clock::now() - std::chrono::hours(24);
  for (const auto& generation : std::filesystem::directory_iterator(root)) {
    if (!generation.is_directory()) continue;
    for (const auto& entry : std::filesystem::directory_iterator(generation.path())) {
      if (!entry.is_directory() || entry.last_write_time() >= cutoff) continue;
      SessionFileLock lease(entry.path() / ".active", LOCK_EX | LOCK_NB);
      if (lease.Valid()) {
        std::error_code ec;
        std::filesystem::remove_all(entry.path(), ec);
      }
    }
    std::error_code ec;
    std::filesystem::remove(generation.path(), ec);
  }
}

template <typename Predicate>
bool WaitUntil(std::chrono::milliseconds timeout, Predicate&& predicate) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  do {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  } while (std::chrono::steady_clock::now() < deadline);
  return predicate();
}

}  // namespace

// Owning the handle means this rank may still read/write session artifacts.
// Destruction acknowledges consumption on every return/exception path.
struct HummingMultirankSessionLease {
  HummingMultirankSessionLease(std::filesystem::path directory, int rank, int world_size)
      : directory(std::move(directory)),
        rank(rank),
        world_size(world_size),
        active(this->directory / ".active", LOCK_SH | LOCK_NB) {}
  ~HummingMultirankSessionLease() {
    if (!active.Valid()) return;
    try {
      SessionFileLock cleanup(directory.parent_path().parent_path() / ".cleanup.lock", LOCK_EX);
      if (!cleanup.Valid()) return;
      if (!AtomicWriteFile(directory / fmt::format("done_rank{}", rank), "done", "session completion")) return;
      // Upgrade under the registration lock; no entrant or cleaner can replace
      // the inode between releasing the shared lock and acquiring exclusivity.
      active.Lock(LOCK_UN);
      if (!active.Lock(LOCK_EX | LOCK_NB)) return;
      for (int peer = 0; peer < world_size; ++peer) {
        if (!std::filesystem::is_regular_file(directory / fmt::format("done_rank{}", peer))) return;
      }
      RemoveSessionDirectory(directory);
    } catch (const std::exception&) {
      // Best-effort cleanup: a later launch can reclaim expired remnants.
    }
  }
  std::filesystem::path directory;
  int rank;
  int world_size;
  SessionFileLock active;
};

HummingMoeSearchCache::HummingMoeSearchCache(const std::string& cache_dir) {
  if (!cache_dir.empty()) {
    cache_dir_ = cache_dir;
    return;
  }
  // Single source of truth: the JIT-side shared resolver (KSANA_HUMMING_KERNEL_PATH
  // or its default). Never parse the env here — divergent defaults would split
  // the cache namespace.
  cache_dir_ = llm_kernels::nvidia::humming::GetKernelCacheRootDir() + "/humming_search_cache";
}

std::string HummingMoeSearchCache::Sha256Hex(const std::string& data) {
  uint8_t digest[32];
  sha256_detail::Sha256(reinterpret_cast<const uint8_t*>(data.data()), data.size(), digest);
  static const char* kHex = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (int i = 0; i < 32; ++i) {
    out.push_back(kHex[digest[i] >> 4]);
    out.push_back(kHex[digest[i] & 0xf]);
  }
  return out;
}

std::string HummingMoeSearchCache::ComputeCacheKey(const HummingSearchCacheKeyParams& params,
                                                   const KernelCandidates& candidates) {
  // Keyed by FULL variant identity (not just the symbol name): two candidate
  // sets with identical symbol names but different compiled variant subsets
  // (tuning parameters are not part of the symbol — see KernelVariantId) must
  // not share a cache file, otherwise a saved schedule could reference a
  // variant the loading process never compiled.
  const std::vector<std::string> keys = CandidateVariantKeys(candidates);
  // gpu_name + sm_count are part of the key: the heuristic picks its class by GPU
  // name (H20 vs generic Sm90) and stream-K scheduling depends on SM count, so two
  // GPUs with identical candidate names but different SM counts must not share a
  // cache (e.g. H100 PCIe 114 SM vs H200 132 SM — same generic Sm90 heuristic).
  // hv=<humming version>: isolates search-cache entries across humming-kernels
  // upgrades, mirroring the cubin cache's hv<version> tag. Without it, a version
  // bump leaves stale profiling results loadable — a pure-perf regression that
  // passes every consistency check (same class of bug as the v1->v2 format fix).
  const std::string material = fmt::format(
      "humming_search|hv={}|n={}|k={}|e={}|dt={}|gt={}|topk={}|mult={}|ep={}|deepep={}|gpu={}|sm={}|kernels={}",
      llm_kernels::nvidia::humming::kHummingTargetVersion, params.n, params.k, params.e, params.dt, params.gt,
      params.top_k, params.size_m_multiplier, params.ep_size, params.using_deepep, params.gpu_name, params.sm_count,
      JoinNames(keys));
  const auto policy =
      nlohmann::json{{"search_revision", 2},          {"measurement", params.measurement_policy},
                     {"iters", params.profile_iters}, {"warmup", params.warmup_iters},
                     {"threshold", params.m_thresh1}, {"buckets", humming_search_internal::kSearchBuckets}};
  return Sha256Hex(material + "|policy=" + policy.dump());
}

std::string HummingMoeSearchCache::CacheFilePath(const HummingSearchCacheKeyParams& params,
                                                 const KernelCandidates& candidates) const {
  return fmt::format("{}/humming_search_{}_n{}_k{}_rank{}.json", cache_dir_,
                     ComputeCacheKey(params, candidates).substr(0, 16), params.n, params.k, params.rank);
}

bool HummingMoeSearchCache::Enabled() {
  const char* v = std::getenv("HUMMING_SEARCH_CACHE");
  return !(v && std::string(v) == "0");
}

bool HummingMoeSearchCache::Regenerate() {
  const char* v = std::getenv("HUMMING_SEARCH_REGENERATE");
  return v && std::string(v) == "1";
}

bool HummingMoeSearchCache::Save(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                 const HummingMoeSearchStatus::ProfiledSchedule& schedule) const {
  if (!Enabled()) return false;
  std::error_code ec;
  std::filesystem::create_directories(cache_dir_, ec);
  if (ec) {
    KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: cannot create dir '{}': {}", cache_dir_, ec.message());
    return false;
  }

  const std::vector<std::string> names = CandidateNames(candidates);
  // attempted_buckets is part of the payload (covered by payload_sha256) so
  // that a tampered or partial bucket list is detectable on load.
  const nlohmann::json payload = nlohmann::json{{"params", ParamsToJson(params, names)},
                                                 {"schedule", ScheduleToJson(schedule)},
                                                 {"attempted_buckets", schedule.attempted_buckets}};
  std::string contents;
  try {
    const nlohmann::json doc{{"format_version", kSearchCacheFormatVersion},
                             {"cache_key", ComputeCacheKey(params, candidates)},
                             {"rank", params.rank},
                             {"created_at", IsoNowUtc()},
                             {"params", payload["params"]},
                             {"schedule", payload["schedule"]},
                             {"attempted_buckets", payload["attempted_buckets"]},
                             {"payload_sha256", Sha256Hex(payload.dump())}};
    contents = doc.dump();
  } catch (const std::exception& e) {
    KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: Save exception: {}", e.what());
    return false;
  }
  return AtomicWriteFile(CacheFilePath(params, candidates), contents, "Save");
}

bool HummingMoeSearchCache::TryLoad(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                    HummingMoeSearchStatus::ProfiledSchedule& out_schedule) const {
  return TryLoadImpl(params, candidates, out_schedule, /*honor_regenerate=*/true);
}

bool HummingMoeSearchCache::TryLoadAnyRank(const HummingSearchCacheKeyParams& params,
                                           const KernelCandidates& candidates, int world_size,
                                           HummingMoeSearchStatus::ProfiledSchedule& out_schedule,
                                           int& source_rank) const {
  out_schedule = {};
  source_rank = -1;
  if (!Enabled() || Regenerate() || candidates.empty() || world_size <= 0 || params.rank < 0 ||
      params.rank >= world_size) {
    return false;
  }

  auto try_rank = [&](int rank) {
    HummingSearchCacheKeyParams source_params = params;
    source_params.rank = rank;
    HummingMoeSearchStatus::ProfiledSchedule schedule;
    if (!TryLoad(source_params, candidates, schedule) || schedule.size_ms.empty()) return false;
    out_schedule = std::move(schedule);
    source_rank = rank;
    return true;
  };

  if (try_rank(params.rank)) return true;
  for (int rank = 0; rank < world_size; ++rank) {
    if (rank != params.rank && try_rank(rank)) return true;
  }
  return false;
}

bool HummingMoeSearchCache::TryLoadImpl(const HummingSearchCacheKeyParams& params, const KernelCandidates& candidates,
                                        HummingMoeSearchStatus::ProfiledSchedule& out_schedule,
                                        bool honor_regenerate) const {
  out_schedule = {};
  if (!Enabled() || (honor_regenerate && Regenerate())) return false;
  const std::string path = CacheFilePath(params, candidates);
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return false;  // common miss, no log

  try {
    nlohmann::json doc;
    {
      std::ifstream ifs(path);
      if (!ifs) return false;
      ifs >> doc;
    }
    if (doc.value("format_version", -1) != kSearchCacheFormatVersion) {
      KLLM_LOG_WARNING << "HummingMoeSearchCache: format_version mismatch, miss: " << path;
      return false;
    }
    if (doc.at("cache_key").get<std::string>() != ComputeCacheKey(params, candidates)) {
      KLLM_LOG_WARNING << "HummingMoeSearchCache: cache_key mismatch, miss: " << path;
      return false;
    }
    const nlohmann::json payload = nlohmann::json{{"params", doc.at("params")},
                                                   {"schedule", doc.at("schedule")},
                                                   {"attempted_buckets", doc.at("attempted_buckets")}};
    if (doc.at("payload_sha256").get<std::string>() != Sha256Hex(payload.dump())) {
      KLLM_LOG_WARNING << "HummingMoeSearchCache: payload_sha256 mismatch, miss: " << path;
      return false;
    }

    // Resolve schedule entries by FULL variant identity (see KernelVariantId):
    // the mangled symbol alone is shared by all tuning variants of a kernel,
    // so keying by kernel_name would silently hand back an arbitrary variant.
    // Identical variant keys among the current candidates denote semantically
    // identical kernels, so last-wins there is harmless.
    std::unordered_map<std::string, const llm_kernels::nvidia::humming::KernelMeta*> by_variant;
    by_variant.reserve(candidates.size());
    for (const auto* meta : candidates) {
      by_variant[VariantKey(MakeVariantId(meta))] = meta;
    }

    const auto& schedule_json = doc.at("schedule");
    HummingMoeSearchStatus::ProfiledSchedule sched;
    for (const auto& entry : schedule_json) {
      const int64_t size_m = entry.at("size_m").get<int64_t>();
      KernelVariantId vid;
      VariantFromJson(entry.at("variant"), &vid);
      auto it = by_variant.find(VariantKey(vid));
      if (it == by_variant.end()) {
        KLLM_LOG_WARNING << "HummingMoeSearchCache: kernel variant '" << vid.kernel_name << "' (bm=" << vid.block_m
                         << " bn=" << vid.block_n << " bk=" << vid.block_k << " stages=" << vid.num_stages
                         << " ctas=" << vid.num_ctas_per_sm << ") not in current table, miss: " << path;
        return false;
      }
      if (!sched.size_ms.empty() && size_m <= sched.size_ms.back()) {
        KLLM_LOG_WARNING << "HummingMoeSearchCache: size_ms not strictly ascending, miss: " << path;
        return false;
      }
      sched.size_ms.push_back(size_m);
      sched.metas.push_back(it->second);
      sched.block_ms.push_back(it->second->block_m);
    }
    sched.attempted_buckets = doc.at("attempted_buckets").get<std::vector<int64_t>>();
    out_schedule = std::move(sched);
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_WARNING << fmt::format("HummingMoeSearchCache: load failed '{}': {}", path, e.what());
    return false;
  }
}

bool HummingMoeSearchCache::StartOrJoinMultirankSession(const HummingSearchCacheKeyParams& params,
                                                        const KernelCandidates& candidates, int world_size,
                                                        std::chrono::milliseconds timeout,
                                                        HummingMultirankSearchSession& out_session) const {
  (void)timeout;
  out_session = {};
  if (params.rank < 0 || params.rank >= world_size || world_size <= 1 || params.parallel_group_key.empty())
    return false;
  // Hash the full opaque communication key (including embedded NUL bytes).
  // Never interpret communication identity as a filesystem path.
  const std::string generation = Sha256Hex(params.parallel_group_key + "|world=" + std::to_string(world_size));
  const auto root = std::filesystem::path(cache_dir_) / ".multirank";
  const auto directory = root / generation / ComputeCacheKey(params, candidates);
  try {
    std::filesystem::create_directories(root);
    SessionFileLock cleanup(root / ".cleanup.lock", LOCK_EX);
    if (!cleanup.Valid()) return false;
    CleanupExpiredSessions(root);
    std::filesystem::create_directories(directory);
    // Finish potentially throwing setup before constructing a live lease:
    // its destructor takes the same cleanup lock.
    std::filesystem::last_write_time(directory, std::filesystem::file_time_type::clock::now());
    out_session.generation = generation;
    out_session.directory = directory.string();
    out_session.world_size = world_size;
    out_session.lease = std::make_shared<HummingMultirankSessionLease>(directory, params.rank, world_size);
    if (!out_session.lease->active.Valid()) return false;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool HummingMoeSearchCache::PublishMultirankCacheStatus(
    const HummingMultirankSearchSession& session, const HummingSearchCacheKeyParams& params,
    const KernelCandidates& candidates) const {
  (void)candidates;  // arrival barrier does not inspect candidates
  const int rank = params.rank;
  if (rank < 0 || rank >= session.world_size) return false;
  const nlohmann::json status{{"generation", session.generation}, {"rank", rank}};
  return AtomicWriteFile(std::filesystem::path(session.directory) / fmt::format("status_rank{}.json", rank),
                         status.dump(), "status");
}

bool HummingMoeSearchCache::WaitForMultirankCacheStatuses(const HummingMultirankSearchSession& session,
                                                          const HummingSearchCacheKeyParams& params,
                                                          const KernelCandidates& candidates,
                                                          std::chrono::milliseconds timeout,
                                                          HummingMoeSearchStatus::ProfiledSchedule* completed) const {
  if (completed) *completed = {};
  return WaitUntil(timeout, [&]() {
    if (completed && TryLoadSessionResult(session, params, candidates, *completed)) return true;
    int ready = 0;
    for (int rank = 0; rank < session.world_size; ++rank) {
      try {
        std::ifstream input(std::filesystem::path(session.directory) / fmt::format("status_rank{}.json", rank));
        if (!input) continue;
        nlohmann::json status;
        input >> status;
        if (status.value("generation", std::string()) != session.generation || status.value("rank", -1) != rank) {
          continue;
        }
        ++ready;
      } catch (const std::exception&) {
        continue;
      }
    }
    return ready == session.world_size;
  });
}

bool HummingMoeSearchCache::PublishMultirankShard(const HummingMultirankSearchSession& session,
                                                  const HummingSearchCacheKeyParams& params,
                                                  const KernelCandidates& candidates,
                                                  const HummingMoeSearchStatus::ProfiledSchedule& shard) const {
  HummingMoeSearchCache shard_cache((std::filesystem::path(session.directory) / "shards").string());
  return shard_cache.Save(params, candidates, shard);
}

bool HummingMoeSearchCache::CollectMultirankShards(const HummingMultirankSearchSession& session,
                                                   const HummingSearchCacheKeyParams& params,
                                                   const KernelCandidates& candidates,
                                                   std::chrono::milliseconds timeout,
                                                   std::vector<HummingMoeSearchStatus::ProfiledSchedule>& shards,
                                                   std::vector<bool>& present,
                                                   HummingMoeSearchStatus::ProfiledSchedule* completed) const {
  shards.assign(session.world_size, {});
  present.assign(session.world_size, false);
  HummingMoeSearchCache shard_cache((std::filesystem::path(session.directory) / "shards").string());
  if (completed) *completed = {};
  auto load_available = [&]() {
    if (completed && TryLoadSessionResult(session, params, candidates, *completed)) return true;
    for (int rank = 0; rank < session.world_size; ++rank) {
      if (present[rank]) continue;
      HummingSearchCacheKeyParams shard_params = params;
      shard_params.rank = rank;
      HummingMoeSearchStatus::ProfiledSchedule shard;
      if (shard_cache.TryLoadImpl(shard_params, candidates, shard, /*honor_regenerate=*/false)) {
        shards[rank] = std::move(shard);
        present[rank] = true;
      }
    }
    return std::all_of(present.begin(), present.end(), [](bool value) { return value; });
  };
  return WaitUntil(timeout, load_available);
}

bool HummingMoeSearchCache::PublishSessionResult(const HummingMultirankSearchSession& session,
                                                 const HummingSearchCacheKeyParams& params,
                                                 const KernelCandidates& candidates,
                                                 const HummingMoeSearchStatus::ProfiledSchedule& schedule) const {
  if (!humming_search_internal::IsCompleteSchedule(schedule)) return false;
  HummingMoeSearchCache result_cache((std::filesystem::path(session.directory) / "results").string());
  return result_cache.Save(params, candidates, schedule);
}

bool HummingMoeSearchCache::TryLoadSessionResult(const HummingMultirankSearchSession& session,
                                                 const HummingSearchCacheKeyParams& params,
                                                 const KernelCandidates& candidates,
                                                 HummingMoeSearchStatus::ProfiledSchedule& schedule) const {
  HummingMoeSearchCache result_cache((std::filesystem::path(session.directory) / "results").string());
  for (int rank = 0; rank < session.world_size; ++rank) {
    auto peer = params;
    peer.rank = rank;
    if (result_cache.TryLoadImpl(peer, candidates, schedule, false) &&
        humming_search_internal::IsCompleteSchedule(schedule))
      return true;
  }
  schedule = {};
  return false;
}

}  // namespace ksana_llm
