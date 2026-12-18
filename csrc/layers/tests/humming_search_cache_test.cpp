/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#  include "layers/nvidia/humming_search_cache.h"
#  include "layers/nvidia/humming_search_schedule.h"

namespace ksana_llm {

using llm_kernels::nvidia::humming::KernelMeta;

class HummingSearchCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = "/tmp/opencode/humming_search_cache_test_" + std::to_string(::getpid());
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    cache_ = std::make_unique<HummingMoeSearchCache>(dir_);
  }
  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  static KernelMeta MakeMeta(const std::string& name, int64_t n, int64_t k, int dt = 1, int gt = 1, int block_m = 64,
                             int num_stages = 3, int num_ctas_per_sm = 1) {
    KernelMeta m{};
    m.kernel_name = name;
    m.size_n = n;
    m.size_k = k;
    m.compute_dtype = static_cast<llm_kernels::nvidia::humming::ComputeDtype>(dt);
    m.gemm_type = static_cast<llm_kernels::nvidia::humming::GemmType>(gt);
    m.block_m = block_m;
    m.num_stages = num_stages;
    m.num_ctas_per_sm = num_ctas_per_sm;
    return m;
  }

  static HummingSearchCacheKeyParams MakeParams() {
    HummingSearchCacheKeyParams p;
    p.n = 3072;
    p.k = 7168;
    p.e = 128;
    p.dt = 1;
    p.gt = 1;
    p.top_k = 8;
    p.size_m_multiplier = 1;
    p.ep_size = 8;
    p.using_deepep = false;
    p.rank = 0;
    p.profile_iters = 15;
    p.warmup_iters = 5;
    p.m_thresh1 = 512;
    p.gpu_name = "TEST-GPU";
    p.sm_count = 78;
    p.cc = "9.0";
    p.parallel_group_key = std::string("test-group\0", 11) + std::to_string(::getpid());
    return p;
  }

  static std::vector<KernelMeta> MakeTable() {
    return {MakeMeta("_ZN7humming8x128x64a", 3072, 7168, 1, 1, 64),
            MakeMeta("_ZN7humming16x128x64b", 3072, 7168, 1, 1, 128),
            MakeMeta("_ZN7humming8x128x64_w4a16", 3072, 7168, 0, 1, 64)};  // BF16, must not affect dt=1 key
  }

  // Pre-filtered candidates for MakeParams() (what GetHummingKernelCandidates
  // would return for n=3072 k=7168 dt=1 gt=1) — the cache consumes these as-is.
  static HummingMoeSearchCache::KernelCandidates MakeCandidates(const std::vector<KernelMeta>& table) {
    return {&table[0], &table[1]};
  }

  // Candidates built from an arbitrary table (filters like the real accessor).
  static HummingMoeSearchCache::KernelCandidates FilterCandidates(const std::vector<KernelMeta>& table) {
    HummingMoeSearchCache::KernelCandidates out;
    for (const auto& m : table) {
      if (m.size_n != 3072 || m.size_k != 7168 || static_cast<int>(m.compute_dtype) != 1 ||
          static_cast<int>(m.gemm_type) != 1) {
        continue;
      }
      out.push_back(&m);
    }
    return out;
  }

  std::string dir_;
  std::unique_ptr<HummingMoeSearchCache> cache_;
};

class EnvGuard {
 public:
  explicit EnvGuard(const char* name) : name_(name) {
    const char* old = std::getenv(name);
    existed_ = (old != nullptr);
    old_value_ = old ? old : "";
  }
  ~EnvGuard() {
    if (existed_) {
      setenv(name_.c_str(), old_value_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::string old_value_;
  bool existed_;
};

HummingMoeSearchStatus::ProfiledSchedule MakeSchedule(const std::vector<KernelMeta>& table) {
  HummingMoeSearchStatus::ProfiledSchedule s;
  s.size_ms = {1, 2};
  s.metas = {&table[0], &table[1]};
  s.block_ms = {table[0].block_m, table[1].block_m};
  s.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                             humming_search_internal::kSearchBuckets.end());
  return s;
}

TEST_F(HummingSearchCacheTest, KeyDeterministicAndSensitive) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const std::string key = cache_->ComputeCacheKey(MakeParams(), cands);
  EXPECT_EQ(key.size(), 64u);
  EXPECT_EQ(key, cache_->ComputeCacheKey(MakeParams(), cands));

  // Every key-identity field change must change the key.
  std::vector<std::function<HummingSearchCacheKeyParams()>> mutations = {
      [] {
        auto p = MakeParams();
        p.n = 4096;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.k = 4096;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.e = 256;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.dt = 0;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.gt = 2;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.top_k = 6;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.size_m_multiplier = 6;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.ep_size = 1;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.using_deepep = true;
        return p;
      },
      [] {
        auto p = MakeParams();
        p.gpu_name = "NVIDIA H200";
        return p;
      },
      [] {
        auto p = MakeParams();
        p.sm_count = 132;
        return p;
      },
  };
  for (const auto& mut : mutations) {
    EXPECT_NE(key, cache_->ComputeCacheKey(mut(), cands));
  }

  for (auto mutate : std::vector<std::function<void(HummingSearchIdentity&)>>{
           [](auto& p) { ++p.profile_iters; }, [](auto& p) { ++p.warmup_iters; }, [](auto& p) { ++p.m_thresh1; }}) {
    auto params = MakeParams();
    mutate(params);
    EXPECT_NE(key, cache_->ComputeCacheKey(params, cands));
  }

  // Diagnostics and communication group must NOT change the persistent key.
  {
    auto p = MakeParams();
    p.rank = 3;
    p.parallel_group_key = "another-group";
    p.cc = "10.0";
    EXPECT_EQ(key, cache_->ComputeCacheKey(p, cands));
  }

  // Candidate-set changes must change the key (FP4_COMPILE_EXTEND scenario).
  {
    auto p = MakeParams();
    p.measurement_policy = "sm120-w4a8-median-v1";
    EXPECT_NE(key, cache_->ComputeCacheKey(p, cands));
  }
  {
    auto extended = MakeTable();
    extended.push_back(MakeMeta("_ZN7humming32x128x64_ext", 3072, 7168, 1, 1, 32));
    EXPECT_NE(key, cache_->ComputeCacheKey(MakeParams(), FilterCandidates(extended)));
  }
  // Removing a candidate also changes the key.
  {
    std::vector<KernelMeta> reduced = {MakeTable()[0]};
    EXPECT_NE(key, cache_->ComputeCacheKey(MakeParams(), FilterCandidates(reduced)));
  }
  // Adding a W4A16 (dt=0) kernel must NOT change the dt=1 key.
  {
    auto with_a16 = MakeTable();
    with_a16.push_back(MakeMeta("_ZN7humming8x128x64_w4a16_extra", 3072, 7168, 0, 1, 64));
    EXPECT_EQ(key, cache_->ComputeCacheKey(MakeParams(), FilterCandidates(with_a16)));
  }
  // Table order must not matter (names sorted before hashing).
  {
    auto shuffled = MakeTable();
    std::reverse(shuffled.begin(), shuffled.end());
    EXPECT_EQ(key, cache_->ComputeCacheKey(MakeParams(), FilterCandidates(shuffled)));
  }
  // Same symbol set but different variant composition (tuning parameters are
  // not part of the mangled symbol) must change the key: a schedule saved
  // against one variant subset must never be consumed by another.
  {
    auto retuned = MakeTable();
    retuned[0].num_stages = 5;
    retuned[0].num_ctas_per_sm = 4;
    EXPECT_NE(key, cache_->ComputeCacheKey(MakeParams(), FilterCandidates(retuned)));
  }
}

TEST_F(HummingSearchCacheTest, Sha256HexKnownVector) {
  // sha256("abc")
  EXPECT_EQ(HummingMoeSearchCache::Sha256Hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

TEST_F(HummingSearchCacheTest, CacheFilePathFormat) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const std::string path = cache_->CacheFilePath(MakeParams(), cands);
  const std::string key = cache_->ComputeCacheKey(MakeParams(), cands);
  EXPECT_EQ(path, dir_ + "/humming_search_" + key.substr(0, 16) + "_n3072_k7168_rank0.json");
}

TEST_F(HummingSearchCacheTest, SaveLoadRoundTrip) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto sched = MakeSchedule(table);
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, sched));

  HummingMoeSearchStatus::ProfiledSchedule loaded;
  ASSERT_TRUE(cache_->TryLoad(MakeParams(), cands, loaded));
  ASSERT_EQ(loaded.size_ms, sched.size_ms);
  ASSERT_EQ(loaded.block_ms, sched.block_ms);
  ASSERT_EQ(loaded.attempted_buckets, sched.attempted_buckets);
  ASSERT_EQ(loaded.metas.size(), 2u);
  EXPECT_EQ(loaded.metas[0]->kernel_name, table[0].kernel_name);
  EXPECT_EQ(loaded.metas[1]->kernel_name, table[1].kernel_name);
}

// Regression test for the variant-ambiguity perf bug: the mangled ELF symbol
// does not encode num_stages / num_ctas_per_sm (they live in cubin
// __constant__ symbols), so multiple tuning variants of one kernel share the
// same kernel_name. A saved schedule must reload the EXACT profiled variant,
// not an arbitrary same-symbol sibling — the old kernel_name→meta map was
// last-writer-wins and silently swapped profiled-best kernels for much slower
// siblings with identical block shapes.
TEST_F(HummingSearchCacheTest, SameSymbolVariantsResolveExactVariant) {
  const std::vector<KernelMeta> table = {
      MakeMeta("_ZN7humming8x256x128_dup", 3072, 7168, 1, 1, 64, /*num_stages=*/3, /*num_ctas_per_sm=*/2),
      MakeMeta("_ZN7humming8x256x128_dup", 3072, 7168, 1, 1, 64, /*num_stages=*/3, /*num_ctas_per_sm=*/4),
      MakeMeta("_ZN7humming8x256x128_dup", 3072, 7168, 1, 1, 64, /*num_stages=*/4, /*num_ctas_per_sm=*/1),
  };
  ASSERT_EQ(table[0].kernel_name, table[1].kernel_name);
  ASSERT_EQ(table[1].kernel_name, table[2].kernel_name);  // same symbol, 3 variants
  const auto cands = FilterCandidates(table);

  HummingMoeSearchStatus::ProfiledSchedule sched;
  sched.size_ms = {1, 2};
  sched.metas = {&table[2], &table[1]};  // profiled bests are NOT the last table entries
  sched.block_ms = {table[2].block_m, table[1].block_m};
  sched.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                 humming_search_internal::kSearchBuckets.end());
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, sched));

  HummingMoeSearchStatus::ProfiledSchedule loaded;
  ASSERT_TRUE(cache_->TryLoad(MakeParams(), cands, loaded));
  ASSERT_EQ(loaded.size_ms, sched.size_ms);
  EXPECT_EQ(loaded.metas[0], &table[2]);  // stages=4, ctas=1 — exact variant
  EXPECT_EQ(loaded.metas[1], &table[1]);  // stages=3, ctas=4 — exact variant
}

// A self-consistent file whose schedule references a variant absent from the
// current candidate set must fail closed (miss), even though same-symbol
// siblings exist: silently substituting a sibling variant is the bug.
TEST_F(HummingSearchCacheTest, MissingVariantFailsClosed) {
  const std::vector<KernelMeta> table = {
      MakeMeta("_ZN7humming8x256x128_dup2", 3072, 7168, 1, 1, 64, /*num_stages=*/3, /*num_ctas_per_sm=*/2),
      MakeMeta("_ZN7humming8x256x128_dup2", 3072, 7168, 1, 1, 64, /*num_stages=*/3, /*num_ctas_per_sm=*/4),
  };
  const auto cands = FilterCandidates(table);

  HummingMoeSearchStatus::ProfiledSchedule sched;
  sched.size_ms = {1};
  sched.metas = {&table[1]};  // stages=3, ctas=4
  sched.block_ms = {table[1].block_m};
  sched.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                 humming_search_internal::kSearchBuckets.end());
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, sched));
  const std::string path = cache_->CacheFilePath(MakeParams(), cands);
  HummingMoeSearchStatus::ProfiledSchedule loaded;

  // a) self-consistent tampering: retune the entry to a variant (stages=9) no
  //    candidate compiled, recompute the payload hash → must miss.
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    doc["schedule"][0]["variant"]["num_stages"] = 9;
    doc["payload_sha256"] = HummingMoeSearchCache::Sha256Hex(
        nlohmann::json({{"params", doc["params"]},
                        {"schedule", doc["schedule"]},
                        {"attempted_buckets", doc["attempted_buckets"]}}).dump());
    std::ofstream(path) << doc.dump();
  }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));

  // b) entry missing the variant object entirely (e.g. foreign writer) → miss.
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, sched));
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    doc["schedule"][0].erase("variant");
    doc["payload_sha256"] = HummingMoeSearchCache::Sha256Hex(
        nlohmann::json({{"params", doc["params"]},
                        {"schedule", doc["schedule"]},
                        {"attempted_buckets", doc["attempted_buckets"]}}).dump());
    std::ofstream(path) << doc.dump();
  }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));
}

TEST_F(HummingSearchCacheTest, TryLoadMissWhenNoFile) {
  const auto table = MakeTable();  // must outlive cands (pointers into it)
  const auto cands = MakeCandidates(table);
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));
}

TEST_F(HummingSearchCacheTest, CorruptFileRejected) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  const std::string path = cache_->CacheFilePath(MakeParams(), cands);
  HummingMoeSearchStatus::ProfiledSchedule loaded;

  // a) truncated / garbage json
  { std::ofstream(path) << "not json at all"; }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));

  // b) tampered payload with stale payload_sha256
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    doc["schedule"][0]["size_m"] = 999;
    std::ofstream(path) << doc.dump();
  }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));

  // c) tampered cache_key (payload hash untouched → still consistent)
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    doc["cache_key"] = std::string(64, '0');
    std::ofstream(path) << doc.dump();
  }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));

  // d) bumped format_version
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    doc["format_version"] = HummingMoeSearchCache::kSearchCacheFormatVersion + 1;
    std::ofstream(path) << doc.dump();
  }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));

  // e) kernel missing from current candidates (e.g. heuristic changed)
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  {
    // schedule references table[1]; reduced candidate set lacks it
    HummingMoeSearchCache::KernelCandidates reduced = {&table[0]};
    EXPECT_FALSE(cache_->TryLoad(MakeParams(), reduced, loaded));
  }

  // f) self-consistent but non-ascending size_ms (payload hash recomputed)
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    std::swap(doc["schedule"][0], doc["schedule"][1]);
    doc["payload_sha256"] = HummingMoeSearchCache::Sha256Hex(
        nlohmann::json({{"params", doc["params"]},
                        {"schedule", doc["schedule"]},
                        {"attempted_buckets", doc["attempted_buckets"]}}).dump());
    std::ofstream(path) << doc.dump();
  }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));
}

TEST_F(HummingSearchCacheTest, TryLoadNoThrowOnBadDir) {
  // Parent path component is a file → filesystem::exists would throw ENOTDIR
  // if the throwing overload were used. Must degrade to a plain miss.
  const auto table = MakeTable();  // must outlive cands (pointers into it)
  const auto cands = MakeCandidates(table);
  { std::ofstream(dir_ + "/notadir") << "i am a file"; }
  HummingMoeSearchCache cache2(dir_ + "/notadir/sub");
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  ASSERT_NO_THROW(EXPECT_FALSE(cache2.TryLoad(MakeParams(), cands, loaded)));
}

TEST_F(HummingSearchCacheTest, OverwriteSelfHeal) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  { std::ofstream(cache_->CacheFilePath(MakeParams(), cands)) << "corrupted"; }
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));  // overwrite heals
  EXPECT_TRUE(cache_->TryLoad(MakeParams(), cands, loaded));
}

// The default-constructed cache must derive its directory from the shared
// JIT-side resolver (single source of truth), not from its own env parsing.
TEST_F(HummingSearchCacheTest, DefaultDirDerivesFromSharedResolver) {
#  ifndef HUMMING_SEARCH_REAL_BACKEND
  GTEST_SKIP() << "The default Humming cache resolver is unavailable in non-SM90 builds";
#  else
  EnvGuard g("KSANA_HUMMING_KERNEL_PATH");
  setenv("KSANA_HUMMING_KERNEL_PATH", dir_.c_str(), 1);
  HummingMoeSearchCache default_cache;
  const auto table = MakeTable();  // must outlive cands (pointers into it)
  const auto cands = MakeCandidates(table);
  const std::string path = default_cache.CacheFilePath(MakeParams(), cands);
  EXPECT_EQ(path, dir_ + "/humming_search_cache/humming_search_" +
                      default_cache.ComputeCacheKey(MakeParams(), cands).substr(0, 16) + "_n3072_k7168_rank0.json");
#  endif
}

TEST_F(HummingSearchCacheTest, EnvDisabledSkipsReadAndWrite) {
  EnvGuard g("HUMMING_SEARCH_CACHE");
  setenv("HUMMING_SEARCH_CACHE", "0", 1);
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_FALSE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  EXPECT_TRUE(std::filesystem::exists(cache_->CacheFilePath(MakeParams(), cands)) == false);
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));
}

TEST_F(HummingSearchCacheTest, EnvRegenerateSkipsLoadButSaves) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  // Seed a valid file with regenerate unset.
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));

  EnvGuard g("HUMMING_SEARCH_REGENERATE");
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));  // forced re-search

  // Re-search result differs (single bucket, different kernel) → Save overwrites.
  HummingMoeSearchStatus::ProfiledSchedule searched;
  searched.size_ms = {1};
  searched.metas = {&table[1]};
  searched.block_ms = {table[1].block_m};
  searched.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                    humming_search_internal::kSearchBuckets.end());
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, searched));
  unsetenv("HUMMING_SEARCH_REGENERATE");
  ASSERT_TRUE(cache_->TryLoad(MakeParams(), cands, loaded));  // loads the overwritten content
  EXPECT_EQ(loaded.size_ms, searched.size_ms);
  EXPECT_EQ(loaded.metas[0]->kernel_name, table[1].kernel_name);
}

TEST_F(HummingSearchCacheTest, AtomicWriteNoTmpResidue) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  std::vector<std::string> entries;
  for (const auto& e : std::filesystem::directory_iterator(dir_)) entries.push_back(e.path().string());
  ASSERT_EQ(entries.size(), 1u);
  EXPECT_EQ(entries[0], cache_->CacheFilePath(MakeParams(), cands));
}

// A self-consistent cache with incomplete attempted_buckets loads via TryLoad
// (TryLoadImpl only checks field presence, not completeness), but
// SearchOrLoadSchedule rejects it as incomplete and re-searches.
TEST_F(HummingSearchCacheTest, IncompleteCacheRejectedBySearchOrLoad) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  // Save a schedule with only partial attempted_buckets (15 of 30).
  HummingMoeSearchStatus::ProfiledSchedule partial = MakeSchedule(table);
  partial.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                   humming_search_internal::kSearchBuckets.begin() + 15);
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, partial));

  // TryLoad itself succeeds (field is present, just incomplete).
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_TRUE(cache_->TryLoad(MakeParams(), cands, loaded));
  EXPECT_EQ(loaded.attempted_buckets.size(), 15u);

  // SearchOrLoadSchedule detects incompleteness and re-searches.
  int profile_calls = 0;
  const auto result = humming_search_internal::SearchOrLoadSchedule(
      *cache_, MakeParams(), cands, 2, std::chrono::milliseconds(0),
      [&](int, int) {
        ++profile_calls;
        return MakeSchedule(table);
      },
      "TEST");
  EXPECT_EQ(profile_calls, 1);  // incomplete cache → re-search
  EXPECT_FALSE(result.size_ms.empty());
}

// A v2-format cache file (format_version=2) must be rejected after the
// v3 bump — it lacks attempted_buckets and cannot be completeness-checked.
TEST_F(HummingSearchCacheTest, V2FormatRejected) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  ASSERT_TRUE(cache_->Save(MakeParams(), cands, MakeSchedule(table)));
  const std::string path = cache_->CacheFilePath(MakeParams(), cands);
  {
    nlohmann::json doc;
    std::ifstream(path) >> doc;
    doc["format_version"] = 2;  // simulate a v2 file
    std::ofstream(path) << doc.dump();
  }
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_FALSE(cache_->TryLoad(MakeParams(), cands, loaded));
}

TEST_F(HummingSearchCacheTest, CompletePeerCacheLoadsWithoutRendezvous) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const auto rank0_params = MakeParams();
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;
  const auto full_schedule = MakeSchedule(table);
  ASSERT_TRUE(cache_->Save(rank0_params, cands, full_schedule));

  HummingMoeSearchStatus::ProfiledSchedule loaded;
  int source_rank = -1;
  ASSERT_TRUE(cache_->TryLoadAnyRank(rank1_params, cands, 2, loaded, source_rank));
  EXPECT_EQ(source_rank, 0);
  EXPECT_EQ(loaded.size_ms, full_schedule.size_ms);
  EXPECT_EQ(loaded.metas, full_schedule.metas);
  EXPECT_FALSE(std::filesystem::exists(dir_ + "/.multirank"));
  EXPECT_FALSE(std::filesystem::exists(cache_->CacheFilePath(rank1_params, cands)));

  ASSERT_TRUE(cache_->Save(rank1_params, cands, loaded));
  ASSERT_TRUE(cache_->TryLoadAnyRank(rank1_params, cands, 2, loaded, source_rank));
  EXPECT_EQ(source_rank, 1);
}

TEST_F(HummingSearchCacheTest, AnyRankLoadRespectsColdAndRegenerate) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const auto params = MakeParams();
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  int source_rank = 7;
  EXPECT_FALSE(cache_->TryLoadAnyRank(params, cands, 2, loaded, source_rank));
  EXPECT_EQ(source_rank, -1);
  EXPECT_FALSE(std::filesystem::exists(dir_ + "/.multirank"));

  ASSERT_TRUE(cache_->Save(params, cands, MakeSchedule(table)));
  EnvGuard regenerate("HUMMING_SEARCH_REGENERATE");
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  EXPECT_FALSE(cache_->TryLoadAnyRank(params, cands, 2, loaded, source_rank));
  EXPECT_EQ(source_rank, -1);
}

TEST_F(HummingSearchCacheTest, MultirankFileRendezvousMissAndShardRoundTrip) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto rank0_params = MakeParams();
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;

  HummingMultirankSearchSession rank0_session;
  HummingMultirankSearchSession rank1_session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank0_params, cands, 2, std::chrono::seconds(1), rank0_session));
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank1_params, cands, 2, std::chrono::seconds(1), rank1_session));
  EXPECT_EQ(rank0_session.generation, rank1_session.generation);

  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(rank0_session, rank0_params, cands));
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(rank1_session, rank1_params, cands));
  ASSERT_TRUE(
      cache_->WaitForMultirankCacheStatuses(rank0_session, rank0_params, cands, std::chrono::seconds(1)));

  HummingMoeSearchStatus::ProfiledSchedule shard0;
  shard0.size_ms = {1};
  shard0.metas = {&table[0]};
  shard0.block_ms = {table[0].block_m};
  shard0.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                  humming_search_internal::kSearchBuckets.end());
  HummingMoeSearchStatus::ProfiledSchedule shard1;
  shard1.size_ms = {2};
  shard1.metas = {&table[1]};
  shard1.block_ms = {table[1].block_m};
  shard1.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                  humming_search_internal::kSearchBuckets.end());
  ASSERT_TRUE(cache_->PublishMultirankShard(rank0_session, rank0_params, cands, shard0));
  ASSERT_TRUE(cache_->PublishMultirankShard(rank1_session, rank1_params, cands, shard1));

  std::vector<HummingMoeSearchStatus::ProfiledSchedule> shards;
  std::vector<bool> present;
  EXPECT_TRUE(
      cache_->CollectMultirankShards(rank0_session, rank0_params, cands, std::chrono::seconds(1), shards, present));
  ASSERT_EQ(shards.size(), 2u);
  EXPECT_EQ(shards[0].size_ms, shard0.size_ms);
  EXPECT_EQ(shards[1].size_ms, shard1.size_ms);
  EXPECT_EQ(present, std::vector<bool>({true, true}));
}

TEST_F(HummingSearchCacheTest, MultirankBarrierCompletesWhenAllStatusesPublished) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto rank0_params = MakeParams();
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;

  HummingMultirankSearchSession rank0_session;
  HummingMultirankSearchSession rank1_session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank0_params, cands, 2, std::chrono::seconds(1), rank0_session));
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank1_params, cands, 2, std::chrono::seconds(1), rank1_session));

  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(rank0_session, rank0_params, cands));
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(rank1_session, rank1_params, cands));
  ASSERT_TRUE(
      cache_->WaitForMultirankCacheStatuses(rank1_session, rank1_params, cands, std::chrono::seconds(1)));
}

TEST_F(HummingSearchCacheTest, MultirankSessionRejectsInvalidRanksAndMissingCommunicationGroup) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto params = MakeParams();
  HummingMultirankSearchSession session;
  const auto no_wait = std::chrono::milliseconds(0);

  params.rank = -1;
  EXPECT_FALSE(cache_->StartOrJoinMultirankSession(params, cands, 2, no_wait, session));
  params.rank = 2;
  EXPECT_FALSE(cache_->StartOrJoinMultirankSession(params, cands, 2, no_wait, session));
  params.rank = 0;
  EXPECT_FALSE(cache_->StartOrJoinMultirankSession(params, cands, 1, no_wait, session));
  params.rank = 1;
  params.parallel_group_key.clear();
  EXPECT_FALSE(cache_->StartOrJoinMultirankSession(params, cands, 2, no_wait, session));
  params.parallel_group_key = MakeParams().parallel_group_key;

  std::filesystem::create_directories(dir_);
  { std::ofstream(dir_ + "/notadir") << "file, not directory"; }
  HummingMoeSearchCache unwritable_cache(dir_ + "/notadir/cache");
  params.rank = 0;
  EXPECT_FALSE(unwritable_cache.StartOrJoinMultirankSession(params, cands, 2, no_wait, session));
}

TEST_F(HummingSearchCacheTest, MultirankCommunicationGroupsAreIsolatedAndStable) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto params = MakeParams();
  HummingMultirankSearchSession first, peer, other, different_world;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 2, std::chrono::milliseconds(0), first));
  params.rank = 1;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 2, std::chrono::milliseconds(0), peer));
  EXPECT_EQ(first.directory, peer.directory);
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(first, MakeParams(), cands));
  // Keys differ only after an embedded NUL: hashing must use all ID bytes.
  params.parallel_group_key.back() ^= 1;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 2, std::chrono::milliseconds(0), other));
  EXPECT_NE(first.directory, other.directory);
  EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(first.directory) / "status_rank0.json"));
  params = MakeParams();
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 3, std::chrono::milliseconds(0), different_world));
  EXPECT_NE(first.directory, different_world.directory);
  // Opaque communication bytes can never escape the cache root.
  params.parallel_group_key = "../../outside";
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 2, std::chrono::milliseconds(0), other));
  EXPECT_EQ(other.directory.find(".."), std::string::npos);
}

TEST_F(HummingSearchCacheTest, MultirankCleanupWaitsForEveryConsumerAndKeepsPersistentCache) {
  const auto table = MakeTable();
  const auto candidates = MakeCandidates(table);
  auto params = MakeParams();
  HummingMultirankSearchSession rank0, rank1;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, candidates, 2, {}, rank0));
  auto retained = rank0;  // an alias must keep this rank active
  const auto directory = rank0.directory;
  ASSERT_TRUE(cache_->Save(params, candidates, MakeSchedule(table)));
  params.rank = 1;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, candidates, 2, {}, rank1));
  rank0 = {};
  rank1 = {};
  EXPECT_TRUE(std::filesystem::exists(directory));
  EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(directory) / "done_rank1"));
  retained = {};
  EXPECT_FALSE(std::filesystem::exists(directory));
  EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(directory).parent_path()));
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  params.rank = 0;
  EXPECT_TRUE(cache_->TryLoad(params, candidates, loaded));
}

TEST_F(HummingSearchCacheTest, ExpiryPreservesLiveSessionsAndReclaimsCrashedParticipants) {
  const auto table = MakeTable();
  const auto candidates = MakeCandidates(table);
  auto params = MakeParams();
  const auto old_time = std::filesystem::file_time_type::clock::now() - std::chrono::hours(25);
  // A child exits without destructing its lease, like an aborted service.
  const auto child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    HummingMultirankSearchSession abandoned;
    if (!cache_->StartOrJoinMultirankSession(params, candidates, 2, {}, abandoned)) _exit(1);
    std::filesystem::last_write_time(abandoned.directory, old_time);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  const auto root = std::filesystem::path(dir_) / ".multirank";
  const auto abandoned_generation = root / HummingMoeSearchCache::Sha256Hex(params.parallel_group_key + "|world=2");
  ASSERT_TRUE(std::filesystem::exists(abandoned_generation));
  params.parallel_group_key += "live";
  HummingMultirankSearchSession live, other;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, candidates, 2, {}, live));
  EXPECT_FALSE(std::filesystem::exists(abandoned_generation));
  std::filesystem::last_write_time(live.directory, old_time);
  params.parallel_group_key += "other";
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, candidates, 2, {}, other));
  EXPECT_TRUE(std::filesystem::exists(live.directory));
  const auto incomplete = live.directory;
  live = {};  // only rank 0 has finished; retain it for a late rank
  EXPECT_TRUE(std::filesystem::exists(incomplete));
  std::filesystem::last_write_time(incomplete, old_time);
  params.parallel_group_key += "restart";
  HummingMultirankSearchSession restart;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, candidates, 2, {}, restart));
  EXPECT_FALSE(std::filesystem::exists(incomplete));
  EXPECT_TRUE(std::filesystem::exists(other.directory));
}

TEST_F(HummingSearchCacheTest, MissingCommunicationGroupUsesLocalSearchWithoutWaiting) {
  EnvGuard regen_guard("HUMMING_SEARCH_REGENERATE");
  unsetenv("HUMMING_SEARCH_REGENERATE");
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto params = MakeParams();
  params.parallel_group_key.clear();
  int calls = 0;
  auto load = [&] {
    return humming_search_internal::SearchOrLoadSchedule(
        *cache_, params, cands, 2, std::chrono::milliseconds(0),
        [&](int owner, int world_size) {
          ++calls;
          EXPECT_EQ(owner, -1);
          EXPECT_EQ(world_size, 1);
          return MakeSchedule(table);
        },
        "TEST");
  };
  EXPECT_EQ(load().metas, MakeSchedule(table).metas);
  EXPECT_EQ(calls, 1);
  EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(dir_) / ".multirank"));
  // A launcher-independent local search still creates a reusable persistent table.
  EXPECT_EQ(load().metas, MakeSchedule(table).metas);
  EXPECT_EQ(calls, 1);
}

TEST_F(HummingSearchCacheTest, MultirankStatusWriteFailureAndInvalidRank) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto params = MakeParams();
  HummingMultirankSearchSession session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 2, std::chrono::milliseconds(0), session));

  params.rank = -1;
  EXPECT_FALSE(cache_->PublishMultirankCacheStatus(session, params, cands));
  params.rank = 2;
  EXPECT_FALSE(cache_->PublishMultirankCacheStatus(session, params, cands));
  params.rank = 0;

  const auto status_path = std::filesystem::path(session.directory) / "status_rank0.json";
  std::filesystem::create_directory(status_path);  // rename cannot replace a nonempty directory.
  { std::ofstream(status_path / "keep") << "keep"; }
  EXPECT_FALSE(cache_->PublishMultirankCacheStatus(session, params, cands));
  for (const auto& entry : std::filesystem::directory_iterator(session.directory))
    EXPECT_EQ(entry.path().filename().string().find(".tmp."), std::string::npos);
  std::filesystem::remove_all(status_path);
  EXPECT_TRUE(cache_->PublishMultirankCacheStatus(session, params, cands));
}

TEST_F(HummingSearchCacheTest, MultirankStatusWaitRejectsInvalidOrMissingStatus) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const auto rank0_params = MakeParams();
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;
  const auto no_wait = std::chrono::milliseconds(0);
  HummingMultirankSearchSession session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank0_params, cands, 2, no_wait, session));
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(session, rank0_params, cands));
  EXPECT_FALSE(cache_->WaitForMultirankCacheStatuses(session, rank0_params, cands, no_wait));

  const auto status_path = std::filesystem::path(session.directory) / "status_rank1.json";
  { std::ofstream(status_path) << "not json"; }
  EXPECT_FALSE(cache_->WaitForMultirankCacheStatuses(session, rank0_params, cands, no_wait));
  std::ofstream(status_path) << nlohmann::json({{"generation", "old"}, {"rank", 1}}).dump();
  EXPECT_FALSE(cache_->WaitForMultirankCacheStatuses(session, rank0_params, cands, no_wait));
  const nlohmann::json wrong_rank_status{{"generation", session.generation}, {"rank", 0}};
  std::ofstream(status_path) << wrong_rank_status.dump();
  EXPECT_FALSE(cache_->WaitForMultirankCacheStatuses(session, rank0_params, cands, no_wait));
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(session, rank1_params, cands));
  EXPECT_TRUE(cache_->WaitForMultirankCacheStatuses(session, rank0_params, cands, no_wait));
}

TEST_F(HummingSearchCacheTest, MultirankShardCollectionPreservesPartialResults) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const auto rank0_params = MakeParams();
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;
  const auto no_wait = std::chrono::milliseconds(0);
  HummingMultirankSearchSession session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank0_params, cands, 2, no_wait, session));

  HummingMoeSearchStatus::ProfiledSchedule shard0;
  shard0.size_ms = {1};
  shard0.metas = {&table[0]};
  shard0.block_ms = {table[0].block_m};
  shard0.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                  humming_search_internal::kSearchBuckets.end());
  ASSERT_TRUE(cache_->PublishMultirankShard(session, rank0_params, cands, shard0));
  std::vector<HummingMoeSearchStatus::ProfiledSchedule> shards;
  std::vector<bool> present;
  EXPECT_FALSE(cache_->CollectMultirankShards(session, rank0_params, cands, no_wait, shards, present));
  EXPECT_EQ(present, std::vector<bool>({true, false}));
  EXPECT_EQ(shards[0].size_ms, shard0.size_ms);

  HummingMoeSearchCache shard_cache(session.directory + "/shards");
  const auto shard1_path = shard_cache.CacheFilePath(rank1_params, cands);
  { std::ofstream(shard1_path) << "not json"; }
  EXPECT_FALSE(cache_->CollectMultirankShards(session, rank0_params, cands, no_wait, shards, present));
  EXPECT_EQ(present, std::vector<bool>({true, false}));

  HummingMoeSearchStatus::ProfiledSchedule shard1;
  shard1.size_ms = {2};
  shard1.metas = {&table[1]};
  shard1.block_ms = {table[1].block_m};
  shard1.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                  humming_search_internal::kSearchBuckets.end());
  ASSERT_TRUE(cache_->PublishMultirankShard(session, rank1_params, cands, shard1));
  EnvGuard regenerate("HUMMING_SEARCH_REGENERATE");
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  EXPECT_TRUE(cache_->CollectMultirankShards(session, rank0_params, cands, no_wait, shards, present));
  EXPECT_EQ(present, std::vector<bool>({true, true}));
  EXPECT_EQ(shards[1].size_ms, shard1.size_ms);

  EnvGuard disabled("HUMMING_SEARCH_CACHE");
  setenv("HUMMING_SEARCH_CACHE", "0", 1);
  EXPECT_FALSE(cache_->PublishMultirankShard(session, rank1_params, cands, shard1));
}

TEST(HummingSearchScheduleTest, DescendingSnakeBalancesAndAssignsEveryBucketOnce) {
  constexpr int kBucketCount = 30;
  for (int world_size : {1, 2, 3, 4, 8, 32}) {
    std::vector<int> counts(world_size, 0);
    for (int bucket = 0; bucket < kBucketCount; ++bucket) {
      const int owner = humming_search_internal::GetBucketOwner(bucket, kBucketCount, world_size);
      ASSERT_GE(owner, 0);
      ASSERT_LT(owner, world_size);
      ++counts[owner];
    }
    EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), 0), kBucketCount);
    const auto [minimum, maximum] = std::minmax_element(counts.begin(), counts.end());
    if (world_size <= 8) {
      EXPECT_LE(*maximum - *minimum, 2);
    }
  }
  // The most expensive buckets are visited first: ranks 0,1,2,3,3,2,1,0.
  for (int descending_index = 0; descending_index < 8; ++descending_index) {
    const int expected = descending_index < 4 ? descending_index : 7 - descending_index;
    EXPECT_EQ(humming_search_internal::GetBucketOwner(kBucketCount - 1 - descending_index, kBucketCount, 4), expected);
  }
  // shard_world_size=1 → GetBucketOwner always returns 0, so shard_rank=-1
  // (local full search fallback) never matches any owner. ProfileAllBuckets
  // guards this with `if (shard_rank >= 0)`, making -1 mean "profile all
  // buckets". This test verifies the precondition for that guard.
  for (int i = 0; i < kBucketCount; ++i) {
    ASSERT_EQ(humming_search_internal::GetBucketOwner(i, kBucketCount, 1), 0);
  }
}

TEST(HummingSearchScheduleTest, MergeSortsShardsAndRestoresBlockSizes) {
  KernelMeta small{};
  small.block_m = 32;
  KernelMeta large{};
  large.block_m = 128;
  std::vector<int64_t> full_buckets(humming_search_internal::kSearchBuckets.begin(),
                                    humming_search_internal::kSearchBuckets.end());
  HummingMoeSearchStatus::ProfiledSchedule first{{8, 1}, {&large, &small}, {0, 0}, full_buckets};
  HummingMoeSearchStatus::ProfiledSchedule second{{4, 8}, {&small, &large}, {0, 0}, full_buckets};

  const auto merged = humming_search_internal::MergeProfiledSchedules({first, second});
  EXPECT_EQ(merged.size_ms, std::vector<int64_t>({1, 4, 8}));
  EXPECT_EQ(merged.metas, (std::vector<const KernelMeta*>{&small, &small, &large}));
  EXPECT_EQ(merged.block_ms, std::vector<int>({32, 32, 128}));
}

TEST(HummingSearchScheduleTest, MergeRejectsMalformedAndConflictingShards) {
  KernelMeta first{};
  KernelMeta second{};
  std::vector<int64_t> full_buckets(humming_search_internal::kSearchBuckets.begin(),
                                    humming_search_internal::kSearchBuckets.end());
  HummingMoeSearchStatus::ProfiledSchedule malformed{{1, 2}, {&first}, {first.block_m}, full_buckets};
  EXPECT_TRUE(humming_search_internal::MergeProfiledSchedules({malformed}).size_ms.empty());

  HummingMoeSearchStatus::ProfiledSchedule shard0{{1}, {&first}, {first.block_m}, full_buckets};
  HummingMoeSearchStatus::ProfiledSchedule shard1{{1}, {&second}, {second.block_m}, full_buckets};
  EXPECT_TRUE(humming_search_internal::MergeProfiledSchedules({shard0, shard1}).size_ms.empty());
}

TEST(HummingSearchScheduleTest, MergeSkipsMissingKernelAndHandlesEmptyInput) {
  EXPECT_TRUE(humming_search_internal::MergeProfiledSchedules({}).size_ms.empty());
  KernelMeta meta{};
  meta.block_m = 64;
  std::vector<int64_t> full_buckets(humming_search_internal::kSearchBuckets.begin(),
                                    humming_search_internal::kSearchBuckets.end());
  HummingMoeSearchStatus::ProfiledSchedule shard{{1, 2}, {nullptr, &meta}, {0, 64}, full_buckets};
  const auto merged = humming_search_internal::MergeProfiledSchedules({shard});
  EXPECT_EQ(merged.size_ms, std::vector<int64_t>({2}));
  EXPECT_EQ(merged.metas, (std::vector<const KernelMeta*>{&meta}));
  EXPECT_EQ(merged.block_ms, std::vector<int>({64}));
}

TEST(HummingSearchScheduleTest, MergeRejectsIncompleteBucketCoverage) {
  // Each shard claims only a subset of buckets → union does not cover all
  // kSearchBuckets → merge returns empty (incomplete search).
  KernelMeta meta{};
  meta.block_m = 64;
  std::vector<int64_t> partial_buckets(humming_search_internal::kSearchBuckets.begin(),
                                       humming_search_internal::kSearchBuckets.begin() + 15);
  HummingMoeSearchStatus::ProfiledSchedule shard{{1}, {&meta}, {meta.block_m}, partial_buckets};
  EXPECT_TRUE(humming_search_internal::MergeProfiledSchedules({shard}).size_ms.empty());
}

TEST_F(HummingSearchCacheTest, SearchOrLoadUsesPeerCacheWithoutProfiling) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto peer = MakeParams();
  peer.rank = 1;
  const auto existing = MakeSchedule(table);
  ASSERT_TRUE(cache_->Save(peer, cands, existing));
  int profile_calls = 0;
  const auto result = humming_search_internal::SearchOrLoadSchedule(
      *cache_, MakeParams(), cands, 2, std::chrono::milliseconds(0),
      [&](int, int) {
        ++profile_calls;
        return HummingMoeSearchStatus::ProfiledSchedule{};
      },
      "TEST");
  EXPECT_EQ(profile_calls, 0);
  EXPECT_EQ(result.size_ms, existing.size_ms);
  EXPECT_EQ(result.metas, existing.metas);
  HummingMoeSearchStatus::ProfiledSchedule saved;
  EXPECT_TRUE(cache_->TryLoad(MakeParams(), cands, saved));
  EXPECT_EQ(saved.size_ms, existing.size_ms);
}

TEST_F(HummingSearchCacheTest, SearchOrLoadProfilesShardsWhenNoCacheDuringRendezvous) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  int profile_calls = 0;
  auto rank0 = std::async(std::launch::async, [&] {
    HummingMoeSearchCache rank0_cache(dir_);
    return humming_search_internal::SearchOrLoadSchedule(
        rank0_cache, MakeParams(), cands, 2, std::chrono::seconds(3),
        [&](int, int) {
          ++profile_calls;
          return MakeSchedule(table);
        },
        "TEST");
  });
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;
  HummingMultirankSearchSession session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank1_params, cands, 2, std::chrono::seconds(3), session));
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(session, rank1_params, cands));
  const auto result = rank0.get();
  EXPECT_GE(profile_calls, 1);  // rank 0 profiles its shard (no cache reuse)
  EXPECT_FALSE(result.size_ms.empty());
}

TEST_F(HummingSearchCacheTest, SearchOrLoadFallsBackWhenStatusWaitTimesOut) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  std::vector<std::pair<int, int>> calls;
  const auto result = humming_search_internal::SearchOrLoadSchedule(
      *cache_, MakeParams(), cands, 2, std::chrono::milliseconds(0),
      [&](int rank, int world_size) {
        calls.emplace_back(rank, world_size);
        return MakeSchedule(table);
      },
      "TEST");
  EXPECT_EQ(calls, (std::vector<std::pair<int, int>>{{-1, 1}}));
  EXPECT_EQ(result.size_ms, std::vector<int64_t>({1, 2}));
  EXPECT_FALSE(result.size_ms.empty());
}

TEST_F(HummingSearchCacheTest, SearchOrLoadUsesLocalSearchWithoutCandidates) {
  const auto table = MakeTable();
  int calls = 0;
  const auto result = humming_search_internal::SearchOrLoadSchedule(
      *cache_, MakeParams(), {}, 2, std::chrono::milliseconds(0),
      [&](int rank, int world_size) {
        ++calls;
        EXPECT_EQ(rank, -1);
        EXPECT_EQ(world_size, 1);
        return MakeSchedule(table);
      },
      "TEST");
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(result.size_ms, std::vector<int64_t>({1, 2}));
  EXPECT_FALSE(result.size_ms.empty());
}

TEST_F(HummingSearchCacheTest, SearchOrLoadFallsBackWhenRendezvousCannotBeCreated) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  std::filesystem::create_directories(dir_);
  { std::ofstream(dir_ + "/notadir") << "file"; }
  HummingMoeSearchCache broken_cache(dir_ + "/notadir/cache");
  int calls = 0;
  const auto result = humming_search_internal::SearchOrLoadSchedule(
      broken_cache, MakeParams(), cands, 2, std::chrono::milliseconds(0),
      [&](int rank, int world_size) {
        ++calls;
        EXPECT_EQ(rank, -1);
        EXPECT_EQ(world_size, 1);
        return MakeSchedule(table);
      },
      "TEST");
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(result.size_ms, std::vector<int64_t>({1, 2}));
  EXPECT_FALSE(result.size_ms.empty());
}

TEST_F(HummingSearchCacheTest, SearchOrLoadFallsBackWhenShardCannotBePublished) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  std::promise<HummingMultirankSearchSession> session_promise;
  auto session_future = session_promise.get_future().share();
  auto rank0 = std::async(std::launch::async, [&] {
    HummingMoeSearchCache rank0_cache(dir_);
    std::vector<int> profiled_ranks;
    auto result = humming_search_internal::SearchOrLoadSchedule(
        rank0_cache, MakeParams(), cands, 2, std::chrono::seconds(3),
        [&](int shard_rank, int) {
          profiled_ranks.push_back(shard_rank);
          if (shard_rank == 0) {
            const auto session = session_future.get();
            HummingMoeSearchCache shard_cache(session.directory + "/shards");
            const auto shard_path = shard_cache.CacheFilePath(MakeParams(), cands);
            std::filesystem::create_directories(shard_path);
            { std::ofstream(shard_path + "/keep") << "keep"; }
          }
          return MakeSchedule(table);
        },
        "TEST");
    return std::make_pair(result, profiled_ranks);
  });
  auto rank1_params = MakeParams();
  rank1_params.rank = 1;
  HummingMultirankSearchSession session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(rank1_params, cands, 2, std::chrono::seconds(3), session));
  ASSERT_TRUE(cache_->PublishMultirankCacheStatus(session, rank1_params, cands));
  session_promise.set_value(session);
  const auto [result, profiled_ranks] = rank0.get();
  EXPECT_EQ(profiled_ranks, std::vector<int>({0, -1}));
  EXPECT_EQ(result.size_ms, std::vector<int64_t>({1, 2}));
}

TEST_F(HummingSearchCacheTest, SearchOrLoadCombinesTwoRanksWithoutGpuProfiling) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto run_rank = [&](int rank) {
    HummingMoeSearchCache rank_cache(dir_);
    auto params = MakeParams();
    params.rank = rank;
    int profile_calls = 0;
    auto schedule = humming_search_internal::SearchOrLoadSchedule(
        rank_cache, params, cands, 2, std::chrono::seconds(3),
        [&](int shard_rank, int world_size) {
          ++profile_calls;
          EXPECT_EQ(shard_rank, rank);
          EXPECT_EQ(world_size, 2);
          HummingMoeSearchStatus::ProfiledSchedule s{{rank + 1}, {&table[rank]}, {table[rank].block_m}};
          s.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                     humming_search_internal::kSearchBuckets.end());
          return s;
        },
        "TEST");
    return std::make_pair(schedule, profile_calls);
  };
  auto rank0 = std::async(std::launch::async, run_rank, 0);
  auto rank1 = std::async(std::launch::async, run_rank, 1);
  const auto [schedule0, calls0] = rank0.get();
  const auto [schedule1, calls1] = rank1.get();
  EXPECT_EQ(calls0, 1);
  EXPECT_EQ(calls1, 1);
  EXPECT_EQ(schedule0.size_ms, std::vector<int64_t>({1, 2}));
  EXPECT_EQ(schedule1.size_ms, schedule0.size_ms);
  EXPECT_EQ(schedule0.metas, (std::vector<const KernelMeta*>{&table[0], &table[1]}));
  EXPECT_EQ(schedule1.metas, schedule0.metas);
}

TEST_F(HummingSearchCacheTest, SearchOrLoadProfilesMissingShardLocally) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  std::promise<void> rank0_done;
  auto rank0_done_future = rank0_done.get_future().share();
  auto run_rank = [&](int rank) {
    HummingMoeSearchCache rank_cache(dir_);
    auto params = MakeParams();
    params.rank = rank;
    std::vector<std::pair<int, int>> calls;
    auto schedule = humming_search_internal::SearchOrLoadSchedule(
        rank_cache, params, cands, 2, std::chrono::seconds(1),
        [&](int shard_rank, int world_size) {
          calls.emplace_back(shard_rank, world_size);
          if (rank == 1) {
            // Hold peer shard until rank 0 takes the missing-owner path, but never hang the suite on a failure.
            EXPECT_EQ(rank0_done_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
          }
          if (shard_rank < 0) return MakeSchedule(table);  // Unexpected fallback is reported by the calls assertion.
          HummingMoeSearchStatus::ProfiledSchedule s{
              {shard_rank + 1}, {&table[shard_rank]}, {table[shard_rank].block_m}};
          s.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                     humming_search_internal::kSearchBuckets.end());
          return s;
        },
        "TEST");
    if (rank == 0) rank0_done.set_value();
    return std::make_pair(schedule, calls);
  };
  auto rank0 = std::async(std::launch::async, run_rank, 0);
  auto rank1 = std::async(std::launch::async, run_rank, 1);
  const auto [schedule0, calls0] = rank0.get();
  const auto [schedule1, calls1] = rank1.get();
  EXPECT_EQ(calls0, (std::vector<std::pair<int, int>>{{0, 2}, {1, 2}}));
  EXPECT_EQ(schedule0.size_ms, std::vector<int64_t>({1, 2}));
  EXPECT_EQ(schedule1.size_ms, schedule0.size_ms);
  EXPECT_EQ(calls1, (std::vector<std::pair<int, int>>{{1, 2}}));
}

TEST_F(HummingSearchCacheTest, SearchOrLoadFallsBackWhenShardsConflict) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto run_rank = [&](int rank) {
    HummingMoeSearchCache rank_cache(dir_);
    auto params = MakeParams();
    params.rank = rank;
    int full_searches = 0;
    auto schedule = humming_search_internal::SearchOrLoadSchedule(
        rank_cache, params, cands, 2, std::chrono::seconds(3),
        [&](int shard_rank, int world_size) {
          if (shard_rank < 0) {
            ++full_searches;
            return MakeSchedule(table);
          }
          EXPECT_EQ(shard_rank, rank);
          EXPECT_EQ(world_size, 2);
          HummingMoeSearchStatus::ProfiledSchedule s{{1}, {&table[rank]}, {table[rank].block_m}};
          s.attempted_buckets.assign(humming_search_internal::kSearchBuckets.begin(),
                                     humming_search_internal::kSearchBuckets.end());
          return s;
        },
        "TEST");
    return std::make_pair(schedule, full_searches);
  };
  auto rank0 = std::async(std::launch::async, run_rank, 0);
  auto rank1 = std::async(std::launch::async, run_rank, 1);
  const auto [schedule0, full0] = rank0.get();
  const auto [schedule1, full1] = rank1.get();
  EXPECT_GE(full0 + full1, 1);
  EXPECT_LE(full0, 1);
  EXPECT_LE(full1, 1);  // A peer can consume the complete fallback result.
  EXPECT_EQ(schedule0.size_ms, std::vector<int64_t>({1, 2}));
  EXPECT_EQ(schedule1.size_ms, schedule0.size_ms);
}

TEST_F(HummingSearchCacheTest, MemoryAndFileShareIdentityAndRegenerateOncePerEpoch) {
  EnvGuard cache_guard("HUMMING_SEARCH_CACHE");
  EnvGuard regen_guard("HUMMING_SEARCH_REGENERATE");
  setenv("HUMMING_SEARCH_CACHE", "0", 1);
  unsetenv("HUMMING_SEARCH_REGENERATE");
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  HummingMoeSearchStatus memory;
  auto params = MakeParams();
  int calls = 0;
  auto load = [&] {
    return humming_search_internal::LoadHummingSearchSchedule(
        memory, *cache_, params, cands, 1, std::chrono::milliseconds(0),
        [&](int, int) {
          ++calls;
          return MakeSchedule(table);
        },
        "TEST");
  };
  auto original = load();
  ASSERT_NE(original, nullptr);
  EXPECT_EQ(load(), original);
  EXPECT_EQ(calls, 1);
  for (auto mutate : std::vector<std::function<void(HummingSearchIdentity&)>>{
           [](auto& p) { ++p.top_k; }, [](auto& p) { ++p.ep_size; }, [](auto& p) { ++p.profile_iters; },
           [](auto& p) { ++p.warmup_iters; }, [](auto& p) { ++p.m_thresh1; },
           [](auto& p) { p.measurement_policy += "-v2"; }}) {
    params = MakeParams();
    mutate(params);
    EXPECT_NE(load(), original);
  }
  EXPECT_EQ(calls, 7);
  params = MakeParams();
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  auto regenerated = load();
  EXPECT_NE(regenerated, original);
  EXPECT_EQ(load(), regenerated);  // Later layers reuse THIS run's fresh result.
  EXPECT_EQ(calls, 8);
  EXPECT_EQ(HummingMoeSearchStatus::GetProfiledMeta(original, 1), &table[0]);
  unsetenv("HUMMING_SEARCH_REGENERATE");
  EXPECT_EQ(load(), regenerated);
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  EXPECT_NE(load(), regenerated);
  EXPECT_EQ(calls, 9);
}

TEST_F(HummingSearchCacheTest, SourceRevisionInvalidatesSameSymbolSearchTable) {
  auto table = MakeTable();
  table[0].source_cache_key = "sm120_hv0.1.13_src3_n3072";
  const auto candidates = MakeCandidates(table);
  const auto params = MakeParams();
  const auto old_key = cache_->ComputeCacheKey(params, candidates);
  ASSERT_TRUE(cache_->Save(params, candidates, MakeSchedule(table)));
  table[0].source_cache_key = "sm120_hv0.1.13_src4_n3072";
  EXPECT_NE(old_key, cache_->ComputeCacheKey(params, candidates));
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_FALSE(cache_->TryLoad(params, candidates, loaded));
}

TEST_F(HummingSearchCacheTest, V3FormatRejected) {
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  const auto params = MakeParams();
  ASSERT_TRUE(cache_->Save(params, cands, MakeSchedule(table)));
  const auto path = cache_->CacheFilePath(params, cands);
  nlohmann::json doc;
  std::ifstream(path) >> doc;
  doc["format_version"] = 3;
  std::ofstream(path) << doc.dump();
  HummingMoeSearchStatus::ProfiledSchedule loaded;
  EXPECT_FALSE(cache_->TryLoad(params, cands, loaded));
}

TEST_F(HummingSearchCacheTest, ColdRankConsumesWarmPeerWithoutWaitingForItsArrival) {
  // Cover both ordinary hits and regenerate: a current-run memory hit must
  // help cold peers even when persistent-file reads are explicitly disabled.
  EnvGuard regen_guard("HUMMING_SEARCH_REGENERATE");
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto params = MakeParams();
  HummingMultirankSearchSession session;
  ASSERT_TRUE(cache_->StartOrJoinMultirankSession(params, cands, 2, std::chrono::milliseconds(0), session));
  auto cold = std::async(std::launch::async, [&] {
    return humming_search_internal::SearchOrLoadSchedule(
        *cache_, params, cands, 2, std::chrono::seconds(3),
        [&](int, int) {
          ADD_FAILURE() << "cold rank should consume peer result";
          return MakeSchedule(table);
        },
        "TEST");
  });
  const auto status = std::filesystem::path(session.directory) / "status_rank0.json";
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!std::filesystem::exists(status) && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(std::filesystem::exists(status));
  params.rank = 1;
  auto warm = std::make_shared<const HummingMoeSearchStatus::ProfiledSchedule>(MakeSchedule(table));
  auto result = humming_search_internal::SearchOrLoadSchedule(
      *cache_, params, cands, 2, std::chrono::seconds(3),
      [&](int, int) {
        ADD_FAILURE() << "warm rank must not profile";
        return MakeSchedule(table);
      },
      "TEST", warm);
  EXPECT_EQ(cold.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  EXPECT_EQ(cold.get().metas, result.metas);
  EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(session.directory) / "status_rank1.json"));
}

TEST_F(HummingSearchCacheTest, ConcurrentServiceGroupsShareTablesButNotRendezvous) {
  EnvGuard regen_guard("HUMMING_SEARCH_REGENERATE");
  setenv("HUMMING_SEARCH_REGENERATE", "1", 1);
  const auto table = MakeTable();
  const auto cands = MakeCandidates(table);
  auto run = [&](int group, int rank) {
    auto params = MakeParams();
    params.rank = rank;
    params.parallel_group_key += "-group-" + std::to_string(group);
    auto result = humming_search_internal::SearchOrLoadSchedule(
        *cache_, params, cands, 2, std::chrono::seconds(3),
        [&](int owner, int) {
          EXPECT_EQ(owner, rank);
          auto shard = MakeSchedule(table);
          shard.metas = {&table[group], &table[group]};
          shard.block_ms = {table[group].block_m, table[group].block_m};
          return shard;
        },
        "TEST");
    for (auto* meta : result.metas) EXPECT_EQ(meta, &table[group]);
    return result;
  };
  std::vector<std::future<HummingMoeSearchStatus::ProfiledSchedule>> tasks;
  for (int group = 0; group < 2; ++group)
    for (int rank = 0; rank < 2; ++rank) tasks.push_back(std::async(std::launch::async, run, group, rank));
  for (auto& task : tasks) EXPECT_FALSE(task.get().size_ms.empty());
}

}  // namespace ksana_llm

#endif  // ENABLE_CUDA
