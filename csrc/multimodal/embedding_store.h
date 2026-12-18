/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ksana_llm {

struct EmbeddingReference {
  std::string embedding_store_id;
  std::string name;
  uint64_t capacity = 0;
  // Monotonic per-allocation provenance counter inside the owning EmbeddingStore;
  // concurrent live allocations hold distinct generation numbers.
  uint64_t generation = 0;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  // Local mapping state, never serialized. Zero denotes the single-range copy path.
  std::shared_ptr<const std::atomic<size_t>> cuda_chunk_bytes;
};

class EmbeddingAllocation {
 public:
  ~EmbeddingAllocation();
  EmbeddingAllocation(const EmbeddingAllocation&);
  EmbeddingAllocation& operator=(const EmbeddingAllocation&) = delete;
  void* Data(uint64_t offset = 0) const;
  uint64_t Size() const { return Reference().bytes; }
  bool IsCacheHit() const noexcept { return cache_hit_; }
  const EmbeddingReference& Reference() const;

 private:
  struct Memory;
  struct Block;
  explicit EmbeddingAllocation(std::shared_ptr<Block> block);
  EmbeddingAllocation(const EmbeddingAllocation&, bool cached);
  std::shared_ptr<Block> block_;
  bool cached_ = false;
  bool cache_hit_ = false;
  friend class EmbeddingStore;
};

struct EmbeddingTensor {
  void* data = nullptr;
  std::string dtype;
  std::vector<size_t> shape;
  std::shared_ptr<EmbeddingAllocation> owner;
  std::shared_ptr<const EmbeddingReference> reference;
};

// One pool and cache per InferenceService. Cached values retain the same allocations
// as requests; Tensor owners may outlive the service without losing their storage.
class EmbeddingStore {
 public:
  using Value = std::map<std::string, EmbeddingTensor>;
  struct Entry {
    Value tensors;
    std::string metadata;
  };
  explicit EmbeddingStore(uint64_t capacity, bool enable_cache = true);
  ~EmbeddingStore();
  EmbeddingStore(const EmbeddingStore&) = delete;
  EmbeddingStore& operator=(const EmbeddingStore&) = delete;

  Entry Get(const std::string& key);
  // Publish only after the producer or transport has finished writing all tensors.
  void Put(const std::string& key, Value value, std::string metadata = {});
  void Clear();
  // Reserve an uncached batch without retaining a partial reservation while waiting.
  // Blocks until unpinned capacity can satisfy the entire batch; throws std::invalid_argument
  // immediately if the batch exceeds total pool capacity or contains invalid sizes.
  std::vector<std::shared_ptr<EmbeddingAllocation>> WaitAllocate(const std::vector<uint64_t>& bytes);
  // Atomically borrow cache hits and reserve every miss. Failed attempts retain
  // neither readers nor partial allocations. Empty keys bypass the cache.
  // The two result vectors preserve input order: each slot has either a hit or
  // an allocation. With wait=false, an empty result means insufficient space;
  // with wait=true, blocks until in-flight readers release enough space.
  std::pair<std::vector<Entry>, std::vector<std::shared_ptr<EmbeddingAllocation>>> Acquire(
      const std::vector<std::string>& keys, const std::vector<uint64_t>& bytes, bool wait = false);
  // Called outside the memory mutex; the notification must be thread-safe, must not throw or reenter the store.
  void SetWakeup(std::function<void()> wakeup);
  const EmbeddingReference& Reference() const;
  // Creates the shared segment on first use; native clients call this before HELLO.
  void* Data() const;
  bool IsInitialized() const;
  // Removes the /dev/shm directory entry once all peers have attached while
  // keeping existing mappings valid for live and future in-process allocations.
  void Unlink() noexcept;
  bool IsUnlinked() const noexcept;
  // Reclaims orphaned /dev/shm/ksana-embedding-* segments left by crashed or SIGKILLed owners.
  static void CleanupOrphanedSegments() noexcept;
  uint64_t UsedBytes() const;
  uint64_t PinnedBytes() const;
  uint64_t CacheHits() const;
  uint64_t CacheMisses() const;

  // Executors own this process-local mapping cache. It allocates no embedding pool.
  class MappingCache {
   public:
    MappingCache();
    ~MappingCache();

   private:
    std::shared_ptr<void> state_;
  };
  // The aliasing pointer retains the process-local mapping. Engine requests keep
  // their allocation alive until every in-flight schedule (including H2D) ends.
  static std::shared_ptr<void> Map(const EmbeddingReference& reference, bool register_cuda = false);
  // Attach the local registration state before the Executor confirms registration.
  static std::shared_ptr<void> MapForTensor(EmbeddingReference& reference);

 private:
  struct Implementation;
  std::unique_ptr<Implementation> impl_;
};

std::string NewEmbeddingIdentity();

}  // namespace ksana_llm
