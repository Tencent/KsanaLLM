/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace ksana_llm {

// Each rank has one scheduler writer and one publisher reader. Token storage
// is reserved up front so Store/Remove do not allocate or wait.
class CacheEventRing {
 public:
  struct Event {
    uint64_t sequence;
    int64_t id;
    int64_t parent;
    bool stored;
  };
  using Load = std::array<size_t, 4>;  // total blocks, usable blocks, running, waiting

  static constexpr int64_t kNoEventId = 0;
  static constexpr size_t kDefaultCapacity = 8192;
  CacheEventRing(size_t ranks, size_t block_tokens, int wake_fd, size_t capacity = kDefaultCapacity);
  size_t RankCount() const { return ranks_.size(); }
  size_t BlockTokens() const { return block_tokens_; }

  // Returns kNoEventId for an invalid rank, a partial block, or an invalid token ID.
  // Invalid token IDs count as lost updates so the consumer can request recovery.
  int64_t Store(size_t rank, int64_t parent, const std::vector<int>& tokens) noexcept;
  void Remove(size_t rank, int64_t id) noexcept;
  void SetLoad(size_t rank, Load load) noexcept;
  Load ReadLoad(size_t rank) noexcept;
  // The reader can reserve BlockTokens() once to reuse the output buffer.
  bool Pop(size_t rank, Event& event, std::vector<int>& tokens);
  uint64_t Dropped(size_t rank) const {
    return rank < ranks_.size() ? ranks_[rank]->dropped.load(std::memory_order_acquire) : 0;
  }
  uint64_t InvalidBlocks(size_t rank) const {
    return rank < ranks_.size() ? ranks_[rank]->invalid_blocks.load(std::memory_order_relaxed) : 0;
  }

  // Clear the coalesced doorbell before draining all ranks. A concurrent
  // writer either wakes the next poll or becomes visible in this drain.
  void DisarmWake() noexcept { wake_pending_.exchange(false, std::memory_order_acq_rel); }
  void Wake() noexcept;

 private:
  struct Rank {
    Rank(size_t capacity, size_t block_tokens) : records(capacity), tokens(capacity * block_tokens) {}
    std::vector<Event> records;
    std::vector<int> tokens;
    uint64_t sequence = 0;
    int64_t next_id = 0;
    alignas(64) std::atomic<uint64_t> write{0};
    alignas(64) std::atomic<uint64_t> read{0};
    std::atomic<uint64_t> dropped{0};
    std::atomic<uint64_t> invalid_blocks{0};
    std::atomic<uint64_t> load_version{0};
    std::array<std::atomic<size_t>, 4> load{};
    Load last_load{};
  };

  void Append(Rank& rank, int64_t id, int64_t parent, const int* tokens) noexcept;

  const size_t block_tokens_;
  const int wake_fd_;
  std::vector<std::unique_ptr<Rank>> ranks_;
  std::atomic<bool> wake_pending_{false};
};

}  // namespace ksana_llm
