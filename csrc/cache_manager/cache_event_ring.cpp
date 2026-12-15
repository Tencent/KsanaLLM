/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/cache_event_ring.h"

#include <sys/eventfd.h>

#include <cerrno>
#include <stdexcept>

namespace ksana_llm {

CacheEventRing::CacheEventRing(size_t ranks, size_t block_tokens, int wake_fd, size_t capacity)
    : block_tokens_(block_tokens), wake_fd_(wake_fd) {
  if (!ranks || !block_tokens || !capacity) throw std::invalid_argument("invalid cache event ring geometry");
  for (size_t rank = 0; rank < ranks; ++rank) {
    ranks_.push_back(std::make_unique<Rank>(capacity, block_tokens));
  }
}

int64_t CacheEventRing::Store(size_t rank, int64_t parent, const std::vector<int>& tokens) noexcept {
  if (rank >= ranks_.size()) return kNoEventId;
  // Only full blocks are published. Skipping a partial tail is expected.
  if (tokens.size() != block_tokens_) return kNoEventId;
  auto& state = *ranks_[rank];
  if (std::any_of(tokens.begin(), tokens.end(), [](int token) { return token < 0; })) {
    ++state.sequence;
    state.invalid_blocks.fetch_add(1, std::memory_order_relaxed);
    state.dropped.fetch_add(1, std::memory_order_release);
    Wake();
    return kNoEventId;
  }
  const int64_t id = ++state.next_id;
  Append(state, id, parent, tokens.data());
  return id;
}

void CacheEventRing::Remove(size_t rank, int64_t id) noexcept {
  if (rank < ranks_.size()) Append(*ranks_[rank], id, 0, nullptr);
}

void CacheEventRing::Append(Rank& rank, int64_t id, int64_t parent, const int* tokens) noexcept {
  const auto sequence = ++rank.sequence;
  const auto write = rank.write.load(std::memory_order_relaxed);
  if (write - rank.read.load(std::memory_order_acquire) >= rank.records.size()) {
    rank.dropped.fetch_add(1, std::memory_order_release);
  } else {
    const size_t slot = write % rank.records.size();
    rank.records[slot] = {sequence, id, parent, tokens != nullptr};
    if (tokens) std::copy_n(tokens, block_tokens_, rank.tokens.data() + slot * block_tokens_);
    rank.write.store(write + 1, std::memory_order_release);
  }
  Wake();
}

bool CacheEventRing::Pop(size_t rank, Event& event, std::vector<int>& tokens) {
  if (rank >= ranks_.size()) return false;
  auto& state = *ranks_[rank];
  const auto read = state.read.load(std::memory_order_relaxed);
  if (read == state.write.load(std::memory_order_acquire)) return false;
  const size_t slot = read % state.records.size();
  event = state.records[slot];
  if (event.stored) {
    const auto* begin = state.tokens.data() + slot * block_tokens_;
    tokens.assign(begin, begin + block_tokens_);
  } else {
    tokens.clear();
  }
  state.read.store(read + 1, std::memory_order_release);
  return true;
}

void CacheEventRing::SetLoad(size_t rank, Load load) noexcept {
  if (rank >= ranks_.size()) return;
  auto& state = *ranks_[rank];
  if (std::equal(load.begin(), load.end(), state.load.begin(),
                 [](size_t value, const auto& current) { return value == current.load(std::memory_order_relaxed); })) {
    return;
  }
  state.load_version.fetch_add(1);
  for (size_t i = 0; i < load.size(); ++i) state.load[i].store(load[i]);
  state.load_version.fetch_add(1);
  Wake();
}

CacheEventRing::Load CacheEventRing::ReadLoad(size_t rank) noexcept {
  if (rank >= ranks_.size()) return {};
  auto& state = *ranks_[rank];
  const auto version = state.load_version.load();
  if (version % 2 == 0) {
    Load load;
    for (size_t i = 0; i < load.size(); ++i) load[i] = state.load[i].load();
    if (version == state.load_version.load()) state.last_load = load;
  }
  return state.last_load;
}

void CacheEventRing::Wake() noexcept {
  if (wake_pending_.exchange(true, std::memory_order_acq_rel)) return;
  while (eventfd_write(wake_fd_, 1) < 0 && errno == EINTR) {
  }
}

}  // namespace ksana_llm
