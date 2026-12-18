/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fmt/format.h"
#include "runtime/speculative/common/draft_tokens.h"
#include "utils/status.h"

namespace ksana_llm {

// Speculative decoding state owned by each ExecutorInferRequest.
// Isolated from the main inference flow to provide clear ownership
// boundaries between speculative and main execution paths.
struct SpeculativeState {
  DraftTokens draft_tokens;

  // Draft tokens that were accepted by the main model verification.
  std::vector<int> accepted_tokens;

  // Number of draft tokens appended to forwarding_tokens.
  // Tracked to correctly undo speculative padding during state restore.
  size_t forwarding_tokens_draft_num = 0;

  // Tokens whose NextN (layer 45) KV and indexer state have been written.
  // Target kv_cached_token_num counts a different cache and must not be reused as this length.
  size_t nextn_cached_token_num = 0;
  // Set once when the ledger had to be resynced, so a per-request condition is reported once instead of on every
  // step of every request. Both this flag and nextn_cached_token_num are per-request state: they must be cleared
  // whenever an ExecutorInferRequest is reused for a new request (today the request object is dropped on completion,
  // so the fields start at their defaults; a future object pool has to reset them explicitly).
  bool nextn_ledger_resynced = false;

  // Set on the first time this request is admitted. Stops a later, longer
  // prefix_cache_len (this request's own cached tokens) from being copied
  // into the NextN ledger.
  bool nextn_prefix_hit_applied = false;

  size_t GetDraftTokenCount() const { return draft_tokens.size(); }
  void ClearDraftTokens() { draft_tokens.clear(); }
};

// write_pos is the first new NextN token. A start past the ledger is a hole:
// the target cache advanced through a span that never ran NextN.
inline Status NoteNextnCacheWrite(SpeculativeState& state, int64_t req_id, size_t write_pos, size_t count) {
  if (count == 0) {
    return Status();
  }
  size_t& cached = state.nextn_cached_token_num;
  if (write_pos > cached) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("NextN cache hole: req {} writes at {} but only {} tokens have "
                                                    "NextN state",
                                                    req_id, write_pos, cached));
  }
  const size_t end = write_pos + count;
  if (end > cached) {
    cached = end;
  }
  return Status();
}

// NextN row i is hidden[i] + embedding(token[i + 1]). A hit of N target tokens
// shares NextN rows [0, N). Row N - 1 already depends on token[N], the first
// token that was not matched, so the ledger stops one short of the target hit.
// The hitter recomputes that row into a private copy of the block.
// Index, inside the request's own FA block list, of the block that carries the NextN boundary row: the last
// block of the matched prefix. A prefix that is not block aligned has no well-defined boundary block -- the
// capture side and the replay side would then pick different blocks -- so say so instead of dividing.
inline constexpr size_t kNoNextnBoundaryIndex = static_cast<size_t>(-1);
inline size_t NextnBoundaryIndex(size_t prefix_cache_len, size_t block_token_num) {
  if (block_token_num == 0 || prefix_cache_len < block_token_num || prefix_cache_len % block_token_num != 0) {
    return kNoNextnBoundaryIndex;
  }
  return prefix_cache_len / block_token_num - 1;
}

inline size_t NextnLedgerLengthForPrefixHit(int prefix_cache_len) {
  if (prefix_cache_len <= 0) {
    return 0;
  }
  return static_cast<size_t>(prefix_cache_len - 1);
}

// A cross-request hit reuses pages whose NextN KV was written before those
// pages became shareable. Record that length once. Do not call this again to
// paper over a later hole.
inline void InheritNextnCacheFromPrefixHit(SpeculativeState& state, int prefix_cache_len) {
  if (state.nextn_prefix_hit_applied) {
    return;
  }
  state.nextn_prefix_hit_applied = true;
  if (prefix_cache_len > 0 && state.nextn_cached_token_num == 0) {
    state.nextn_cached_token_num = NextnLedgerLengthForPrefixHit(prefix_cache_len);
  }
}

}  // namespace ksana_llm
