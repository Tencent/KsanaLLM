/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <vector>

#include "runtime/speculative/common/draft_tokens.h"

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

  size_t GetDraftTokenCount() const { return draft_tokens.size(); }
  void ClearDraftTokens() { draft_tokens.clear(); }
};

}  // namespace ksana_llm
