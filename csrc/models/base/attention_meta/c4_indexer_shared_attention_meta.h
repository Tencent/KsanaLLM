/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/attention_meta/indexer_shared_attention_meta.h"

namespace ksana_llm {

// Derived shared attention meta for the C4 Indexer component (DSV4 / compress_ratio=4).
// Extends IndexerSharedAttentionMeta with C4-specific statistics.
struct C4IndexerSharedAttentionMeta : public IndexerSharedAttentionMeta {
  static constexpr size_t kC4Ratio = 4;

  // ── C4-specific running statistics ────────────────────────────────────────
  size_t dp_context_kv_tokens = 0;

  // Allocates base tensors for the C4 (compress_ratio=4) path.
  // No-op when dsv4_attn is nullptr.
  void Init(const RuntimeConfig& runtime_config, int rank) override;

  // Also resets C4-specific running statistics.
  void ResetCursor() override;
};

}  // namespace ksana_llm
