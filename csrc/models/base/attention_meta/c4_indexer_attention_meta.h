/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "models/base/attention_meta/indexer_attention_meta.h"

namespace ksana_llm {

// Derived per-batch attention meta for the C4 Indexer component (DSV4 / compress_ratio=4).
struct C4IndexerAttentionMeta : public IndexerAttentionMeta {
  size_t total_dp_compressed_input_ids_len = 0;

  void Reset() override {
    IndexerAttentionMeta::Reset();
    total_dp_compressed_input_ids_len = 0;
  }
};

}  // namespace ksana_llm
