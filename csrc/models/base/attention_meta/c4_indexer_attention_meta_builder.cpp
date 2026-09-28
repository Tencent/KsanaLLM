/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/c4_indexer_attention_meta_builder.h"

#include "utils/logger.h"

namespace ksana_llm {

namespace {
constexpr size_t kC4Ratio = C4IndexerSharedAttentionMeta::kC4Ratio;
}  // namespace

// ── Public API ────────────────────────────────────────────────────────────────

void PrepareFlashC4Indexer(C4IndexerAttentionMeta& indexer_meta, C4IndexerSharedAttentionMeta& indexer_shared,
                           const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config) {
  // Base path: prepares cu_seq_len_{start,end}, batch_indices, chunk data.
  PrepareFlashIndexer(indexer_meta, indexer_shared, flash_meta, config);

  // C4-specific: compute compressed extend count and dp_context_kv_tokens.
  indexer_meta.total_dp_compressed_input_ids_len = 0;
  for (const auto* req : flash_meta.dp_reqs) {
    const size_t seq_len = req->forwarding_tokens->size();
    const size_t extend_len = req->GetInputIdsLength();
    const size_t prefix_len = seq_len - extend_len;
    const size_t compressed_extend_len = seq_len / kC4Ratio - prefix_len / kC4Ratio;
    indexer_meta.total_dp_compressed_input_ids_len += compressed_extend_len;
    indexer_shared.dp_context_kv_tokens += compressed_extend_len;
  }
}

void PreparePagedC4Indexer(C4IndexerAttentionMeta& indexer_meta, C4IndexerSharedAttentionMeta& indexer_shared,
                           const PagedAttentionMeta& page_meta, const AttentionBuilderConfig& config) {
  // Base path: prepares cu_seq_len_{start,end} (paged)
  PreparePagedIndexer(indexer_meta, indexer_shared, page_meta, config);

  // C4-specific: compressed extend count.
  indexer_meta.total_dp_compressed_input_ids_len = 0;
  for (const auto* req : page_meta.dp_reqs) {
    const size_t seq_len = req->forwarding_tokens->size();
    const size_t extend_len = req->GetInputIdsLength();
    const size_t prefix_len = seq_len - extend_len;
    indexer_meta.total_dp_compressed_input_ids_len += seq_len / kC4Ratio - prefix_len / kC4Ratio;
  }
}

}  // namespace ksana_llm
