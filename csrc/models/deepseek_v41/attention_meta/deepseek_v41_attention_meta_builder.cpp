/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"

#include "models/base/attention_meta/dsa_attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"
#include "models/base/attention_meta/mla_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.h"

namespace ksana_llm {

using namespace attention_meta_builder_detail;

// ── Flash builder ──────────────────────────────────────────────────────────

void DeepSeekV41FlashAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                      StandardSharedAttentionMeta& shared_meta) {
  PrepareKVCacheBlockTable(meta, shared_meta, config_, /*layer_factor=*/1, /*kv_factor=*/1);
}

void DeepSeekV41FlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                                 size_t dp_total_prefix_len) {
  StandardFlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  if (meta.dp_reqs.empty()) {
    return;
  }

  auto& dsv41_meta = static_cast<DeepSeekV41FlashAttentionMeta&>(meta);
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);

  PrepareFlashMla(dsv41_meta.mla, dsv41_meta.dsa, dsv41_shared.mla, dsv41_shared.dsa, standard_meta, config_);
  if (meta.use_cache) {
    PrepareStoreOutLoc(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
    PrepareDSAExpandedBlockTable(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
  }
  PrepareMqaV41Flash(dsv41_meta.mqa_v41, dsv41_shared.mqa_v41, meta, config_);
  if (config_.run_mode == RunMode::kMain) {
    PrepareFlashIndexer(dsv41_meta.c1_indexer, dsv41_shared.c1_indexer, meta, config_);
    PrepareFlashIndexer(dsv41_meta.c2_indexer, dsv41_shared.c2_indexer, meta, config_);
  }
}

// ── Paged builder ──────────────────────────────────────────────────────────

void DeepSeekV41PagedAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                      StandardSharedAttentionMeta& shared_meta) {
  PrepareKVCacheBlockTable(meta, shared_meta, config_, /*layer_factor=*/1, /*kv_factor=*/1);
}

void DeepSeekV41PagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  StandardPagedAttentionMetaBuilder::Build(meta, shared_meta);

  if (meta.dp_reqs.empty()) {
    return;
  }

  auto& dsv41_meta = static_cast<DeepSeekV41PagedAttentionMeta&>(meta);
  auto& dsv41_shared = static_cast<DeepSeekV41SharedAttentionMeta&>(shared_meta);
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);

  PrepareFlashMla(dsv41_meta.mla, dsv41_meta.dsa, dsv41_shared.mla, dsv41_shared.dsa, standard_meta, config_);
  PrepareStoreOutLoc(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
  PrepareDSAExpandedBlockTable(dsv41_meta.dsa, dsv41_shared.dsa, meta, config_);
  PrepareMqaV41Paged(dsv41_meta.mqa_v41, dsv41_shared.mqa_v41, meta, config_);
  if (config_.run_mode == RunMode::kMain) {
    PreparePagedIndexer(dsv41_meta.c1_indexer, dsv41_shared.c1_indexer, meta, config_);
    PreparePagedIndexer(dsv41_meta.c2_indexer, dsv41_shared.c2_indexer, meta, config_);
  }
}

}  // namespace ksana_llm
