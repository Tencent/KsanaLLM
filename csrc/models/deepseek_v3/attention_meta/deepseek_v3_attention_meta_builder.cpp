/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v3/attention_meta/deepseek_v3_attention_meta_builder.h"
#include "models/base/attention_meta/indexer_attention_meta_builder.h"

namespace ksana_llm {

using namespace attention_meta_builder_detail;

// ── Flash builder ──────────────────────────────────────────────────────────

DeepSeekV3FlashAttentionMetaBuilder::DeepSeekV3FlashAttentionMetaBuilder(const AttentionBuilderConfig& config)
    : StandardFlashAttentionMetaBuilder(config) {}

void DeepSeekV3FlashAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                     StandardSharedAttentionMeta& shared_meta) {
  const int layer_factor =
      config_.model_config.dsa != nullptr
          ? 1
          : (config_.layer_num_per_block > 0 ? config_.layer_num_per_block : config_.layer_num_on_node);
  const int kv_factor = config_.model_config.mla != nullptr ? 1 : 2;
  PrepareKVCacheBlockTable(meta, shared_meta, config_, layer_factor, kv_factor);
}

void DeepSeekV3FlashAttentionMetaBuilder::Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta,
                                                size_t dp_total_prefix_len) {
  StandardFlashAttentionMetaBuilder::Build(meta, shared_meta, dp_total_prefix_len);

  auto& dsv3_meta = static_cast<DeepSeekV3FlashAttentionMeta&>(meta);
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);

  // MLA+DSA prefill path: PrepareFlashMla is only needed when use_dsa is also true
  // (pure-MLA prefill does not require tile_scheduler_metadata).
  if (config_.model_config.mla != nullptr && config_.model_config.dsa != nullptr) {
    PrepareFlashMla(dsv3_meta.mla, dsv3_meta.dsa, *shared_meta.GetMLA(), *shared_meta.GetDSA(), standard_meta, config_);
  }
  if (meta.use_cache && config_.model_config.dsa != nullptr) {
    // Prefill: DCP (like dense MLA's) only shards decode-time KV growth; the prompt is always
    // fully replicated on every rank, so apply_dcp_filter is false here.
    PrepareStoreOutLoc(dsv3_meta.dsa, *shared_meta.GetDSA(), meta, config_, /*apply_dcp_filter=*/false);
    PrepareDSAExpandedBlockTable(dsv3_meta.dsa, *shared_meta.GetDSA(), meta, config_);
  }
  // Chunked-KV offset tensors for the MLA flash path (pure-MLA and MLA+DSA).
  if (config_.model_config.mla != nullptr && !meta.dp_reqs.empty()) {
    PrepareChunkKV(*shared_meta.GetMLA(), meta, config_);
  }
  if (config_.model_config.dsa != nullptr && !meta.dp_reqs.empty()) {
    PrepareFlashIndexer(dsv3_meta.indexer, *shared_meta.GetIndexer(), meta, config_);
  }
}

// ── Paged builder ──────────────────────────────────────────────────────────

DeepSeekV3PagedAttentionMetaBuilder::DeepSeekV3PagedAttentionMetaBuilder(const AttentionBuilderConfig& config)
    : StandardPagedAttentionMetaBuilder(config) {}

void DeepSeekV3PagedAttentionMetaBuilder::OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta,
                                                                     StandardSharedAttentionMeta& shared_meta) {
  const int layer_factor =
      config_.model_config.dsa != nullptr
          ? 1
          : (config_.layer_num_per_block > 0 ? config_.layer_num_per_block : config_.layer_num_on_node);
  const int kv_factor = config_.model_config.mla != nullptr ? 1 : 2;
  PrepareKVCacheBlockTable(meta, shared_meta, config_, layer_factor, kv_factor);
}

void DeepSeekV3PagedAttentionMetaBuilder::Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) {
  StandardPagedAttentionMetaBuilder::Build(meta, shared_meta);

  auto& dsv3_meta = static_cast<DeepSeekV3PagedAttentionMeta&>(meta);
  auto& standard_meta = static_cast<StandardAttentionMeta&>(meta);

  if (config_.model_config.mla != nullptr) {
    // Decode path always needs tile_scheduler_metadata regardless of use_dsa.
    PrepareFlashMla(dsv3_meta.mla, dsv3_meta.dsa, *shared_meta.GetMLA(), *shared_meta.GetDSA(), standard_meta, config_);
  }
  if (config_.model_config.dsa != nullptr) {
    // Decode: filter to this rank's own DCP-owned positions (no-op when config_.dcp_size <= 1).
    PrepareStoreOutLoc(dsv3_meta.dsa, *shared_meta.GetDSA(), meta, config_, /*apply_dcp_filter=*/true,
                       meta.dcp_mtp_token_index);
    PrepareDSAExpandedBlockTable(dsv3_meta.dsa, *shared_meta.GetDSA(), meta, config_);
  }
  if (config_.model_config.dsa != nullptr && !meta.dp_reqs.empty()) {
    PreparePagedIndexer(dsv3_meta.indexer, *shared_meta.GetIndexer(), meta, config_);
  }
}

}  // namespace ksana_llm
