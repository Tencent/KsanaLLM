/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include "models/base/attention_meta/flash_attention_meta_builder.h"
#include "models/base/attention_meta/paged_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

namespace ksana_llm {

// Flash (prefill) attention input builder for DeepSeekV4.1.
// Prepares unified compressor/MQA/decode indexer metadata and this prefill bucket's indexer views.
class DeepSeekV41FlashAttentionMetaBuilder : public StandardFlashAttentionMetaBuilder {
 public:
  explicit DeepSeekV41FlashAttentionMetaBuilder(const AttentionBuilderConfig& config)
      : StandardFlashAttentionMetaBuilder(config) {}

  void Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta, size_t dp_total_prefix_len) override;

 protected:
  // DSA/MLA capacity factors for layer_kv_cache_ptr initialisation.
  void OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta) override;
};

// Paged (decode) attention input builder for DeepSeekV4.1.
// Prepares unified compressor/MQA/decode indexer metadata.
class DeepSeekV41PagedAttentionMetaBuilder : public StandardPagedAttentionMetaBuilder {
 public:
  explicit DeepSeekV41PagedAttentionMetaBuilder(const AttentionBuilderConfig& config)
      : StandardPagedAttentionMetaBuilder(config) {}

  void Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) override;

 protected:
  void OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta) override;
};

}  // namespace ksana_llm
