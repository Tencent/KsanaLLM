/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/attention_meta/attention_meta_builder.h"

namespace ksana_llm {

// Rank r's local dense KV length once a request has grown to global_len tokens (0-indexed
// positions [0, global_len)), when tokens are round-robin sharded by position % dcp_size: rank r
// physically stores exactly the positions p in [0, global_len) with p % dcp_size == r, packed
// contiguously (no gaps) in the order they arrive. Exposed (rather than file-local) for unit
// testing; see paged_attention_meta_builder_test.cpp.
int ComputeDcpLocalDenseLen(int global_len, int dcp_size, int dcp_rank);

// Abstract base for paged (decode) attention input builders.
class PagedAttentionMetaBuilder {
 public:
  virtual ~PagedAttentionMetaBuilder() = default;
  virtual void Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) = 0;
};

// Default paged builder: owns the paged-specific prepare logic.
class StandardPagedAttentionMetaBuilder : public PagedAttentionMetaBuilder {
 public:
  explicit StandardPagedAttentionMetaBuilder(const AttentionBuilderConfig& config);

  // Prepares all paged-path tensors in `meta`.
  void Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) override;

 protected:
  const AttentionBuilderConfig& config_;

  // Template-method hook — override to customise layer_kv_cache_ptr capacity and block_table setup.
  // Default: standard capacity (layer_num_on_node × 2).
  virtual void OnPrepareKVCacheBlockTable(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta);

 private:
  // Prepare input_length tensor. Substitutes each request's per-rank local dense KV length
  // (ComputeDcpLocalDenseLen) for its true sequence length when config_.dcp_size > 1.
  void PrepareInputLength(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta);

  // Prepares the DCP write-batch compaction fields (PagedAttentionMeta::dcp_write_row_indices/
  // dcp_write_cache_offset/dcp_write_input_length). Must run after PrepareInputLength, which this
  // reads standard_shared.input_length_host back from. No-op (0-row views) when config_.dcp_size
  // <= 1.
  void PrepareDcpWriteBatch(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta);

  // Prepare rotary embedding position and mask tensors for the decode (paged) path.
  void PrepareDecodeRotary(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta);
};

}  // namespace ksana_llm
