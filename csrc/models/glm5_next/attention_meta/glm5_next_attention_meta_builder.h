/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.h"

namespace ksana_llm {

// Glm5Next flash builder extends KimiK3's flash builder.
class Glm5NextFlashAttentionMetaBuilder : public KimiK3FlashAttentionMetaBuilder {
 public:
  explicit Glm5NextFlashAttentionMetaBuilder(const AttentionBuilderConfig& config)
      : KimiK3FlashAttentionMetaBuilder(config) {}

  void Build(FlashAttentionMeta& meta, SharedAttentionMeta& shared_meta, size_t dp_total_prefix_len) override;

 private:
  void PrepareKpoolPlan(Glm5NextFlashAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
  void PrepareKpoolSeqLens(Glm5NextFlashAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
};

// Glm5Next paged builder extends KimiK3's paged builder.
class Glm5NextPagedAttentionMetaBuilder : public KimiK3PagedAttentionMetaBuilder {
 public:
  explicit Glm5NextPagedAttentionMetaBuilder(const AttentionBuilderConfig& config)
      : KimiK3PagedAttentionMetaBuilder(config) {}

  void Build(PagedAttentionMeta& meta, SharedAttentionMeta& shared_meta) override;

 private:
#ifdef ENABLE_KUNLUN
  void PrepareSparseMlaDecode(Glm5NextPagedAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
  void PrepareKpoolDecode(Glm5NextPagedAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
  void PrepareKpoolDecodeStep(Glm5NextPagedAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared,
                             KunlunKpoolDecodeMeta& decode, size_t query);
  // One max-batch backing shared by every batch-size bucket. The gathered rows
  // are per-step scratch written and read on the ordered compute stream, so
  // buckets never overlap; a single allocation also keeps captured graph
  // addresses valid and stops the per-bucket O(batch * max_pools) growth.
  Tensor kpool_gathered_backing_;
  size_t kpool_gathered_batch_capacity_ = 0;
  size_t kpool_gathered_pools_capacity_ = 0;
#endif
  void PrepareKpoolWritePlan(Glm5NextPagedAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
  void PrepareKpoolStateIndices(Glm5NextPagedAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
  void PrepareKpoolSeqLens(Glm5NextPagedAttentionMeta& meta, Glm5NextSharedAttentionMeta& glm5_shared);
};

}  // namespace ksana_llm
