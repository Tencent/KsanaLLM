/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "models/glm5_next/attention_meta/glm5_next_attention_meta.h"
#include "models/glm5_next/attention_meta/glm5_next_attention_meta_builder.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta_creator.h"

namespace ksana_llm {

// Glm5Next AttentionMetaCreator extends KimiK3's creator.
// Inherits all MLA / DSA / Indexer / KDA (mamba) initialization; additionally handles kpool state.
class Glm5NextAttentionMetaCreator : public KimiK3AttentionMetaCreator {
 public:
  explicit Glm5NextAttentionMetaCreator(const Config& config) : KimiK3AttentionMetaCreator(config) {}

  // Override to create Glm5Next-typed objects with kpool state fields.
  std::unique_ptr<SharedAttentionMeta> CreateSharedAttentionMeta() override;
  std::unique_ptr<FlashAttentionMeta> CreateFlashAttentionMeta() override;
  std::unique_ptr<PagedAttentionMeta> CreatePagedAttentionMeta() override;

  // Reset the shared tensor shapes.
  MetaArrays BuildAttentionMetas(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                                 SharedAttentionMeta& shared_meta) override;

  // Builders return Glm5Next-specific builders that add kpool state steps.
  std::unique_ptr<FlashAttentionMetaBuilder> CreateFlashBuilder(const AttentionBuilderConfig& config) override;
  std::unique_ptr<PagedAttentionMetaBuilder> CreatePagedBuilder(const AttentionBuilderConfig& config) override;

  void WireInflightResources(InflightResourceManager* mgr, SharedAttentionMeta* shared_meta) override;
};

}  // namespace ksana_llm
