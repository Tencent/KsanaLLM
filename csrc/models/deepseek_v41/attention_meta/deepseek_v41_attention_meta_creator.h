/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <memory>

#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.h"

namespace ksana_llm {

// Model-specific AttentionMetaCreator for DeepSeekV4.1.
class DeepSeekV41AttentionMetaCreator : public AttentionMetaCreator {
 public:
  explicit DeepSeekV41AttentionMetaCreator(const Config& config) : AttentionMetaCreator(config) {}

  // Creates a DeepSeekV41SharedAttentionMeta.
  std::unique_ptr<SharedAttentionMeta> CreateSharedAttentionMeta() override;

  std::unique_ptr<FlashAttentionMeta> CreateFlashAttentionMeta() override;

  std::unique_ptr<PagedAttentionMeta> CreatePagedAttentionMeta() override;

  MetaArrays BuildAttentionMetas(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                                 SharedAttentionMeta& shared_meta) override;

  std::unique_ptr<FlashAttentionMetaBuilder> CreateFlashBuilder(const AttentionBuilderConfig& config) override;
  std::unique_ptr<PagedAttentionMetaBuilder> CreatePagedBuilder(const AttentionBuilderConfig& config) override;
  void PrepareLateLayerTailMetadata(const FlashAttentionMeta& flash_meta, SharedAttentionMeta& shared_meta,
                                   const AttentionBuilderConfig& builder_config, bool batch_shared,
                                   const std::vector<std::unique_ptr<PagedAttentionMeta>>& page_metas,
                                   const std::vector<ForwardRequest>& forward_reqs) override;

  // Wire CompressorSlotResource into the V41 shared meta (reuses the V4 pool).
  void WireInflightResources(InflightResourceManager* mgr, SharedAttentionMeta* shared_meta) override;
};

}  // namespace ksana_llm
