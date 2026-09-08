/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.h"

namespace ksana_llm {

// Qwen3.5/3.6 AttentionMetaCreator：标准 flash 路径 + GDN 扩展
// （Qwen3_5SharedAttentionMeta / Qwen3_5FlashAttentionMeta / 专属 builder）。
class Qwen3_5AttentionMetaCreator : public AttentionMetaCreator {
 public:
  explicit Qwen3_5AttentionMetaCreator(const Config& config) : AttentionMetaCreator(config) {}

  // slot 资源从 InflightResourceManager 取（KimiK3/DeepSeekV4 同款）。
  void WireInflightResources(InflightResourceManager* mgr, SharedAttentionMeta* shared_meta) override;

  std::unique_ptr<SharedAttentionMeta> CreateSharedAttentionMeta() override;
  std::unique_ptr<FlashAttentionMeta> CreateFlashAttentionMeta() override;

  // 每步：重置 shared meta 的 GDN 计数（两个 builder 分侧累加）。GDN 布局与
  // state 池由 CreateSharedAttentionMeta 内的 InitGdnStatePool 自持。
  MetaArrays BuildAttentionMetas(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                                 SharedAttentionMeta& shared_meta) override;

  std::unique_ptr<FlashAttentionMetaBuilder> CreateFlashBuilder(const AttentionBuilderConfig& config) override;
  std::unique_ptr<PagedAttentionMetaBuilder> CreatePagedBuilder(const AttentionBuilderConfig& config) override;
};

}  // namespace ksana_llm
