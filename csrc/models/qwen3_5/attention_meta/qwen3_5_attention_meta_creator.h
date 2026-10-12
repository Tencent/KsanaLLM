/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "models/base/attention_meta/attention_meta_creator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.h"

namespace ksana_llm {

class ForwardingContext;

// build-ahead 下 ForwardingContext 有双 ModelInput，而通用的 creator 注入
// （CommonModel::InitRunConfig）只覆盖 active slot —— 这里补齐第二个槽，并让两槽共用 GDN state 池。
// dense 与 MoE 两个模型共用这一份实现。
void AttachQwen35SharedMetaToAllSlots(ForwardingContext* forwarding_context);

// Qwen3.5/3.6 AttentionMetaCreator：标准 flash 路径 + GDN 扩展
// （Qwen35SharedAttentionMeta / Qwen35FlashAttentionMeta / 专属 builder）。
class Qwen35AttentionMetaCreator : public AttentionMetaCreator {
 public:
  // allocate_state_pool=false：只建 meta、不分配 GDN state 池（build-ahead 的 secondary 槽用，
  // 池由 primary 槽共享，见 AttachQwen35SharedMetaToAllSlots）。
  explicit Qwen35AttentionMetaCreator(const Config& config, bool allocate_state_pool = true)
      : AttentionMetaCreator(config), allocate_state_pool_(allocate_state_pool) {}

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

 private:
  bool allocate_state_pool_ = true;
};

}  // namespace ksana_llm
