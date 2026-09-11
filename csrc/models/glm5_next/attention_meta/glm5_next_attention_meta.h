/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/attention_meta/kpool_attention_meta.h"
#include "models/kimi_k3/attention_meta/kimi_k3_attention_meta.h"

namespace ksana_llm {

// Glm5Next shared attention meta — inherits all KimiK3 shared tensors.
struct Glm5NextSharedAttentionMeta : public KimiK3SharedAttentionMeta {
  // Kpool shared tensors.
  KpoolSharedAttentionMeta kpool;

  // Reuse slot resource from the deepseek-v4 compressor.
  CompressorSlotResource* kpool_slot_resource_ = nullptr;

  KpoolSharedAttentionMeta* GetKpool() override { return &kpool; }
  const KpoolSharedAttentionMeta* GetKpool() const override { return &kpool; }

  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, int rank,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout) override;
};

struct Glm5NextFlashAttentionMeta : public KimiK3FlashAttentionMeta {
  // Kpool per-batch tensors.
  KpoolAttentionMeta kpool;

  KpoolAttentionMeta* GetKpool() override { return &kpool; }
  const KpoolAttentionMeta* GetKpool() const override { return &kpool; }
};

struct Glm5NextPagedAttentionMeta : public KimiK3PagedAttentionMeta {
  // Kpool per-batch tensors.
  KpoolAttentionMeta kpool;

  KpoolAttentionMeta* GetKpool() override { return &kpool; }
  const KpoolAttentionMeta* GetKpool() const override { return &kpool; }
};

}  // namespace ksana_llm
