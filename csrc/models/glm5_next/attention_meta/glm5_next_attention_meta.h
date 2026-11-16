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

  // Layer-major INT8 attention pool, [dsa_layers, num_slots, 528]. Empty until
  // kv_cache.dtype=int8 installs it. The slab attention region is left unused.
  Tensor int8_attention_pool;
  // Physical block count the pool above was sized for. Part of the meta so the pool lives and dies with the model
  // instead of a process-lifetime function static.
  int64_t int8_attention_pool_blocks = 0;
  bool int8_attention_pool_ready = false;

  void Init(const RuntimeConfig& runtime_config, int layer_num_on_node, int rank,
            std::shared_ptr<BaseModelCacheLayout> block_cache_layout, bool allocate_mamba_state = true) override;

  // draft 槽用 draft 那一份 sidecar 标志（两个池各自的 boundary 页独立维护）。
  bool is_speculative_draft = false;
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
