/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/c4_indexer_shared_attention_meta.h"
#include "configure/environment.h"
#include "utils/singleton.h"

namespace ksana_llm {

void C4IndexerSharedAttentionMeta::Init(const RuntimeConfig& runtime_config, int rank) {
  const auto* base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig().get();
  if (base_cfg->dsv4_attn == nullptr) {
    return;
  }

  // Allocate base tensors with C4 compress ratio (bypasses dsa guard in base Init).
  IndexerSharedAttentionMeta::InitCore(runtime_config, rank, static_cast<int>(kC4Ratio));
}

void C4IndexerSharedAttentionMeta::ResetCursor() {
  IndexerSharedAttentionMeta::ResetCursor();
  dp_context_kv_tokens = 0;
}

}  // namespace ksana_llm
