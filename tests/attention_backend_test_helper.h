/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/attention_backend/attention_backend_manager.h"

namespace ksana_llm {

// Initialize() dlopens every FlashAttention lib (seconds); reuse it, but Reset() first if the attn config changed.
inline void EnsureAttentionBackendInitialized() {
  auto attention_backend_manager = AttentionBackendManager::GetInstance();
  if (!attention_backend_manager->IsReady()) {
    attention_backend_manager->Initialize();
  }
}

}  // namespace ksana_llm
