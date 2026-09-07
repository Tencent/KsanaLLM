/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "models/base/base_model_config.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace pd_v2 {

// Whether the loaded model uses DSV4 attention (SWA KV + compressor state).
// Capability-based, NOT model-name-based: any model whose config enables
// dsv4_attn gets the SWA / compressor-state transfer paths — kimi or
// other models with SWA will work without code changes here.
// Reads the live Environment config (no caching) so config injection in
// tests is honored; the read is one shared_ptr copy per hook invocation,
// negligible next to the scheduling work around it.
// TODO(winminkong): Delete this after DSV4 decode node can use swa prefix cache.
inline bool ModelUsesDsv4Attention() {
  auto mc = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  return mc && mc->dsv4_attn != nullptr;
}

}  // namespace pd_v2
}  // namespace ksana_llm
