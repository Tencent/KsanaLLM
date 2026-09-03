/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "configure/model_config.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace pd_v2 {

// Whether the loaded model uses DSV4 attention (SWA KV + compressor state).
// Capability-based, NOT model-name-based: any model whose config enables
// use_dsv4_attn gets the SWA / compressor-state transfer paths — kimi or
// other models with SWA will work without code changes here.
// Reads the live Environment config (no caching) so config injection in
// tests is honored; the read is one ModelConfig copy per hook invocation,
// negligible next to the scheduling work around it.
// TODO(winminkong): Delete this after DSV4 decode node can use swa prefix cache.
inline bool ModelUsesDsv4Attention() {
  ModelConfig mc;
  return Singleton<Environment>::GetInstance()->GetModelConfig(mc).OK() && mc.use_dsv4_attn;
}

}  // namespace pd_v2
}  // namespace ksana_llm
