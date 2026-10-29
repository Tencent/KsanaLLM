/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <cstdint>

namespace ksana_llm {

// Result of the last prefix-cache clear. Written by the scheduler thread when the internal
// /clear_cache request finishes, read back by the HTTP layer through ServingOp so /clear_cache can
// report what it actually did. Only that internal trigger updates it.
struct ClearCacheStats {
  std::atomic<int64_t> sequence{0};
  std::atomic<int64_t> freed_fa_blocks{0};
  std::atomic<int64_t> freed_swa_blocks{0};
  std::atomic<int64_t> skipped_active_swa_blocks{0};
};

inline ClearCacheStats& GetClearCacheStats() {
  static ClearCacheStats stats;
  return stats;
}

}  // namespace ksana_llm
