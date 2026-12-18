/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

#include <cinttypes>

namespace ksana_llm {
namespace pd_v2 {

// Debug helper: uint64 address → "0x..." hex string (avoids relying on the
// log stream's std::hex manipulator). Shared by the KV dispatcher and the
// prefill endpoint logs.
inline std::string Hex(uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0x%" PRIx64, v);
  return std::string(buf);
}

}  // namespace pd_v2
}  // namespace ksana_llm
