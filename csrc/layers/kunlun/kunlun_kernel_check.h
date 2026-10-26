/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <xpu/runtime.h>

#include <cstddef>
#include <string>

#include "utils/status.h"

namespace ksana_llm {

// Converts a Kunlun kernel return code (0 == success) to a Status for the layer
// to propagate. Shared by the sparse MLA prefill/decode indexers.
inline Status CheckKernel(int rc, const char* name) {
  if (rc == 0) {
    return Status();
  }
  return Status(RET_INVALID_ARGUMENT, std::string(name) + " failed on Kunlun, rc=" + std::to_string(rc));
}

// Reserves a process-static device scratch region that outlives every layer and
// step. The Kunlun runtime has no stream-ordered free, so growing the region
// must drain the stream that writes it first: a previous step's async tail
// copy may still target the old buffer. If that wait fails the buffer is left
// alone rather than freed under an in-flight kernel.
inline Status ReserveScratch(void** base, size_t* cap, size_t bytes, void* stream) {
  if (*cap >= bytes) {
    return Status();
  }
  if (*base != nullptr) {
    if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun scratch grow could not drain its stream");
    }
    xpu_free(*base);
    *base = nullptr;
    *cap = 0;
  }
  if (xpu_malloc(base, bytes) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun scratch allocation failed");
  }
  *cap = bytes;
  return Status();
}

}  // namespace ksana_llm
