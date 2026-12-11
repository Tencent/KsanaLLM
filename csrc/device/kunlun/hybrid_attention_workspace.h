/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

namespace ksana_llm {

// Owned by one DeviceContext and reused on its primary stream. Signals are
// zeroed at allocation; SDNN clears each consumed slot. Dual launch joins both
// kernels back to that stream before the workspace is reused.
struct HybridAttentionWorkspace {
  HybridAttentionWorkspace() = default;
  HybridAttentionWorkspace(const HybridAttentionWorkspace&) = delete;
  HybridAttentionWorkspace& operator=(const HybridAttentionWorkspace&) = delete;

  // Initialize signals synchronously before publishing the buffers.
  void Allocate(int ncluster);
  // Caller must quiesce the primary stream before calling.
  // Free() releases the buffers without synchronizing.
  void Free();

  int32_t* signals = nullptr;
  void* gathered = nullptr;
  int64_t signal_elems = 0;
  int64_t gathered_elems = 0;
};

}  // namespace ksana_llm
