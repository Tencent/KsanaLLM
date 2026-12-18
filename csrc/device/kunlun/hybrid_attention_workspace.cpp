/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "device/kunlun/hybrid_attention_workspace.h"

#include <vector>

#include "device/kunlun/xpu_utils.h"

namespace ksana_llm {

void HybridAttentionWorkspace::Allocate(int ncluster) {
  if (gathered) return;
  KLLM_CHECK(ncluster > 0);
  // Upstream uses 64 signals per cluster and ring_depth * slot_tokens <= 3 * 1280.
  signal_elems = int64_t{64} * ncluster;
  gathered_elems = int64_t{3} * 1280 * ncluster * 512;
  const size_t signal_bytes = signal_elems * sizeof(int32_t);
  const size_t gathered_bytes = gathered_elems * sizeof(uint16_t);
  try {
    void* signal_buffer = nullptr;
    XPU_CHECK(xpu_malloc(&signal_buffer, signal_bytes));
    signals = static_cast<int32_t*>(signal_buffer);
    // Initialize once with a synchronous copy. SDNN returns consumed slots to
    // zero, and dual launch joins both kernels before this workspace is reused.
    const std::vector<int32_t> zero_signals(signal_elems, 0);
    XPU_CHECK(xpu_memcpy(signals, zero_signals.data(), signal_bytes, XPU_HOST_TO_DEVICE));
    const int l3_ret = xpu_malloc(&gathered, gathered_bytes, XPU_MEM_L3);
    if (l3_ret != 0) {
      gathered = nullptr;
      KLLM_LOG_WARNING << "Hybrid attention L3 ring allocation failed, ret=" << l3_ret << ", bytes=" << gathered_bytes
                       << "; using GM ring";
      XPU_CHECK(xpu_malloc(&gathered, gathered_bytes));
    }
    KLLM_LOG_INFO << "Hybrid attention KV ring: " << (l3_ret == 0 ? "L3" : "GM") << ", bytes=" << gathered_bytes;
  } catch (...) {
    Free();
    throw;
  }
}

void HybridAttentionWorkspace::Free() {
  if (signals) xpu_free(signals);
  if (gathered) xpu_free(gathered);
  signals = nullptr;
  gathered = nullptr;
  signal_elems = 0;
  gathered_elems = 0;
}

}  // namespace ksana_llm
