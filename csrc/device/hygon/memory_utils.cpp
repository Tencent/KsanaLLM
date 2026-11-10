/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "utils/memory_utils.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {

// DeepSeek's device address-list copies are not implemented on this backend.
// Match the common empty-list contract, then reject at the actual operation.
void BatchMemoryD2D(const Tensor& src_addr_list, const Tensor&, size_t, size_t, size_t block_size, Stream&) {
  if (src_addr_list.shape.empty() || src_addr_list.shape[0] == 0 || block_size == 0) {
    return;
  }
  KLLM_THROW("BatchMemoryD2D is not implemented on DCU.");
}

}  // namespace ksana_llm
