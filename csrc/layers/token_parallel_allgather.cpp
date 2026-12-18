/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/base_moe_layer.h"

#include "utils/logger.h"

namespace ksana_llm {

Status TokenParallelAllGather(Tensor*, Tensor*, size_t, const std::shared_ptr<Context>&, int) {
  KLLM_THROW("TokenParallelAllGather is not supported on this device.");
}

}  // namespace ksana_llm
