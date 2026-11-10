/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/zixiao/kernel_wrapper.h"

#include "kernels/prompt_score.h"

namespace ksana_llm {

const PromptScoreKernels* GetPromptScoreKernels() { return nullptr; }

Status PromptScoreProbabilities(const void*, DataType, const int32_t*, int32_t, int32_t, int32_t, float*, Stream&) {
  return Status(RET_NOT_IMPLEMENTED, "Compact prompt-score kernels are not supported by this backend.");
}

Status PromptScoreExpand(const float*, const int32_t*, int32_t, float*, Stream&) {
  return Status(RET_NOT_IMPLEMENTED, "Compact prompt-score expansion is not supported by this backend.");
}

}  // namespace ksana_llm
