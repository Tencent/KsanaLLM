/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <xpu/runtime.h>
#include <cstdint>

namespace ksana_llm {

template <typename T>
int LaunchGreedyArgMax(const T* logits, int32_t* output, int batch, int vocab, int clusters, XPUStream stream);

extern template int LaunchGreedyArgMax<float>(const float*, int32_t*, int, int, int, XPUStream);
extern template int LaunchGreedyArgMax<uint16_t>(const uint16_t*, int32_t*, int, int, int, XPUStream);
extern template int LaunchGreedyArgMax<int16_t>(const int16_t*, int32_t*, int, int, int, XPUStream);

}  // namespace ksana_llm
