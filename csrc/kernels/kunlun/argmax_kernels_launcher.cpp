/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/argmax_kernels_launcher.h"

#include <type_traits>

__attribute__((global)) void greedy_argmax_fp32_kernel(const float*, int32_t*, int, int);
__attribute__((global)) void greedy_argmax_bf16_kernel(const uint16_t*, int32_t*, int, int);
__attribute__((global)) void greedy_argmax_fp16_kernel(const int16_t*, int32_t*, int, int);

namespace ksana_llm {

template <typename T>
int LaunchGreedyArgMax(const T* logits, int32_t* output, int batch, int vocab, int clusters, XPUStream stream) {
  if constexpr (std::is_same_v<T, float>) {
    return greedy_argmax_fp32_kernel<<<clusters, 64, stream>>>(logits, output, batch, vocab);
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    return greedy_argmax_bf16_kernel<<<clusters, 64, stream>>>(logits, output, batch, vocab);
  } else {
    static_assert(std::is_same_v<T, int16_t>, "Kunlun greedy argmax supports FP32/BF16/FP16");
    return greedy_argmax_fp16_kernel<<<clusters, 64, stream>>>(logits, output, batch, vocab);
  }
}

template int LaunchGreedyArgMax<float>(const float*, int32_t*, int, int, int, XPUStream);
template int LaunchGreedyArgMax<uint16_t>(const uint16_t*, int32_t*, int, int, int, XPUStream);
template int LaunchGreedyArgMax<int16_t>(const int16_t*, int32_t*, int, int, int, XPUStream);

}  // namespace ksana_llm
