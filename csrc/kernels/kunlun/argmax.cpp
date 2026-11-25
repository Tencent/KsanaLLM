/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/argmax.h"

#include "xpu/refactor/xpukernel_aten.h"

#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

namespace xpukernel = xpytorch::xpu::api;

// All supported logits types (FP32/FP16/BF16) use the SDK's int32 index
// output directly, matching the caller-facing 32-bit token slot.

template <typename T>
Status ArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* result, Stream& stream,
              void* device_ctx, void* /*buffer_ptr*/) {
  KLLM_CHECK_WITH_INFO(device_ctx != nullptr, "ArgMax on Kunlun requires device_ctx (xpukernel::Context*)");

  auto* ctx = static_cast<xpukernel::Context*>(device_ctx);
  // xpukernel enqueues work on the stream bound to this context by the caller.
  const int ret = xpukernel::argmax(ctx, xcast(input), reinterpret_cast<int32_t*>(result),
                                    {static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)}, /*axis=*/1);
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, FormatStr("xpukernel int32 argmax failed, ret=%d", ret));
  }

  return Status();
}

template Status ArgMax<float>(const float*, const int32_t, const int32_t, uint32_t*, Stream&, void*, void*);
template Status ArgMax<int16_t>(const int16_t*, const int32_t, const int32_t, uint32_t*, Stream&, void*, void*);
template Status ArgMax<uint16_t>(const uint16_t*, const int32_t, const int32_t, uint32_t*, Stream&, void*, void*);

}  // namespace ksana_llm
