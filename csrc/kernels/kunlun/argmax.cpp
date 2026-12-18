/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/argmax.h"

#include "xpu/refactor/xpukernel_aten.h"

#include "kernels/kunlun/argmax_kernels_launcher.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

namespace xpukernel = xpytorch::xpu::api;

// All supported logits types (FP32/FP16/BF16) write int32 indices directly,
// matching the caller-facing 32-bit token slot.

template <typename T>
Status ArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* result, Stream& /*stream*/,
              void* device_ctx, void* /*buffer_ptr*/) {
  KLLM_CHECK_WITH_INFO(device_ctx != nullptr, "ArgMax on Kunlun requires device_ctx (xpukernel::Context*)");

  auto* ctx = static_cast<xpukernel::Context*>(device_ctx);
  // The caller binds the sampling stream to this context.
  KLLM_CHECK_WITH_INFO(ctx->dev().type() == xpukernel::kXPU3, "Kunlun greedy argmax requires XPU3");
  KLLM_CHECK_WITH_INFO(batch_size >= 0 && vocab_size > 0, "Invalid Kunlun argmax dimensions");
  const int ret = LaunchGreedyArgMax(input, reinterpret_cast<int32_t*>(result), batch_size, vocab_size, ctx->ncluster(),
                                     ctx->get_stream());
  if (ret != 0) return Status(RET_RUNTIME_FAILED, FormatStr("Kunlun greedy argmax launch failed, ret=%d", ret));

  return Status();
}

template Status ArgMax<float>(const float*, const int32_t, const int32_t, uint32_t*, Stream&, void*, void*);
template Status ArgMax<int16_t>(const int16_t*, const int32_t, const int32_t, uint32_t*, Stream&, void*, void*);
template Status ArgMax<uint16_t>(const uint16_t*, const int32_t, const int32_t, uint32_t*, Stream&, void*, void*);

}  // namespace ksana_llm
