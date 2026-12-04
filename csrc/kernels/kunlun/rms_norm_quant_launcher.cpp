/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/rms_norm_quant_launcher.h"

#include <xpu/runtime.h>

template <int Group, int Width = 0>
__attribute__((global)) void rms_norm_quant_kernel(const void*, const void*, int8_t*, float*, int64_t, int, float);

template <int Group, int Width>
__attribute__((global)) void rms_norm_quant_prefill_kernel(const void*, const void*, int8_t*, float*, int64_t, float);

namespace {

template <int Group, int Width = 0>
int launch(const void* input, const void* weight, int8_t* quantized, float* scales, int64_t rows, int width, float eps,
           int clusters, XPUStream stream) {
  return rms_norm_quant_kernel<Group, Width>
      <<<clusters, 64, stream>>>(input, weight, quantized, scales, rows, width, eps);
}

}  // namespace

extern "C" int launch_rms_norm_quant(const void* input, const void* weight, int8_t* quantized, float* scales,
                                     int64_t rows, int64_t width, float eps, int clusters, void* stream) {
  if (rows < 0 || width <= 0 || width > 16384 || !(eps > 0.f) || clusters <= 0) return 1;
  if (rows == 0) return 0;
  if (!input || !weight || !quantized || !scales) return 1;
  auto xpu_stream = static_cast<XPUStream>(stream);
  if (width == 5120) {
    if (rows >= 256)
      return rms_norm_quant_prefill_kernel<4, 5120>
          <<<clusters, 64, xpu_stream>>>(input, weight, quantized, scales, rows, eps);
    if (rows <= 32) return launch<32, 5120>(input, weight, quantized, scales, rows, width, eps, clusters, xpu_stream);
    return launch<8, 5120>(input, weight, quantized, scales, rows, width, eps, clusters, xpu_stream);
  }
  if (width <= 1024 && rows > 32)
    return launch<1>(input, weight, quantized, scales, rows, width, eps, clusters, xpu_stream);
  if (width <= 4096) return launch<4>(input, weight, quantized, scales, rows, width, eps, clusters, xpu_stream);
  if (width <= 8192) return launch<8>(input, weight, quantized, scales, rows, width, eps, clusters, xpu_stream);
  return launch<16>(input, weight, quantized, scales, rows, width, eps, clusters, xpu_stream);
}
