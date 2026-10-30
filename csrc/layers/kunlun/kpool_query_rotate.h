/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "device/device_types.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "utils/logger.h"

// kpool query rotation shared by the flash (prefill) and paged (decode) sparse
// MLA indexers. Both use the same scaled 128x128 Hadamard, uploaded to the
// device once from layer Init.
namespace ksana_llm {
namespace kunlun_kpool {

inline const std::vector<float>& Hadamard128() {
  static const std::vector<float> matrix = [] {
    std::vector<float> h(1, 1.f);
    while (h.size() < 128 * 128) {
      const int n = static_cast<int>(std::sqrt(static_cast<float>(h.size())));
      std::vector<float> next(static_cast<size_t>(2 * n) * 2 * n);
      for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
          const float v = h[static_cast<size_t>(r * n + c)];
          next[static_cast<size_t>(r * 2 * n + c)] = v;
          next[static_cast<size_t>(r * 2 * n + n + c)] = v;
          next[static_cast<size_t>((r + n) * 2 * n + c)] = v;
          next[static_cast<size_t>((r + n) * 2 * n + n + c)] = -v;
        }
      }
      h.swap(next);
    }
    const float scale = 1.f / std::sqrt(128.f);
    for (float& v : h) {
      v *= scale;
    }
    return h;
  }();
  return matrix;
}

// One process-wide device copy of the bf16 Hadamard matrix.
inline bfloat16*& HadamardMatrix() {
  static bfloat16* matrix = nullptr;
  return matrix;
}

// Uploads the Hadamard matrix. Idempotent; call from layer Init so the first
// forward does not allocate. Returns 0 on success.
inline int InitHadamardMatrix() {
  bfloat16*& matrix = HadamardMatrix();
  if (matrix != nullptr) {
    return 0;
  }
  const std::vector<float>& h = Hadamard128();
  std::vector<uint16_t> host(h.size());
  for (size_t i = 0; i < h.size(); ++i) {
    host[i] = kunlun_host::Fp32ToBf16Rounded(h[i]);
  }
  KLLM_CHECK_WITH_INFO(xpu_malloc(reinterpret_cast<void**>(&matrix), host.size() * sizeof(uint16_t)) == 0 &&
                           matrix != nullptr,
                       "Kunlun kpool Hadamard matrix allocation failed");
  KLLM_CHECK_WITH_INFO(xpu_memcpy(matrix, host.data(), host.size() * sizeof(uint16_t), XPU_HOST_TO_DEVICE) == 0,
                       "Kunlun kpool Hadamard matrix upload failed");
  return 0;
}

// q is [rows, 128]. Matches xsglang klx_rotate_activation: one gemm with the
// scaled Hadamard, then the result is stored back over q. InitHadamardMatrix
// must have run first. Returns the failing kernel's rc, or 0.
inline int RotateQueries(xpytorch::xpu::api::Context* xpu_ctx, xdnn::Context* xdnn_ctx, bfloat16* q, bfloat16* scratch,
                         int64_t rows) {
  bfloat16* matrix = HadamardMatrix();
  KLLM_CHECK_WITH_INFO(matrix != nullptr, "Kunlun kpool Hadamard matrix is not initialized");
  constexpr int kDim = 128;
  int rc = XpuFcFusion<bfloat16, bfloat16, bfloat16>(xdnn_ctx, q, matrix, scratch, rows, kDim, kDim, /*x_trans=*/false,
                                                     /*w_trans=*/false, nullptr, nullptr, nullptr);
  if (rc != 0) {
    return rc;
  }
  return XpuCopy<bfloat16>(xpu_ctx, scratch, q, rows * kDim);
}

}  // namespace kunlun_kpool
}  // namespace ksana_llm
