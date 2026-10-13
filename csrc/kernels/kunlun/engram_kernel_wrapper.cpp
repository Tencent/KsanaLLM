/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/engram_kernel_wrapper.h"

#include <infer_ops.h>
#include <xpu/xdnn.h>

#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

// Engram geometry fixed by the infer_ops kernels.
constexpr int kEngramHeadDim = 256;
constexpr int kEngramQuantBlock = 32;

// `ctx` is the device's own xdnn context, obtained from GetDeviceCtxPtr (the same per-device source the other Kunlun
// kernels use), with its stream already bound. The engram kernels do not create or rebind a context themselves.
void KunlunEngramDequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                         int block_size, void* ctx) {
  KLLM_CHECK_WITH_INFO(block_size == kEngramQuantBlock, "KunlunEngramDequant: block_size must be 32");
  if (element_num == 0) return;
  KLLM_CHECK_WITH_INFO(element_num % kEngramHeadDim == 0, "KunlunEngramDequant: element_num must be a multiple of 256");
  const int64_t rows = element_num / kEngramHeadDim;
  int ret = infer_ops::engram_dequant_rows<xdnn_bf16>(
      static_cast<xdnn::Context*>(ctx), static_cast<const uint8_t*>(fp8_data), static_cast<const uint8_t*>(e8m0_scale),
      static_cast<xdnn_bf16*>(bf16_out), rows, kEngramHeadDim, kEngramQuantBlock);
  KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramDequant: engram_dequant_rows failed");
}

void KunlunEngramCastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, void* ctx) {
  if (element_num == 0) return;
  int ret = xdnn::cast<xdnn_fp16, xdnn_bf16>(static_cast<xdnn::Context*>(ctx),
                                             static_cast<const xdnn_fp16*>(fp16_in),
                                             static_cast<xdnn_bf16*>(bf16_out), element_num);
  KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramCastF16ToBf16: xdnn::cast failed");
}

void KunlunEngramGate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                      int token_num, int hc_mult, int hidden_dim, float eps, void* ctx, const int32_t* input_ids,
                      int32_t image_token_id) {
  KLLM_CHECK_WITH_INFO(hc_mult == 4, "KunlunEngramGate: infer_ops gate requires hc_mult == 4");
  KLLM_CHECK_WITH_INFO(!(input_ids != nullptr && image_token_id >= 0),
                       "KunlunEngramGate: image-token masking is not supported by the infer_ops gate");
  if (token_num == 0) return;
  // clamp mirrors the CUDA gate's signed-sqrt floor (1e-6).
  int ret = infer_ops::fused_deepseek_v41_engram_gate<xdnn_bf16>(
      static_cast<xdnn::Context*>(ctx), static_cast<const xdnn_bf16*>(residual), static_cast<const xdnn_bf16*>(kv),
      static_cast<const xdnn_bf16*>(q_weight), static_cast<const xdnn_bf16*>(k_weight), static_cast<xdnn_bf16*>(out),
      token_num, hc_mult, hidden_dim, eps, /*clamp=*/1e-6f);
  KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramGate: fused_deepseek_v41_engram_gate failed");
}

}  // namespace ksana_llm
