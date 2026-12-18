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
  int ret = xdnn::cast<xdnn_fp16, xdnn_bf16>(static_cast<xdnn::Context*>(ctx), static_cast<const xdnn_fp16*>(fp16_in),
                                             static_cast<xdnn_bf16*>(bf16_out), element_num);
  KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramCastF16ToBf16: xdnn::cast failed");
}

void KunlunEngramGate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                      int token_num, int hc_mult, int hidden_dim, float eps, void* ctx, void* xpu_ctx,
                      const int32_t* input_ids, int32_t image_token_id, void* workspace) {
  KLLM_CHECK_WITH_INFO(hc_mult == 4, "KunlunEngramGate: infer_ops gate requires hc_mult == 4");
  if (token_num == 0) return;

  // TODO(zhongzhicao): 在host判断本序列是否包含image_token_id，跳过不必要的mask和where
  const bool masked = input_ids != nullptr && image_token_id >= 0;
  // Keep the original residual until the select, even when out aliases it. Writing the gated result to scratch
  // avoids copying the full residual before the gate.
  void* gate_out = masked ? workspace : out;
  bool* image_mask = nullptr;
  auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(xpu_ctx);
  if (masked) {
    KLLM_CHECK_WITH_INFO(workspace != nullptr, "KunlunEngramGate: image masking needs a workspace");
    const int64_t elems = static_cast<int64_t>(token_num) * hc_mult * hidden_dim;
    image_mask = reinterpret_cast<bool*>(static_cast<uint8_t*>(workspace) + elems * sizeof(xdnn_bf16));
    int ret = XpuEqScalar<int32_t>(xpuctx, input_ids, image_mask, image_token_id, token_num);
    KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramGate: image mask failed");
  }

  // clamp mirrors the CUDA gate's signed-sqrt floor (1e-6).
  int ret = infer_ops::fused_deepseek_v41_engram_gate<xdnn_bf16>(
      static_cast<xdnn::Context*>(ctx), static_cast<const xdnn_bf16*>(residual), static_cast<const xdnn_bf16*>(kv),
      static_cast<const xdnn_bf16*>(q_weight), static_cast<const xdnn_bf16*>(k_weight),
      static_cast<xdnn_bf16*>(gate_out), token_num, hc_mult, hidden_dim, eps, /*clamp=*/1e-6f);
  KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramGate: fused_deepseek_v41_engram_gate failed");

  if (masked) {
    // out = image ? residual : gated. The elementwise select allows residual to alias out.
    ret = XpuWhereSelf<bfloat16>(xpuctx, image_mask, {token_num, 1, 1}, static_cast<const bfloat16*>(residual),
                                 static_cast<const bfloat16*>(gate_out), static_cast<bfloat16*>(out),
                                 {token_num, hc_mult, hidden_dim});
    KLLM_CHECK_WITH_INFO(ret == 0, "KunlunEngramGate: image-row restore failed");
  }
}

}  // namespace ksana_llm
