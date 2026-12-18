/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

namespace ksana_llm {

// Kunlun Engram kernels, backed by infer_ops (fused_deepseek_v41_engram_* / engram_dequant_rows).
// Same signatures as layers/engram_compute.h so the shared engram module stays backend-neutral.

// Dequantize FP8 e4m3 rows with UE8M0 per-block scales into bf16. Requires block_size == 32 and width == 256
// (the only geometry the infer_ops kernel supports). `ctx` is the device's xdnn::Context with its stream bound.
void KunlunEngramDequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                         int block_size, void* ctx);

// Convert gathered fp16 table rows to bf16 (fp16 checkpoints carry no per-block scale, so there is no dequant).
void KunlunEngramCastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, void* ctx);

// Engram post-wkv gate: out = residual + gate * value over [token_num, hc_mult, hidden_dim].
// hc_mult must be 4. `out` may alias `residual`.
//
// When input_ids != nullptr and image_token_id >= 0, image rows keep their original residual.
// Masking requires workspace for token_num * hc_mult * hidden_dim bf16 gate outputs, then token_num bool mask
// values, without overlap with inputs or out. No workspace is used otherwise.
// ctx (xdnn::Context) and xpu_ctx (xpytorch::xpu::api::Context) must use the same stream.
void KunlunEngramGate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                      int token_num, int hc_mult, int hidden_dim, float eps, void* ctx, void* xpu_ctx,
                      const int32_t* input_ids = nullptr, int32_t image_token_id = -1, void* workspace = nullptr);

}  // namespace ksana_llm
