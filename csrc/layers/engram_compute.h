/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "layers/engram_kv_layout.h"

namespace ksana_llm {

// CUDA launchers for the Engram compute steps. They are implemented in nvidia/engram_compute.cu and called only by
// layers/nvidia/engram_layer.cpp. The module reaches them through EngramLayer (layers/engram_layer.h), so the Kunlun
// build does not compile or link this header's functions.

// Dequantize gathered n-gram rows: fp8 e4m3 values with one ue8m0 scale per `block_size`
// elements, into bf16. The e8m0 byte is a pure power of two, 2^(byte - 127).
//
// `element_num` is the total number of values (rows * width), not bytes; the scale buffer holds
// element_num / block_size bytes. The row width is NOT a parameter: the backends derive the row
// count from element_num, so each backend imposes its own geometry constraint on that width.
// Kunlun's engram_dequant_rows is fixed at 256-wide rows and block_size == 32 (see
// kernels/kunlun/engram_kernel_wrapper.cpp); the CUDA kernel walks element_num linearly and fixes
// no width. A backend that cannot describe the caller's width must reject it rather than infer a
// row count that silently covers only part of the buffer.
void LaunchEngramDequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                         int block_size, void* stream);

// Convert gathered fp16 table rows to bf16 for the wkv projection (fp16 checkpoints carry no scale, so no dequant).
//
// `element_num` is the total number of values (rows * width), not bytes. Both backends walk it
// linearly, so unlike LaunchEngramDequant this one imposes no row-width constraint.
void LaunchEngramCastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, void* stream);

// Fuse the gated engram value into the residual stream.
//
// `kv` is the wkv projection for one layer, laid out per token as [hc_mult * dim keys][dim value].
// `residual` is [token_num, hc_mult * dim] and is updated in place (out may alias residual).
//
// Per (token, hc copy), with weight = q_weight * k_weight and eps the model's rms norm eps:
//   rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(key^2) + eps)
//   g    = sum(h * weight * key) * rstd / sqrt(dim)
//   gate = sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))
//   out  = h + gate * value
void LaunchEngramGate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                      int token_num, int hc_mult, int hidden_dim, float eps, void* stream,
                      const int32_t* input_ids = nullptr, int32_t image_token_id = -1);

// The caller validates geometry and storage through EngramLayer before using this internal launcher.
void LaunchEngramGateWithLayout(const void* residual, const void* kv, const void* q_weight, const void* k_weight,
                                void* out, int token_num, int hc_mult, int hidden_dim, float eps, void* stream,
                                const int32_t* input_ids, int32_t image_token_id, EngramKvLayout layout);

}  // namespace ksana_llm
