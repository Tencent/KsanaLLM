/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

namespace ksana_llm {

// Dequantize gathered n-gram rows: fp8 e4m3 values with one ue8m0 scale per `block_size`
// elements, into bf16. The e8m0 byte is a pure power of two, 2^(byte - 127).
//
// `element_num` is the total number of values (rows * width), and the scale buffer holds
// element_num / block_size bytes.
void LaunchEngramDequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                         int block_size, void* stream);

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

}  // namespace ksana_llm
