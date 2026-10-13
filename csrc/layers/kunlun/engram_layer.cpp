/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_layer.h"

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/engram_kernel_wrapper.h"

namespace ksana_llm {

// The device's xdnn context is taken from the layer's own device ext, with the stream bound, as the other Kunlun
// layers do; the kernel wrapper only receives it.
Status EngramLayer::Dequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                            int block_size, Stream& stream) {
  void* ctx = context_->device->ext->GetXdnnContext(stream.Get());
  KunlunEngramDequant(fp8_data, e8m0_scale, bf16_out, element_num, block_size, ctx);
  return Status();
}

// Same per-device context source as Dequant; the fp16 cast needs no scale and so no block geometry.
Status EngramLayer::CastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, Stream& stream) {
  void* ctx = context_->device->ext->GetXdnnContext(stream.Get());
  KunlunEngramCastF16ToBf16(fp16_in, bf16_out, element_num, ctx);
  return Status();
}

// The image-token mask is rejected inside the wrapper, since the infer_ops gate cannot apply it.
Status EngramLayer::Gate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                         int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                         const int32_t* input_ids, int32_t image_token_id) {
  void* ctx = context_->device->ext->GetXdnnContext(stream.Get());
  KunlunEngramGate(residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim, eps, ctx, input_ids,
                   image_token_id);
  return Status();
}

}  // namespace ksana_llm
