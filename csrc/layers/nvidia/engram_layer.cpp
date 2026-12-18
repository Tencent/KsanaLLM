/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_layer.h"

#include "layers/engram_compute.h"
#include "layers/nvidia/engram_gate_geometry.h"

namespace ksana_llm {

// CUDA kernels take the raw stream directly, so the layer forwards it to the launcher without a context lookup.
Status EngramLayer::Dequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num,
                            int block_size, Stream& stream) {
  LaunchEngramDequant(fp8_data, e8m0_scale, bf16_out, element_num, block_size, stream.Get());
  return Status();
}

// Same stream forwarding as Dequant.
Status EngramLayer::CastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, Stream& stream) {
  LaunchEngramCastF16ToBf16(fp16_in, bf16_out, element_num, stream.Get());
  return Status();
}

// Same stream forwarding as Dequant; the CUDA gate applies the image-token mask itself.
Status EngramLayer::Gate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                         int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                         const int32_t* input_ids, int32_t image_token_id) {
  LaunchEngramGate(residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim, eps, stream.Get(),
                   input_ids, image_token_id);
  return Status();
}

bool EngramLayer::SupportsKvWorkspaceReuse() const {
#if defined(HAS_SM120) || defined(HAS_SM120A)
  return false;
#else
  return true;
#endif
}

bool EngramLayer::SupportsKvLayout(EngramKvLayout layout, int hc_mult, int hidden_dim) const {
  return SupportsCudaEngramKvLayout(layout, hc_mult, hidden_dim);
}

Status EngramLayer::GateWithLayout(const void* residual, const void* kv, const void* q_weight, const void* k_weight,
                                   void* out, int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                                   const int32_t* input_ids, int32_t image_token_id, EngramKvLayout layout) {
  if (!IsCudaEngramGateGeometryValid(layout, token_num, hc_mult, hidden_dim)) {
    return Status(RET_INVALID_ARGUMENT, "Unsupported Engram KV layout or gate geometry");
  }
  if (token_num == 0) return Status();
  if (residual == nullptr || kv == nullptr || q_weight == nullptr || k_weight == nullptr || out == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Engram gate requires non-null device buffers");
  }
  LaunchEngramGateWithLayout(residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim, eps, stream.Get(),
                             input_ids, image_token_id, layout);
  return Status();
}

}  // namespace ksana_llm
