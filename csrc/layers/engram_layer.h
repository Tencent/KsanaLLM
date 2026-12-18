/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "layers/base_layer.h"
#include "layers/engram_kv_layout.h"

namespace ksana_llm {

// Engram compute steps for one layer. The shared module calls only these methods; each backend supplies its own
// implementation (layers/kunlun/engram_layer.cpp, layers/nvidia/engram_layer.cpp). The layer owns the device-specific
// lookup of the kernel context, the same way the other layers do, so the module never reaches into device ext.
class EngramLayer : public BaseLayer {
 public:
#ifdef ENABLE_KUNLUN
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;

  // Scratch bytes needed from the shared layer workspace.
  size_t GetWorkspaceSize() override;
#endif

  // Dequantize FP8 e4m3 rows with UE8M0 per-block scales into bf16. `element_num` counts values, not bytes; the
  // scale buffer holds element_num / block_size bytes.
  Status Dequant(const void* fp8_data, const void* e8m0_scale, void* bf16_out, int64_t element_num, int block_size,
                 Stream& stream);

  // Convert gathered fp16 table rows to bf16. fp16 checkpoints carry no per-block scale, so there is no dequant.
  Status CastF16ToBf16(const void* fp16_in, void* bf16_out, int64_t element_num, Stream& stream);

  // Post-wkv gate, out = residual + gate * value over [token_num, hc_mult, hidden_dim]. `out` may alias `residual`.
  Status Gate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
              int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream, const int32_t* input_ids,
              int32_t image_token_id);

  bool SupportsKvLayout(EngramKvLayout layout, int hc_mult, int hidden_dim) const;

  // The receive view may alias layer workspace only on audited backend stream topologies.
#ifdef ENABLE_CUDA
  bool SupportsKvWorkspaceReuse() const;
#else
  bool SupportsKvWorkspaceReuse() const { return false; }
#endif

  // Explicit physical KV layout; unsupported layouts are rejected before submitting device work.
  Status GateWithLayout(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                        int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                        const int32_t* input_ids, int32_t image_token_id, EngramKvLayout layout);

#ifdef ENABLE_KUNLUN

 private:
  // Geometry used to size the workspace.
  size_t max_token_num_ = 0;
  size_t hc_mult_ = 0;
  size_t hidden_units_ = 0;
#endif
};

}  // namespace ksana_llm
