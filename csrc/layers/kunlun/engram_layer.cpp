/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/engram_layer.h"

#include <limits>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/engram_kernel_wrapper.h"

namespace ksana_llm {

Status EngramLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                         std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  KLLM_CHECK_WITH_INFO(parameters.size() == 3, "EngramLayer on Kunlun needs {max_token_num, hc_mult, hidden_units}");
  max_token_num_ = std::any_cast<size_t>(parameters[0]);
  hc_mult_ = std::any_cast<size_t>(parameters[1]);
  hidden_units_ = std::any_cast<size_t>(parameters[2]);
  return Status();
}

// Scratch for the image-row restore, sized for the largest step: the gated output of every row (bf16), then
// the image mask (bool).
size_t EngramLayer::GetWorkspaceSize() {
  return max_token_num_ * hc_mult_ * hidden_units_ * sizeof(bfloat16) + max_token_num_ * sizeof(bool);
}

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

// The gate and the image-row restore share the stream; the workspace carries the gated output and mask.
Status EngramLayer::Gate(const void* residual, const void* kv, const void* q_weight, const void* k_weight, void* out,
                         int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                         const int32_t* input_ids, int32_t image_token_id) {
  void* ctx = context_->device->ext->GetXdnnContext(stream.Get());
  void* xpu_ctx = context_->device->ext->GetXpuKernelContext(stream.Get());
  KLLM_CHECK_WITH_INFO(workspace_buffer_ != nullptr, "EngramLayer on Kunlun: SetWorkspaceBuffer was not called");
  KunlunEngramGate(residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim, eps, ctx, xpu_ctx, input_ids,
                   image_token_id, workspace_buffer_->GetPtr<void>());
  return Status();
}

bool EngramLayer::SupportsKvLayout(EngramKvLayout layout, int hc_mult, int hidden_dim) const {
  return layout.type == EngramKvLayoutType::kTokenMajor && layout.rank_count == 1 && hc_mult > 0 && hidden_dim > 0 &&
         static_cast<int64_t>(hc_mult) * hidden_dim <= std::numeric_limits<int>::max();
}

Status EngramLayer::GateWithLayout(const void* residual, const void* kv, const void* q_weight, const void* k_weight,
                                   void* out, int token_num, int hc_mult, int hidden_dim, float eps, Stream& stream,
                                   const int32_t* input_ids, int32_t image_token_id, EngramKvLayout layout) {
  if (!SupportsKvLayout(layout, hc_mult, hidden_dim) || token_num < 0) {
    return Status(RET_INVALID_ARGUMENT, "Unsupported Engram KV layout or gate geometry");
  }
  if (token_num == 0) return Status();
  if (residual == nullptr || kv == nullptr || q_weight == nullptr || k_weight == nullptr || out == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Engram gate requires non-null device buffers");
  }
  return Gate(residual, kv, q_weight, k_weight, out, token_num, hc_mult, hidden_dim, eps, stream, input_ids,
              image_token_id);
}

}  // namespace ksana_llm
