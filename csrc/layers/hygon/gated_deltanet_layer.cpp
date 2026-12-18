/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "layers/gated_deltanet_layer.h"

#include <algorithm>
#include <string>
#include <vector>

#include "kernels/hygon/qwen_gdn_wrapper.h"
#include "utils/ret_code.h"

namespace ksana_llm {

Status GatedDeltaNetLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  if (parameters.size() != 1 || parameters.front().type() != typeid(GdnAttentionLayerParameters)) {
    return Status(RET_INVALID_ARGUMENT, "GDN requires GdnAttentionLayerParameters");
  }
  const auto& p = std::any_cast<const GdnAttentionLayerParameters&>(parameters.front());
  if (inter_data_type_ != TYPE_BF16 || p.conv_kernel_size != 4 || p.num_slots <= 0 || p.layer_stride <= 0 ||
      p.conv_slot_bytes <= 0 || p.rec_row_stride_elems <= 0 || p.gdn_layer_idx < 0 ||
      p.conv_state_len < p.conv_kernel_size - 1 || p.norm_eps <= 0) {
    return Status(RET_INVALID_ARGUMENT, "DCU GDN requires BF16, kernel width 4 and valid FP32 state geometry");
  }
  num_key_heads_ = p.num_key_heads;
  num_value_heads_ = p.num_value_heads;
  head_k_ = p.head_k;
  head_v_ = p.head_v;
  conv_kernel_size_ = p.conv_kernel_size;
  conv_state_len_ = p.conv_state_len;
  state_versions_ = p.state_versions;
  gdn_layer_idx_ = p.gdn_layer_idx;
  num_slots_ = p.num_slots;
  layer_stride_ = p.layer_stride;
  conv_slot_bytes_ = p.conv_slot_bytes;
  conv_slot_stride_elems_ = p.conv_slot_stride_elems;
  rec_row_stride_elems_ = p.rec_row_stride_elems;
  norm_eps_ = p.norm_eps;
  conv1d_weight_ = p.conv1d_weight;
  A_log_ = p.A_log;
  dt_bias_ = p.dt_bias;
  norm_weight_ = p.norm_weight;
  max_step_token_num_ = static_cast<int>(runtime_config.max_step_token_num);

  std::string error;
  if (!PrepareQwenGdnDecodeBf16(num_key_heads_, num_value_heads_, head_k_, head_v_, rank_, &error) ||
      !PrepareQwenGdnPrefillBf16(num_key_heads_, num_value_heads_, head_k_, head_v_, rank_, &error)) {
    return Status(RET_RUNTIME_FAILED, "Required DCU GDN AOT specialization is unavailable: " + error);
  }
  return Status();
}

size_t GatedDeltaNetLayer::GetWorkspaceSize() { return 0; }

Status GatedDeltaNetLayer::ForwardPrefill(const GdnPrefillInputs& inputs, Tensor* output,
                                          const LayerExecContext& exec_ctx) {
  if (inputs.num_tokens == 0) return Status();
  if (inputs.num_tokens < 0 || inputs.num_tokens > max_step_token_num_ || inputs.num_seqs <= 0 ||
      inputs.num_chunks <= 0 || inputs.common.packed_qkvz == nullptr || inputs.common.ba == nullptr ||
      inputs.common.state_base == nullptr || inputs.slot_indices == nullptr || inputs.cu_seqlens == nullptr ||
      inputs.cu_seqlens_host == nullptr || inputs.chunk_indices_i64 == nullptr || inputs.chunk_offsets_i64 == nullptr ||
      inputs.conv_has_initial == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Incomplete DCU GDN prefill inputs");
  }
  Tensor cu(LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(inputs.num_seqs + 1)},
            const_cast<int32_t*>(inputs.cu_seqlens));
  Tensor chunks(LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(inputs.num_chunks), 2},
                const_cast<int64_t*>(inputs.chunk_indices_i64));
  Tensor offsets(LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(inputs.num_seqs + 1)},
                 const_cast<int64_t*>(inputs.chunk_offsets_i64));
  Tensor initial(LOCATION_DEVICE, TYPE_UINT8, {static_cast<size_t>(inputs.num_seqs)},
                 const_cast<uint8_t*>(inputs.conv_has_initial));
  int max_length = 0;
  for (int i = 0; i < inputs.num_seqs; ++i) {
    max_length = std::max(max_length, inputs.cu_seqlens_host[i + 1] - inputs.cu_seqlens_host[i]);
  }
  auto* conv = static_cast<uint8_t*>(inputs.common.state_base) + static_cast<size_t>(gdn_layer_idx_) * layer_stride_;
  auto* recurrent = conv + static_cast<size_t>(state_versions_ == 1 ? 1 : num_slots_) * conv_slot_bytes_;
  std::string error;
  if (!InvokeQwenGdnBf16(*inputs.common.packed_qkvz, *inputs.common.ba, conv1d_weight_, A_log_, dt_bias_, norm_weight_,
                         *output, conv, recurrent, num_slots_, conv_slot_stride_elems_, conv_state_len_,
                         rec_row_stride_elems_, *inputs.slot_indices, &cu, &chunks, &offsets, &initial, max_length,
                         num_key_heads_, num_value_heads_, head_k_, head_v_, conv_kernel_size_, norm_eps_, rank_,
                         GetComputeStream(exec_ctx), &error, nullptr, inputs.snapshots, inputs.snapshot_count,
                         inputs.cu_seqlens_host)) {
    return Status(RET_RUNTIME_FAILED, "DCU GDN prefill failed: " + error);
  }
  return Status();
}

Status GatedDeltaNetLayer::ForwardDecode(const GdnDecodeInputs& inputs, Tensor* output,
                                         const LayerExecContext& exec_ctx) {
  if (inputs.num_tokens == 0) return Status();
  if (inputs.num_tokens < 0 || inputs.num_tokens > max_step_token_num_ || inputs.num_decode_reqs <= 0 ||
      inputs.common.packed_qkvz == nullptr || inputs.common.ba == nullptr || inputs.common.state_base == nullptr ||
      inputs.slot_indices == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Incomplete DCU GDN decode inputs");
  }
  auto* conv = static_cast<uint8_t*>(inputs.common.state_base) + static_cast<size_t>(gdn_layer_idx_) * layer_stride_;
  auto* recurrent = conv + static_cast<size_t>(state_versions_ == 1 ? 1 : num_slots_) * conv_slot_bytes_;
  QwenGdnSpecDecodeParams spec;
  if (state_versions_ > 1) {
    spec.num_accepted = inputs.num_accepted;
    spec.rec_state_indices = inputs.rec_state_indices;
    spec.query_start = inputs.decode_query_start_loc;
    spec.request_count = inputs.num_decode_reqs;
    spec.state_versions = state_versions_;
  } else if (inputs.num_tokens != inputs.num_decode_reqs) {
    return Status(RET_INVALID_ARGUMENT, "Non-speculative GDN decode requires one token per request");
  }
  std::string error;
  if (!InvokeQwenGdnBf16(*inputs.common.packed_qkvz, *inputs.common.ba, conv1d_weight_, A_log_, dt_bias_, norm_weight_,
                         *output, conv, recurrent, num_slots_, conv_slot_stride_elems_, conv_state_len_,
                         rec_row_stride_elems_, *inputs.slot_indices, nullptr, nullptr, nullptr, nullptr, 1,
                         num_key_heads_, num_value_heads_, head_k_, head_v_, conv_kernel_size_, norm_eps_, rank_,
                         GetComputeStream(exec_ctx), &error, state_versions_ > 1 ? &spec : nullptr)) {
    return Status(RET_RUNTIME_FAILED, "DCU GDN decode failed: " + error);
  }
  return Status();
}

}  // namespace ksana_llm
