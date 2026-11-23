/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/base_layer.h"
#include "models/base/layer_creation_context.h"

namespace ksana_llm {

// Buffers used in mHC.
struct MhcBuffers {
  size_t partial_rows_capacity{0};
  size_t mix_width_capacity{0};
  TensorBuffer* norm_buffer;            // sqr_sum ([t])
  TensorBuffer* mix_h_buffer;           // H': [H'^pre, H'^post, H'^res] ([t, (2 + hc) * hc])
  TensorBuffer* h_post_buffer;          // H^post ([t, hc])
  TensorBuffer* h_res_buffer;           // H^res ([t, hc * hc])
  TensorBuffer* h_pre_buffer;           // H^pre ([t, hc])
  TensorBuffer* h_pre_identity_buffer;  // one-hot pre ([t, hc]) for the first sublayer
};

class Mhc {
 public:
  Mhc(const std::string& weight_name, const LayerCreationContext& creation_context, MhcBuffers& mhc_buffers,
      const std::string& norm_weight_name = "");

  ~Mhc() = default;

  static Status CreateBuffers(BufferManager* buffer_mgr, const MhcConfig& mhc_config,
                              const LayerCreationContext& creation_context, MhcBuffers& mhc_buffers);

  // Fused pre-forward: applies before attn/mlp and fuses the subsequent
  // RMSNorm into the collapse.
  // output[0] is already normed after this call.
  Status PreForwardWithNorm(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

  // Applied after attn/mlp
  // Compute output[0] = H^res * output[0] + H^post * input[0]
  // input[0]: [t, d]
  // output[0]: [t, hc, d]
  Status PostForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

  // Applied after embedding lookup
  // Expand input[0] along the hc dimention to get output[0]
  // input[0]: [t, d]
  // output[0]: [t, hc, d]
  Status InitialForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

  // Applied before lmhead
  // 1. Compute output[1] = input[0] * fn
  // 2. Compute output[1] = sigmoid(scale * output[1] / rms + base)
  // 3. Compute output[0] = output[1] * input[0]
  // input[0]: [t, hc, d]
  // output[0]: [t, hc]
  Status FinalForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                      Tensor* workspace_tensor = nullptr);

  // Like PreForwardWithNorm, but for the shifted scheme: the pre coefficients
  // computed from input[0] are applied to the next sublayer's residual instead
  // of this one's.
  // 1. Compute output[0] = prev_pre * input[0], where prev_pre is the one-hot
  //    identity mix for the first sublayer (is_first_sublayer = true) or the
  //    pre stored in the shared buffer by the previous sublayer
  // 2. Compute [H^pre, H^post, H^res] from input[0]; H^pre is stored in the
  //    shared buffer for the next sublayer, H^post and H^res are stored for
  //    the subsequent PostForward call
  // input[0]: [t, hc, d]
  // output[0]: [t, d] already normed
  Status PreShiftForwardWithNorm(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                 bool is_first_sublayer);

  // Post + pre/norm, then coefficient stats; hidden is updated in place.
  Status PostPreShiftForwardWithNorm(std::vector<Tensor>& hidden, std::vector<Tensor>& residual);

  // Shifted-scheme head, applied before lmhead instead of FinalForward:
  // collapse the residual with the pre coefficients stored in the shared
  // buffer by the last sublayer.
  // Compute output[0] = prev_pre * input[0]
  // input[0]: [t, hc, d]
  // output[0]: [t, d]
  Status FinalShiftForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                           Tensor* workspace_tensor = nullptr);

 private:
  bool FusePostPreWithNorm(const Tensor& residual) const;

  Status ComputeShiftCoefficients(const Tensor& residual);

  std::shared_ptr<Context> context_;
  const MhcConfig& mhc_config_;

  MhcBuffers& mhc_buffers_;

  Tensor fn_weight_;     // [(2 + hc) * hc, hc * d] FP32
  Tensor scale_weight_;  // [3] FP32
  Tensor base_weight_;   // [(2 + hc) * hc] FP32
  Tensor norm_weight_;   // [d] T (RMSNorm weight, only for fused path)

  std::unique_ptr<BaseLayer> mhc_layer_;
  std::unique_ptr<BaseLayer> copy_layer_;
};

}  // namespace ksana_llm
