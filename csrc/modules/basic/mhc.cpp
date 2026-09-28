/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/mhc.h"

#include "device/device_utils.h"
#include "layers/mhc_layer.h"

namespace ksana_llm {

namespace {

const MhcConfig& RequireMhcConfig(const BaseModelConfig* base_cfg) {
  KLLM_CHECK_WITH_INFO(base_cfg->mhc != nullptr, "Mhc module requires a non-null mhc config");
  return *base_cfg->mhc;
}

}  // namespace

Mhc::Mhc(const std::string& weight_name, const LayerCreationContext& creation_context, MhcBuffers& mhc_buffers,
         const std::string& norm_weight_name)
    : context_(creation_context.context),
      mhc_config_(RequireMhcConfig(creation_context.base_cfg)),
      mhc_buffers_(mhc_buffers) {
  mhc_layer_ = std::make_unique<MhcLayer>();
  mhc_layer_->Init({creation_context.base_cfg->layernorm_eps, mhc_config_.hc_mult, mhc_config_.hc_sinkhorn_iters,
                    mhc_config_.hc_eps, creation_context.base_cfg->hidden_units},
                   creation_context.runtime_config, creation_context.context, creation_context.rank);
  if (!weight_name.empty()) {
    fn_weight_ = creation_context.base_weight->GetModelWeights(weight_name + "_fn");
    scale_weight_ = creation_context.base_weight->GetModelWeights(weight_name + "_scale");
    base_weight_ = creation_context.base_weight->GetModelWeights(weight_name + "_base");
  }
  if (!norm_weight_name.empty()) {
    norm_weight_ = creation_context.base_weight->GetModelWeights(norm_weight_name);
  }
}

Status Mhc::CreateBuffers(BufferManager* buffer_mgr, const MhcConfig& mhc_config, const RuntimeConfig& runtime_config,
                          MhcBuffers& mhc_buffers) {
  const size_t max_token_num = runtime_config.max_step_token_num;
  const size_t mix_hc = (2 + mhc_config.hc_mult) * mhc_config.hc_mult;
  mhc_buffers.mix_h_buffer = buffer_mgr->CreateBufferTensor(
      "mhc_buffers.mix_h_buffer", {MhcLayer::kMaxNumSplits, max_token_num, mix_hc}, TYPE_FP32);
  mhc_buffers.norm_buffer =
      buffer_mgr->CreateBufferTensor("mhc_buffers.norm_buffer", {MhcLayer::kMaxNumSplits, max_token_num}, TYPE_FP32);
  mhc_buffers.h_post_buffer =
      buffer_mgr->CreateBufferTensor("mhc_buffers.h_post_buffer", {max_token_num, mhc_config.hc_mult}, TYPE_FP32);
  mhc_buffers.h_res_buffer = buffer_mgr->CreateBufferTensor(
      "mhc_buffers.h_res_buffer", {max_token_num, mhc_config.hc_mult * mhc_config.hc_mult}, TYPE_FP32);
  if (mhc_config.hc_use_shift) {
    mhc_buffers.h_pre_buffer =
        buffer_mgr->CreateBufferTensor("mhc_buffers.h_pre_buffer", {max_token_num, mhc_config.hc_mult}, TYPE_FP32);
    mhc_buffers.h_pre_identity_buffer = buffer_mgr->CreateBufferTensor("mhc_buffers.h_pre_identity_buffer",
                                                                       {max_token_num, mhc_config.hc_mult}, TYPE_FP32);

    // One-hot pre mix for the first sublayer: each row [1, 0, ..., 0].
    std::vector<float> identity_host(max_token_num * mhc_config.hc_mult, 0.0f);
    for (size_t t = 0; t < max_token_num; ++t) {
      identity_host[t * mhc_config.hc_mult] = 1.0f;
    }
    CREATE_BUFFER_SCOPE(h_pre_identity_tensors, mhc_buffers.h_pre_identity_buffer);
    Memcpy(h_pre_identity_tensors[0].GetPtr<void>(), identity_host.data(), identity_host.size() * sizeof(float),
           MEMCPY_HOST_TO_DEVICE);
  }
  return Status();
}

Status Mhc::PreForwardWithNorm(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  KLLM_CHECK(input_tensors.size() == 1);
  KLLM_CHECK(output_tensors.size() == 1);

  PROFILE_EVENT_SCOPE(Mhc, fmt::format("Mhc_PreForwardWithNorm_seq{}", input_tensors[0].shape[0]));

  CREATE_BUFFER_SCOPE(mix_h_buffer_tensors, mhc_buffers_.mix_h_buffer);
  CREATE_BUFFER_SCOPE(norm_buffer_tensors, mhc_buffers_.norm_buffer);
  CREATE_BUFFER_SCOPE(h_post_buffer_tensors, mhc_buffers_.h_post_buffer);
  CREATE_BUFFER_SCOPE(h_res_buffer_tensors, mhc_buffers_.h_res_buffer);
  auto* typed = static_cast<MhcLayer*>(mhc_layer_.get());
  return typed->ForwardPreWithNorm(&input_tensors[0], &fn_weight_, &scale_weight_, &base_weight_, &norm_weight_,
                                   &output_tensors[0], &mix_h_buffer_tensors[0], &norm_buffer_tensors[0],
                                   &h_post_buffer_tensors[0], &h_res_buffer_tensors[0]);
}

Status Mhc::PostForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  KLLM_CHECK(input_tensors.size() == 1);
  KLLM_CHECK(output_tensors.size() == 1);

  PROFILE_EVENT_SCOPE(PostForward, fmt::format("Mhc_PostForward_seq{}", input_tensors[0].shape[0]));

  CREATE_BUFFER_SCOPE(h_post_buffer_tensors, mhc_buffers_.h_post_buffer);
  CREATE_BUFFER_SCOPE(h_res_buffer_tensors, mhc_buffers_.h_res_buffer);

  auto* typed = static_cast<MhcLayer*>(mhc_layer_.get());
  return typed->ForwardPost(&input_tensors[0], &h_post_buffer_tensors[0], &h_res_buffer_tensors[0], &output_tensors[0]);
}

Status Mhc::InitialForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  KLLM_CHECK(input_tensors.size() == 1);
  KLLM_CHECK(output_tensors.size() == 1);

  auto* typed = static_cast<MhcLayer*>(mhc_layer_.get());
  return typed->ForwardInitial(&input_tensors[0], &output_tensors[0]);
}

Status Mhc::FinalForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                         Tensor* workspace_tensor) {
  KLLM_CHECK(input_tensors.size() == 1);
  KLLM_CHECK(output_tensors.size() == 1);

  if (input_tensors[0].GetPtr<void>() == output_tensors[0].GetPtr<void>()) {
    KLLM_CHECK_WITH_INFO(workspace_tensor != nullptr,
                         "Mhc::FinalForward runs in-place but no workspace tensor was provided");
    KLLM_CHECK_WITH_INFO(workspace_tensor->GetPtr<void>() != input_tensors[0].GetPtr<void>(),
                         "Mhc::FinalForward workspace must not alias input");

    std::vector<Tensor> workspace_tensors = {*workspace_tensor};
    STATUS_CHECK_RETURN(FinalForward(input_tensors, workspace_tensors));
    MemcpyAsync(output_tensors[0].GetPtr<void>(), workspace_tensors[0].GetPtr<void>(),
                workspace_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());
    output_tensors[0].shape = workspace_tensors[0].shape;
    output_tensors[0].dtype = workspace_tensors[0].dtype;
    return Status();
  }

  CREATE_BUFFER_SCOPE(mix_h_buffer_tensors, mhc_buffers_.mix_h_buffer);
  CREATE_BUFFER_SCOPE(norm_buffer_tensors, mhc_buffers_.norm_buffer);
  auto* typed = static_cast<MhcLayer*>(mhc_layer_.get());
  return typed->ForwardFinal(&input_tensors[0], &fn_weight_, &scale_weight_, &base_weight_, &output_tensors[0],
                             &mix_h_buffer_tensors[0], &norm_buffer_tensors[0]);
}

Status Mhc::FinalShiftForward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                              Tensor* workspace_tensor) {
  KLLM_CHECK(input_tensors.size() == 1);
  KLLM_CHECK(output_tensors.size() == 1);

  if (input_tensors[0].GetPtr<void>() == output_tensors[0].GetPtr<void>()) {
    KLLM_CHECK_WITH_INFO(workspace_tensor != nullptr,
                         "Mhc::FinalShiftForward runs in-place but no workspace tensor was provided");
    KLLM_CHECK_WITH_INFO(workspace_tensor->GetPtr<void>() != input_tensors[0].GetPtr<void>(),
                         "Mhc::FinalShiftForward workspace must not alias input");

    std::vector<Tensor> workspace_tensors = {*workspace_tensor};
    STATUS_CHECK_RETURN(FinalShiftForward(input_tensors, workspace_tensors));
    MemcpyAsync(output_tensors[0].GetPtr<void>(), workspace_tensors[0].GetPtr<void>(),
                workspace_tensors[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());
    output_tensors[0].shape = workspace_tensors[0].shape;
    output_tensors[0].dtype = workspace_tensors[0].dtype;
    return Status();
  }

  CREATE_BUFFER_SCOPE(h_pre_buffer_tensors, mhc_buffers_.h_pre_buffer);
  const size_t token_num = input_tensors[0].shape[0];
  KLLM_CHECK_WITH_INFO(
      h_pre_buffer_tensors[0].shape[0] == token_num,
      fmt::format("Mhc::FinalShiftForward: h_pre rows ({}) != hidden rows ({}); the shift-mHC fold requires "
                  "per-token alignment between the pre coefficients and the residual stream",
                  h_pre_buffer_tensors[0].shape[0], token_num));
  h_pre_buffer_tensors[0].shape = {token_num, mhc_config_.hc_mult};
  auto* typed = static_cast<MhcLayer*>(mhc_layer_.get());
  return typed->ForwardApplyShift(&input_tensors[0], &h_pre_buffer_tensors[0], &output_tensors[0]);
}

Status Mhc::PreShiftForwardWithNorm(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                    bool is_first_sublayer) {
  KLLM_CHECK(input_tensors.size() == 1);
  KLLM_CHECK(output_tensors.size() == 1);

  PROFILE_EVENT_SCOPE(PreShiftForwardWithNorm,
                      fmt::format("Mhc_PreShiftForwardWithNorm_seq{}", input_tensors[0].shape[0]));

  CREATE_BUFFER_SCOPE(mix_h_buffer_tensors, mhc_buffers_.mix_h_buffer);
  CREATE_BUFFER_SCOPE(norm_buffer_tensors, mhc_buffers_.norm_buffer);
  CREATE_BUFFER_SCOPE(h_post_buffer_tensors, mhc_buffers_.h_post_buffer);
  CREATE_BUFFER_SCOPE(h_res_buffer_tensors, mhc_buffers_.h_res_buffer);
  CREATE_BUFFER_SCOPE(h_pre_buffer_tensors, mhc_buffers_.h_pre_buffer);
  CREATE_BUFFER_SCOPE(h_pre_identity_tensors, mhc_buffers_.h_pre_identity_buffer);
  auto* typed = static_cast<MhcLayer*>(mhc_layer_.get());

  const size_t token_num = input_tensors[0].shape[0];
  h_pre_buffer_tensors[0].shape = {token_num, mhc_config_.hc_mult};
  h_pre_identity_tensors[0].shape = {token_num, mhc_config_.hc_mult};

  const Tensor& prev_pre = is_first_sublayer ? h_pre_identity_tensors[0] : h_pre_buffer_tensors[0];
  STATUS_CHECK_RETURN(
      typed->ForwardApplyWithNormShift(&input_tensors[0], &prev_pre, &norm_weight_, &output_tensors[0]));
  return typed->ForwardPreShift(&input_tensors[0], &fn_weight_, &scale_weight_, &base_weight_, &h_pre_buffer_tensors[0],
                                &h_post_buffer_tensors[0], &h_res_buffer_tensors[0], &mix_h_buffer_tensors[0],
                                &norm_buffer_tensors[0]);
}

}  // namespace ksana_llm
