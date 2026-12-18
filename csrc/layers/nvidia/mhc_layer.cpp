/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/mhc_layer.h"
#include <algorithm>
#include <iterator>

#include "csrc/kernels/nvidia/dspark/dspark.h"
#include "csrc/kernels/nvidia/expand/expand.h"
#include "csrc/kernels/nvidia/mhc/mhc_kernel.h"
#include "csrc/utils/nvidia/cuda_utils.h"
#include "kernels/nvidia/basic_kernel_wrapper.h"
#include "kernels/nvidia/deepseek_deepgemm_wrapper.h"
#include "kernels/nvidia/mhc_kernel_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm {

Status MhcLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  int parameter_index = 0;
  rms_norm_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  hc_mult_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  KLLM_CHECK_WITH_INFO(hc_mult_ == 4, "MhcLayer requires hc_mult == 4");
  hc_sinkhorn_iters_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  hc_eps_ = std::any_cast<const float>(parameters[parameter_index++]);
  hidden_dim_ = std::any_cast<const uint32_t>(parameters[parameter_index++]);
  max_token_num_ = runtime_config.max_step_token_num;
  return Status();
}

size_t MhcLayer::GetMhcPreNumSplits(size_t token_num, size_t hc_hidden_dim) {
  KLLM_CHECK_WITH_INFO(token_num <= static_cast<size_t>(std::numeric_limits<int>::max() - 63),
                       "mHC token count exceeds the split selector range");
  KLLM_CHECK_WITH_INFO(hc_hidden_dim <= static_cast<size_t>(std::numeric_limits<int>::max() - 63),
                       "mHC hidden width exceeds the split selector range");
  return SelectMhcPreNumSplits(token_num, hc_hidden_dim, llm_kernels::utils::GetSMCount(),
                               context_->device->ext->GetComputeCapacity());
}

size_t MhcLayer::SelectMhcPreNumSplits(int token_num, int hc_hidden_dim, int sm_count, int sm_version) {
  KLLM_CHECK_WITH_INFO(token_num >= 0 && token_num <= std::numeric_limits<int>::max() - 63 && hc_hidden_dim > 0 &&
                           hc_hidden_dim <= std::numeric_limits<int>::max() - 63 && sm_count > 0,
                       "Invalid mHC split geometry");
  constexpr int block_m = 64, block_k = 64;
  const int grid_size = std::max(1, (token_num + block_m - 1) / block_m);
  const int num_block_k = (hc_hidden_dim + block_k - 1) / block_k;
  const size_t target = std::max(1, std::min(sm_count / grid_size, num_block_k / 4));
  constexpr size_t supported[] = {1, 2, 16, 32, 64};
  if (sm_version == 120) {
    const auto it = std::lower_bound(std::begin(supported), std::end(supported), target);
    return it == std::end(supported) ? supported[4] : *it;
  }
  return *std::prev(std::upper_bound(std::begin(supported), std::end(supported), target));
}

size_t MhcLayer::GetPreScratchRows(size_t max_tokens, size_t hc_hidden_dim,
                                  const std::shared_ptr<Context>& context, int rank) {
  KLLM_CHECK(max_tokens <= std::numeric_limits<size_t>::max() / kMaxNumSplits);
  const size_t legacy_rows = kMaxNumSplits * max_tokens;
  const int sm_version = context->device->ext->GetComputeCapacity();
  // Only the SM90 prenorm output layout has been audited for tight allocation.
  if (sm_version != 90) {
    return legacy_rows;
  }
  int device = -1;
  int device_sm_count = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&device_sm_count, cudaDevAttrMultiProcessorCount, device));
  const int sm_count = llm_kernels::utils::GetSMCount();
  if (device != rank || sm_count != device_sm_count) {
    return legacy_rows;
  }
  KLLM_CHECK(max_tokens <= static_cast<size_t>(std::numeric_limits<int>::max() - 63));
  KLLM_CHECK(hc_hidden_dim <= static_cast<size_t>(std::numeric_limits<int>::max() - 63));
  size_t rows = 0;
  for (size_t tokens = 1; tokens <= max_tokens; ++tokens) {
    const size_t splits = SelectMhcPreNumSplits(tokens, hc_hidden_dim, sm_count, sm_version);
    rows = std::max(rows, tokens * splits);
  }
  return rows;
}

void MhcLayer::CheckPreScratchCapacity(size_t tokens, size_t splits, size_t mix_width) const {
  KLLM_CHECK_WITH_INFO(tokens <= max_token_num_,
                       fmt::format("mHC token capacity exceeded: rank={}, tokens={}, capacity={}",
                                   rank_, tokens, max_token_num_));
  KLLM_CHECK_WITH_INFO(splits > 0 && tokens <= partial_rows_capacity_ / splits,
                       fmt::format("mHC partial scratch capacity exceeded: rank={}, tokens={}, splits={}, rows={}",
                                   rank_, tokens, splits, partial_rows_capacity_));
  KLLM_CHECK_WITH_INFO(mix_width <= mix_width_capacity_,
                       fmt::format("mHC width capacity exceeded: rank={}, width={}, capacity={}",
                                   rank_, mix_width, mix_width_capacity_));
}

// PreForwardWithNormT: Down-project + fused RMSNorm
template <typename T>
Status MhcLayer::PreForwardWithNormT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w,
                                     const Tensor& base_w, const Tensor& norm_w, Tensor& out, Tensor& mix_h,
                                     Tensor& norm_buf, Tensor& h_post, Tensor& h_res) {
  KLLM_CHECK(hidden.shape.size() == 2);
  KLLM_CHECK(fn_w.shape.size() == 2);
  KLLM_CHECK(hidden.shape[1] == fn_w.shape[1]);

  const size_t token_num = hidden.shape[0];
  const size_t num_splits = GetMhcPreNumSplits(token_num, hidden.shape[1]);
  CheckPreScratchCapacity(token_num, num_splits, fn_w.shape[0]);
  mix_h.shape = {num_splits, token_num, fn_w.shape[0]};
  norm_buf.shape = {num_splits, token_num};
  auto wrapper = ksana_llm::nvidia::DeepSeekDeepGEMMWrapper::GetInstance();
  wrapper->Tf32HcPreNormGemm(hidden, fn_w, mix_h, norm_buf, num_splits, rank_,
                             context_->device->GetPrimaryComputeStream().Get());

  InvokeMhcPreBigFuseWithNorm(mix_h.GetPtr<void>(), norm_buf.GetPtr<void>(), scale_w.GetPtr<void>(),
                              base_w.GetPtr<void>(), hidden.GetPtr<void>(), norm_w.GetPtr<void>(),
                              h_post.GetPtr<void>(), h_res.GetPtr<void>(), out.GetPtr<void>(), token_num, hidden_dim_,
                              rms_norm_eps_, hc_eps_, /*hc_sinkhorn_eps*/ hc_eps_,
                              /*hc_post_mult_value*/ 2, hc_sinkhorn_iters_, num_splits, hc_mult_,
                              context_->device->GetPrimaryComputeStream().Get());

  out.shape = {token_num, hidden_dim_};
  out.dtype = hidden.dtype;
  return Status();
}

// PostForwardT: Combine input and residual after attn/mlp
template <typename T>
Status MhcLayer::PostForwardT(const Tensor& hidden, const Tensor& h_post, const Tensor& h_res, Tensor& output) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  llm_kernels::nvidia::mhc_post(
      /*out=*/output.GetPtr<void>(), hidden.GetPtr<void>(),
      /*residual=*/output.GetPtr<void>(), h_post.GetPtr<float>(), h_res.GetPtr<float>(), token_num, hidden_dim_,
      context_->device->GetPrimaryComputeStream().Get());

  output.shape = {token_num, hc_mult_ * hidden_dim_};
  output.dtype = hidden.dtype;
  return Status();
}

// InitialForwardT: Up-project input after embedding lookup
template <typename T>
Status MhcLayer::InitialForwardT(const Tensor& hidden, Tensor& output) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];
  const size_t hidden_size = hidden.shape[1];
  llm_kernels::nvidia::InvokeExpand<T>(hidden.GetPtr<const T>(), output.GetPtr<T>(), token_num, hc_mult_, hidden_size,
                                       context_->device->GetPrimaryComputeStream().Get());

  output.shape = {token_num, hc_mult_ * hidden_size};
  output.dtype = hidden.dtype;
  return Status();
}

// FinalForwardT: Down-project input before lmhead
template <typename T>
Status MhcLayer::FinalForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                               Tensor& out, Tensor& mix_h, Tensor& norm_buf, const LayerExecContext&) {
  KLLM_CHECK(hidden.shape.size() == 2);

  const size_t token_num = hidden.shape[0];

  if (fn_w.shape.empty()) {
    // Models without hc_head weights (e.g. GLM5-next) squeeze the expanded
    // hidden states by averaging over the hc axis:
    //   out = hidden.unflatten(-1, (hc_mult, hidden_dim)).mean(dim=-2)
    KLLM_CHECK(hidden.shape[1] == hc_mult_ * hidden_dim_);
    llm_kernels::nvidia::InvokeDSparkCaptureMeanReduce<__nv_bfloat16>(
        out.GetPtr<void>(), hidden.GetPtr<void>(), token_num, hc_mult_, hidden_dim_,
        static_cast<int64_t>(hidden_dim_) * sizeof(__nv_bfloat16), context_->device->GetPrimaryComputeStream().Get());
  } else {
    KLLM_CHECK(fn_w.shape.size() == 2);
    KLLM_CHECK(hidden.shape[1] == fn_w.shape[1]);
    KLLM_CHECK(fn_w.shape[0] == 2 * hc_mult_);
    const size_t num_splits = GetMhcPreNumSplits(token_num, hidden.shape[1]);
    CheckPreScratchCapacity(token_num, num_splits, fn_w.shape[0]);
    mix_h.shape = {num_splits, token_num, fn_w.shape[0]};
    norm_buf.shape = {num_splits, token_num};
    auto wrapper = ksana_llm::nvidia::DeepSeekDeepGEMMWrapper::GetInstance();
    wrapper->Tf32HcPreNormGemm(hidden, fn_w, mix_h, norm_buf, num_splits, rank_,
                               context_->device->GetPrimaryComputeStream().Get());

    InvokeMhcHeadBigFuse(mix_h.GetPtr<void>(), norm_buf.GetPtr<void>(), scale_w.GetPtr<void>(), base_w.GetPtr<void>(),
                         hidden.GetPtr<void>(), out.GetPtr<void>(), token_num, hidden_dim_, rms_norm_eps_, hc_eps_,
                         num_splits, hc_mult_, context_->device->GetPrimaryComputeStream().Get());
  }

  out.shape = {token_num, hidden_dim_};
  out.dtype = hidden.dtype;
  return Status();
}

Status MhcLayer::ForwardPreWithNorm(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w,
                                    const Tensor* base_w, const Tensor* norm_w, Tensor* out, Tensor* mix_h,
                                    Tensor* norm_buf, Tensor* h_post, Tensor* h_res, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PreForwardWithNormT, *hidden, *fn_w, *scale_w, *base_w, *norm_w, *out, *mix_h,
                      *norm_buf, *h_post, *h_res);
}

Status MhcLayer::ForwardPost(const Tensor* hidden, const Tensor* h_post, const Tensor* h_res, Tensor* output,
                             const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PostForwardT, *hidden, *h_post, *h_res, *output);
}

Status MhcLayer::ForwardInitial(const Tensor* hidden, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, InitialForwardT, *hidden, *output);
}

Status MhcLayer::ForwardFinal(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                              Tensor* out, Tensor* mix_h, Tensor* norm_buf, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, FinalForwardT, *hidden, *fn_w, *scale_w, *base_w, *out, *mix_h, *norm_buf);
}

// ===================== Shifted version =====================

// PreShiftForwardT: GEMM + ReduceSinkhorn into h_pre/h_post/h_res; h_pre is stored, not applied
template <typename T>
Status MhcLayer::PreShiftForwardT(const Tensor& hidden, const Tensor& fn_w, const Tensor& scale_w, const Tensor& base_w,
                                  Tensor& h_pre, Tensor& h_post, Tensor& h_res, Tensor& mix_h, Tensor& norm_buf) {
  KLLM_CHECK(hidden.shape.size() == 2);
  KLLM_CHECK(fn_w.shape.size() == 2);
  KLLM_CHECK(hidden.shape[1] == fn_w.shape[1]);

  const size_t token_num = hidden.shape[0];
  const size_t num_splits = GetMhcPreNumSplits(token_num, hidden.shape[1]);
  CheckPreScratchCapacity(token_num, num_splits, fn_w.shape[0]);
  mix_h.shape = {num_splits, token_num, fn_w.shape[0]};
  norm_buf.shape = {num_splits, token_num};
  auto wrapper = ksana_llm::nvidia::DeepSeekDeepGEMMWrapper::GetInstance();
  wrapper->Tf32HcPreNormGemm(hidden, fn_w, mix_h, norm_buf, num_splits, rank_,
                             context_->device->GetPrimaryComputeStream().Get());

  InvokeMhcReduceSinkhorn(mix_h.GetPtr<void>(), norm_buf.GetPtr<void>(), scale_w.GetPtr<void>(), base_w.GetPtr<void>(),
                          h_pre.GetPtr<void>(), h_post.GetPtr<void>(), h_res.GetPtr<void>(), token_num, hidden_dim_,
                          rms_norm_eps_, hc_eps_, /*hc_sinkhorn_eps*/ hc_eps_,
                          /*hc_post_mult_value*/ 2, hc_sinkhorn_iters_, num_splits, hc_mult_,
                          context_->device->GetPrimaryComputeStream().Get());

  h_pre.shape = {token_num, hc_mult_};
  h_post.shape = {token_num, hc_mult_};
  h_res.shape = {token_num, hc_mult_ * hc_mult_};
  return Status();
}

// ApplyWithNormShiftForwardT: same collapse with the sublayer RMSNorm fused in.
template <typename T>
Status MhcLayer::ApplyWithNormShiftForwardT(const Tensor& residual, const Tensor& prev_pre, const Tensor& norm_w,
                                            Tensor& out) {
  KLLM_CHECK(residual.shape.size() == 2);
  KLLM_CHECK(residual.shape[1] == hc_mult_ * hidden_dim_);
  KLLM_CHECK(prev_pre.shape.size() == 2);
  KLLM_CHECK(prev_pre.shape[0] == residual.shape[0]);
  KLLM_CHECK(prev_pre.shape[1] == hc_mult_);

  const size_t token_num = residual.shape[0];
  InvokeMhcApplyPreWithNorm(prev_pre.GetPtr<void>(), residual.GetPtr<void>(), norm_w.GetPtr<void>(), out.GetPtr<void>(),
                            token_num, hidden_dim_, rms_norm_eps_, hc_mult_,
                            context_->device->GetPrimaryComputeStream().Get());

  out.shape = {token_num, hidden_dim_};
  out.dtype = residual.dtype;
  return Status();
}

// ApplyShiftForwardT: collapse without norm, used by the shifted-scheme head.
template <typename T>
Status MhcLayer::ApplyShiftForwardT(const Tensor& residual, const Tensor& prev_pre, Tensor& out) {
  KLLM_CHECK(residual.shape.size() == 2);
  KLLM_CHECK(residual.shape[1] == hc_mult_ * hidden_dim_);
  KLLM_CHECK(prev_pre.shape.size() == 2);
  KLLM_CHECK(prev_pre.shape[0] == residual.shape[0]);
  KLLM_CHECK(prev_pre.shape[1] == hc_mult_);

  const size_t token_num = residual.shape[0];
  InvokeMhcApplyPre(prev_pre.GetPtr<void>(), residual.GetPtr<void>(), out.GetPtr<void>(), token_num, hidden_dim_,
                    hc_mult_, context_->device->GetPrimaryComputeStream().Get());

  out.shape = {token_num, hidden_dim_};
  out.dtype = residual.dtype;
  return Status();
}

Status MhcLayer::ForwardPreShift(const Tensor* hidden, const Tensor* fn_w, const Tensor* scale_w, const Tensor* base_w,
                                 Tensor* h_pre, Tensor* h_post, Tensor* h_res, Tensor* mix_h, Tensor* norm_buf,
                                 const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, PreShiftForwardT, *hidden, *fn_w, *scale_w, *base_w, *h_pre, *h_post, *h_res,
                      *mix_h, *norm_buf);
}

Status MhcLayer::ForwardApplyWithNormShift(const Tensor* residual, const Tensor* prev_pre, const Tensor* norm_w,
                                           Tensor* out, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ApplyWithNormShiftForwardT, *residual, *prev_pre, *norm_w, *out);
}

Status MhcLayer::ForwardApplyShift(const Tensor* residual, const Tensor* prev_pre, Tensor* out,
                                   const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ApplyShiftForwardT, *residual, *prev_pre, *out);
}

Status MhcLayer::ForwardPostApplyWithNormShift(const Tensor* hidden, const Tensor* prev_pre, const Tensor* h_post,
                                               const Tensor* h_res, const Tensor* norm_w, Tensor* residual, Tensor* out,
                                               const LayerExecContext&) {
  const size_t token_num = hidden->shape[0];
  auto& device = *context_->device->ext;
  const bool use_clusters = device.GetComputeCapacity() >= 90 && device.GetSmCount() >= 8;
  CUDA_CHECK(llm_kernels::nvidia::mhc_post_pre_norm(
      hidden->GetPtr<void>(), residual->GetPtr<void>(), prev_pre->GetPtr<float>(), h_post->GetPtr<float>(),
      h_res->GetPtr<float>(), norm_w->GetPtr<void>(), out->GetPtr<void>(), token_num, rms_norm_eps_, use_clusters,
      context_->device->GetPrimaryComputeStream().Get()));
  out->shape = {token_num, hidden_dim_};
  out->dtype = hidden->dtype;
  return Status();
}

}  // namespace ksana_llm
