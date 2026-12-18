/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/hyper_connection_layer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <memory>
#include <vector>

#include "csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"
#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_hc_combine/hc_combine.h"
#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_hc_combine/hc_mix_unfused.h"
#include "csrc/kernels/nvidia/others/sglang/main/qwen4_exp_ple/ple_kernels.h"
#include "device/nvidia/cuda_utils.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status HyperConnectionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                  std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);

  KLLM_CHECK_WITH_INFO(parameters.size() == 4,
                       "HyperConnectionLayer::Init expects exactly 4 parameters (hc, hs, lowrank, eps).");
  size_t idx = 0;
  hc_count_ = std::any_cast<const uint32_t>(parameters[idx++]);
  hidden_size_ = std::any_cast<const uint32_t>(parameters[idx++]);
  hc_lowrank_ = std::any_cast<const uint32_t>(parameters[idx++]);
  rms_norm_eps_ = std::any_cast<const float>(parameters[idx++]);

  // Fused fast-path eligibility mirrors sglang's `_jit_mix_ok` / `_jit_combine_ok`.
  fused_path_ok_ = (hc_count_ > 0) && (hidden_size_ > 0) && (hidden_size_ % 8 == 0) &&
                   (hc_lowrank_ > 0) && (hc_lowrank_ % 8 == 0) &&
                   ((hc_count_ * hidden_size_) % 2048 == 0);

  max_step_tokens_ = static_cast<uint32_t>(runtime_config.max_step_token_num);

  KLLM_LOG_INFO << fmt::format(
      "HyperConnectionLayer init: hc={}, hs={}, lowrank={}, eps={}, fused_path={}, max_step_tokens={}",
      hc_count_, hidden_size_, hc_lowrank_, rms_norm_eps_, fused_path_ok_ ? "ON" : "OFF", max_step_tokens_);

  // Allocate unfused scratch only for shapes that need it (MTP hc=5, or
  // prefill rows>16 on fused-eligible shapes). Sized to `max_step_token_num`
  // — the scheduler bounds any single forward's row count by this.
  const uint32_t row_size = hc_count_ * hidden_size_;
  const auto scratch_dtype = inter_data_type_;
  unfused_t_ = Tensor(MemoryLocation::LOCATION_DEVICE, scratch_dtype, {max_step_tokens_, hc_lowrank_}, "hc_unfused_t");
  unfused_u_ = Tensor(MemoryLocation::LOCATION_DEVICE, scratch_dtype, {max_step_tokens_, row_size}, "hc_unfused_u");
  unfused_inject_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, scratch_dtype, {max_step_tokens_, hc_count_}, "hc_unfused_inject");
  return Status();
}

size_t HyperConnectionLayer::GetWorkspaceSize() {
  // t_raw scratch (fp32) : [rows_pad=16, lowrank]
  // counters scratch     : [3] int32
  // The workspace layout is: [ t_raw (rows_pad * lowrank * sizeof(float)) | counters (3 * sizeof(int32_t)) ]
  constexpr size_t kRowsPad = 16;
  size_t t_raw_bytes = kRowsPad * hc_lowrank_ * sizeof(float);
  size_t counters_bytes = 3 * sizeof(int32_t);
  // Align counters slot to 16 bytes to avoid straddling.
  size_t aligned_t_raw = (t_raw_bytes + 15) & ~static_cast<size_t>(15);
  return aligned_t_raw + counters_bytes;
}

bool HyperConnectionLayer::IsFusedPathEligible() const { return fused_path_ok_; }

// ---------------------------------------------------------------------------
// ForwardMix
// ---------------------------------------------------------------------------

template <typename T>
Status HyperConnectionLayer::ForwardMixT(const Tensor& hyper_input, const Tensor& hc_norm_weight,
                                         const Tensor& w_down, const Tensor& w_up, Tensor& normed_residual,
                                         Tensor& mixed_input, const LayerExecContext& exec_ctx) {
  KLLM_CHECK_WITH_INFO(hyper_input.shape.size() == 2, "hyper_input must be rank-2 [rows, hc*hs]");
  const uint32_t rows = static_cast<uint32_t>(hyper_input.shape[0]);
  const uint32_t row_size = hc_count_ * hidden_size_;
  KLLM_CHECK_WITH_INFO(hyper_input.shape[1] == row_size,
                       fmt::format("hyper_input row_size {} != hc*hs {}", hyper_input.shape[1], row_size));

  cudaStream_t stream = GetComputeStream(exec_ctx);

  // Step 1: hc_norm — sglang `GroupedGemmaRMSNorm` with `hc_per_branch_norm=True`:
  // the checkpoint weight is [hc*hs] = 10240 with DISTINCT per-branch values and
  // each hs=2560 slice of a row is normalized with its own variance, then scaled
  // by (1 + w) elementwise. `ple_grouped_rmsnorm_one_plus_w` implements exactly
  // this (fp32 variance, group = hs, raw w from checkpoint, out = x_hat * (1 + w)).
  llm_kernels::nvidia::qwen4_exp::ple_grouped_rmsnorm_one_plus_w<T>(
      hyper_input.GetPtr<T>(), hc_norm_weight.GetPtr<T>(), normed_residual.GetPtr<T>(),
      static_cast<int>(rows), static_cast<int>(row_size), static_cast<int>(hidden_size_),
      rms_norm_eps_, stream);
  normed_residual.shape = {rows, row_size};
  normed_residual.dtype = hyper_input.dtype;

  // Step 2: mix. Fast path uses the fused triton persistent kernel; unfused fallback needed
  // for MTP layers (hc=5 doesn't satisfy `HC*HS % 2048 == 0`).
  if (fused_path_ok_ && rows <= 16) {
    KLLM_CHECK_WITH_INFO(workspace_buffer_ != nullptr,
                         "HyperConnectionLayer fused path requires workspace_buffer_ (call SetWorkspaceBuffer)");
    constexpr size_t kRowsPad = 16;
    char* ws_base = workspace_buffer_->GetPtr<char>();
    float* t_raw = reinterpret_cast<float*>(ws_base);
    size_t t_raw_bytes = kRowsPad * hc_lowrank_ * sizeof(float);
    size_t aligned_t_raw = (t_raw_bytes + 15) & ~static_cast<size_t>(15);
    int32_t* counters = reinterpret_cast<int32_t*>(ws_base + aligned_t_raw);
    // The triton kernel zeroes t_raw itself in phase 0 and self-resets counters at the end,
    // so no host-side memset is required across replays (see hc_mix_triton.py header comment).
    // The counters must still start at zero: upstream allocates them via torch.zeros,
    // while this workspace comes from the layer workspace manager unzeroed — and the
    // kernel's grid barrier spins until every CTA arrives, so stale bytes deadlock it.
    cudaMemsetAsync(counters, 0, 3 * sizeof(int32_t), stream);

    T* normed_ptr = normed_residual.GetPtr<T>();
    T* w_down_ptr = w_down.GetPtr<T>();
    T* w_up_ptr = w_up.GetPtr<T>();
    T* out_ptr = mixed_input.GetPtr<T>();
    Singleton<TritonWrapper>::GetInstance()->InvokeHcMix<T>(
        normed_ptr, w_down_ptr, w_up_ptr, t_raw, counters, out_ptr, static_cast<int>(rows),
        static_cast<int>(hc_count_), static_cast<int>(hidden_size_), static_cast<int>(hc_lowrank_), stream);
  } else {
    // Unfused fallback: reproduces sglang `GatedResidual._mix_compute` on top
    // of two cublas GEMMs plus two elementwise post-op kernels.  Layout
    // (row-major, matching sglang's `F.linear(x, w)` weight shape `[out, in]`):
    //   normed [R, hc*hs]  @  w_down [L, hc*hs].T   -> t [R, L]      GEMM
    //   t := silu(t / hc)                                            in-place
    //   t [R, L]           @  w_up [hc*hs, L].T     -> u [R, hc*hs]  GEMM
    //   mixed[r, c] = mean_h(sigmoid(u[r, h*hs + c]) * normed[r, h*hs + c])
    KLLM_CHECK_WITH_INFO(rows <= max_step_tokens_,
                         fmt::format("HyperConnectionLayer unfused: rows {} exceeds max_step_tokens {}",
                                     rows, max_step_tokens_));

    const cudaDataType_t cuda_type = (inter_data_type_ == DataType::TYPE_BF16) ? CUDA_R_16BF : CUDA_R_16F;
    const cudaDataType_t compute_type = CUDA_R_32F;
    cudaStream_t stream_ref = stream;

    T* normed_ptr = normed_residual.GetPtr<T>();
    T* w_down_ptr = w_down.GetPtr<T>();
    T* w_up_ptr = w_up.GetPtr<T>();
    T* t_ptr = unfused_t_.GetPtr<T>();
    T* u_ptr = unfused_u_.GetPtr<T>();

    const int m_rows = static_cast<int>(rows);
    const int k_row = static_cast<int>(row_size);
    const int n_lowrank = static_cast<int>(hc_lowrank_);

    // GEMM 1: t[R, L] = normed[R, K] @ w_down[L, K].T
    CUDA_CHECK(static_cast<cudaError_t>(llm_kernels::nvidia::InvokeCublasGemm(
        context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        n_lowrank, m_rows, k_row, w_down_ptr, k_row, cuda_type, normed_ptr, k_row, cuda_type, t_ptr, n_lowrank,
        cuda_type, compute_type, stream_ref, nullptr, 0)));

    // silu(t / hc) in-place — matches sglang `F.silu(t / hc)`.
    llm_kernels::nvidia::qwen4_exp::ple_hc_silu_scale<T>(t_ptr, m_rows, n_lowrank, static_cast<int>(hc_count_), stream);

    // GEMM 2: u[R, K] = t[R, L] @ w_up[K, L].T
    CUDA_CHECK(static_cast<cudaError_t>(llm_kernels::nvidia::InvokeCublasGemm(
        context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        k_row, m_rows, n_lowrank, w_up_ptr, n_lowrank, cuda_type, t_ptr, n_lowrank, cuda_type, u_ptr, k_row, cuda_type,
        compute_type, stream_ref, nullptr, 0)));

    // sigmoid + reshape + hc mean → mixed[R, hs].
    T* mixed_ptr = mixed_input.GetPtr<T>();
    llm_kernels::nvidia::qwen4_exp::ple_hc_sigmoid_reshape_mean<T>(u_ptr, normed_ptr, mixed_ptr, m_rows,
                                                                    static_cast<int>(hc_count_),
                                                                    static_cast<int>(hidden_size_), stream);
  }
  mixed_input.shape = {rows, hidden_size_};
  mixed_input.dtype = hyper_input.dtype;
  return Status();
}

Status HyperConnectionLayer::ForwardMix(const Tensor* hyper_input, const Tensor* hc_norm_weight,
                                        const Tensor* w_down, const Tensor* w_up, Tensor* normed_residual,
                                        Tensor* mixed_input, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_2_DTYPE(inter_data_type_, ForwardMixT, *hyper_input, *hc_norm_weight, *w_down, *w_up,
                      *normed_residual, *mixed_input, exec_ctx);
}

// ---------------------------------------------------------------------------
// ForwardCombine
// ---------------------------------------------------------------------------

template <typename T>
Status HyperConnectionLayer::ForwardCombineT(const Tensor& block_output, const Tensor& residual,
                                             const Tensor& normed_residual, const Tensor& inject_weight,
                                             Tensor& updated_residual, const LayerExecContext& exec_ctx) {
  KLLM_CHECK_WITH_INFO(block_output.shape.size() == 2, "block_output must be rank-2 [rows, hs]");
  KLLM_CHECK_WITH_INFO(residual.shape.size() == 2, "residual must be rank-2 [rows, hc*hs]");
  const uint32_t rows = static_cast<uint32_t>(block_output.shape[0]);
  const uint32_t row_size = hc_count_ * hidden_size_;
  KLLM_CHECK_WITH_INFO(residual.shape[1] == row_size,
                       fmt::format("residual row_size {} != hc*hs {}", residual.shape[1], row_size));

  cudaStream_t stream = GetComputeStream(exec_ctx);

  if (fused_path_ok_) {
    // Fast path: single-CTA-per-row fused CUDA kernel.
    const T* y = block_output.GetPtr<const T>();
    const T* r = residual.GetPtr<const T>();
    const T* n = normed_residual.GetPtr<const T>();
    const T* w = inject_weight.GetPtr<const T>();
    T* o = updated_residual.GetPtr<T>();
    llm_kernels::nvidia::qwen4_exp::hc_combine<T>(y, r, n, w, o, static_cast<int>(rows),
                                                  static_cast<int>(hc_count_),
                                                  static_cast<int>(hidden_size_), stream);
  } else {
    // Unfused fallback: sglang `GatedResidual._combine_compute` — small inject
    // GEMM (out width == hc, at most 16) + fused sigmoid+broadcast+add.
    //   inject_out [R, hc] = normed_residual [R, hc*hs] @ inject_weight [hc, hc*hs].T
    //   out[r, h*hs + c] = residual[r, h*hs + c]
    //                    + block_output[r, c] * 2 * sigmoid(inject_out[r, h] / hc)
    KLLM_CHECK_WITH_INFO(rows <= max_step_tokens_,
                         fmt::format("HyperConnectionLayer unfused combine: rows {} exceeds max_step_tokens {}",
                                     rows, max_step_tokens_));

    const cudaDataType_t cuda_type = (inter_data_type_ == DataType::TYPE_BF16) ? CUDA_R_16BF : CUDA_R_16F;
    const cudaDataType_t compute_type = CUDA_R_32F;
    cudaStream_t stream_ref = stream;

    T* inject_out = unfused_inject_.GetPtr<T>();
    const int m_rows = static_cast<int>(rows);
    const int n_hc = static_cast<int>(hc_count_);
    const int k_row = static_cast<int>(row_size);

    // inject_out[R, hc] = normed_residual[R, K] @ inject_weight[hc, K].T
    CUDA_CHECK(static_cast<cudaError_t>(llm_kernels::nvidia::InvokeCublasGemm(
        context_->device->ext->GetCublasHandle(), context_->device->ext->GetCublasLtHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
        n_hc, m_rows, k_row, inject_weight.GetPtr<T>(), k_row, cuda_type, normed_residual.GetPtr<T>(), k_row, cuda_type,
        inject_out, n_hc, cuda_type, compute_type, stream_ref, nullptr, 0)));

    // sigmoid + broadcast add — the epilogue is a single fused kernel because
    // block_output is reused across every hc branch.  Division by hc is folded
    // into the fused kernel's `2 / hc` scale.
    llm_kernels::nvidia::qwen4_exp::ple_hc_combine_broadcast<T>(
        residual.GetPtr<T>(), block_output.GetPtr<T>(), inject_out, updated_residual.GetPtr<T>(), m_rows, n_hc,
        static_cast<int>(hidden_size_), stream);
  }
  updated_residual.shape = {rows, row_size};
  updated_residual.dtype = residual.dtype;
  return Status();
}

Status HyperConnectionLayer::ForwardCombine(const Tensor* block_output, const Tensor* residual,
                                            const Tensor* normed_residual, const Tensor* inject_weight,
                                            Tensor* updated_residual, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_2_DTYPE(inter_data_type_, ForwardCombineT, *block_output, *residual, *normed_residual,
                      *inject_weight, *updated_residual, exec_ctx);
}

}  // namespace ksana_llm
