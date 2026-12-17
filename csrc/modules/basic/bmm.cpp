/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/bmm.h"

#include "layers/batched_matmul_layer.h"

#ifdef ENABLE_CUDA
#  include <algorithm>
#  include <cstdint>
#  include <cstdlib>

#  include "device/device_utils.h"
#  include "kernels/nvidia/deepseek_deepgemm_wrapper.h"
#  include "utils/memory_utils.h"
#  ifdef ENABLE_FP8
#    include <cuda_bf16.h>
#    include <cuda_fp16.h>

#    include "csrc/kernels/nvidia/bmm_fp8_prequant/bmm_fp8_prequant_kernels.h"
#    include "layers/blockwise_matmul_layer.h"
#  endif
#endif

namespace ksana_llm {

Bmm::Bmm(const std::string& weight_name, const LayerCreationContext& creation_context,
         const LinearComputeBackend& linear_compute_backend, bool group_major_output) {
  context_ = creation_context.context;
  rank_ = creation_context.rank;

  weight_name_ = weight_name;
  weight_ = creation_context.base_weight->GetModelWeights(weight_name);

#ifdef ENABLE_CUDA
  fp8_group_major_output_ = group_major_output;
  if (InitFp8Grouped(creation_context)) {
    return;
  }
#endif

  bmm_layer_ = creation_context.matmul_layer_factory->AutoCreateLayer(
      creation_context.base_weight, "", TYPE_VOID, creation_context.input_type, creation_context.output_type,
      linear_compute_backend, {});

  bmm_layer_->SetWorkspaceBuffer(creation_context.workspace_mgr->GetWorkspace(bmm_layer_->GetWorkspaceSize()));
  auto bmm_layer_info = ConvertModelConfigToLayerCreateInfo(*creation_context.base_cfg);
  bmm_layer_->Preprocess(bmm_layer_info, creation_context.runtime_config);
}

#ifdef ENABLE_CUDA
bool Bmm::InitFp8Grouped(const LayerCreationContext& creation_context) {
#  ifdef ENABLE_FP8
  const bool is_block_fp8 = weight_.dtype == TYPE_FP8_E4M3 || weight_.dtype == TYPE_BLOCK_FP8_E4M3;
  if (!is_block_fp8 || weight_.weight_scales == nullptr || weight_.shape.size() != 3 ||
      weight_.weight_scales->shape.size() != 3) {
    return false;
  }

  const QuantConfig* quant = creation_context.base_cfg->quant;
  KLLM_CHECK_WITH_INFO(quant != nullptr && quant->weight_block_size.size() >= 2,
                       "Grouped Bmm on a blockwise FP8 weight requires quant.weight_block_size");
  const size_t block_n = quant->weight_block_size[0];
  const size_t block_k = quant->weight_block_size[1];
  fp8_group_num_ = weight_.shape[0];
  fp8_n_ = weight_.shape[1];
  fp8_k_ = weight_.shape[2];
  // One quant block size drives both the weight scale layout and the activation
  // quantizer, so the grouped path only takes square blocks the bridge supports.
  KLLM_CHECK_WITH_INFO(
      block_n == block_k && (block_k == 32 || block_k == 128) && fp8_n_ % block_k == 0 && fp8_k_ % block_k == 0,
      fmt::format("Grouped Bmm weight {} has shape [{}, {}, {}] with block ({}, {}), which the blockwise "
                  "FP8 kernel does not support",
                  weight_name_, fp8_group_num_, fp8_n_, fp8_k_, block_n, block_k));
  KLLM_CHECK_WITH_INFO(fp8_n_ % 8 == 0 && fp8_k_ % 32 == 0,
                       fmt::format("Grouped Bmm needs N % 8 == 0 and K % 32 == 0, got N={} K={}", fp8_n_, fp8_k_));

  // The blockwise layer requires max_m aligned to 4; the attention path may hand in
  // up to max_step_token_num rows per group.
  constexpr size_t kAlignSize = 4;
  fp8_max_m_ = RoundUp(static_cast<size_t>(creation_context.runtime_config.max_step_token_num), kAlignSize);
  KLLM_CHECK_WITH_INFO(fp8_max_m_ >= kAlignSize,
                       "Grouped Bmm requires a positive max_step_token_num, got " +
                           std::to_string(creation_context.runtime_config.max_step_token_num));

  fp8_block_ = block_k;
  // Block 32 is forced onto the patched DeepGEMM bridge, whose activation scales are a
  // column-major [K / block, m] buffer and whose D may be a pitched view of the grouped
  // output. Both fit the fused pre-op exactly, so blocks that still route through other
  // backends (128) keep the eager gather + quant + scatter path.
#if !(defined(HAS_SM120) || defined(HAS_SM120A))
  fp8_fused_prequant_ = (block_k == 32) && context_->device->ext->GetComputeCapacity() != 120 &&
                        std::getenv("KSANA_DISABLE_BMM_FP8_FUSION") == nullptr;
#else
  fp8_fused_prequant_ = false;
#endif

  // G=8 prefill uses masked GEMM only when the following Linear can consume its output
  // directly; otherwise keep pitched per-group stores to avoid a large output unpack.
  fp8_group_major_output_ = fp8_group_major_output_ && creation_context.input_type == TYPE_BF16 && fp8_n_ <= fp8_k_;
#if ENABLE_DEEPSEEK_DEEPGEMM && !(defined(HAS_SM120) || defined(HAS_SM120A))
  fp8_masked_grouped_ = fp8_fused_prequant_ &&
                        (fp8_group_num_ == 2 || (fp8_group_num_ == 8 && fp8_group_major_output_)) &&
                        std::getenv("KSANA_DISABLE_BMM_MASKED_GROUPED") == nullptr;
#endif
  fp8_group_major_output_ = fp8_group_major_output_ && fp8_masked_grouped_;
  if (fp8_masked_grouped_) {
    // The masked grouped kernel stores whole BLOCK_M tiles of its own group and the tallest masked
    // tile is 128 rows: a capacity that is not a multiple of it would let a padded store run into
    // the neighbouring group instead of being clipped by the tensor bounds.
    fp8_masked_m_pad_ = RoundUp(fp8_max_m_, static_cast<size_t>(128));
    const size_t scale_groups = fp8_k_ / block_k;
    const size_t a_q_bytes = fp8_group_num_ * fp8_masked_m_pad_ * fp8_k_;
    const size_t a_s_bytes = fp8_group_num_ * scale_groups * fp8_masked_m_pad_ * sizeof(float);
    const size_t d_bytes = fp8_group_num_ * fp8_masked_m_pad_ * fp8_n_ * GetTypeSize(creation_context.input_type);
    const size_t masked_m_bytes = RoundUp(fp8_group_num_ * sizeof(int32_t), static_cast<size_t>(256));
    const size_t workspace_bytes =
        RoundUp(a_q_bytes, 256) + RoundUp(a_s_bytes, 256) + RoundUp(d_bytes, 256) + masked_m_bytes;
    fp8_workspace_ = creation_context.workspace_mgr->GetWorkspace(workspace_bytes);
    fp8_masked_aq_offset_ = 0;
    fp8_masked_as_offset_ = RoundUp(a_q_bytes, 256);
    fp8_masked_d_offset_ = fp8_masked_as_offset_ + RoundUp(a_s_bytes, 256);
    fp8_masked_mm_offset_ = fp8_masked_d_offset_ + RoundUp(d_bytes, 256);
    // Build the masked grouped JIT kernel now: every decode layer and every later step reuses it,
    // so the first request must not pay the compile.
    auto& stream = context_->device->GetPrimaryComputeStream();
    nvidia::DeepSeekDeepGEMMWrapper::GetInstance()->BuildFp8BlockGroupedGemmMaskedKernel(
        static_cast<int>(fp8_group_num_), static_cast<int>(std::min(fp8_max_m_, static_cast<size_t>(128))),
        static_cast<int>(fp8_masked_m_pad_), static_cast<int>(fp8_n_), static_cast<int>(fp8_k_),
        static_cast<int>(block_k), stream.Get());
    // Same ledger line as the per-group path (the perf harness matches it verbatim), extended with
    // the masked grouped mode so a log alone tells which launch shape the layer took.
    KLLM_LOG_INFO << fmt::format(
        "Rank[{}] Bmm {} runs grouped blockwise FP8: G={}, N={}, K={}, block={}, max_m={}, fused_prequant={}, "
        "workspace={:.2f} MiB, masked_grouped=1, m_pad={}",
        rank_, weight_name_, fp8_group_num_, fp8_n_, fp8_k_, block_k, fp8_max_m_, fp8_fused_prequant_ ? 1 : 0,
        static_cast<double>(workspace_bytes) / 1048576.0, fp8_masked_m_pad_);
    fp8_grouped_ = true;
    return true;
  }

  const size_t scale_rows = fp8_n_ / block_k;
  const size_t scale_cols = fp8_k_ / block_k;
  const Tensor& scales = *weight_.weight_scales;
  KLLM_CHECK_WITH_INFO(scales.shape[0] == fp8_group_num_ && scales.shape[1] == scale_rows &&
                           scales.shape[2] == scale_cols,
                       fmt::format("Grouped Bmm weight scales of {} have shape [{}, {}, {}], expected [{}, {}, {}]",
                                   weight_name_, scales.shape[0], scales.shape[1], scales.shape[2], fp8_group_num_,
                                   scale_rows, scale_cols));

  fp8_group_layers_.reserve(fp8_group_num_);
  fp8_group_weights_.reserve(fp8_group_num_);
  fp8_group_scales_.reserve(fp8_group_num_);
  // The [G, N, K] weight and [G, N/block, K/block] scales are contiguous, so every
  // group is one plain 2-D view; reserve() above keeps these addresses stable.
  for (size_t g = 0; g < fp8_group_num_; ++g) {
    fp8_group_weights_.push_back(weight_.GetView({fp8_n_, fp8_k_}, g * fp8_n_ * fp8_k_));
    fp8_group_scales_.push_back(scales.GetView({scale_rows, scale_cols}, g * scale_rows * scale_cols));
  }
  for (size_t g = 0; g < fp8_group_num_; ++g) {
    fp8_group_weights_[g].weight_scales = &fp8_group_scales_[g];
  }

  auto layer_info = ConvertModelConfigToLayerCreateInfo(*creation_context.base_cfg);
  size_t layer_ws_bytes = 0;
  for (size_t g = 0; g < fp8_group_num_; ++g) {
    auto layer = std::make_shared<BlockwiseMatMulLayer>();
    // Same parameter order the matmul factory uses: (max_m, n, k, block, weight), then the
    // optional (skip_quant, swiglu_limit) pair. The fused path quantizes every group into
    // this layer's workspace itself, so it takes over the quantizer.
    std::vector<std::any> layer_params{fp8_max_m_, fp8_n_, fp8_k_, block_k, fp8_group_weights_[g]};
    if (fp8_fused_prequant_) {
      layer_params.push_back(true);
      layer_params.push_back(0.0f);
    }
    const Status status = layer->Init(layer_params, creation_context.runtime_config, creation_context.context,
                                      creation_context.rank);
    KLLM_CHECK_WITH_INFO(status.OK(), status.GetMessage());
    if (g == 0) {
      layer_ws_bytes = layer->GetWorkspaceSize();
    }
    if (fp8_fused_prequant_) {
      // Every group stores into its own column of the [T, G, N] output, G * N elements apart.
      layer->EnablePitchedRowOutput(static_cast<int>(fp8_group_num_ * fp8_n_));
    }
    fp8_group_layers_.push_back(layer);
  }

  const size_t dtype_bytes = GetTypeSize(creation_context.input_type);
  // The eager path stages each group as a contiguous [max_m, K] bf16 tile and scatters the
  // [max_m, N] result back out; the fused path reads the strided activation in place and lets
  // the GEMM write the grouped output directly, so neither scratch is reserved.
  const size_t input_scratch_bytes = fp8_fused_prequant_ ? 0 : fp8_max_m_ * fp8_k_ * dtype_bytes;
  const size_t output_scratch_bytes = fp8_fused_prequant_ ? 0 : fp8_max_m_ * fp8_n_ * dtype_bytes;
  fp8_workspace_ =
      creation_context.workspace_mgr->GetWorkspace(layer_ws_bytes + input_scratch_bytes + output_scratch_bytes);
  fp8_input_scratch_offset_ = layer_ws_bytes;
  fp8_output_scratch_offset_ = layer_ws_bytes + input_scratch_bytes;

  for (auto& layer : fp8_group_layers_) {
    // Every group borrows the leading (and only) blockwise workspace region; the groups
    // execute sequentially inside one forward, so they never overlap each other.
    layer->SetWorkspaceBuffer(fp8_workspace_);
    // Warms the DeepGEMM JIT once per (rank, n, k, block): the wrapper dedups the build,
    // so the 43 layers x G groups do not compile the same kernel over and over.
    layer->Preprocess(layer_info, creation_context.runtime_config);
  }

  KLLM_LOG_INFO << fmt::format(
      "Rank[{}] Bmm {} runs grouped blockwise FP8: G={}, N={}, K={}, block={}, max_m={}, fused_prequant={}, "
      "workspace={:.2f} MiB",
      rank_, weight_name_, fp8_group_num_, fp8_n_, fp8_k_, block_k, fp8_max_m_, fp8_fused_prequant_ ? 1 : 0,
      static_cast<double>(layer_ws_bytes + input_scratch_bytes + output_scratch_bytes) / 1048576.0);
  fp8_grouped_ = true;
  return true;
#  else
  return false;
#  endif
}

Status Bmm::ForwardFp8Grouped(const Tensor& input, Tensor& output, bool group_major_output) {
  KLLM_CHECK_WITH_INFO(fp8_grouped_, "ForwardFp8Grouped called without InitFp8Grouped");
  output.outer_stride = 0;
  const size_t tokens = input.shape.empty() ? 0 : input.shape[0];
  if (tokens == 0) {
    output.shape = {0, fp8_group_num_, fp8_n_};
    output.dtype = input.dtype;
    return Status();
  }

  if (fp8_masked_grouped_) {
    return ForwardFp8MaskedGrouped(input, output, group_major_output);
  }

  KLLM_CHECK_WITH_INFO(input.shape.size() == 3 && input.shape[1] == fp8_group_num_ && input.shape[2] == fp8_k_,
                       fmt::format("Grouped Bmm input shape {} does not match weight [G={}, N={}, K={}]",
                                   Vector2Str(std::vector<size_t>(input.shape)), fp8_group_num_, fp8_n_, fp8_k_));
  KLLM_CHECK_WITH_INFO(tokens <= fp8_max_m_,
                       fmt::format("Grouped Bmm got {} rows, more than max_step_token_num-aligned {}", tokens,
                                   fp8_max_m_));
  KLLM_CHECK_WITH_INFO(output.GetTotalBytes() >= tokens * fp8_group_num_ * fp8_n_ * input.GetDTypeSize(),
                       fmt::format("Grouped Bmm output buffer ({} bytes) is smaller than the required [{} , {}, {}]",
                                   output.GetTotalBytes(), tokens, fp8_group_num_, fp8_n_));

  // The shared workspace may have grown (and moved) after this layer was created.
  uint8_t* workspace = fp8_workspace_->GetPtr<uint8_t>();
  auto* input_scratch = workspace + fp8_input_scratch_offset_;
  auto* output_scratch = workspace + fp8_output_scratch_offset_;

  const size_t dtype_bytes = input.GetDTypeSize();
  const size_t row_bytes_k = fp8_k_ * dtype_bytes;
  const size_t row_bytes_n = fp8_n_ * dtype_bytes;
  auto& stream = context_->device->GetPrimaryComputeStream();

  if (fp8_fused_prequant_) {
    // BlockwiseMatMulLayer's block-32 quant buffers are [rows, K] FP8 at the workspace base
    // with the column-major [rows, K / block] FP32 scales right behind them.
    const size_t rows = RoundUp(tokens, static_cast<size_t>(4));
    void* a_q = workspace;
    void* a_s = workspace + rows * fp8_k_;
    for (size_t g = 0; g < fp8_group_num_; ++g) {
      if (input.dtype == TYPE_BF16) {
        llm_kernels::nvidia::InvokeBmmGroupedPrequantFp8E4m3<__nv_bfloat16>(
            input.GetPtr<void>(), a_q, a_s, static_cast<int>(tokens), static_cast<int>(rows),
            static_cast<int>(fp8_group_num_), static_cast<int>(g), static_cast<int>(fp8_k_),
            static_cast<int>(fp8_block_), stream.Get());
      } else if (input.dtype == TYPE_FP16) {
        llm_kernels::nvidia::InvokeBmmGroupedPrequantFp8E4m3<half>(
            input.GetPtr<void>(), a_q, a_s, static_cast<int>(tokens), static_cast<int>(rows),
            static_cast<int>(fp8_group_num_), static_cast<int>(g), static_cast<int>(fp8_k_),
            static_cast<int>(fp8_block_), stream.Get());
      } else {
        KLLM_THROW("The fused grouped Bmm pre-quant only takes bf16/fp16 activations.");
      }
      // Only the shapes matter below: the layer was created with skip_quant, so it consumes
      // the quantized buffers above, and it stores straight into this group's output column.
      Tensor group_input(MemoryLocation::LOCATION_DEVICE, input.dtype, {tokens, fp8_k_},
                         input.GetPtr<uint8_t>() + g * row_bytes_k);
      Tensor group_output(MemoryLocation::LOCATION_DEVICE, input.dtype, {tokens, fp8_n_},
                          output.GetPtr<uint8_t>() + g * row_bytes_n);
      STATUS_CHECK_RETURN(fp8_group_layers_[g]->Forward(&group_input, &fp8_group_weights_[g], &group_output));
    }
    output.shape = {tokens, fp8_group_num_, fp8_n_};
    output.dtype = input.dtype;
    return Status();
  }

  for (size_t g = 0; g < fp8_group_num_; ++g) {
    // Gather this group out of [T, G, K] into a contiguous [T, K] tile: every row of the
    // tile is one K-long stride of the strided activation, so a pitched copy is enough.
    Memcpy2DAsync(input_scratch, row_bytes_k, input.GetPtr<uint8_t>() + g * row_bytes_k,
                  fp8_group_num_ * row_bytes_k, row_bytes_k, tokens, MEMCPY_DEVICE_TO_DEVICE, stream);
    const size_t aligned_tokens = RoundUp(tokens, static_cast<size_t>(4));
    if (aligned_tokens > tokens) {
      MemsetAsync(input_scratch + tokens * row_bytes_k, 0, (aligned_tokens - tokens) * row_bytes_k, stream);
    }

    Tensor group_input(MemoryLocation::LOCATION_DEVICE, input.dtype, {tokens, fp8_k_}, input_scratch);
    Tensor group_output(MemoryLocation::LOCATION_DEVICE, input.dtype, {tokens, fp8_n_}, output_scratch);
    STATUS_CHECK_RETURN(
        fp8_group_layers_[g]->Forward(&group_input, &fp8_group_weights_[g], &group_output));

    // Scatter the [T, N] group result back into [T, G, N].
    Memcpy2DAsync(output.GetPtr<uint8_t>() + g * row_bytes_n, fp8_group_num_ * row_bytes_n, output_scratch, row_bytes_n,
                  row_bytes_n, tokens, MEMCPY_DEVICE_TO_DEVICE, stream);
  }

  output.shape = {tokens, fp8_group_num_, fp8_n_};
  output.dtype = input.dtype;
  return Status();
}

Status Bmm::ForwardFp8MaskedGrouped(const Tensor& input, Tensor& output, bool group_major_output) {
  const size_t tokens = input.shape[0];
  KLLM_CHECK_WITH_INFO(input.shape.size() == 3 && input.shape[1] == fp8_group_num_ && input.shape[2] == fp8_k_,
                       fmt::format("Grouped Bmm input shape {} does not match weight [G={}, N={}, K={}]",
                                   Vector2Str(std::vector<size_t>(input.shape)), fp8_group_num_, fp8_n_, fp8_k_));
  KLLM_CHECK_WITH_INFO(tokens <= fp8_max_m_,
                       fmt::format("Grouped Bmm got {} rows, more than max_step_token_num-aligned {}", tokens,
                                   fp8_max_m_));
  KLLM_CHECK_WITH_INFO(output.GetTotalBytes() >= tokens * fp8_group_num_ * fp8_n_ * input.GetDTypeSize(),
                       fmt::format("Grouped Bmm output buffer ({} bytes) is smaller than the required [{} , {}, {}]",
                                   output.GetTotalBytes(), tokens, fp8_group_num_, fp8_n_));

  // The shared workspace may have grown (and moved) after this layer was created.
  uint8_t* workspace = fp8_workspace_->GetPtr<uint8_t>();
  void* a_q = workspace + fp8_masked_aq_offset_;
  void* a_s = workspace + fp8_masked_as_offset_;
  void* d_grouped = workspace + fp8_masked_d_offset_;
  auto* masked_m = reinterpret_cast<int32_t*>(workspace + fp8_masked_mm_offset_);
  auto& stream = context_->device->GetPrimaryComputeStream();

  // The masked grouped kernel tiles M in BLOCK_M (at most 128) chunks and stores whole tiles, so
  // one step only touches the live rows rounded up to a single tile; the workspace keeps the
  // fp8_max_m_ capacity for a wider step.
  const size_t m_pad = RoundUp(tokens, static_cast<size_t>(128));
  if (input.dtype == TYPE_BF16) {
    llm_kernels::nvidia::InvokeBmmAllGroupsPrequantFp8E4m3<__nv_bfloat16>(
        input.GetPtr<void>(), a_q, a_s, masked_m, static_cast<int>(tokens), static_cast<int>(m_pad),
        static_cast<int>(fp8_group_num_), static_cast<int>(fp8_k_), static_cast<int>(fp8_block_), stream.Get());
  } else if (input.dtype == TYPE_FP16) {
    llm_kernels::nvidia::InvokeBmmAllGroupsPrequantFp8E4m3<half>(
        input.GetPtr<void>(), a_q, a_s, masked_m, static_cast<int>(tokens), static_cast<int>(m_pad),
        static_cast<int>(fp8_group_num_), static_cast<int>(fp8_k_), static_cast<int>(fp8_block_), stream.Get());
  } else {
    KLLM_THROW("The fused grouped Bmm pre-quant only takes bf16/fp16 activations.");
  }
  nvidia::DeepSeekDeepGEMMWrapper::GetInstance()->Fp8BlockGroupedGemmMasked(
      a_q, a_s, weight_.GetPtr<void>(), weight_.weight_scales->GetPtr<void>(), d_grouped, masked_m,
      static_cast<int>(fp8_group_num_), static_cast<int>(tokens), static_cast<int>(m_pad), static_cast<int>(fp8_n_),
      static_cast<int>(fp8_k_), stream.Get(), static_cast<int>(fp8_block_));
  if (group_major_output) {
    // The view borrows the shared workspace until the following Linear consumes it.
    output = Tensor(MemoryLocation::LOCATION_DEVICE, input.dtype, {fp8_group_num_, tokens, fp8_n_}, d_grouped);
    output.outer_stride = m_pad * fp8_n_;
    return Status();
  }
  if (input.dtype == TYPE_BF16) {
    llm_kernels::nvidia::InvokeBmmUnpackGroupedOutput<__nv_bfloat16>(
        d_grouped, output.GetPtr<void>(), static_cast<int>(tokens), static_cast<int>(m_pad),
        static_cast<int>(fp8_group_num_), static_cast<int>(fp8_n_), stream.Get());
  } else if (input.dtype == TYPE_FP16) {
    llm_kernels::nvidia::InvokeBmmUnpackGroupedOutput<half>(
        d_grouped, output.GetPtr<void>(), static_cast<int>(tokens), static_cast<int>(m_pad),
        static_cast<int>(fp8_group_num_), static_cast<int>(fp8_n_), stream.Get());
  } else {
    KLLM_THROW("The grouped Bmm output unpack only takes bf16/fp16 activations.");
  }
  output.shape = {tokens, fp8_group_num_, fp8_n_};
  output.dtype = input.dtype;
  return Status();
}
#endif  // ENABLE_CUDA

Status Bmm::Forward(const Tensor& input, Tensor& output) {
#ifdef ENABLE_CUDA
  if (fp8_grouped_) {
    return ForwardFp8Grouped(input, output, /*group_major_output=*/false);
  }
#endif

  if (input.shape[1] == weight_.shape[0] && input.shape[2] == weight_.shape[1]) {
    STATUS_CHECK_RETURN(bmm_layer_->Forward(&input, &weight_, &output));
    output.outer_stride = 0;
    return Status();
  }

#ifdef ENABLE_KUNLUN
  // Kunlun: weight is stored as [B, N, K] (trans_b=true for xblas::fc_batch), and the
  // activation may carry a reserved RoPE tail in its last dim (input.shape[2] = K + D_in
  // for the fast-bf16 decode-q bmm), so the contraction dim is weight_.shape[2] and the
  // activation's last dim is >= it. BatchedMatMulLayer derives the stride from the shapes.
  // Check: input[B] == weight[B] && input[K] >= weight[K(dim2)]
  if (input.shape[1] == weight_.shape[0] && input.shape[2] >= weight_.shape[2]) {
    KLLM_LOG_DEBUG << fmt::format(
        "Bmm::Forward kunlun: input shape={} dtype={}, weight shape={} dtype={}, output shape={} dtype={}",
        Vector2Str(std::vector<size_t>(input.shape)), input.dtype,
        Vector2Str(std::vector<size_t>(weight_.shape)), weight_.dtype,
        Vector2Str(std::vector<size_t>(output.shape)), output.dtype);
    STATUS_CHECK_RETURN(bmm_layer_->Forward(&input, &weight_, &output));
    output.outer_stride = 0;
    return Status();
  }
#endif

  KLLM_THROW("The input shapes: " + Vector2Str(std::vector<size_t>(input.shape)) + " and weight shapes: " +
             Vector2Str(std::vector<size_t>(weight_.shape)) + " of bmm that have not been implemented yet.");
  return Status();
}

Status Bmm::ForwardForLinear(const Tensor& input, Tensor& output) {
#ifdef ENABLE_CUDA
  if (fp8_grouped_ && fp8_group_major_output_ && !input.shape.empty() && input.shape[0] != 0) {
    return ForwardFp8Grouped(input, output, /*group_major_output=*/true);
  }
#endif
  STATUS_CHECK_RETURN(Forward(input, output));
  output.shape = {output.shape[0], output.shape[1] * output.shape[2]};
  return Status();
}

}  // namespace ksana_llm
