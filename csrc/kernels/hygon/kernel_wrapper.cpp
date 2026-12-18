/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/hygon/kernel_wrapper.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <string>
#include <type_traits>

#include "kernels/argmax.h"
#include "kernels/hygon/aiter_norm_wrapper.h"
#include "kernels/prompt_score.h"

#include "csrc/kernels/hygon/activation/activation.h"
#include "csrc/kernels/hygon/add/add.h"
#include "csrc/kernels/hygon/argmax/argmax.h"
#include "csrc/kernels/hygon/arithmetic/arithmetic.h"
#include "csrc/kernels/hygon/assemble/assemble.h"
#include "csrc/kernels/hygon/embedding/embedding.h"
#include "csrc/kernels/hygon/gemm_wrapper/gemm_wrapper.h"
#include "csrc/kernels/hygon/layernorm/layernorm.h"
#include "csrc/kernels/hygon/permute/permute.h"
#include "csrc/kernels/hygon/prompt_logprobs/prompt_logprobs.h"

namespace ksana_llm {
namespace {
Status KernelLaunchStatus(const char* operation) {
  const hipError_t error = hipGetLastError();
  if (error == hipSuccess) return Status();
  return Status(RET_RUNTIME_FAILED, fmt::format("DCU {} launch failed: {}", operation, hipGetErrorString(error)));
}
void CheckKernelLaunch(const char* operation) { STATUS_CHECK_FAILURE(KernelLaunchStatus(operation)); }
}  // namespace

Status PromptScoreProbabilities(const void* logits, DataType dtype, const int32_t* target_ids, int32_t row_count,
                                int32_t vocab_size, int32_t vocab_stride, float* output, Stream& stream) {
  if (row_count < 0 || vocab_size <= 0 || vocab_stride < vocab_size || (dtype != TYPE_FP16 && dtype != TYPE_FP32) ||
      (dtype == TYPE_FP32 && vocab_stride != vocab_size)) {
    return Status(RET_INVALID_ARGUMENT, "Prompt scoring requires FP16 padded or FP32 compact logits rows.");
  }
  if (row_count == 0) return Status();
  if (logits == nullptr || target_ids == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Prompt scoring requires logits, target IDs and an output buffer.");
  }
  if (dtype == TYPE_FP16) {
    llm_kernels::hygon::InvokePromptProbabilitiesFp16(logits, target_ids, row_count, vocab_size, vocab_stride, output,
                                                      stream.Get());
  } else {
    llm_kernels::hygon::InvokePromptProbabilities(static_cast<const float*>(logits), target_ids, row_count, vocab_size,
                                                  output, stream.Get());
  }
  return KernelLaunchStatus("PromptScoreProbabilities");
}

Status PromptScoreExpand(const float* unique_scores, const int32_t* output_to_unique, int32_t output_count,
                         float* output, Stream& stream) {
  if (output_count < 0) return Status(RET_INVALID_ARGUMENT, "Prompt-score output count must be non-negative.");
  if (output_count == 0) return Status();
  if (unique_scores == nullptr || output_to_unique == nullptr || output == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Prompt-score expansion requires scores, an output map and a buffer.");
  }
  llm_kernels::hygon::InvokeExpandPromptScores(unique_scores, output_to_unique, output_count, output, stream.Get());
  return KernelLaunchStatus("PromptScoreExpand");
}

const PromptScoreKernels* GetPromptScoreKernels() {
  static const PromptScoreKernels kernels{PromptScoreProbabilities, PromptScoreExpand};
  return &kernels;
}

void InvokeCopyElements(float* const* source_ptrs, float* output, int32_t count, hipStream_t stream) {
  llm_kernels::hygon::InvokeCopyElements(source_ptrs, output, count, stream);
  CheckKernelLaunch("InvokeCopyElements");
}

// Maps the public ksana_llm bfloat16 alias (hip_bfloat16) and float16 alias (uint16_t) to the
// backend-side element types used by the kernel libraries. float16 is stored as uint16_t in
// ksana_llm because it is never manipulated on host; the kernel library treats it as __half.
template <typename T>
struct DcuKernelDType {
  using type = T;
};
template <>
struct DcuKernelDType<uint16_t> {
  using type = __half;
};
template <>
struct DcuKernelDType<hip_bfloat16> {
  using type = hip_bfloat16;
};
template <>
struct DcuKernelDType<float> {
  using type = float;
};

template <typename T>
using DcuT = typename DcuKernelDType<T>::type;

// --------------------------------------------------------------------------
// LookupEmbedding
// --------------------------------------------------------------------------
template <typename T>
void LookupEmbedding(const void* input_ids, const void* /*ids_offsets*/, const void* /*prefix_offsets*/,
                     const void* emb, const void* pos, const void* steps, void* output, bool use_emb_scale,
                     float emb_scale, int vocab_size, int hidden_size, int bs, int vocab_id, hipStream_t stream,
                     void* /*workspace_ptr*/) {
  using K = DcuT<T>;
  const int32_t total_tokens = bs;
  if (pos != nullptr && steps != nullptr) {
    llm_kernels::hygon::LookupEmbeddingWithPosition<K>(
        reinterpret_cast<K*>(output), reinterpret_cast<const K*>(emb), reinterpret_cast<const K*>(pos),
        reinterpret_cast<const int32_t*>(input_ids), reinterpret_cast<const size_t*>(steps), total_tokens,
        static_cast<uint32_t>(hidden_size), static_cast<size_t>(vocab_size), static_cast<size_t>(vocab_id),
        use_emb_scale, emb_scale, stream);
  } else {
    llm_kernels::hygon::LookupEmbedding<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(emb),
                                           reinterpret_cast<const int32_t*>(input_ids), total_tokens,
                                           static_cast<uint32_t>(hidden_size), static_cast<size_t>(vocab_size),
                                           static_cast<size_t>(vocab_id), stream, use_emb_scale, emb_scale);
  }
  CheckKernelLaunch("LookupEmbedding");
}

template void LookupEmbedding<float>(const void*, const void*, const void*, const void*, const void*, const void*,
                                     void*, bool, float, int, int, int, int, hipStream_t, void*);
template void LookupEmbedding<uint16_t>(const void*, const void*, const void*, const void*, const void*, const void*,
                                        void*, bool, float, int, int, int, int, hipStream_t, void*);
template void LookupEmbedding<hip_bfloat16>(const void*, const void*, const void*, const void*, const void*,
                                            const void*, void*, bool, float, int, int, int, int, hipStream_t, void*);

// --------------------------------------------------------------------------
// RMSNorm / LayerNorm
// --------------------------------------------------------------------------
template <typename T>
void InvokeRMSNorm(void* input, void* weight, float eps, int m, int n, void* output, hipStream_t stream) {
  using K = DcuT<T>;
  llm_kernels::hygon::InvokeRMSNorm<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input),
                                       reinterpret_cast<const K*>(weight), eps, m, static_cast<uint32_t>(n), stream);
  CheckKernelLaunch("InvokeRMSNorm");
}

template void InvokeRMSNorm<float>(void*, void*, float, int, int, void*, hipStream_t);
template void InvokeRMSNorm<uint16_t>(void*, void*, float, int, int, void*, hipStream_t);
template void InvokeRMSNorm<hip_bfloat16>(void*, void*, float, int, int, void*, hipStream_t);

template <typename T>
void InvokeFusedAddRMSNorm(const void* input, void* residual, const void* weight, float eps, int m, int n, void* output,
                           hipStream_t stream) {
  using K = DcuT<T>;
  llm_kernels::hygon::InvokeFusedAddRMSNorm<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input),
                                               reinterpret_cast<K*>(residual), reinterpret_cast<const K*>(weight), eps,
                                               m, static_cast<uint32_t>(n), stream);
}

template void InvokeFusedAddRMSNorm<float>(const void*, void*, const void*, float, int, int, void*, hipStream_t);
template void InvokeFusedAddRMSNorm<uint16_t>(const void*, void*, const void*, float, int, int, void*, hipStream_t);
template void InvokeFusedAddRMSNorm<hip_bfloat16>(const void*, void*, const void*, float, int, int, void*, hipStream_t);

template <typename T>
Status InvokeLayerNorm(const void* input, const void* weight, const void* bias, float layernorm_eps, int m, int n,
                       void* output, hipStream_t stream) {
  if constexpr (std::is_same_v<T, uint16_t>) {
    std::string error;
    if (!InvokeAiterLayerNormFp16(input, weight, bias, layernorm_eps, m, n, output, stream, &error)) {
      return Status(RET_RUNTIME_FAILED, "AITER LayerNorm failed: " + error);
    }
    return KernelLaunchStatus("LayerNorm");
  }

  if (bias != nullptr) {
    return Status(RET_UNDEFINED_REFERENCE, "DCU LayerNorm bias is not implemented for this dtype.");
  }
  using K = DcuT<T>;
  llm_kernels::hygon::InvokeLayerNorm<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input),
                                         reinterpret_cast<const K*>(weight), layernorm_eps, m, static_cast<uint32_t>(n),
                                         stream);
  return KernelLaunchStatus("LayerNorm");
}
template Status InvokeLayerNorm<float>(const void*, const void*, const void*, float, int, int, void*, hipStream_t);
template Status InvokeLayerNorm<uint16_t>(const void*, const void*, const void*, float, int, int, void*, hipStream_t);
template Status InvokeLayerNorm<hip_bfloat16>(const void*, const void*, const void*, float, int, int, void*,
                                              hipStream_t);

// --------------------------------------------------------------------------
// MatMul (hipBLASLt)
// --------------------------------------------------------------------------
template <typename T>
hipblasStatus_t InvokeMatMul(hipblasLtHandle_t handle, int m, int n, int k, const void* a_ptr, const void* b_ptr,
                             void* c_ptr, hipStream_t stream, void* workspace_ptr, size_t workspace_size) {
  using K = DcuT<T>;
  return llm_kernels::hygon::InvokeHipBlasLtGemm<K>(handle, m, n, k, a_ptr, b_ptr, c_ptr, stream, workspace_ptr,
                                                    workspace_size);
}

template hipblasStatus_t InvokeMatMul<float>(hipblasLtHandle_t, int, int, int, const void*, const void*, void*,
                                             hipStream_t, void*, size_t);
template hipblasStatus_t InvokeMatMul<uint16_t>(hipblasLtHandle_t, int, int, int, const void*, const void*, void*,
                                                hipStream_t, void*, size_t);
template hipblasStatus_t InvokeMatMul<hip_bfloat16>(hipblasLtHandle_t, int, int, int, const void*, const void*, void*,
                                                    hipStream_t, void*, size_t);

// --------------------------------------------------------------------------
// Residual add (used by AddLayer)
// --------------------------------------------------------------------------
template <typename T>
void InvokeAddBiasResidual(const void* input_a, const void* input_b, const void* bias, int m, int n, void* output,
                           hipStream_t stream) {
  using K = DcuT<T>;
  // Phase-1 semantics: only element-wise add is used. bias is used when input_b has a shape
  // mismatch in row count (bias broadcast). The NVIDIA layer passes either (a,b,nullptr) for
  // residual, or (a,nullptr,b) for broadcast bias. We replicate that.
  if (input_b != nullptr) {
    llm_kernels::hygon::InvokeAddResidual<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input_a),
                                             reinterpret_cast<const K*>(input_b), m, n, /*broadcast_b=*/false, stream);
  } else if (bias != nullptr) {
    llm_kernels::hygon::InvokeAddResidual<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input_a),
                                             reinterpret_cast<const K*>(bias), m, n, /*broadcast_b=*/true, stream);
  } else {
    KLLM_LOG_ERROR << "InvokeAddBiasResidual called with neither residual nor bias.";
    KLLM_THROW("Unsupported DCU kernel arguments; see the preceding diagnostic.");
  }
  CheckKernelLaunch("InvokeAddBiasResidual");
}

template void InvokeAddBiasResidual<float>(const void*, const void*, const void*, int, int, void*, hipStream_t);
template void InvokeAddBiasResidual<uint16_t>(const void*, const void*, const void*, int, int, void*, hipStream_t);
template void InvokeAddBiasResidual<hip_bfloat16>(const void*, const void*, const void*, int, int, void*, hipStream_t);

// --------------------------------------------------------------------------
// Activation (SiLU only in Phase-1)
// --------------------------------------------------------------------------
template <template <typename T> class Activation, typename T>
void InvokeRowBasedGatedActivation(const void* input, int m, int n, void* output, hipStream_t stream) {
  using K = DcuT<T>;
  static_assert(std::is_same<Activation<T>, SiluActivation<T>>::value, "Only SiluActivation is implemented on DCU.");
  // Input layout: [m, n] with n = 2 * intermediate_size.
  const uint32_t intermediate_size = static_cast<uint32_t>(n) / 2u;
  llm_kernels::hygon::InvokeSiluMul<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input), m,
                                       intermediate_size, stream);
  CheckKernelLaunch("InvokeRowBasedGatedActivation");
}

template void InvokeRowBasedGatedActivation<SiluActivation, float>(const void*, int, int, void*, hipStream_t);
template void InvokeRowBasedGatedActivation<SiluActivation, uint16_t>(const void*, int, int, void*, hipStream_t);
template void InvokeRowBasedGatedActivation<SiluActivation, hip_bfloat16>(const void*, int, int, void*, hipStream_t);

template <template <typename T> class Activation, typename T>
void InvokeGatedActivation(const void* input, const void* bias, const void* gated_weights, const void* gated_bias,
                           int m, int n, void* output, hipStream_t stream) {
  using K = DcuT<T>;
  static_assert(std::is_same<Activation<T>, SiluActivation<T>>::value, "Only SiluActivation is implemented on DCU.");
  if (bias != nullptr || gated_bias != nullptr) {
    KLLM_LOG_ERROR << "InvokeGatedActivation with bias not implemented on DCU (Qwen2 path has no bias).";
    KLLM_THROW("Unsupported DCU kernel arguments; see the preceding diagnostic.");
  }
  if (gated_weights == nullptr) {
    // Single-tensor merged layout (gate|up) of shape [m, 2n].
    llm_kernels::hygon::InvokeSiluMul<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input), m,
                                         static_cast<uint32_t>(n), stream);
  } else {
    // Two-tensor layout: gate=input [m,n], up=gated_weights [m,n], output [m,n].
    llm_kernels::hygon::InvokeSiluMulSeparate<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input),
                                                 reinterpret_cast<const K*>(gated_weights), m, static_cast<uint32_t>(n),
                                                 stream);
  }
  CheckKernelLaunch("InvokeGatedActivation");
}

template void InvokeGatedActivation<SiluActivation, float>(const void*, const void*, const void*, const void*, int, int,
                                                           void*, hipStream_t);
template void InvokeGatedActivation<SiluActivation, uint16_t>(const void*, const void*, const void*, const void*, int,
                                                              int, void*, hipStream_t);
template void InvokeGatedActivation<SiluActivation, hip_bfloat16>(const void*, const void*, const void*, const void*,
                                                                  int, int, void*, hipStream_t);

// --------------------------------------------------------------------------
// AssembleTokensHidden
// --------------------------------------------------------------------------
template <typename T>
void AssembleTokensHidden(const void* inputs, const void* logits_idx, int batch_size, int hidden_units_num,
                          void* output, hipStream_t stream) {
  using K = DcuT<T>;
  // logits_idx is passed in as `logits_idx_uint64_tensor` (uint64/size_t per index), matching
  // the NVIDIA kernel's `const size_t*` signature.
  llm_kernels::hygon::AssembleTokensHidden<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(inputs),
                                              reinterpret_cast<const size_t*>(logits_idx), batch_size,
                                              static_cast<uint32_t>(hidden_units_num), stream);
  CheckKernelLaunch("AssembleTokensHidden");
}

template void AssembleTokensHidden<float>(const void*, const void*, int, int, void*, hipStream_t);
template void AssembleTokensHidden<uint16_t>(const void*, const void*, int, int, void*, hipStream_t);
template void AssembleTokensHidden<hip_bfloat16>(const void*, const void*, int, int, void*, hipStream_t);

// --------------------------------------------------------------------------
// DataToFloat (cast logits to fp32)
// --------------------------------------------------------------------------
template <typename T>
void DataToFloat(const void* input, int data_size, size_t vocab_size, size_t vocab_size_pad, void* output,
                 hipStream_t stream) {
  using K = DcuT<T>;
  llm_kernels::hygon::DataToFloat<K>(reinterpret_cast<const K*>(input), data_size, static_cast<int32_t>(vocab_size),
                                     static_cast<int32_t>(vocab_size_pad), reinterpret_cast<float*>(output), stream);
  CheckKernelLaunch("DataToFloat");
}

template void DataToFloat<float>(const void*, int, size_t, size_t, void*, hipStream_t);
template void DataToFloat<uint16_t>(const void*, int, size_t, size_t, void*, hipStream_t);
template void DataToFloat<hip_bfloat16>(const void*, int, size_t, size_t, void*, hipStream_t);

// --------------------------------------------------------------------------
// Element-wise arithmetic
// --------------------------------------------------------------------------
template <typename T>
void InvokeMulThenAdd(const void* input1, const void* input2, float scale1, float scale2, int m, int n, void* output,
                      hipStream_t stream) {
  using K = DcuT<T>;
  const int64_t numel = static_cast<int64_t>(m) * static_cast<int64_t>(n);
  llm_kernels::hygon::InvokeMulThenAdd<K>(reinterpret_cast<K*>(output), reinterpret_cast<const K*>(input1),
                                          reinterpret_cast<const K*>(input2), scale1, scale2, numel, stream);
  CheckKernelLaunch("InvokeMulThenAdd");
}
template void InvokeMulThenAdd<float>(const void*, const void*, float, float, int, int, void*, hipStream_t);
template void InvokeMulThenAdd<uint16_t>(const void*, const void*, float, float, int, int, void*, hipStream_t);
template void InvokeMulThenAdd<hip_bfloat16>(const void*, const void*, float, float, int, int, void*, hipStream_t);

// --------------------------------------------------------------------------
// ArgMax (greedy sampler)
// --------------------------------------------------------------------------
template <typename T>
void InvokeArgMax(const void* input, const int32_t batch_size, const int32_t vocab_size, void* output,
                  hipStream_t stream, void* workspace) {
  using K = DcuT<T>;
  llm_kernels::hygon::InvokeArgMax<K>(reinterpret_cast<const K*>(input), batch_size, vocab_size,
                                      reinterpret_cast<uint32_t*>(output), stream, workspace);
  CheckKernelLaunch("InvokeArgMax");
}
template void InvokeArgMax<float>(const void*, const int32_t, const int32_t, void*, hipStream_t, void*);
template void InvokeArgMax<uint16_t>(const void*, const int32_t, const int32_t, void*, hipStream_t, void*);
template void InvokeArgMax<hip_bfloat16>(const void*, const int32_t, const int32_t, void*, hipStream_t, void*);

// --------------------------------------------------------------------------
// Sampler-facing FP32 and BF16 greedy reduction, with persistent stream-ordered workspace.
// --------------------------------------------------------------------------
size_t GetArgMaxWorkspaceSize(int32_t max_batch_size) {
  return llm_kernels::hygon::GetArgMaxWorkspaceSize(max_batch_size);
}

template <typename T>
Status ArgMax(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* result, Stream& stream,
              void* /*device_ctx*/, void* buffer_ptr) {
  using K = DcuT<T>;
  llm_kernels::hygon::InvokeArgMax<K>(reinterpret_cast<const K*>(input), batch_size, vocab_size, result, stream.Get(),
                                      buffer_ptr);
  return KernelLaunchStatus("ArgMax");
}

#define INSTANTIATE_ARG_MAX(T)                                                                                    \
  template Status ArgMax<T>(const T* input, const int32_t batch_size, const int32_t vocab_size, uint32_t* result, \
                            Stream& stream, void* device_ctx, void* buffer_ptr);
INSTANTIATE_ARG_MAX(float);
INSTANTIATE_ARG_MAX(uint16_t);
INSTANTIATE_ARG_MAX(hip_bfloat16);
#undef INSTANTIATE_ARG_MAX

// --------------------------------------------------------------------------
// Permute (1, 0, 2) — used by RcclAllGatherLayer's gather-along-dim-1 path.
// The kernel treats the row as opaque bytes, so this is a single non-templated
// entry that just multiplies w_per by the dtype size.
// --------------------------------------------------------------------------
void InvokePermute102(const void* in, void* out, int tp_size, int h, int w_per, DataType dtype, hipStream_t stream) {
  const size_t elem_size = GetTypeSize(dtype);
  if (elem_size == 0) {
    KLLM_LOG_ERROR << "InvokePermute102: unsupported dtype " << GetTypeString(dtype);
    KLLM_THROW("Unsupported DCU kernel arguments; see the preceding diagnostic.");
  }
  llm_kernels::hygon::InvokePermute102Bytes(in, out, tp_size, h, static_cast<size_t>(w_per) * elem_size, stream);
  CheckKernelLaunch("InvokePermute102");
}

Status WriteTokenRing(int64_t*, const int64_t*, const uint32_t*, int batch_size, hipStream_t) {
  if (batch_size == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU sampled-token ring publication is not implemented.");
}

Status ReplaceLastToken(int32_t*, const int64_t*, const int64_t*, int batch_size, hipStream_t) {
  if (batch_size == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU input token placeholder backfill is not implemented.");
}

Status BroadcastTokenRing(int64_t*, size_t elements, hipStream_t) {
  if (elements == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU sampled-token ring broadcast is not implemented.");
}

Status ApplyTokenBitmask(float*, const int32_t*, int, const std::vector<size_t>& logits_offsets, hipStream_t) {
  if (logits_offsets.empty()) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU token bitmask application is not implemented.");
}

Status InvokeGreedySampling(float* logits, uint32_t* output_tokens, int batch_size, int vocab_size, const int* top_ks,
                            const float* top_ps, const float* temperatures, Stream& stream, void* workspace) {
  if (batch_size == 0) return Status();
  if (top_ks != nullptr || top_ps != nullptr || temperatures != nullptr) {
    return Status(RET_NOT_IMPLEMENTED,
                  "DCU token selection implements greedy sampling without top-k, top-p or temperature transforms.");
  }
  return ArgMax(logits, batch_size, vocab_size, output_tokens, stream, nullptr, workspace);
}

Status InvokeSamplingSoftmax(float* logits, int batch_size, int vocab_size, const float* top_ps,
                             const float* temperatures, hipStream_t stream) {
  if (batch_size == 0) return Status();
  if (top_ps != nullptr || temperatures != nullptr) {
    return Status(RET_NOT_IMPLEMENTED, "DCU sampling softmax does not implement top-p or temperature transforms.");
  }
  llm_kernels::hygon::InvokeSoftmax(logits, batch_size, vocab_size, stream);
  return KernelLaunchStatus("SamplingSoftmax");
}

Status InvokeRepetitionPenalty(float*, const float*, int vocab_size, hipStream_t) {
  if (vocab_size == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU repetition-penalty application is not implemented.");
}

Status AddNoRepeatBias(float*, const float*, int vocab_size, hipStream_t) {
  if (vocab_size == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU no-repeat token bias application is not implemented.");
}

Status CalcLogprobs(const float*, const float*, int, int requested_output_rows, int top_num, float*, int64_t*,
                    hipStream_t) {
  if (requested_output_rows == 0 || top_num == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU output logprobs calculation is not implemented.");
}

Status CalcInputLogprobs(float*, const float*, int, int row_count, std::vector<std::vector<std::pair<int, float>>>&,
                         int top_num, hipStream_t) {
  if (row_count == 0 || top_num == 0) return Status();
  return Status(RET_NOT_IMPLEMENTED, "DCU input logprobs calculation is not implemented.");
}

}  // namespace ksana_llm
