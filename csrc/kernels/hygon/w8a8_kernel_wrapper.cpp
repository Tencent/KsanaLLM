/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "kernels/hygon/w8a8_kernel_wrapper.h"

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <moe_c_sum.h>
#include <moe_sorting.h>
#include <quant_api.h>
#include <topk_gate.h>

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "device/hygon/graph/graph_executor.h"
#include "kernels/hygon/aiter_moe_tuned_config.h"
#include "kernels/hygon/aiter_moe_wrapper.h"
#include "kernels/hygon/kernel_wrapper.h"
#include "kernels/hygon/qwen_moe_fused_reduce.h"
#include "kernels/hygon/w8a8_moe_workspace.h"
#include "profiler/profile_event.h"

namespace ksana_llm {
namespace {
void CheckBlasLt(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("W8A8 hipBLASLt status " + std::to_string(static_cast<int>(status)));
  }
}

struct W8A8GemmPlan {
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
  hipblasLtMatmulPreference_t preference = nullptr;
  hipblasLtMatmulHeuristicResult_t algorithm{};

  void Init(hipblasLtHandle_t handle, int m, int n, int k) {
    CheckBlasLt(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32I, HIP_R_32F));
    hipblasOperation_t trans_a = HIPBLAS_OP_T, trans_b = HIPBLAS_OP_N;
    CheckBlasLt(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    CheckBlasLt(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    auto mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    CheckBlasLt(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    CheckBlasLt(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    // Column-major W^T * X exposes per-channel A and per-token B scales.
    CheckBlasLt(hipblasLtMatrixLayoutCreate(&a, HIP_R_8I, k, n, k));
    CheckBlasLt(hipblasLtMatrixLayoutCreate(&b, HIP_R_8I, k, m, k));
    CheckBlasLt(hipblasLtMatrixLayoutCreate(&c, HIP_R_32I, n, m, n));
    CheckBlasLt(hipblasLtMatrixLayoutCreate(&d, HIP_R_16BF, n, m, n));
    CheckBlasLt(hipblasLtMatmulPreferenceCreate(&preference));
    const size_t workspace_bytes = 0;
    CheckBlasLt(hipblasLtMatmulPreferenceSetAttribute(preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &workspace_bytes, sizeof(workspace_bytes)));
    int count = 0;
    CheckBlasLt(hipblasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, d, preference, 1, &algorithm, &count));
    if (count != 1 || algorithm.state != HIPBLAS_STATUS_SUCCESS || algorithm.workspaceSize != 0) {
      throw std::runtime_error("No zero-workspace W8A8 hipBLASLt algorithm for " + std::to_string(m) + "x" +
                               std::to_string(n) + "x" + std::to_string(k));
    }
  }

  ~W8A8GemmPlan() {
    if (preference) hipblasLtMatmulPreferenceDestroy(preference);
    if (desc) hipblasLtMatmulDescDestroy(desc);
    for (auto layout : {a, b, c, d}) {
      if (layout) hipblasLtMatrixLayoutDestroy(layout);
    }
  }
};

using W8A8GemmKey = std::tuple<int, int, int, int>;
using W8A8GemmPlans = std::map<W8A8GemmKey, std::unique_ptr<W8A8GemmPlan>>;

W8A8GemmPlans& GetW8A8GemmPlans() {
  // hipBLASLt descriptors contain mutable scale pointers and are therefore
  // thread-local. Plans are never evicted because a captured graph may retain
  // descriptor state for the lifetime of the serving worker.
  thread_local W8A8GemmPlans plans;
  return plans;
}

at::Tensor View(const Tensor& tensor, at::ScalarType dtype, int rank) {
  return at::from_blob(tensor.GetPtr<void>(), std::vector<int64_t>(tensor.shape.begin(), tensor.shape.end()),
                       at::TensorOptions().device(at::kCUDA, rank).dtype(dtype));
}
}  // namespace

Status PrepareHipblasLtW8A8GemmPlan(hipblasLtHandle_t handle, int m, int n, int k, int rank) {
  try {
    auto& plans = GetW8A8GemmPlans();
    const W8A8GemmKey key{rank, m, n, k};
    if (plans.find(key) == plans.end()) {
      if (GraphCaptureContext::IsCapturing()) {
        return Status(RET_GRAPH_CAPTURE_FORBIDDEN_API,
                      "W8A8 hipBLASLt plan creation is forbidden during graph capture");
      }
      auto plan = std::make_unique<W8A8GemmPlan>();
      plan->Init(handle, m, n, k);
      plans.emplace(key, std::move(plan));
    }
    return Status();
  } catch (const std::exception& error) {
    return Status(RET_INFER_FAILED, error.what());
  }
}

Status InvokeHipblasLtW8A8Gemm(hipblasLtHandle_t handle, const Tensor& input, const Tensor& weight,
                               const Tensor& input_scale, Tensor& output, void* c_buffer, int rank,
                               hipStream_t stream) {
  try {
    PROFILE_EVENT_SCOPE(w8a8_dense_gemm, "W8A8.DenseGemm", rank);
    STATUS_CHECK_RETURN(PrepareHipblasLtW8A8GemmPlan(handle, input.shape[0], weight.shape[0], input.shape[1], rank));
    auto& plans = GetW8A8GemmPlans();
    const W8A8GemmKey key{rank, input.shape[0], weight.shape[0], input.shape[1]};
    auto it = plans.find(key);
    auto& plan = *it->second;
    const void* ws = weight.weight_scales->GetPtr<void>();
    const void* xs = input_scale.GetPtr<void>();
    CheckBlasLt(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws)));
    CheckBlasLt(hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof(xs)));
    // This DTK mixed C=INT32/D=BF16 interface requires INT32 alpha/beta despite FP32 scaleType.
    // beta=0 leaves C unread; its valid storage belongs to the layer workspace, not a temporary allocation.
    const int32_t alpha = 1, beta = 0;
    CheckBlasLt(hipblasLtMatmul(handle, plan.desc, &alpha, weight.GetPtr<void>(), plan.a, input.GetPtr<void>(), plan.b,
                                &beta, c_buffer, plan.c, output.GetPtr<void>(), plan.d, &plan.algorithm.algo, nullptr,
                                0, stream));
    return Status();
  } catch (const std::exception& error) {
    return Status(RET_INFER_FAILED, error.what());
  }
}

Status InvokeAiterPerTokenW8A8Quantize(const void* input, float* scales, int8_t* output, int rows, int cols,
                                       hipStream_t stream, int rank) {
  PROFILE_EVENT_SCOPE(w8a8_quant, "W8A8.Quant", rank);
  try {
    auto torch_stream = c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, rank);
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const at::NoGradGuard no_grad;
    auto input_tensor = at::from_blob(const_cast<void*>(input), {rows, cols},
                                      at::TensorOptions().device(at::kCUDA, rank).dtype(at::kBFloat16));
    auto scale_tensor = at::from_blob(scales, {rows, 1}, at::TensorOptions().device(at::kCUDA, rank).dtype(at::kFloat));
    auto output_tensor =
        at::from_blob(output, {rows, cols}, at::TensorOptions().device(at::kCUDA, rank).dtype(at::kChar));
    aiter::native::dynamic_per_token_scaled_quant(output_tensor, input_tensor, scale_tensor);
    return Status();
  } catch (const std::exception& error) {
    return Status(RET_INFER_FAILED, error.what());
  }
}

size_t GetQwenW8A8MoeWorkspaceSize(size_t max_tokens, size_t intermediate, bool fuse_shared) {
  TORCH_CHECK(max_tokens > 0 && intermediate > 0, "Qwen W8A8 MoE workspace dimensions must be positive");
  size_t bytes = 0;
  // Each fixed-block layout grows monotonically with tokens. Tuning can change
  // the sorting block at a bucket boundary, so bound every supported block size.
  for (size_t block_size : {16u, 32u, 64u, 128u, 256u}) {
    bytes = std::max(bytes, W8A8MoeWorkspaceLayout(max_tokens, intermediate, block_size, fuse_shared).total_bytes);
  }
  return bytes;
}

namespace {

Status InvokeQwenW8A8MoeImpl(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* shared_expert_gate,
                             const Tensor* w1, const Tensor* w2, Tensor* output, Tensor* workspace, int rank,
                             hipStream_t stream) {
  try {
    const bool fuse_shared = shared_expert_gate != nullptr;
    const size_t topk = fuse_shared ? 9 : 8;
    const size_t experts_num = fuse_shared ? 257 : 256;
    const size_t tokens = hidden_states->shape[0], routed = tokens * topk;
    const size_t intermediate = w2->shape[2];
    AiterAsmMoeTuningConfig moe_config{};
    TORCH_CHECK(GetTunedAiterW8A8MoeConfig(tokens, 2048, intermediate, experts_num, topk, moe_config),
                "No AITER W8A8 MoE tuning entry for tokens=", tokens, ", hidden=2048, inter=", intermediate);
    TORCH_CHECK(moe_config.stage2_solution != 23002, "AITER W8A8 MoE solution 23002 is disabled");
    const size_t block = moe_config.block_size;
    const W8A8MoeWorkspaceLayout layout(tokens, intermediate, block, fuse_shared);
    TORCH_CHECK(layout.total_bytes <= workspace->GetTotalBytes(), "Qwen MoE workspace overflow");
    LogTunedAiterW8A8MoeTokenBucketsOnce(2048, intermediate, experts_num, topk, rank);
    auto ts = c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, rank);
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(ts);
    const at::NoGradGuard no_grad;
    auto view = [&](const Tensor& t, at::ScalarType dtype) { return View(t, dtype, rank); };
    auto bind = [&](const W8A8MoeWorkspaceBuffer& buffer) {
      return Tensor(MemoryLocation::LOCATION_DEVICE, buffer.dtype,
                    std::vector<size_t>(buffer.shape.begin(), buffer.shape.begin() + buffer.dimensions),
                    workspace->GetPtr<uint8_t>() + buffer.offset);
    };
    auto xq = bind(layout.input_quantized), xs = bind(layout.input_scales);
    auto logits_t = bind(layout.router_logits);
    auto scores_t = bind(layout.routing_weights), ids_t = bind(layout.routing_ids);
    auto token_expert_t = bind(layout.token_expert_ids);
    Tensor routed_scores_t;
    Tensor routed_ids_t;
    if (fuse_shared) {
      routed_scores_t = bind(layout.routed_weights);
      routed_ids_t = bind(layout.routed_ids);
    }
    auto sorted_ids_t = bind(layout.sorted_token_ids), sorted_scores_t = bind(layout.sorted_weights);
    auto experts_t = bind(layout.sorted_experts), positions_t = bind(layout.expert_offsets);
    auto valid_t = bind(layout.valid_count), first_t = bind(layout.gate_up_output);
    auto activation_t = bind(layout.activation), aq = bind(layout.activation_quantized);
    auto as = bind(layout.activation_scales), second_t = bind(layout.down_output);
    auto logits = view(logits_t, at::kFloat);
    auto scores = view(scores_t, at::kFloat), ids = view(ids_t, at::kInt),
         token_expert = view(token_expert_t, at::kInt);
    auto sorted_ids = view(sorted_ids_t, at::kInt), sorted_scores = view(sorted_scores_t, at::kFloat);
    auto experts = view(experts_t, at::kInt), positions = view(positions_t, at::kInt), valid = view(valid_t, at::kInt);
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_route, "W8A8.MoE.Route", rank);
      logits.copy_(view(*gating_output, at::kBFloat16));
      auto routed_scores = fuse_shared ? view(routed_scores_t, at::kFloat) : scores;
      auto routed_ids = fuse_shared ? view(routed_ids_t, at::kInt) : ids;
      aiter::native::topk_softmax(routed_scores, routed_ids, token_expert, logits, true);
      if (fuse_shared) {
        const hipError_t status =
            InvokeQwenMoeAppendSharedRoute(routed_scores.data_ptr<float>(), routed_ids.data_ptr<int32_t>(),
                                           scores.data_ptr<float>(), ids.data_ptr<int32_t>(), tokens, 8, 256, stream);
        TORCH_CHECK(status == hipSuccess, "Qwen W8A8 shared route append failed: ", hipGetErrorString(status));
      }
    }
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_sort, "W8A8.MoE.Sort", rank);
      aiter::native::moe_sorting_fwd(ids, scores, sorted_ids, sorted_scores, experts, positions, valid, std::nullopt,
                                     experts_num, block, std::nullopt);
    }
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_quant1, "W8A8.MoE.Quant1", rank);
      STATUS_CHECK_RETURN(InvokeAiterPerTokenW8A8Quantize(hidden_states->GetPtr<void>(), xs.GetPtr<float>(),
                                                          xq.GetPtr<int8_t>(), tokens, 2048, stream, rank));
    }
    auto x = view(xq, at::kChar), xscale = view(xs, at::kFloat), first = view(first_t, at::kBFloat16);
    auto up = view(*w1, at::kChar), up_scale = view(*w1->weight_scales, at::kFloat);
    std::string error;
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_stage1, "W8A8.MoE.Stage1", rank);
      if (!InvokeAiterAsmQwenW8A8Stage(first, x, up, xscale, up_scale, sorted_ids, scores, experts, valid, 0, rank,
                                       moe_config.stage1_solution, moe_config.block_size, experts_num, topk, stream,
                                       &error))
        return Status(RetCode::RET_INFER_FAILED, error);
    }
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_act_quant, "W8A8.MoE.ActivationQuant", rank);
      InvokeRowBasedGatedActivation<SiluActivation, hip_bfloat16>(first_t.GetPtr<void>(), static_cast<int>(routed),
                                                                  static_cast<int>(intermediate * 2),
                                                                  activation_t.GetPtr<void>(), stream);
      STATUS_CHECK_RETURN(InvokeAiterPerTokenW8A8Quantize(activation_t.GetPtr<void>(), as.GetPtr<float>(),
                                                          aq.GetPtr<int8_t>(), routed, intermediate, stream, rank));
    }
    auto a = view(aq, at::kChar), ascale = view(as, at::kFloat), second = view(second_t, at::kBFloat16);
    auto down = view(*w2, at::kChar), down_scale = view(*w2->weight_scales, at::kFloat);
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_stage2, "W8A8.MoE.Stage2", rank);
      if (!InvokeAiterAsmQwenW8A8Stage(second, a, down, ascale, down_scale, sorted_ids, scores, experts, valid, 1, rank,
                                       moe_config.stage2_solution, moe_config.block_size, experts_num, topk, stream,
                                       &error))
        return Status(RetCode::RET_INFER_FAILED, error);
    }
    output->shape = {tokens, 2048};
    auto out = View(*output, at::kBFloat16, rank);
    {
      PROFILE_EVENT_SCOPE(w8a8_moe_sum, "W8A8.MoE.Sum", rank);
      if (fuse_shared) {
        const hipError_t status = InvokeQwenMoeFusedSharedReduceBf16(
            second.data_ptr(), shared_expert_gate->GetPtr<void>(), out.data_ptr(), tokens, 2048, 8, stream);
        TORCH_CHECK(status == hipSuccess, "Qwen W8A8 fused shared reduction failed: ", hipGetErrorString(status));
      } else {
        auto second_by_expert = second.view({static_cast<int64_t>(tokens), 8, 2048});
        moe_c_sum_moe_sum_opt_v2(second_by_expert, out, 1.0f);
      }
    }
    return Status();
  } catch (const std::exception& error) {
    return Status(RET_INFER_FAILED, error.what());
  }
}

}  // namespace

Status InvokeQwenW8A8Moe(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         Tensor* output, Tensor* workspace, int rank, hipStream_t stream) {
  return InvokeQwenW8A8MoeImpl(hidden_states, gating_output, nullptr, w1, w2, output, workspace, rank, stream);
}

Status InvokeQwenW8A8MoeFusedShared(const Tensor* hidden_states, const Tensor* gating_output,
                                    const Tensor* shared_expert_gate, const Tensor* w1, const Tensor* w2,
                                    Tensor* output, Tensor* workspace, int rank, hipStream_t stream) {
  return InvokeQwenW8A8MoeImpl(hidden_states, gating_output, shared_expert_gate, w1, w2, output, workspace, rank,
                               stream);
}

}  // namespace ksana_llm
