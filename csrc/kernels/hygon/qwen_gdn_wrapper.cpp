/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "kernels/hygon/qwen_gdn_wrapper.h"

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <causal_conv1d_cpp_api.h>
#include <fla_api.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "csrc/kernels/hygon/layernorm/layernorm.h"
#include "kernels/hygon/hygon_triton_wrapper.h"
#include "kernels/hygon/qwen_gdn_spec_conv.h"
#include "layers/gated_deltanet_layer.h"

namespace ksana_llm {
namespace {

constexpr char kQwenGdnDecodeJob[] = "qwen_gdn_decode";
constexpr char kQwenGdnDecodeSymbol[] = "qwen_gdn_decode_kernel";
constexpr char kQwenGdnDecodeArch[] = "gfx936";
constexpr char kQwenGdnPrefillJob[] = "qwen_gdn_prefill";
constexpr char kQwenGdnVerifyJob[] = "qwen_gdn_verify";
constexpr char kQwenGdnVerifySymbol[] = "qwen_gdn_verify_kernel";

struct QwenGdnPrefillKernels {
  std::shared_ptr<HygonTritonKernel> prepare;
  std::shared_ptr<HygonTritonKernel> cumsum;
  std::shared_ptr<HygonTritonKernel> kkt;
  std::shared_ptr<HygonTritonKernel> wu;
  std::shared_ptr<HygonTritonKernel> output;
};

struct QwenGdnDecodeSpec {
  int key_heads;
  int value_heads;
  int key_dim;
  int value_dim;
  const char* artifact_stem;
};

constexpr std::array<QwenGdnDecodeSpec, 2> kQwenGdnDecodeSpecs{{
    {8, 16, 128, 128, "qwen_gdn_decode_bf16_H_8_HV_16_K_128_V_128_BK_128_BV_32_SSM_FP32"},
    {16, 32, 128, 128, "qwen_gdn_decode_bf16_H_16_HV_32_K_128_V_128_BK_128_BV_32_SSM_FP32"},
}};

const QwenGdnDecodeSpec* FindQwenGdnDecodeSpec(int key_heads, int value_heads, int key_dim, int value_dim) {
  for (const auto& spec : kQwenGdnDecodeSpecs) {
    if (spec.key_heads == key_heads && spec.value_heads == value_heads && spec.key_dim == key_dim &&
        spec.value_dim == value_dim) {
      return &spec;
    }
  }
  return nullptr;
}

std::shared_ptr<HygonTritonKernel> GetQwenGdnDecodeKernel(int key_heads, int value_heads, int key_dim, int value_dim,
                                                          int rank, std::string* error) {
  const auto* spec = FindQwenGdnDecodeSpec(key_heads, value_heads, key_dim, value_dim);
  if (spec == nullptr) {
    if (error != nullptr) *error = "No matching Qwen GDN fused decode specialization";
    return nullptr;
  }
  std::shared_ptr<HygonTritonKernel> kernel;
  if (!HygonTritonWrapper::Instance().LoadKernel(kQwenGdnDecodeJob, spec->artifact_stem, kQwenGdnDecodeSymbol,
                                                 kQwenGdnDecodeArch, rank, &kernel, error)) {
    return nullptr;
  }
  return kernel;
}

std::shared_ptr<HygonTritonKernel> GetQwenGdnVerifyKernel(int key_heads, int value_heads, int key_dim, int value_dim,
                                                          int rank, std::string* error) {
  if (FindQwenGdnDecodeSpec(key_heads, value_heads, key_dim, value_dim) == nullptr) {
    if (error != nullptr) *error = "No matching Qwen GDN verify specialization";
    return nullptr;
  }
  const std::string stem = "qwen_gdn_verify_bf16_H_" + std::to_string(key_heads) + "_HV_" +
                           std::to_string(value_heads) + "_K_128_V_128_BK_128_BV_32_SSM_FP32";
  std::shared_ptr<HygonTritonKernel> kernel;
  if (!HygonTritonWrapper::Instance().LoadKernel(kQwenGdnVerifyJob, stem, kQwenGdnVerifySymbol, kQwenGdnDecodeArch,
                                                 rank, &kernel, error)) {
    return nullptr;
  }
  return kernel;
}

bool GetQwenGdnPrefillKernels(int key_heads, int value_heads, int key_dim, int value_dim, int rank,
                              QwenGdnPrefillKernels* kernels, std::string* error) {
  if (kernels == nullptr) {
    if (error != nullptr) *error = "Qwen GDN prefill kernel output is null";
    return false;
  }
  if (FindQwenGdnDecodeSpec(key_heads, value_heads, key_dim, value_dim) == nullptr) {
    if (error != nullptr) *error = "No matching Qwen GDN fused prefill specialization";
    return false;
  }
  const std::string suffix =
      "_bf16_H_" + std::to_string(key_heads) + "_HV_" + std::to_string(value_heads) + "_K_128_V_128_BT_64";
  struct KernelEntry {
    const char* operation;
    const char* symbol;
    std::shared_ptr<HygonTritonKernel>* destination;
  };
  const std::array<KernelEntry, 5> entries{{
      {"prepare", "qwen_gdn_prefill_prepare_kernel", &kernels->prepare},
      {"cumsum", "qwen_gdn_prefill_cumsum_kernel", &kernels->cumsum},
      {"kkt", "qwen_gdn_prefill_kkt_kernel", &kernels->kkt},
      {"wu", "qwen_gdn_prefill_wu_kernel", &kernels->wu},
      {"output", "qwen_gdn_prefill_output_kernel", &kernels->output},
  }};
  for (const auto& entry : entries) {
    const std::string stem = "qwen_gdn_prefill_" + std::string(entry.operation) + suffix;
    if (!HygonTritonWrapper::Instance().LoadKernel(kQwenGdnPrefillJob, stem, entry.symbol, kQwenGdnDecodeArch, rank,
                                                   entry.destination, error)) {
      return false;
    }
  }
  return true;
}

bool RunQwenGdnDecodeKernel(const at::Tensor& convolved, const at::Tensor& ba, const Tensor& a_log_tensor,
                            const Tensor& dt_bias_tensor, Tensor& output_tensor, void* recurrent_state_ptr,
                            int recurrent_slot_stride, const at::Tensor& state_indices, int tokens, int key_heads,
                            int value_heads, int key_dim, int value_dim, int rank, hipStream_t stream,
                            std::string* error, const QwenGdnSpecDecodeParams* spec_decode = nullptr) {
  auto kernel = spec_decode != nullptr
                    ? GetQwenGdnVerifyKernel(key_heads, value_heads, key_dim, value_dim, rank, error)
                    : GetQwenGdnDecodeKernel(key_heads, value_heads, key_dim, value_dim, rank, error);
  if (kernel == nullptr) return false;

  const int key_size = key_heads * key_dim;
  const int value_size = value_heads * value_dim;
  const int conv_dim = 2 * key_size + value_size;
  auto* convolved_base = static_cast<char*>(convolved.data_ptr());
  auto* ba_base = static_cast<char*>(ba.data_ptr());
  constexpr int kBf16Bytes = 2;
  // Verify receives contiguous Q/K/V and B/A planes written by speculative Conv.
  // Ordinary decode retains its packed token rows.
  const int64_t plane_tokens = spec_decode != nullptr ? tokens : 1;
  void* a_log = a_log_tensor.GetPtr<void>();
  void* a = ba_base + plane_tokens * value_heads * kBf16Bytes;
  void* dt_bias = dt_bias_tensor.GetPtr<void>();
  float softplus_beta = 1.0f;
  float softplus_threshold = 20.0f;
  void* q = convolved_base;
  void* k = convolved_base + plane_tokens * key_size * kBf16Bytes;
  void* v = convolved_base + plane_tokens * 2 * key_size * kBf16Bytes;
  void* b = ba_base;
  void* output = output_tensor.GetPtr<void>();
  void* state = recurrent_state_ptr;
  void* indices = state_indices.data_ptr();
  float scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
  int stride_q = conv_dim;
  int stride_k = conv_dim;
  int stride_v = conv_dim;
  int stride_b = 2 * value_heads;
  int state_slot_stride = recurrent_slot_stride;
  hipDeviceptr_t scratch_zero = 0;
  if (spec_decode != nullptr) {
    if ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v) |
         reinterpret_cast<uintptr_t>(output) | reinterpret_cast<uintptr_t>(state)) %
                16 !=
            0 ||
        conv_dim % 16 != 0 || state_slot_stride % 16 != 0) {
      if (error != nullptr) *error = "Qwen GDN verify requires 16-byte aligned vectors and 16-element row strides";
      return false;
    }
    indices = spec_decode->rec_state_indices->GetPtr<void>();
    void* accepted = spec_decode->num_accepted->GetPtr<void>();
    void* query_offsets = spec_decode->query_start->GetPtr<void>();
    int index_stride = spec_decode->state_versions;
    int64_t request_count = spec_decode->request_count;
    int64_t token_count = tokens;
    void* verify_args[] = {&a_log,
                           &a,
                           &b,
                           &dt_bias,
                           &softplus_beta,
                           &softplus_threshold,
                           &q,
                           &k,
                           &v,
                           &output,
                           &state,
                           &state,
                           &query_offsets,
                           &indices,
                           &accepted,
                           &scale,
                           &request_count,
                           &token_count,
                           &state_slot_stride,
                           &state_slot_stride,
                           &index_stride,
                           &scratch_zero,
                           &scratch_zero};
    return HygonTritonWrapper::Instance().LaunchKernel(
        kernel, /*grid_x=*/1, /*grid_y=*/4, static_cast<unsigned int>(spec_decode->request_count * value_heads), stream,
        verify_args, error);
  }
  void* args[] = {&a_log,
                  &a,
                  &dt_bias,
                  &softplus_beta,
                  &softplus_threshold,
                  &q,
                  &k,
                  &v,
                  &b,
                  &output,
                  &state,
                  &indices,
                  &scale,
                  &stride_q,
                  &stride_k,
                  &stride_v,
                  &stride_b,
                  &state_slot_stride,
                  &scratch_zero,
                  &scratch_zero};
  return HygonTritonWrapper::Instance().LaunchKernel(kernel, /*grid_x=*/1, /*grid_y=*/4,
                                                     /*grid_z=*/static_cast<unsigned int>(tokens * value_heads), stream,
                                                     args, error);
}

at::Tensor Wrap(void* p, at::IntArrayRef sizes, at::IntArrayRef strides, at::ScalarType dtype, int rank) {
  return torch::from_blob(p, sizes, strides, at::TensorOptions().dtype(dtype).device(torch::kCUDA, rank));
}

at::Tensor Wrap(const void* p, at::IntArrayRef sizes, at::ScalarType dtype, int rank) {
  return torch::from_blob(const_cast<void*>(p), sizes, at::TensorOptions().dtype(dtype).device(torch::kCUDA, rank));
}

at::Tensor RunFusedAiterChunkPrefill(const at::Tensor& convolved, const at::Tensor& ba, const Tensor& a_log_tensor,
                                     const Tensor& dt_bias_tensor, at::Tensor& recurrent_state,
                                     const at::Tensor& state_indices, const at::Tensor& cu_seqlens,
                                     const at::Tensor& chunk_indices, const at::Tensor& chunk_offsets, int key_heads,
                                     int value_heads, int key_dim, int value_dim, int rank, hipStream_t stream) {
  constexpr int64_t kChunkSize = 64;
  constexpr int64_t kValueBlock = 64;
  const int64_t tokens = convolved.size(0);
  const int64_t chunks = chunk_indices.size(0);
  const int64_t sequences = state_indices.numel();
  if (key_dim != 128 || value_dim != 128 || chunks <= 0) {
    throw std::runtime_error("Invalid Qwen GDN fused prefill geometry or empty chunk list");
  }

  QwenGdnPrefillKernels kernels;
  std::string load_error;
  if (!GetQwenGdnPrefillKernels(key_heads, value_heads, key_dim, value_dim, rank, &kernels, &load_error)) {
    throw std::runtime_error("Failed to obtain preloaded Qwen GDN prefill kernels: " + load_error);
  }

  const auto bf16_options = convolved.options().dtype(at::kBFloat16);
  const auto fp32_options = convolved.options().dtype(at::kFloat);
  at::Tensor q = at::empty({tokens, value_heads, key_dim}, bf16_options);
  at::Tensor k = at::empty_like(q);
  at::Tensor v = at::empty({tokens, value_heads, value_dim}, bf16_options);
  at::Tensor gate = at::empty({tokens, value_heads}, fp32_options);
  at::Tensor beta = at::empty_like(gate);
  at::Tensor gate_cumsum = at::empty_like(gate);
  at::Tensor inverse = at::empty({tokens, value_heads, kChunkSize}, bf16_options);
  at::Tensor w = at::empty_like(q);
  at::Tensor u = at::empty_like(v);

  hipDeviceptr_t scratch_zero = 0;
  void* x_ptr = convolved.data_ptr();
  void* ba_ptr = ba.data_ptr();
  void* a_log_ptr = a_log_tensor.GetPtr<void>();
  void* dt_bias_ptr = dt_bias_tensor.GetPtr<void>();
  void* q_ptr = q.data_ptr();
  void* k_ptr = k.data_ptr();
  void* v_ptr = v.data_ptr();
  void* gate_ptr = gate.data_ptr();
  void* beta_ptr = beta.data_ptr();
  void* prepare_args[] = {&x_ptr, &ba_ptr,   &a_log_ptr, &dt_bias_ptr,  &q_ptr,       &k_ptr,
                          &v_ptr, &gate_ptr, &beta_ptr,  &scratch_zero, &scratch_zero};
  std::string launch_error;
  if (!HygonTritonWrapper::Instance().LaunchKernel(kernels.prepare, static_cast<unsigned int>(tokens),
                                                   static_cast<unsigned int>(value_heads), 1, stream, prepare_args,
                                                   &launch_error)) {
    throw std::runtime_error("Qwen GDN prefill prepare launch failed: " + launch_error);
  }

  void* gate_cumsum_ptr = gate_cumsum.data_ptr();
  void* cu_ptr = cu_seqlens.data_ptr();
  void* chunk_indices_ptr = chunk_indices.data_ptr();
  int token_count = static_cast<int>(tokens);
  void* cumsum_args[] = {&gate_ptr,    &gate_cumsum_ptr, &cu_ptr,      &chunk_indices_ptr,
                         &token_count, &scratch_zero,    &scratch_zero};
  if (!HygonTritonWrapper::Instance().LaunchKernel(kernels.cumsum, static_cast<unsigned int>(chunks),
                                                   static_cast<unsigned int>(value_heads), 1, stream, cumsum_args,
                                                   &launch_error)) {
    throw std::runtime_error("Qwen GDN prefill cumsum launch failed: " + launch_error);
  }

  void* inverse_ptr = inverse.data_ptr();
  void* kkt_args[] = {&k_ptr,       &gate_cumsum_ptr, &beta_ptr,    &inverse_ptr, &cu_ptr, &chunk_indices_ptr,
                      &token_count, &scratch_zero,    &scratch_zero};
  if (!HygonTritonWrapper::Instance().LaunchKernel(kernels.kkt, static_cast<unsigned int>(chunks),
                                                   static_cast<unsigned int>(value_heads), 1, stream, kkt_args,
                                                   &launch_error)) {
    throw std::runtime_error("Qwen GDN prefill KKT launch failed: " + launch_error);
  }

  void* w_ptr = w.data_ptr();
  void* u_ptr = u.data_ptr();
  void* wu_args[] = {&k_ptr, &v_ptr,  &beta_ptr,          &inverse_ptr, &gate_cumsum_ptr, &w_ptr,
                     &u_ptr, &cu_ptr, &chunk_indices_ptr, &token_count, &scratch_zero,    &scratch_zero};
  if (!HygonTritonWrapper::Instance().LaunchKernel(kernels.wu, static_cast<unsigned int>(chunks),
                                                   static_cast<unsigned int>(value_heads), 1, stream, wu_args,
                                                   &launch_error)) {
    throw std::runtime_error("Qwen GDN prefill W/U launch failed: " + launch_error);
  }

  // The native state propagation kernel currently requires compact request
  // slots. Ksana's persistent pool includes a per-layer slot stride, so only
  // active states are gathered and scattered around this single kernel.
  at::Tensor pool_indices = state_indices.to(at::kLong);
  at::Tensor compact_state = recurrent_state.index_select(0, pool_indices).contiguous();
  at::Tensor compact_indices = at::arange(sequences, state_indices.options().dtype(at::kInt));
  // Keep the SGLang varlen convention: tensors retain a singleton batch
  // dimension while cu_seqlens describes the N packed sequences. Passing a
  // rank-3 packed tensor makes AITER set B=N and allocate [N, NT, H, V, K],
  // even though NT is already the global chunk count.
  auto aiter_outputs = aiter::native::chunk_gated_delta_rule_fwd_sglang(
      k.unsqueeze(0), w.unsqueeze(0), u.unsqueeze(0), gate_cumsum.unsqueeze(0), std::nullopt, compact_state,
      compact_indices,
      /*output_final_state=*/true, kChunkSize, /*save_new_value=*/true, cu_seqlens, chunk_indices, chunk_offsets,
      /*use_exp2=*/false,
      /*transpose_state_layout=*/true);
  if (aiter_outputs.size() != 2) {
    throw std::runtime_error("AITER SGLang chunk GDN returned an unexpected output count");
  }
  const int64_t expected_state_elements = chunks * value_heads * value_dim * key_dim;
  const int64_t expected_value_elements = tokens * value_heads * value_dim;
  if (aiter_outputs[0].numel() != expected_state_elements || aiter_outputs[1].numel() != expected_value_elements) {
    throw std::runtime_error("AITER SGLang chunk GDN returned an unexpected packed output shape");
  }
  recurrent_state.index_copy_(0, pool_indices, compact_state);

  at::Tensor chunk_state = aiter_outputs[0].reshape({chunks, value_heads, value_dim, key_dim});
  at::Tensor corrected_value = aiter_outputs[1].squeeze(0);
  at::Tensor output = at::empty_like(v);
  void* state_ptr = chunk_state.data_ptr();
  void* corrected_value_ptr = corrected_value.data_ptr();
  void* output_ptr = output.data_ptr();
  float scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
  void* output_args[] = {&q_ptr,        &k_ptr,       &corrected_value_ptr, &state_ptr, &gate_cumsum_ptr,
                         &output_ptr,   &cu_ptr,      &chunk_indices_ptr,   &scale,     &token_count,
                         &scratch_zero, &scratch_zero};
  if (!HygonTritonWrapper::Instance().LaunchKernel(
          kernels.output, static_cast<unsigned int>((value_dim + kValueBlock - 1) / kValueBlock),
          static_cast<unsigned int>(chunks), static_cast<unsigned int>(value_heads), stream, output_args,
          &launch_error)) {
    throw std::runtime_error("Qwen GDN prefill output launch failed: " + launch_error);
  }
  // The gated RMSNorm kernel upcasts each BF16 value to FP32 while loading it.
  return output;
}

// AITER exposes BF16 chunk states, but prefix restoration requires the exact FP32 state.
// Finish each requested segment through the existing kernel and copy its persistent FP32 row.
at::Tensor RunPrefillWithSnapshots(const at::Tensor& convolved, const at::Tensor& ba, const Tensor& a_log,
                                   const Tensor& dt_bias, at::Tensor& recurrent_state, const at::Tensor& state_indices,
                                   const int32_t* cu_host, const GdnPrefillSnapshot* snapshots, size_t snapshot_count,
                                   int key_heads, int value_heads, int key_dim, int value_dim, int rank,
                                   hipStream_t stream) {
  at::Tensor output = at::empty({convolved.size(0), value_heads, value_dim}, convolved.options());
  const auto cpu_int = at::TensorOptions().dtype(at::kInt).device(at::kCPU);
  const auto cpu_long = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  size_t next_snapshot = 0;
  for (int64_t seq = 0; seq < state_indices.numel(); ++seq) {
    const int64_t start = cu_host[seq];
    const int64_t length = cu_host[seq + 1] - start;
    at::Tensor index = state_indices.narrow(0, seq, 1);
    auto run_segment = [&](int64_t offset, int64_t count) {
      const int64_t chunks = (count + 63) / 64;
      std::vector<int64_t> indices(static_cast<size_t>(chunks) * 2, 0);
      for (int64_t c = 0; c < chunks; ++c) indices[static_cast<size_t>(c) * 2 + 1] = c;
      std::vector<int64_t> offsets = {0, chunks};
      at::Tensor cu = at::tensor({0, static_cast<int32_t>(count)}, cpu_int).to(convolved.device());
      at::Tensor chunk_indices = torch::from_blob(indices.data(), {chunks, 2}, cpu_long).to(convolved.device());
      at::Tensor chunk_offsets = torch::from_blob(offsets.data(), {2}, cpu_long).to(convolved.device());
      at::Tensor segment =
          RunFusedAiterChunkPrefill(convolved.narrow(0, start + offset, count), ba.narrow(0, start + offset, count),
                                    a_log, dt_bias, recurrent_state, index, cu, chunk_indices, chunk_offsets, key_heads,
                                    value_heads, key_dim, value_dim, rank, stream);
      output.narrow(0, start + offset, count).copy_(segment);
    };
    int64_t offset = 0;
    while (next_snapshot < snapshot_count && snapshots[next_snapshot].sequence_index == seq) {
      const auto& task = snapshots[next_snapshot++];
      run_segment(offset, task.token_count - offset);
      Wrap(task.recurrent_state, {value_heads, value_dim, key_dim}, at::kFloat, rank)
          .copy_(recurrent_state.index_select(0, index.to(at::kLong)).squeeze(0));
      offset = task.token_count;
    }
    if (offset < length) run_segment(offset, length - offset);
  }
  return output;
}

}  // namespace

bool PrepareQwenGdnDecodeBf16(int key_heads, int value_heads, int key_dim, int value_dim, int rank,
                              std::string* error) {
  return GetQwenGdnDecodeKernel(key_heads, value_heads, key_dim, value_dim, rank, error) != nullptr &&
         GetQwenGdnVerifyKernel(key_heads, value_heads, key_dim, value_dim, rank, error) != nullptr;
}

bool PrepareQwenGdnPrefillBf16(int key_heads, int value_heads, int key_dim, int value_dim, int rank,
                               std::string* error) {
  QwenGdnPrefillKernels kernels;
  return GetQwenGdnPrefillKernels(key_heads, value_heads, key_dim, value_dim, rank, &kernels, error);
}

bool InvokeQwenGdnBf16(const Tensor& qkvz_tensor, const Tensor& ba_tensor, const Tensor& conv_weight_tensor,
                       const Tensor& a_log_tensor, const Tensor& dt_bias_tensor, const Tensor& norm_weight_tensor,
                       Tensor& output_tensor, void* conv_state_ptr, void* recurrent_state_ptr, int num_state_slots,
                       int conv_slot_stride, int conv_state_width, int recurrent_slot_stride,
                       const Tensor& state_indices_tensor, const Tensor* cu_seqlens_tensor,
                       const Tensor* chunk_indices_tensor, const Tensor* chunk_offsets_tensor,
                       const Tensor* has_initial_state_tensor, int max_seqlen, int key_heads, int value_heads,
                       int key_dim, int value_dim, int conv_width, float norm_eps, int rank, hipStream_t stream,
                       std::string* error, const QwenGdnSpecDecodeParams* spec_decode,
                       const GdnPrefillSnapshot* snapshots, size_t snapshot_count, const int32_t* cu_seqlens_host) {
  try {
    const int64_t tokens = static_cast<int64_t>(qkvz_tensor.shape[0]);
    const int64_t key_size = static_cast<int64_t>(key_heads) * key_dim;
    const int64_t value_size = static_cast<int64_t>(value_heads) * value_dim;
    const int64_t conv_dim = 2 * key_size + value_size;
    if (tokens == 0) return true;
    if (qkvz_tensor.dtype != TYPE_BF16 || ba_tensor.dtype != TYPE_BF16 || output_tensor.dtype != TYPE_BF16 ||
        conv_weight_tensor.dtype != TYPE_BF16 || norm_weight_tensor.dtype != TYPE_BF16 ||
        a_log_tensor.dtype != TYPE_FP32 || dt_bias_tensor.dtype != TYPE_FP32 || conv_state_ptr == nullptr ||
        recurrent_state_ptr == nullptr) {
      if (error) *error = "Qwen GDN requires BF16 activations/weights, FP32 A_log/dt_bias and valid persistent state";
      return false;
    }
    if (cu_seqlens_tensor != nullptr &&
        (chunk_indices_tensor == nullptr || chunk_offsets_tensor == nullptr ||
         chunk_indices_tensor->dtype != TYPE_INT64 || chunk_offsets_tensor->dtype != TYPE_INT64)) {
      if (error) *error = "Qwen GDN prefill requires precomputed int64 AITER chunk metadata";
      return false;
    }

    auto torch_stream = c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(rank));
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const at::NoGradGuard no_grad;

    at::Tensor qkvz = Wrap(qkvz_tensor.GetPtr<void>(), {tokens, 2 * key_size + 2 * value_size}, at::kBFloat16, rank);
    at::Tensor ba = Wrap(ba_tensor.GetPtr<void>(), {tokens, 2 * value_heads}, at::kBFloat16, rank);
    at::Tensor weight = Wrap(conv_weight_tensor.GetPtr<void>(), {conv_dim, conv_width}, at::kBFloat16, rank);
    at::Tensor state_indices = Wrap(state_indices_tensor.GetPtr<void>(),
                                    {static_cast<int64_t>(state_indices_tensor.GetElementNumber())}, at::kInt, rank);
    // The persistent pool may reserve extra MTP history. Causal convolution consumes
    // only the width-1 history window while retaining the physical pool stride.
    if (conv_state_width < conv_width - 1) {
      throw std::runtime_error("Qwen GDN convolution state is smaller than its history window");
    }
    at::Tensor conv_state = Wrap(conv_state_ptr, {num_state_slots, conv_dim, conv_width - 1},
                                 {conv_slot_stride, conv_state_width, 1}, at::kBFloat16, rank);
    at::Tensor recurrent_state = Wrap(recurrent_state_ptr, {num_state_slots, value_heads, value_dim, key_dim},
                                      {recurrent_slot_stride, value_dim * key_dim, key_dim, 1}, at::kFloat, rank);

    at::Tensor mixed = qkvz.narrow(1, 0, conv_dim);
    if (snapshot_count > 0) {
      if (snapshots == nullptr || cu_seqlens_host == nullptr || cu_seqlens_tensor == nullptr ||
          spec_decode != nullptr) {
        throw std::runtime_error("GDN intermediate snapshots require host prefill metadata");
      }
      int32_t previous_seq = -1;
      int32_t previous_offset = 0;
      for (size_t i = 0; i < snapshot_count; ++i) {
        const auto& task = snapshots[i];
        if (task.sequence_index < 0 || task.sequence_index >= state_indices.numel() ||
            task.sequence_index < previous_seq || task.token_count <= 0 || task.token_count % 64 != 0 ||
            task.conv_state_width < conv_width - 1 || task.conv_state == nullptr || task.recurrent_state == nullptr) {
          throw std::runtime_error("Invalid GDN intermediate snapshot descriptor");
        }
        const int32_t start = cu_seqlens_host[task.sequence_index];
        const int32_t length = cu_seqlens_host[task.sequence_index + 1] - start;
        if (task.token_count >= length ||
            (task.sequence_index == previous_seq && task.token_count <= previous_offset)) {
          throw std::runtime_error("GDN snapshot boundaries must be ordered and inside their prefill sequence");
        }
        // All requested boundaries follow a block-aligned prefix, so the convolution history
        // is entirely inside this forward's raw packed projection (before causal-conv updates it).
        Wrap(task.conv_state, {conv_dim, conv_width - 1}, {task.conv_state_width, 1}, at::kBFloat16, rank)
            .copy_(mixed.narrow(0, static_cast<int64_t>(start) + task.token_count - (conv_width - 1), conv_width - 1)
                       .transpose(0, 1));
        previous_seq = task.sequence_index;
        previous_offset = task.token_count;
      }
    }
    const bool target_decode_geometry =
        cu_seqlens_tensor == nullptr && FindQwenGdnDecodeSpec(key_heads, value_heads, key_dim, value_dim) != nullptr;
    // Compact native-conv history beyond 32-bit offsets; keep recurrent slots unchanged.
    const int64_t last_conv_element = static_cast<int64_t>(num_state_slots - 1) * conv_slot_stride +
                                      (conv_dim - 1) * conv_state_width + conv_width - 2;
    const bool compact_conv = spec_decode == nullptr && last_conv_element > std::numeric_limits<uint32_t>::max();
    at::Tensor conv_pool;
    at::Tensor conv_pool_indices;
    at::Tensor conv_indices = state_indices;
    if (compact_conv) {
      conv_pool = conv_state;
      conv_pool_indices = state_indices.to(at::kLong);
      conv_state = conv_pool.index_select(0, conv_pool_indices);
      conv_indices = at::arange(state_indices.numel(), state_indices.options());
    }
    at::Tensor convolved;
    c10::optional<at::Tensor> no_bias;
    if (spec_decode != nullptr) {
      if (cu_seqlens_tensor != nullptr || spec_decode->request_count <= 0 || spec_decode->state_versions <= 1 ||
          spec_decode->num_accepted == nullptr || spec_decode->rec_state_indices == nullptr ||
          spec_decode->query_start == nullptr) {
        throw std::runtime_error("Qwen GDN speculative decode metadata is incomplete");
      }
      void* gate_output = nullptr;
      const void* packed_ba = ba.data_ptr();
      if (target_decode_geometry) {
        // One allocation holds Q/K/V/B/A planes, with no repack kernel.
        at::Tensor workspace = at::empty({tokens * (conv_dim + 2 * value_heads)}, mixed.options());
        convolved = workspace.narrow(0, 0, tokens * conv_dim);
        ba = workspace.narrow(0, tokens * conv_dim, tokens * 2 * value_heads);
        gate_output = ba.data_ptr();
      } else {
        convolved = at::empty({tokens, conv_dim}, mixed.options());
      }
      const hipError_t launch_status = InvokeQwenGdnSpecConv(
          mixed.data_ptr(), weight.data_ptr(), conv_state_ptr, state_indices.data_ptr<int32_t>(),
          spec_decode->num_accepted->GetPtr<int32_t>(), spec_decode->query_start->GetPtr<int32_t>(),
          convolved.data_ptr(), spec_decode->request_count, static_cast<int>(tokens), static_cast<int>(conv_dim),
          static_cast<int>(qkvz.size(1)), conv_width, conv_state_width, conv_slot_stride, stream,
          static_cast<int>(key_size), value_heads, packed_ba, gate_output);
      if (launch_status != hipSuccess) {
        throw std::runtime_error(std::string("Qwen GDN speculative convolution failed: ") +
                                 hipGetErrorString(launch_status));
      }
    } else if (cu_seqlens_tensor != nullptr) {
      // The HCU kernel maps adjacent threads to adjacent channels. Keep the
      // physical [tokens, channels] layout so those loads are coalesced; the
      // [channels, tokens] tensor passed to causal-conv is only a strided view.
      at::Tensor x = mixed.transpose(0, 1);
      at::Tensor cu = Wrap(cu_seqlens_tensor->GetPtr<void>(),
                           {static_cast<int64_t>(cu_seqlens_tensor->GetElementNumber())}, at::kInt, rank);
      c10::optional<at::Tensor> cache_indices = conv_indices;
      c10::optional<at::Tensor> has_initial;
      if (has_initial_state_tensor != nullptr) {
        has_initial = Wrap(has_initial_state_tensor->GetPtr<void>(),
                           {static_cast<int64_t>(has_initial_state_tensor->GetElementNumber())}, at::kBool, rank);
      }
      // mixed is a narrow view of QKVZ and has gaps between token rows.
      // Allocate the output explicitly instead of relying on empty_like(x)
      // to choose a channel-last stride for this non-dense input view.
      at::Tensor y_storage = at::empty({tokens, conv_dim}, mixed.options());
      at::Tensor y = y_storage.transpose(0, 1);
      causal_conv1d_fwd_hcu(x, weight, no_bias, conv_state, y, cu, cache_indices, has_initial, max_seqlen,
                            std::string("silu"), -1);
      convolved = y_storage;
    } else {
      // The extended C++ update ABI keeps an explicit sequence dimension,
      // even for the one-token decode path: [batch, dim, 1].
      at::Tensor x = mixed.unsqueeze(-1).contiguous();
      at::Tensor y = at::empty_like(x);
      causal_conv1d_update(x, conv_state, weight, no_bias, y, true, c10::nullopt, conv_indices);
      convolved = y.squeeze(-1);
    }
    if (compact_conv) conv_pool.index_copy_(0, conv_pool_indices, conv_state);

    if (value_heads % key_heads != 0) {
      throw std::runtime_error("Qwen GDN value heads must be a multiple of key heads");
    }
    at::Tensor core;
    if (spec_decode != nullptr && target_decode_geometry) {
      if (!RunQwenGdnDecodeKernel(convolved, ba, a_log_tensor, dt_bias_tensor, output_tensor, recurrent_state_ptr,
                                  recurrent_slot_stride, state_indices, static_cast<int>(tokens), key_heads,
                                  value_heads, key_dim, value_dim, rank, stream, error, spec_decode)) {
        return false;
      }
      core = Wrap(output_tensor.GetPtr<void>(), {tokens, value_heads, value_dim}, at::kBFloat16, rank);
    } else if (target_decode_geometry) {
      if (state_indices.numel() != tokens) {
        throw std::runtime_error("Qwen GDN decode state index count does not match batch size");
      }
      if (!RunQwenGdnDecodeKernel(convolved, ba, a_log_tensor, dt_bias_tensor, output_tensor, recurrent_state_ptr,
                                  recurrent_slot_stride, state_indices, static_cast<int>(tokens), key_heads,
                                  value_heads, key_dim, value_dim, rank, stream, error)) {
        return false;
      }
      // Gated RMSNorm upcasts the BF16 output to FP32 during its fused load.
      core = Wrap(output_tensor.GetPtr<void>(), {tokens, value_heads, value_dim}, at::kBFloat16, rank);
    } else if (cu_seqlens_tensor != nullptr) {
      at::Tensor cu_device = Wrap(cu_seqlens_tensor->GetPtr<void>(),
                                  {static_cast<int64_t>(cu_seqlens_tensor->GetElementNumber())}, at::kInt, rank);
      at::Tensor chunk_indices = Wrap(chunk_indices_tensor->GetPtr<void>(),
                                      {static_cast<int64_t>(chunk_indices_tensor->shape[0]), 2}, at::kLong, rank);
      at::Tensor chunk_offsets =
          Wrap(chunk_offsets_tensor->GetPtr<void>(), {static_cast<int64_t>(chunk_offsets_tensor->GetElementNumber())},
               at::kLong, rank);
      if (snapshot_count > 0) {
        core = RunPrefillWithSnapshots(convolved, ba, a_log_tensor, dt_bias_tensor, recurrent_state, state_indices,
                                       cu_seqlens_host, snapshots, snapshot_count, key_heads, value_heads, key_dim,
                                       value_dim, rank, stream);
      } else {
        core = RunFusedAiterChunkPrefill(convolved, ba, a_log_tensor, dt_bias_tensor, recurrent_state, state_indices,
                                         cu_device, chunk_indices, chunk_offsets, key_heads, value_heads, key_dim,
                                         value_dim, rank, stream);
      }
    } else {
      throw std::runtime_error("Qwen GDN requires an available Triton AOT specialization");
    }
    if (core.scalar_type() == at::kBFloat16 && core.is_contiguous() && value_dim == 128 &&
        tokens <= std::numeric_limits<int32_t>::max() && qkvz.size(1) <= std::numeric_limits<int32_t>::max()) {
      // z is a strided slice of packed QKVZ. Read it directly in the kernel,
      // avoiding a materialized reshape and all intermediate FP32 tensors.
      const auto* z_ptr = reinterpret_cast<const hip_bfloat16*>(qkvz.data_ptr()) + conv_dim;
      llm_kernels::hygon::InvokeQwenGdnGatedRMSNormBf16(
          reinterpret_cast<hip_bfloat16*>(output_tensor.GetPtr<void>()),
          reinterpret_cast<const hip_bfloat16*>(core.data_ptr()), z_ptr,
          reinterpret_cast<const hip_bfloat16*>(norm_weight_tensor.GetPtr<void>()), norm_eps,
          static_cast<int32_t>(tokens), value_heads, static_cast<int32_t>(qkvz.size(1)), stream);
      const hipError_t launch_status = hipGetLastError();
      if (launch_status != hipSuccess) {
        throw std::runtime_error(std::string("Qwen GDN gated RMSNorm launch failed: ") +
                                 hipGetErrorString(launch_status));
      }
    } else {
      throw std::runtime_error("Unsupported Qwen GDN gated RMSNorm shape");
    }
    output_tensor.shape = {static_cast<size_t>(tokens), static_cast<size_t>(value_size)};
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace ksana_llm
