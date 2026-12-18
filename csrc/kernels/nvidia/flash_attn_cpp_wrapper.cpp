/* Copyright 2026 Tencent Inc.  All rights reserved.
   modify from https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp

==============================================================================*/
#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "configure/environment.h"
#include "device/device_types.h"
#include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#include "utils/attention_backend/flash_attention_backend.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
namespace ksana_llm {

namespace py = pybind11;

// Narrow GetAttnBackendConfig() (not a full RuntimeConfig copy). Not cached: tests rewrite it
// in-process via SetAttnBackendConfig().
static AttnBackendConfig GetAttnBackendConfig() {
  AttnBackendConfig attn_backend_config;
  auto env = Singleton<Environment>::GetInstance();
  if (env) {
    env->GetAttnBackendConfig(attn_backend_config);
  }
  return attn_backend_config;
}

static AttnBackendConfig::FlashAttnImplChoice GetFlashAttnImplChoice() {
  return GetAttnBackendConfig().flash_attn_impl_choice;
}

// Availability helpers
static bool HasFA3() { return ksana_llm::FlashAttentionBackend::mha_fwd_fa3_ != nullptr; }

// True iff FA3 will actually run. Callers skip ReverseCacheCopy / apply FA3 Q-quant on this.
// HasFA3() already implies Hopper: the FA3 library is only enumerated on IsFa3ArchSupported().
bool IsUsingFA3() {
  if (!HasFA3()) {
    return false;
  }
  const auto config = GetAttnBackendConfig();
  if (config.flash_attn_impl_choice == AttnBackendConfig::FlashAttnImplChoice::FA3) {
    return true;
  }
  // Under AUTO, hpc-ops attention wins when the model fits it, and FA3 is then not what runs.
  return config.flash_attn_impl_choice == AttnBackendConfig::FlashAttnImplChoice::AUTO && !config.use_hpc_attention;
}

// Public function to check if hpc-ops attention is selected. Reads the RESOLVED flag, not the raw
// choice, so both an explicit `flash_attn_impl: hpc` and `auto` (resolved to hpc for a model inside
// the envelope — see ResolveUseHpcAttention) return true.
bool IsUsingHpcAttention() { return GetAttnBackendConfig().use_hpc_attention; }

static bool HasVllmV26() {
  return ksana_llm::FlashAttentionBackend::mha_varlen_fwd_vllm_flash_attn_v26_ != nullptr &&
         ksana_llm::FlashAttentionBackend::mha_fwd_kvcache_vllm_flash_attn_v26_ != nullptr;
}
static bool HasFA2V26() {
  return ksana_llm::FlashAttentionBackend::mha_varlen_fwd_flash_attn_v26_ != nullptr &&
         ksana_llm::FlashAttentionBackend::mha_fwd_kvcache_flash_attn_v26_ != nullptr;
}
static bool HasFA2V25() {
  return ksana_llm::FlashAttentionBackend::mha_varlen_fwd_flash_attn_v25_ != nullptr &&
         ksana_llm::FlashAttentionBackend::mha_fwd_kvcache_flash_attn_v25_ != nullptr;
}

// MLA varlen is FA3 or FA4 (FA2/vLLM cannot). Reads the init-time ResolveFlashAttnImpl choice.
bool IsMlaAttentionAvailable() {
  return IsUsingFA3() || GetFlashAttnImplChoice() == AttnBackendConfig::FlashAttnImplChoice::FA4;
}

// One flash_attn_varlen_func call. `cu_q`/`cu_k` are int32 cumulative offsets from 0.
// FA4 allocates its own output; copy into `out` when it is defined.
static at::Tensor InvokeFa4VarlenOnce(const py::object &flash_attn_varlen_func, const MhaVarlenFwdParams &params,
                                      const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                      const at::Tensor &cu_q, const at::Tensor &cu_k, int max_seqlen_q,
                                      int max_seqlen_k, const at::Tensor &out) {
  auto window_size = py::make_tuple(params.window_size_left, params.window_size_right);
  py::object result = flash_attn_varlen_func(
      q, k, v, py::arg("cu_seqlens_q") = cu_q, py::arg("cu_seqlens_k") = cu_k, py::arg("max_seqlen_q") = max_seqlen_q,
      py::arg("max_seqlen_k") = max_seqlen_k, py::arg("softmax_scale") = params.softmax_scale,
      py::arg("causal") = params.is_causal, py::arg("window_size") = window_size,
      py::arg("softcap") = static_cast<double>(params.softcap));

  // FA4 returns either the output tensor or a (out, softmax_lse, ...) tuple.
  at::Tensor result_tensor =
      py::isinstance<py::tuple>(result) ? result.cast<py::tuple>()[0].cast<at::Tensor>() : result.cast<at::Tensor>();
  if (out.defined()) {
    out.copy_(result_tensor);
    return out;
  }
  return result_tensor;
}

// One call per sequence; see the dispatch site in CallFA4Varlen.
static at::Tensor CallFa4VarlenSplit(const py::object &flash_attn_varlen_func, const MhaVarlenFwdParams &params,
                                     const at::Tensor &q, const at::Tensor &k, const at::Tensor &v) {
  const at::Tensor &cu_q = params.seqlen_q;
  const at::Tensor &cu_k = params.seqlen_k;
  const int64_t batch = cu_q.numel() - 1;

  // Per-sequence bounds live on the host. Read q/k offsets independently: prefix-cache paths
  // can give them different values.
  at::Tensor cu_q_host = cu_q.to(torch::kCPU);
  at::Tensor cu_k_host = cu_k.data_ptr() == cu_q.data_ptr() ? cu_q_host : cu_k.to(torch::kCPU);
  const int32_t *q_offsets = cu_q_host.data_ptr<int32_t>();
  const int32_t *k_offsets = cu_k_host.data_ptr<int32_t>();

  std::vector<at::Tensor> outs;
  outs.reserve(batch);
  for (int64_t i = 0; i < batch; ++i) {
    const int32_t q_begin = q_offsets[i];
    const int32_t q_len = q_offsets[i + 1] - q_begin;
    const int32_t k_begin = k_offsets[i];
    const int32_t k_len = k_offsets[i + 1] - k_begin;
    if (q_len == 0) {
      // An empty sequence contributes no rows, so skipping it still yields total_q rows after cat.
      continue;
    }
    // Rebase the two-entry slice to start at 0 on the device, avoiding a H2D per sequence.
    at::Tensor sub_cu_q = (cu_q.narrow(0, i, 2) - cu_q.narrow(0, i, 1)).contiguous();
    at::Tensor sub_cu_k = (cu_k.narrow(0, i, 2) - cu_k.narrow(0, i, 1)).contiguous();
    at::Tensor sub_out =
        InvokeFa4VarlenOnce(flash_attn_varlen_func, params, q.narrow(0, q_begin, q_len), k.narrow(0, k_begin, k_len),
                            v.narrow(0, k_begin, k_len), sub_cu_q, sub_cu_k, q_len, k_len, /*out=*/at::Tensor());
    if (params.out.has_value()) {
      params.out.value().narrow(0, q_begin, q_len).copy_(sub_out);
    } else {
      outs.push_back(std::move(sub_out));
    }
  }
  if (params.out.has_value()) {
    return params.out.value();
  }
  // Empty batch (total_q == 0): throw rather than torch::cat on an empty list.
  if (outs.empty()) {
    KLLM_THROW("FA4 varlen call carries no query tokens (total_q == 0).");
  }
  return torch::cat(outs, 0);
}

static std::vector<at::Tensor> CallFA4Varlen(const MhaVarlenFwdParams &params) {
  // TODO(zezhao): replace with FlashInfer paged attention. FA4 varlen has no page_table
  // (flash_attn/cute/interface.py:1304); reject paged-KV rather than treat it as dense.
  // Same guard on InvokeMhaFwdKvcCache.
  if (params.block_table.has_value()) {
    KLLM_THROW(
        "FA4 on SM120 has no paged-KV support, so blocked multi-token KV forwarding cannot be "
        "served here. Set enable_blocked_multi_token_forwarding_kv=false; SM120 runs attention "
        "through the non-blocked varlen path instead.");
  }

  // FA4 is Python/JIT only, so it is reached by module attribute lookup. Availability was confirmed
  // at init (FlashAttentionBackend::ResolveFlashAttnImpl), hence no probe here; failures throw.
  py::gil_scoped_acquire gil;
  try {
    py::object flash_attn_varlen_func = py::module::import("flash_attn.cute.interface").attr("flash_attn_varlen_func");

    // q/k/v reach us as views into the fused qkv tensor, so their row stride is the full qkv width
    // (e.g. 5120 for 32+2*4 heads of 128) and k/v additionally start at a non-zero column offset.
    // FA4's own maybe_contiguous() only repacks a tensor whose *last* dimension is strided, so these
    // views would be handed to the kernel as-is. Pack them here to keep the layout FA4 is exercised
    // with upstream.
    at::Tensor q = params.q.contiguous();
    at::Tensor k = params.k.contiguous();
    at::Tensor v = params.v.contiguous();

    // cu_seqlens holds batch + 1 entries. One call per sequence: FA4's SM120 forward only supports
    // a single sequence per call, and a multi-sequence cu_seqlens faults inside the kernel.
    at::Tensor out;
    if (params.seqlen_q.numel() > 2) {
      out = CallFa4VarlenSplit(flash_attn_varlen_func, params, q, k, v);
    } else {
      const int max_seqlen_q = params.max_seqlen_q.has_value() ? static_cast<int>(params.max_seqlen_q.value()) : 0;
      const int max_seqlen_k = params.max_seqlen_k.has_value() ? static_cast<int>(params.max_seqlen_k.value()) : 0;
      out = InvokeFa4VarlenOnce(flash_attn_varlen_func, params, q, k, v, params.seqlen_q, params.seqlen_k, max_seqlen_q,
                                max_seqlen_k, params.out.has_value() ? params.out.value() : at::Tensor());
    }
    return {out, out, out, out};
  } catch (py::error_already_set &e) {
    KLLM_LOG_ERROR << "FA4 varlen call failed: " << e.what();
    throw;
  } catch (const std::exception &e) {
    // Failures raised on the C++ side of the call rather than by Python: the torch ops above
    // (`.copy_`, the narrows, the tensor casts) throw c10::Error, and a CUDA error latched by an
    // earlier async launch surfaces here as one. Log before rethrowing so the failing call and its
    // message are identifiable.
    KLLM_LOG_ERROR << "FA4 varlen call failed (C++ side): " << e.what();
    throw;
  }
}

static int GetCachedSm() {
  static int cached_sm = -1;
  if (cached_sm < 0) {
    cached_sm = FlashAttentionBackend{}.GetCudaComputeCapability();
  }
  return cached_sm;
}

// AUTO prefers FA3 on Hopper+RoPE. Paged KV stays on FA2/vLLM unless the caller opts in:
// page size, prefix cache, and FP8 descale are not validated for general blocked MHA.
static bool CanAutoSelectFA3(bool is_rope, bool need_blocked, bool allow_paged_fa3) {
  return GetCachedSm() >= 90 && is_rope && (!need_blocked || allow_paged_fa3);
}

// Call helpers (wrap type conversions and refs)
static std::vector<at::Tensor> CallFA3Varlen(const MhaVarlenFwdParams &params) {
  if (params.alibi_slopes.has_value()) {
    KLLM_THROW("Flash Attention 3 does not support alibi_slopes.");
  }
  // FA3 paged: page_table xor cu_seqlens_k. FA2/vLLM still consume the original cumulative tensor.
  c10::optional<at::Tensor> fa3_seqlen_k = params.seqlen_k;
  if (params.block_table.has_value()) {
    fa3_seqlen_k = c10::nullopt;
  }
  return mha_fwd_fa3(params.q, params.k, params.v, c10::nullopt, c10::nullopt, params.qv, params.out, params.seqlen_q,
                     fa3_seqlen_k, c10::nullopt, params.seqused_q, params.seqused_k, params.max_seqlen_q,
                     params.max_seqlen_k, params.block_table, c10::nullopt, params.leftpad_k, c10::nullopt,
                     c10::nullopt, c10::nullopt, params.q_descale, params.k_descale, params.v_descale,
                     std::optional<double>(params.softmax_scale), params.is_causal, params.window_size_left,
                     params.window_size_right, 0, static_cast<double>(params.softcap), false, c10::nullopt,
                     params.num_splits, params.pack_gqa, params.sm_margin);
}

static std::vector<at::Tensor> CallVllmV26Varlen(const MhaVarlenFwdParams &params) {
  auto max_seqlen_q_val = static_cast<int>(params.max_seqlen_q.value_or(0));
  auto max_seqlen_k_val = static_cast<int>(params.max_seqlen_k.value_or(0));
  return mha_varlen_fwd_vllm_flash_attn_v26(
      const_cast<at::Tensor &>(params.q), params.k, params.v, const_cast<c10::optional<at::Tensor> &>(params.out),
      params.seqlen_q, params.seqlen_k, const_cast<c10::optional<at::Tensor> &>(params.seqused_k),
      const_cast<c10::optional<at::Tensor> &>(params.block_table),
      const_cast<c10::optional<at::Tensor> &>(params.alibi_slopes), max_seqlen_q_val, max_seqlen_k_val,
      params.p_dropout, static_cast<float>(params.softmax_scale), params.zero_tensors, params.is_causal,
      params.window_size_left, params.window_size_right, params.softcap, params.return_softmax,
      const_cast<c10::optional<at::Generator> &>(params.gen));
}

static std::vector<at::Tensor> CallFA2V26Varlen(const MhaVarlenFwdParams &params) {
  auto max_seqlen_q_val = static_cast<int>(params.max_seqlen_q.value_or(0));
  auto max_seqlen_k_val = static_cast<int>(params.max_seqlen_k.value_or(0));
  auto &leftpad_k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.leftpad_k));
  return mha_varlen_fwd_flash_attn_v26(
      const_cast<at::Tensor &>(params.q), params.k, params.v, const_cast<c10::optional<at::Tensor> &>(params.out),
      params.seqlen_q, params.seqlen_k, const_cast<c10::optional<at::Tensor> &>(params.seqused_k), leftpad_k_ref,
      const_cast<c10::optional<at::Tensor> &>(params.block_table),
      const_cast<c10::optional<at::Tensor> &>(params.alibi_slopes), max_seqlen_q_val, max_seqlen_k_val,
      params.p_dropout, static_cast<float>(params.softmax_scale), params.zero_tensors, params.is_causal,
      params.window_size_left, params.window_size_right, params.softcap, params.return_softmax,
      const_cast<c10::optional<at::Generator> &>(params.gen));
}

static std::vector<at::Tensor> CallFA2V25Varlen(const MhaVarlenFwdParams &params) {
  auto max_seqlen_q_val = static_cast<int>(params.max_seqlen_q.value_or(0));
  auto max_seqlen_k_val = static_cast<int>(params.max_seqlen_k.value_or(0));
  return mha_varlen_fwd_flash_attn_v25(
      const_cast<at::Tensor &>(params.q), params.k, params.v, const_cast<c10::optional<at::Tensor> &>(params.out),
      params.seqlen_q, params.seqlen_k, const_cast<c10::optional<at::Tensor> &>(params.seqused_k),
      const_cast<c10::optional<at::Tensor> &>(params.alibi_slopes), max_seqlen_q_val, max_seqlen_k_val,
      params.p_dropout, static_cast<float>(params.softmax_scale), params.zero_tensors, params.is_causal,
      params.window_size_left, params.window_size_right, params.return_softmax,
      const_cast<c10::optional<at::Generator> &>(params.gen));
}

static void CallFA3Kvcache(MhaFwdKVCacheParams &params) {
  if (!ksana_llm::FlashAttentionBackend::mha_fwd_fa3_) {
    KLLM_THROW("FlashAttention 3 is not available but is forced by configuration.");
  }
  if (params.alibi_slopes.has_value()) {
    KLLM_THROW("Flash Attention 3 does not support alibi_slopes.");
  }
  // Paged decode keeps 4D Q and must not pair it with cu_seqlens_q.
  const c10::optional<at::Tensor> fa3_seqlen_q = params.block_table.has_value() ? c10::nullopt : params.seqlen_q;
  mha_fwd_fa3(params.q, params.k_cache, params.v_cache, params.k, params.v, params.qv, params.out, fa3_seqlen_q,
              c10::nullopt, params.cu_seqlens_k_new, c10::nullopt, params.seqlens_k, params.max_seqlen_q, c10::nullopt,
              params.block_table, params.cache_batch_idx, params.leftpad_k, params.rotary_cos, params.rotary_sin,
              params.rotary_seqlens, params.q_descale, params.k_descale, params.v_descale, params.softmax_scale,
              params.is_causal, params.window_size_left, params.window_size_right, 0, params.softcap,
              params.rotary_interleaved, params.scheduler_metadata, params.num_splits, params.pack_gqa,
              params.sm_margin);
}

static void CallVllmV26Kvcache(MhaFwdKVCacheParams &params) {
  if (!HasVllmV26()) {
    KLLM_THROW("vLLM FlashAttention 2.6 is not available but is forced by configuration.");
  }
  auto &k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.k));
  auto &v_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.v));
  auto &seqlens_k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.seqlens_k));
  auto &rotary_cos_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.rotary_cos));
  auto &rotary_sin_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.rotary_sin));
  auto &cache_batch_idx_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.cache_batch_idx));

  mha_fwd_kvcache_vllm_flash_attn_v26(params.q, params.k_cache, params.v_cache, k_ref, v_ref, seqlens_k_ref,
                                      rotary_cos_ref, rotary_sin_ref, cache_batch_idx_ref, params.block_table,
                                      params.alibi_slopes, params.out, static_cast<float>(params.softmax_scale),
                                      params.is_causal, params.window_size_left, params.window_size_right,
                                      params.softcap, params.rotary_interleaved, params.num_splits);
}

static void CallFA2V26Kvcache(MhaFwdKVCacheParams &params) {
  if (!HasFA2V26()) {
    KLLM_THROW("FlashAttention 2.6 is not available but is forced by configuration.");
  }
  auto &k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.k));
  auto &v_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.v));
  auto &seqlens_k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.seqlens_k));
  auto &rotary_cos_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.rotary_cos));
  auto &rotary_sin_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.rotary_sin));
  auto &cache_batch_idx_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.cache_batch_idx));
  auto &leftpad_k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.leftpad_k));

  mha_fwd_kvcache_flash_attn_v26(params.q, params.k_cache, params.v_cache, k_ref, v_ref, seqlens_k_ref, rotary_cos_ref,
                                 rotary_sin_ref, cache_batch_idx_ref, leftpad_k_ref, params.block_table,
                                 params.alibi_slopes, params.out, static_cast<float>(params.softmax_scale),
                                 params.is_causal, params.window_size_left, params.window_size_right, params.softcap,
                                 params.rotary_interleaved, params.num_splits);
}

static void CallFA2V25Kvcache(MhaFwdKVCacheParams &params) {
  if (!HasFA2V25()) {
    KLLM_THROW("FlashAttention 2.5 is not available but is forced by configuration.");
  }
  auto &k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.k));
  auto &v_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.v));
  auto &seqlens_k_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.seqlens_k));
  auto &rotary_cos_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.rotary_cos));
  auto &rotary_sin_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.rotary_sin));
  auto &cache_batch_idx_ref = const_cast<std::optional<const at::Tensor> &>(
      reinterpret_cast<const std::optional<const at::Tensor> &>(params.cache_batch_idx));

  mha_fwd_kvcache_flash_attn_v25(params.q, params.k_cache, params.v_cache, k_ref, v_ref, seqlens_k_ref, rotary_cos_ref,
                                 rotary_sin_ref, cache_batch_idx_ref, params.block_table, params.alibi_slopes,
                                 params.out, static_cast<float>(params.softmax_scale), params.is_causal,
                                 params.window_size_left, params.window_size_right, params.rotary_interleaved,
                                 params.num_splits);
}

// FA3 implementation - compatible with FA2 return type
std::vector<at::Tensor> mha_fwd_fa3(
    at::Tensor q,  // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    at::Tensor k,  // (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size, h_k, d)
                   // if there is page_table.
    at::Tensor v,  // (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages, page_size, h_k,
                   // dv) if there is page_table.
    std::optional<at::Tensor> k_new_,  // (b, s_k_new, h_k, d) or (total_k_new, h_k, d) if there is cu_seqlens_k_new
    std::optional<at::Tensor> v_new_,  // (b, s_k_new, h_k, dv) or (total_k_new, h_k, dv) if there is cu_seqlens_k_new
    std::optional<at::Tensor> q_v_,    // (b, s_q, h, dv) or (total_q_new, h, dv) if there is cu_seqlens_q
    std::optional<at::Tensor> out_,    // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    std::optional<at::Tensor> cu_seqlens_q_,      // b+1
    std::optional<at::Tensor> cu_seqlens_k_,      // b+1
    std::optional<at::Tensor> cu_seqlens_k_new_,  // b+1
    std::optional<at::Tensor>
        seqused_q_,  // b. If given, only this many elements of each batch element's queries and outputs are used.
    std::optional<at::Tensor>
        seqused_k_,  // b. If given, only this many elements of each batch element's keys are used.
    std::optional<int64_t> max_seqlen_q_, std::optional<int64_t> max_seqlen_k_,
    std::optional<at::Tensor> page_table_,      // (b_k, max_num_pages_per_seq)
    std::optional<at::Tensor> kv_batch_idx_,    // b. indices to index into the KV cache
    std::optional<at::Tensor> leftpad_k_,       // b
    std::optional<at::Tensor> rotary_cos_,      // seqlen_ro x (rotary_dim / 2)
    std::optional<at::Tensor> rotary_sin_,      // seqlen_ro x (rotary_dim / 2)
    std::optional<at::Tensor> seqlens_rotary_,  // b
    std::optional<at::Tensor> q_descale_,       // (b, h_k), not (b, h)
    std::optional<at::Tensor> k_descale_,       // (b, h_k)
    std::optional<at::Tensor> v_descale_,       // (b, h_k)
    std::optional<double> softmax_scale_, bool is_causal, int64_t window_size_left, int64_t window_size_right,
    int64_t attention_chunk, double softcap,
    bool is_rotary_interleaved,  // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    std::optional<at::Tensor> scheduler_metadata_,  // (b + 1)
    int64_t num_splits, std::optional<bool> pack_gqa_, int64_t sm_margin) {
  KLLM_LOG_DEBUG << "FlashAttention 3 is used";
  // Call FA3 backend function and convert tuple to vector for compatibility
  auto result_tuple = ksana_llm::FlashAttentionBackend::mha_fwd_fa3_(
      q, k, v, k_new_, v_new_, q_v_, out_, cu_seqlens_q_, cu_seqlens_k_, cu_seqlens_k_new_, seqused_q_, seqused_k_,
      max_seqlen_q_, max_seqlen_k_, page_table_, kv_batch_idx_, leftpad_k_, rotary_cos_, rotary_sin_, seqlens_rotary_,
      q_descale_, k_descale_, v_descale_, softmax_scale_, is_causal, window_size_left, window_size_right,
      attention_chunk, softcap, is_rotary_interleaved, scheduler_metadata_, num_splits, pack_gqa_, sm_margin);
  std::vector<at::Tensor> result_vector;
  result_vector.push_back(std::get<0>(result_tuple));
  result_vector.push_back(std::get<1>(result_tuple));
  result_vector.push_back(std::get<2>(result_tuple));
  result_vector.push_back(std::get<3>(result_tuple));
  return result_vector;
}

std::vector<at::Tensor> mha_varlen_fwd_vllm_flash_attn_v26(
    at::Tensor &q,        // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
    const at::Tensor &k,  // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x
                          // page_block_size x num_heads_k x head_size if there's a block_table.
    const at::Tensor &v,  // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x
                          // page_block_size x num_heads_k x head_size if there's a block_table.
    c10::optional<at::Tensor> &out_,  // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
    const at::Tensor &cu_seqlens_q,   // b+1
    const at::Tensor &cu_seqlens_k,   // b+1
    c10::optional<at::Tensor>
        &seqused_k,  // b. If given, only this many elements of each batch element's keys are used.
    c10::optional<at::Tensor> &block_table_,   // batch_size x max_num_blocks_per_seq
    c10::optional<at::Tensor> &alibi_slopes_,  // num_heads or b x num_heads
    int max_seqlen_q, const int max_seqlen_k, const float p_dropout, const float softmax_scale, const bool zero_tensors,
    bool is_causal, int window_size_left, int window_size_right, const float softcap, const bool return_softmax,
    c10::optional<at::Generator> gen_) {
  KLLM_LOG_DEBUG << "VLLM FlashAttention Varlen V26 is used";
  return ksana_llm::FlashAttentionBackend::mha_varlen_fwd_vllm_flash_attn_v26_(
      q, k, v, out_, cu_seqlens_q, cu_seqlens_k, seqused_k, block_table_, alibi_slopes_, max_seqlen_q, max_seqlen_k,
      p_dropout, softmax_scale, zero_tensors, is_causal, window_size_left, window_size_right, softcap, return_softmax,
      gen_);
}

std::vector<at::Tensor> mha_fwd_kvcache_vllm_flash_attn_v26(
    at::Tensor &q,             // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor &kcache,  // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x
                               // num_heads_k x head_size if there's a block_table.
    const at::Tensor &vcache,  // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x
                               // num_heads_k x head_size if there's a block_table.
    c10::optional<const at::Tensor> &k_,                // batch_size x seqlen_knew x num_heads_k x head_size
    c10::optional<const at::Tensor> &v_,                // batch_size x seqlen_knew x num_heads_k x head_size
    c10::optional<const at::Tensor> &seqlens_k_,        // batch_size
    c10::optional<const at::Tensor> &rotary_cos_,       // seqlen_ro x (rotary_dim / 2)
    c10::optional<const at::Tensor> &rotary_sin_,       // seqlen_ro x (rotary_dim / 2)
    c10::optional<const at::Tensor> &cache_batch_idx_,  // indices to index into the KV cache
    c10::optional<at::Tensor> &block_table_,            // batch_size x max_num_blocks_per_seq
    c10::optional<at::Tensor> &alibi_slopes_,           // num_heads or batch_size x num_heads
    c10::optional<at::Tensor> &out_,                    // batch_size x seqlen_q x num_heads x head_size
    const float softmax_scale, bool is_causal, int window_size_left, int window_size_right, const float softcap,
    bool is_rotary_interleaved,  // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    int num_splits) {
  KLLM_LOG_DEBUG << "VLLM FlashAttention KVcache V26 is used";
  return ksana_llm::FlashAttentionBackend::mha_fwd_kvcache_vllm_flash_attn_v26_(
      q, kcache, vcache, k_, v_, seqlens_k_, rotary_cos_, rotary_sin_, cache_batch_idx_, block_table_, alibi_slopes_,
      out_, softmax_scale, is_causal, window_size_left, window_size_right, softcap, is_rotary_interleaved, num_splits);
}

std::vector<at::Tensor> mha_varlen_fwd_flash_attn_v25(
    at::Tensor &q,                    // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
    const at::Tensor &k,              // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
    const at::Tensor &v,              // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
    c10::optional<at::Tensor> &out_,  // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
    const at::Tensor &cu_seqlens_q,   // b+1
    const at::Tensor &cu_seqlens_k,   // b+1
    c10::optional<at::Tensor>
        &seqused_k,  // b. If given, only this many elements of each batch element's keys are used.
    c10::optional<at::Tensor> &alibi_slopes_,  // num_heads or b x num_heads
    int max_seqlen_q, const int max_seqlen_k, const float p_dropout, const float softmax_scale, const bool zero_tensors,
    bool is_causal, int window_size_left, int window_size_right, const bool return_softmax,
    c10::optional<at::Generator> gen_) {
  KLLM_LOG_DEBUG << "FlashAttention Varlen V25 is used";
  return ksana_llm::FlashAttentionBackend::mha_varlen_fwd_flash_attn_v25_(
      q, k, v, out_, cu_seqlens_q, cu_seqlens_k, seqused_k, alibi_slopes_, max_seqlen_q, max_seqlen_k, p_dropout,
      softmax_scale, zero_tensors, is_causal, window_size_left, window_size_right, return_softmax, gen_);
}

std::vector<at::Tensor> mha_varlen_fwd_flash_attn_v26(
    at::Tensor &q,                    // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
    const at::Tensor &k,              // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
    const at::Tensor &v,              // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
    c10::optional<at::Tensor> &out_,  // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
    const at::Tensor &cu_seqlens_q,   // b+1
    const at::Tensor &cu_seqlens_k,   // b+1
    c10::optional<at::Tensor>
        &seqused_k,  // b. If given, only this many elements of each batch element's keys are used.
    c10::optional<const at::Tensor> &leftpad_k_,  // indices that the KV cache starts. [batch_size,], nullptr, default 0
    c10::optional<at::Tensor> &block_table_,      //
    c10::optional<at::Tensor> &alibi_slopes_,     // num_heads or b x num_heads
    int max_seqlen_q, const int max_seqlen_k, const float p_dropout, const float softmax_scale, const bool zero_tensors,
    bool is_causal, int window_size_left, int window_size_right, const float softcap,
    /* default 0.0 */ const bool return_softmax, c10::optional<at::Generator> gen_) {
  KLLM_LOG_DEBUG << "FlashAttention Varlen V26 is used";
  return ksana_llm::FlashAttentionBackend::mha_varlen_fwd_flash_attn_v26_(
      q, k, v, out_, cu_seqlens_q, cu_seqlens_k, seqused_k, leftpad_k_, block_table_, alibi_slopes_, max_seqlen_q,
      max_seqlen_k, p_dropout, softmax_scale, zero_tensors, is_causal, window_size_left, window_size_right, softcap,
      return_softmax, gen_);
}

std::vector<at::Tensor> mha_fwd_kvcache_flash_attn_v25(
    at::Tensor &q,             // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor &kcache,  // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x
                               // num_heads_k x head_size if there's a block_table.
    const at::Tensor &vcache,  // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x
                               // num_heads_k x head_size if there's a block_table.
    c10::optional<const at::Tensor> &k_,                // batch_size x seqlen_knew x num_heads_k x head_size
    c10::optional<const at::Tensor> &v_,                // batch_size x seqlen_knew x num_heads_k x head_size
    c10::optional<const at::Tensor> &seqlens_k_,        // batch_size
    c10::optional<const at::Tensor> &rotary_cos_,       // seqlen_ro x (rotary_dim / 2)
    c10::optional<const at::Tensor> &rotary_sin_,       // seqlen_ro x (rotary_dim / 2)
    c10::optional<const at::Tensor> &cache_batch_idx_,  // indices to index into the KV cache
    c10::optional<at::Tensor> &block_table_,            // batch_size x max_num_blocks_per_seq
    c10::optional<at::Tensor> &alibi_slopes_,           // num_heads or batch_size x num_heads
    c10::optional<at::Tensor> &out_,                    // batch_size x seqlen_q x num_heads x head_size
    const float softmax_scale, bool is_causal, int window_size_left, int window_size_right,
    bool is_rotary_interleaved,  // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    int num_splits) {
  KLLM_LOG_DEBUG << "FlashAttention KVcache V25 is used";
  return ksana_llm::FlashAttentionBackend::mha_fwd_kvcache_flash_attn_v25_(
      q, kcache, vcache, k_, v_, seqlens_k_, rotary_cos_, rotary_sin_, cache_batch_idx_, block_table_, alibi_slopes_,
      out_, softmax_scale, is_causal, window_size_left, window_size_right, is_rotary_interleaved, num_splits);
}

std::vector<at::Tensor> mha_fwd_kvcache_flash_attn_v26(
    at::Tensor &q,             // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor &kcache,  // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x
                               // num_heads_k x head_size if there's a block_table.
    const at::Tensor &vcache,  // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x
                               // num_heads_k x head_size if there's a block_table.
    c10::optional<const at::Tensor> &k_,                // batch_size x seqlen_knew x num_heads_k x head_size
    c10::optional<const at::Tensor> &v_,                // batch_size x seqlen_knew x num_heads_k x head_size
    c10::optional<const at::Tensor> &seqlens_k_,        // batch_size
    c10::optional<const at::Tensor> &rotary_cos_,       // seqlen_ro x (rotary_dim / 2)
    c10::optional<const at::Tensor> &rotary_sin_,       // seqlen_ro x (rotary_dim / 2)
    c10::optional<const at::Tensor> &cache_batch_idx_,  // indices to index into the KV cache
    c10::optional<const at::Tensor> &leftpad_k_,  // indices that the KV cache starts. [batch_size,], nullptr, default 0
    c10::optional<at::Tensor> &block_table_,      // batch_size x max_num_blocks_per_seq
    c10::optional<at::Tensor> &alibi_slopes_,     // num_heads or batch_size x num_heads
    c10::optional<at::Tensor> &out_,              // batch_size x seqlen_q x num_heads x head_size
    const float softmax_scale, bool is_causal, int window_size_left, int window_size_right,
    const float softcap,         // Since v2.6.0, support this param.
    bool is_rotary_interleaved,  // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    int num_splits) {
  KLLM_LOG_DEBUG << "FlashAttention KVcache V26 is used";
  return ksana_llm::FlashAttentionBackend::mha_fwd_kvcache_flash_attn_v26_(
      q, kcache, vcache, k_, v_, seqlens_k_, rotary_cos_, rotary_sin_, cache_batch_idx_, leftpad_k_, block_table_,
      alibi_slopes_, out_, softmax_scale, is_causal, window_size_left, window_size_right, softcap,
      is_rotary_interleaved, num_splits);
}

// Unified interface functions that handle version selection
std::vector<at::Tensor> InvokeMhaVarlenFwd(MhaVarlenFwdParams &params) {
  const bool is_rope = !params.alibi_slopes.has_value();
  const bool need_blocked = params.block_table.has_value();
  auto choice = GetFlashAttnImplChoice();
  if (choice != AttnBackendConfig::FlashAttnImplChoice::AUTO) {
    switch (choice) {
      case AttnBackendConfig::FlashAttnImplChoice::FA3: {
        if (!HasFA3()) {
          KLLM_THROW("FlashAttention 3 is not available but is forced by configuration.");
        }
        if (need_blocked && !params.allow_paged_fa3) {
          KLLM_LOG_WARNING << "FA3 forced but block_table required (blocked multi-token forwarding), "
                           << "falling back to auto selection.";
          break;
        }
        return CallFA3Varlen(params);
      }
      case AttnBackendConfig::FlashAttnImplChoice::VLLM_V26: {
        if (!HasVllmV26()) {
          KLLM_THROW("vLLM FlashAttention 2.6 is not available but is forced by configuration.");
        }
        return CallVllmV26Varlen(params);
      }
      case AttnBackendConfig::FlashAttnImplChoice::FA2_V26: {
        if (!HasFA2V26()) {
          KLLM_THROW("FlashAttention 2.6 is not available but is forced by configuration.");
        }
        return CallFA2V26Varlen(params);
      }
      case AttnBackendConfig::FlashAttnImplChoice::FA2_V25: {
        if (!HasFA2V25()) {
          KLLM_THROW("FlashAttention 2.5 is not available but is forced by configuration.");
        }
        return CallFA2V25Varlen(params);
      }
      case AttnBackendConfig::FlashAttnImplChoice::FA4:
        // Availability was confirmed at init (ResolveFlashAttnImpl imports flash_attn.cute and fails
        // initialization otherwise); call directly and let CallFA4Varlen throw on failure.
        return CallFA4Varlen(params);
      default:
        break;
    }
  }
  // AUTO: FA3 (Hopper) -> FA2 family (vLLM / v2.6 / v2.5). Whether each is executable was settled
  // when the libraries were enumerated (IsFa3ArchSupported / IsFa2ArchSupported), and the pointers
  // stay null on architectures that cannot run them. What remains here is availability plus the
  // per-call facts (is_rope, need_blocked, allow_paged_fa3). Architectures with no native library
  // at all (SM120) were resolved to FA4 at init and never reach AUTO.
  if (CanAutoSelectFA3(is_rope, need_blocked, params.allow_paged_fa3)) {
    if (HasFA3()) {
      return CallFA3Varlen(params);
    }
    if (!need_blocked) {
      KLLM_THROW("FlashAttention 3 is not available.");
    }
  }
  if (HasVllmV26()) return CallVllmV26Varlen(params);
  if (HasFA2V26()) return CallFA2V26Varlen(params);
  if (HasFA2V25() && !need_blocked) return CallFA2V25Varlen(params);
  KLLM_THROW("No suitable mha_varlen_fwd function loaded.");
}

void InvokeMhaFwdKvcCache(MhaFwdKVCacheParams &params) {
  const bool is_rope = !params.alibi_slopes.has_value();
  const bool need_blocked = params.block_table.has_value();
  auto choice = GetFlashAttnImplChoice();
  if (choice != AttnBackendConfig::FlashAttnImplChoice::AUTO) {
    switch (choice) {
      case AttnBackendConfig::FlashAttnImplChoice::FA3: {
        if (!HasFA3()) {
          KLLM_THROW("FlashAttention 3 is not available but is forced by configuration.");
        }
        if (params.alibi_slopes.has_value()) {
          KLLM_THROW("Flash Attention 3 does not support alibi_slopes.");
        }
        if (need_blocked && !params.allow_paged_fa3) {
          KLLM_LOG_WARNING << "FA3 forced but block_table required (blocked multi-token forwarding), "
                           << "falling back to auto selection.";
          break;
        }
        CallFA3Kvcache(params);
        return;
      }
      case AttnBackendConfig::FlashAttnImplChoice::VLLM_V26: {
        if (!HasVllmV26()) {
          KLLM_THROW("vLLM FlashAttention 2.6 is not available but is forced by configuration.");
        }
        CallVllmV26Kvcache(params);
        return;
      }
      case AttnBackendConfig::FlashAttnImplChoice::FA2_V26: {
        if (!HasFA2V26()) {
          KLLM_THROW("FlashAttention 2.6 is not available but is forced by configuration.");
        }
        CallFA2V26Kvcache(params);
        return;
      }
      case AttnBackendConfig::FlashAttnImplChoice::FA2_V25: {
        if (!HasFA2V25()) {
          KLLM_THROW("FlashAttention 2.5 is not available but is forced by configuration.");
        }
        CallFA2V25Kvcache(params);
        return;
      }
      case AttnBackendConfig::FlashAttnImplChoice::FA4:
        // TODO(zezhao): replace with FlashInfer paged attention. FA4 has no paged-KV kvcache
        // path (flash_attn/cute/interface.py:1304); same constraint as CallFA4Varlen.
        KLLM_THROW(
            "FlashAttention 4 does not support the paged-KV kvcache path. "
            "Set enable_blocked_multi_token_forwarding_kv=false and use_flashinfer_for_decode=false; "
            "SM120 runs attention through the non-blocked varlen path instead.");
      default:
        break;
    }
  }

  // AUTO: priority shared with InvokeMhaVarlenFwd; architecture checks were done at library
  // enumeration time, see the note there.
  if (CanAutoSelectFA3(is_rope, need_blocked, params.allow_paged_fa3)) {
    if (HasFA3()) {
      CallFA3Kvcache(params);
      return;
    }
    if (!need_blocked) {
      KLLM_THROW("FlashAttention 3 is not available.");
    }
  }
  if (HasVllmV26()) {
    CallVllmV26Kvcache(params);
    return;
  }
  if (HasFA2V26()) {
    CallFA2V26Kvcache(params);
    return;
  }
  if (HasFA2V25() && !need_blocked) {
    CallFA2V25Kvcache(params);
    return;
  }
  KLLM_THROW("No suitable mha_fwd_kvcache function loaded.");
}

}  // namespace ksana_llm
#endif
