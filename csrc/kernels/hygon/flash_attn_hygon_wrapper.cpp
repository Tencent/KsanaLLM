/* Copyright 2026 Tencent Inc.  All rights reserved.

Typed glue between HygonFlashAttentionBackend (void* function pointers) and the
DAS flash_attn_2_cuda .so (C++ Tensor-based signatures). No Nvidia code is
touched; this file is compiled only under ENABLE_DCU.

DAS prefill signature reference (from the public
`flash_attn_2_cuda.mha_varlen_fwd` extension entry point on torch 2.9.0 HIP +
flash_attn 2.8.3+das.opt1):

  mha_varlen_fwd(q, k, v, out|None, cu_seqlens_q, cu_seqlens_k,
                 seqused_k|None, leftpad_k|None, block_table|None,
                 alibi_slopes|None, max_seqlen_q, max_seqlen_k, p_dropout,
                 softmax_scale, zero_tensors, is_causal, window_size_left,
                 window_size_right, softcap, return_softmax, q_descale|None,
                 k_descale|None, v_descale|None, gen|None,
                 attn_mask|None) -> list[Tensor]

Paged-KV prefill/decode use graph-safe `hg_prefix_prefill_varlen_fwd` and
`hg_prefix_decode_varlen_fwd` from the bundled libflash_attention.so. Their
explicit max_seqlen arguments form part of the graph shape contract.

==============================================================================*/

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <c10/util/Optional.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "csrc/kernels/hygon/attention/dcu_attention_bridge.h"
#include "profiler/profile_event.h"
#include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

bool CopyAttentionOutput(void* dst, const void* src, size_t bytes, hipStream_t stream) {
  const hipError_t status = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
  if (status == hipSuccess) {
    return true;
  }
  KLLM_LOG_ERROR << "DAS attention output copy failed: " << hipGetErrorString(status);
  return false;
}

// When DAS receives an output tensor, only copy if it returned different storage.
// Calls made with out=None retain their unconditional copy on the caller's stream.
bool FinalizeAttentionOutput(const std::vector<at::Tensor>& result, void* out_ptr, size_t out_bytes, hipStream_t stream,
                             const char* operation, bool output_was_provided) {
  if (result.empty() || !result[0].defined()) {
    KLLM_LOG_ERROR << "DAS " << operation << " returned empty result";
    return false;
  }
  if (output_was_provided && result[0].data_ptr() == out_ptr) {
    return true;
  }
  return CopyAttentionOutput(out_ptr, result[0].data_ptr(), out_bytes, stream);
}

// 25-arg DAS prefill signature. See the docstring at the top of this file.
using DasMhaVarlenFwdFn = std::vector<at::Tensor> (*)(
    at::Tensor& q, const at::Tensor& k, const at::Tensor& v, c10::optional<at::Tensor>& out_,
    const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_k, c10::optional<at::Tensor>& seqused_k,
    c10::optional<at::Tensor>& leftpad_k_, c10::optional<at::Tensor>& block_table_,
    c10::optional<at::Tensor>& alibi_slopes_, int max_seqlen_q, int max_seqlen_k, float p_dropout, float softmax_scale,
    bool zero_tensors, bool is_causal, int window_size_left, int window_size_right, float softcap, bool return_softmax,
    c10::optional<at::Tensor>& q_descale_, c10::optional<at::Tensor>& k_descale_, c10::optional<at::Tensor>& v_descale_,
    c10::optional<at::Generator> gen_, c10::optional<at::Tensor>& attn_mask_);

// HG prefix entry points share the ABI except for the query tensor constness.
template <typename QueryTensor>
using DasHgPrefixVarlenFwdFn = std::vector<at::Tensor> (*)(
    QueryTensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache, c10::optional<at::Tensor>& out_,
    const at::Tensor& cu_seqlens_q, c10::optional<at::Tensor>& cu_seqlens_k_, at::Tensor& seqused_k,
    c10::optional<at::Tensor>& alibi_slopes_, at::Tensor& block_table, int max_seqlen_q, int max_seqlen_k,
    float p_dropout, float softmax_scale, bool zero_tensors, bool is_causal, int window_size_left,
    int window_size_right, float softcap, bool return_softmax, int layout, c10::optional<at::Tensor> scales_q_,
    c10::optional<at::Tensor> scales_k_, c10::optional<at::Tensor> scales_v_, c10::optional<at::Tensor> s_aux_,
    bool is_bf16_output);

// Graph-safe decode accepts an explicit max_seqlen_k bucket.
using DasHgPrefixDecodeVarlenFwdFn = DasHgPrefixVarlenFwdFn<at::Tensor>;

// Graph-safe paged-KV prefill takes a const query tensor.
using DasHgPrefixPrefillVarlenFwdFn = DasHgPrefixVarlenFwdFn<const at::Tensor>;

using DasPagedKvToContiguousFn = void (*)(at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
                                          at::Tensor&, int, int);

using DasPagedAttentionFn = void (*)(at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, double, at::Tensor&,
                                     at::Tensor&, const c10::optional<at::Tensor>&, const std::string&,
                                     const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                                     const c10::optional<at::Tensor>&, int, const c10::optional<at::Tensor>&, int, int,
                                     int, bool);

struct CompactKvScratch {
  size_t capacity = 0;
  int kv_heads = 0;
  int head_size = 0;
  at::Tensor k;
  at::Tensor v;
  at::Tensor cu_k;

  bool Fits(size_t tokens, int heads, int dim, int batch) const {
    return k.defined() && capacity >= tokens && kv_heads == heads && head_size == dim && cu_k.numel() >= batch + 1;
  }

  void Reserve(size_t tokens, int heads, int dim, int batch, int device) {
    if (Fits(tokens, heads, dim, batch)) return;

    const bool kv_shape_changed = !k.defined() || capacity < tokens || kv_heads != heads || head_size != dim;
    if (kv_shape_changed) {
      // Eager prefill allocates and consumes scratch on the worker's compute stream.
      // The caching allocator can reuse replaced buffers in stream order.
      capacity = capacity < tokens ? std::max(tokens, capacity * 2) : capacity;
      kv_heads = heads;
      head_size = dim;
      const auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(torch::kCUDA, device);
      k = at::empty({static_cast<int64_t>(capacity), heads, dim}, bf16);
      v = at::empty({static_cast<int64_t>(capacity), heads, dim}, bf16);
    }

    // Grow batch metadata independently of the much larger K/V buffers.
    if (!cu_k.defined() || cu_k.numel() < batch + 1) {
      cu_k = at::empty({batch + 1}, at::TensorOptions().dtype(at::kInt).device(torch::kCUDA, device));
    }
  }
};

CompactKvScratch& GetCompactKvScratch(int device) {
  static thread_local std::unordered_map<int, CompactKvScratch> by_device;
  return by_device[device];
}

std::mutex& PagedAttentionWarmupMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_set<uint64_t>& PagedAttentionWarmKeys() {
  static std::unordered_set<uint64_t> keys;
  return keys;
}

uint64_t PagedAttentionWarmKey(int device, HygonKvCacheDtype cache_dtype) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(device)) << 1) |
         static_cast<uint64_t>(cache_dtype == HygonKvCacheDtype::kFp8E5M2);
}

at::ScalarType ScalarType(HygonAttnDtype dt) {
  switch (dt) {
    case HygonAttnDtype::kFp16:
      return at::kHalf;
    case HygonAttnDtype::kBf16:
      return at::kBFloat16;
  }
  return at::kHalf;  // unreachable; silences -Wreturn-type
}

// PyTorch HIP exposes DCU devices under torch::kCUDA (hipification quirk) —
// at::TensorOptions with device_index set to the current DCU rank matches the
// device the caller's pointers already live on.
at::Tensor FromBlob(void* ptr, at::IntArrayRef sizes, HygonAttnDtype dt, int device_rank) {
  auto options = at::TensorOptions().dtype(ScalarType(dt)).device(torch::kCUDA, device_rank);
  return torch::from_blob(ptr, sizes, options);
}

// Strided variant — use when the input is a view into a larger packed buffer
// (e.g. Q inside a packed QKV block) so the outer stride isn't
// num_heads*head_size elements but the full packed stride.
at::Tensor FromKvCacheBlob(void* ptr, at::IntArrayRef sizes, HygonAttnDtype activation_dtype,
                           HygonKvCacheDtype cache_dtype, int device_rank) {
  const at::ScalarType scalar_type =
      cache_dtype == HygonKvCacheDtype::kFp8E5M2 ? at::kFloat8_e5m2 : ScalarType(activation_dtype);
  auto options = at::TensorOptions().dtype(scalar_type).device(torch::kCUDA, device_rank);
  return torch::from_blob(ptr, sizes, options);
}

at::Tensor FromBlobStrided(void* ptr, at::IntArrayRef sizes, at::IntArrayRef strides, HygonAttnDtype dt,
                           int device_rank) {
  auto options = at::TensorOptions().dtype(ScalarType(dt)).device(torch::kCUDA, device_rank);
  return torch::from_blob(ptr, sizes, strides, options);
}

at::Tensor FromBlobInt32(void* ptr, at::IntArrayRef sizes, int device_rank) {
  auto options = at::TensorOptions().dtype(at::kInt).device(torch::kCUDA, device_rank);
  return torch::from_blob(ptr, sizes, options);
}

}  // namespace

bool PrewarmDasPagedAttention(int32_t num_heads, int32_t num_kv_heads, int32_t head_size, HygonKvCacheDtype cache_dtype,
                              int32_t device_rank, hipStream_t stream) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  if (!backend || !backend->paged_attention()) return false;
  std::lock_guard<std::mutex> lock(PagedAttentionWarmupMutex());
  const uint64_t warm_key = PagedAttentionWarmKey(device_rank, cache_dtype);
  if (PagedAttentionWarmKeys().count(warm_key)) return true;
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  const auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(torch::kCUDA, device_rank);
  const auto i32 = at::TensorOptions().dtype(at::kInt).device(torch::kCUDA, device_rank);
  try {
    at::Tensor k = at::zeros({1, 64, num_kv_heads, head_size}, bf16);
    at::Tensor v = at::zeros_like(k);
    if (cache_dtype == HygonKvCacheDtype::kFp8E5M2) {
      k = k.to(at::kFloat8_e5m2);
      v = v.to(at::kFloat8_e5m2);
    }
    at::Tensor bt = at::zeros({1, 1}, i32);
    int layout = 2;
    if (num_kv_heads == 1) {
      k = k.permute({0, 2, 1, 3});
      v = v.permute({0, 2, 1, 3});
      layout = 1;
    }
    auto* fn = reinterpret_cast<DasPagedAttentionFn>(backend->paged_attention());
    // The multi-KV-head BSHD path groups verify queries; the single-KV-head
    // path retains ordinary decode. Warm each used grouping before capture.
    const int max_query_len = num_kv_heads == 1 ? 1 : 4;
    for (int query_len = 1; query_len <= max_query_len; ++query_len) {
      at::Tensor q = at::zeros({1, query_len, num_heads, head_size}, bf16);
      at::Tensor out = at::empty({query_len, num_heads, head_size}, bf16);
      at::Tensor lengths = at::full({1}, query_len, i32);
      fn(out, q, k, v, 1.0 / std::sqrt(static_cast<double>(head_size)), bt, lengths, c10::nullopt, "", c10::nullopt,
         c10::nullopt, c10::nullopt, 64, c10::nullopt, layout, -1, -1, true);
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        KLLM_LOG_ERROR << "DAS paged_attention prewarm failed: " << hipGetErrorString(status);
        return false;
      }
    }
    PagedAttentionWarmKeys().insert(warm_key);
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS paged_attention prewarm failed: " << e.what();
    return false;
  }
}

bool InvokeDasPagedKvContiguousVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                         void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                         int32_t batch_size, int32_t total_tokens, size_t total_k_tokens,
                                         int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                                         int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks,
                                         int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                                         bool is_causal, bool graph_capture, HygonAttnDtype dtype,
                                         HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream) {
  // Compact KV scratch is owned by eager prefill; Qwen decode graphs use InvokeDasPagedAttention.
  if (graph_capture) return false;
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  if (!backend || !backend->pagedkv_to_contiguouskv() || !backend->mha_varlen_fwd()) return false;
  if (dtype != HygonAttnDtype::kBf16 || block_size != 64 || head_size != 256 || batch_size <= 0 ||
      total_k_tokens < static_cast<size_t>(total_tokens) || max_seqlen_k > max_blocks_per_seq * block_size)
    return false;

  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  CompactKvScratch& scratch = GetCompactKvScratch(device_rank);
  try {
    scratch.Reserve(total_k_tokens, num_kv_heads, head_size, batch_size, device_rank);
    at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {q_stride_per_token, head_size, 1},
                                   dtype, device_rank);
    at::Tensor kc = FromKvCacheBlob(k_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype,
                                    cache_dtype, device_rank);
    at::Tensor vc = FromKvCacheBlob(v_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype,
                                    cache_dtype, device_rank);
    at::Tensor cu_q = FromBlobInt32(cu_seqlens_q, {batch_size + 1}, device_rank);
    at::Tensor seq_k = FromBlobInt32(seqused_k, {batch_size}, device_rank);
    at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);
    at::Tensor out = FromBlob(out_ptr, {total_tokens, num_heads, head_size}, dtype, device_rank);
    at::Tensor cu_k = scratch.cu_k.narrow(0, 0, batch_size + 1);
    auto* convert = reinterpret_cast<DasPagedKvToContiguousFn>(backend->pagedkv_to_contiguouskv());
    {
      PROFILE_EVENT_SCOPE(fa_compact, "FA.PagedKvCompact", device_rank);
      convert(scratch.k, scratch.v, kc, vc, bt, seq_k, cu_k, max_seqlen_k, /*BSHD*/ 2);
    }

    c10::optional<at::Tensor> out_opt(out);
    c10::optional<at::Tensor> none;
    auto* forward = reinterpret_cast<DasMhaVarlenFwdFn>(backend->mha_varlen_fwd());
    std::vector<at::Tensor> result;
    {
      PROFILE_EVENT_SCOPE(fa_forward, "FA.PrefillForward", device_rank);
      result = forward(q, scratch.k, scratch.v, out_opt, cu_q, cu_k, none, none, none, none, max_seqlen_q, max_seqlen_k,
                       0.0f, softmax_scale, false, is_causal, -1, is_causal ? 0 : -1, 0.0f, false, none, none, none,
                       c10::nullopt, none);
    }
    if (result.empty() || !result[0].defined()) return false;
    if (result[0].data_ptr() != out_ptr) {
      PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_PagedAttentionOutput,
                          "D2D.CommunicationStaging.PagedAttentionOutput", device_rank);
      if (!CopyAttentionOutput(out_ptr, result[0].data_ptr(),
                               static_cast<size_t>(total_tokens) * num_heads * head_size * 2, stream)) {
        return false;
      }
    }
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS pagedkv_to_contiguouskv + varlen_fwd failed: " << e.what();
    return false;
  }
}

bool InvokeDasPagedAttention(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                             void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                             int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                             int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                             bool is_causal, HygonAttnDtype dtype, HygonKvCacheDtype cache_dtype, int32_t device_rank,
                             hipStream_t stream, int32_t query_len) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  if (!backend || !backend->paged_attention() || dtype != HygonAttnDtype::kBf16 || block_size != 64 ||
      head_size != 256 || batch_size <= 0 || query_len < 1 || query_len > 4 || max_context_len < query_len)
    return false;
  {
    std::lock_guard<std::mutex> lock(PagedAttentionWarmupMutex());
    if (!PagedAttentionWarmKeys().count(PagedAttentionWarmKey(device_rank, cache_dtype))) return false;
  }
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  try {
    const int64_t total_queries = static_cast<int64_t>(batch_size) * query_len;
    at::Tensor q = FromBlobStrided(q_ptr, {total_queries, num_heads, head_size}, {q_stride_per_token, head_size, 1},
                                   dtype, device_rank);
    if (!q.is_contiguous()) {
      KLLM_LOG_ERROR << "DAS paged_attention requires pre-compacted Q for graph-safe decode.";
      return false;
    }
    q = q.view({batch_size, query_len, num_heads, head_size});
    at::Tensor kc = FromKvCacheBlob(k_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype,
                                    cache_dtype, device_rank);
    at::Tensor vc = FromKvCacheBlob(v_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype,
                                    cache_dtype, device_rank);
    at::Tensor out = FromBlob(out_ptr, {total_queries, num_heads, head_size}, dtype, device_rank);
    at::Tensor lengths = FromBlobInt32(cache_seqlens, {batch_size}, device_rank);
    at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);
    int layout = 2;
    if (num_kv_heads == 1) {
      kc = kc.permute({0, 2, 1, 3});
      vc = vc.permute({0, 2, 1, 3});
      layout = 1;
    }
    auto* fn = reinterpret_cast<DasPagedAttentionFn>(backend->paged_attention());
    {
      PROFILE_EVENT_SCOPE(fa_decode, "FA.DecodeForward", device_rank);
      fn(out, q, kc, vc, softmax_scale, bt, lengths, c10::nullopt, "", c10::nullopt, c10::nullopt, c10::nullopt,
         max_context_len, c10::nullopt, layout, -1, -1, is_causal);
    }
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS paged_attention failed: " << e.what();
    return false;
  }
}

bool InvokeDasDenseMhaVarlenFwd(void* q_ptr, void* k_ptr, void* v_ptr, int32_t qkv_stride_per_token, void* out_ptr,
                                void* cu_seqlens, int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen, float softmax_scale,
                                bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend && backend->Ready() ? backend->mha_varlen_fwd() : nullptr;
  if (raw == nullptr) return false;
  auto* fn = reinterpret_cast<DasMhaVarlenFwdFn>(raw);

  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);

  // KsanaLLM stores Q/K/V as interleaved views of [token, packed_qkv]. The
  // public mha_varlen_fwd path receives logical THD views with a packed outer
  // stride, matching FlashAttention's qkv-packed calling convention. Unlike
  // the paged split-KV fallback below, the dense forward dispatcher consumes
  // these strides and can select its 16x64 prefetch specialization without
  // three per-layer compaction copies.
  at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {qkv_stride_per_token, head_size, 1},
                                 dtype, device_rank);
  at::Tensor k = FromBlobStrided(k_ptr, {total_tokens, num_kv_heads, head_size}, {qkv_stride_per_token, head_size, 1},
                                 dtype, device_rank);
  at::Tensor v = FromBlobStrided(v_ptr, {total_tokens, num_kv_heads, head_size}, {qkv_stride_per_token, head_size, 1},
                                 dtype, device_rank);
  at::Tensor cu = FromBlobInt32(cu_seqlens, {batch_size + 1}, device_rank);
  at::Tensor out = FromBlob(out_ptr, {total_tokens, num_heads, head_size}, dtype, device_rank);

  // Let DAS write directly into KsanaLLM's stable output buffer. Older builds
  // that ignore the supplied output remain supported by the pointer check
  // below.
  c10::optional<at::Tensor> out_opt(out);
  c10::optional<at::Tensor> none_opt;
  std::vector<at::Tensor> result;
  try {
    result = fn(q, k, v,
                /*out*/ out_opt, cu, cu,
                /*seqused_k*/ none_opt,
                /*leftpad_k*/ none_opt,
                /*block_table*/ none_opt,
                /*alibi_slopes*/ none_opt, max_seqlen, max_seqlen,
                /*p_dropout*/ 0.0f, softmax_scale,
                /*zero_tensors*/ false, is_causal,
                /*window_size_left*/ -1,
                /*window_size_right*/ is_causal ? 0 : -1,
                /*softcap*/ 0.0f,
                /*return_softmax*/ false,
                /*q_descale*/ none_opt,
                /*k_descale*/ none_opt,
                /*v_descale*/ none_opt,
                /*gen*/ c10::nullopt,
                /*attn_mask*/ none_opt);
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS dense mha_varlen_fwd threw: " << e.what();
    return false;
  }

  const size_t out_bytes = static_cast<size_t>(total_tokens) * num_heads * head_size * 2;  // fp16/bf16
  return FinalizeAttentionOutput(result, out_ptr, out_bytes, stream, "dense mha_varlen_fwd",
                                 /*output_was_provided=*/true);
}

bool InvokeDasHgPrefixPrefillVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                       void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                       int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                       int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen_q,
                                       int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                                       int32_t max_blocks_per_seq, float softmax_scale, bool is_causal,
                                       HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream) {
  // Match DAS's public dispatcher: short-query prefill uses its decode path,
  // and 256-wide heads use varlen_fwd_unified instead of the HG prefix kernel.
  if (max_seqlen_q < 16 || head_size == 256) return false;
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend && backend->Ready() ? backend->hg_prefix_prefill_varlen_fwd() : nullptr;
  if (raw == nullptr) return false;
  auto* fn = reinterpret_cast<DasHgPrefixPrefillVarlenFwdFn>(raw);

  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);

  // HG prefix prefill expects a compact Q tensor. The allocation is managed by
  // ATen and therefore belongs to the program's graph pool during full capture.
  at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype,
                                 device_rank)
                     .contiguous();
  at::Tensor k_cache = FromBlob(k_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype, device_rank);
  at::Tensor v_cache = FromBlob(v_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype, device_rank);
  at::Tensor cu_q = FromBlobInt32(cu_seqlens_q, {batch_size + 1}, device_rank);
  at::Tensor seq_k = FromBlobInt32(seqused_k, {batch_size}, device_rank);
  at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);
  at::Tensor out = FromBlob(out_ptr, {total_tokens, num_heads, head_size}, dtype, device_rank);

  c10::optional<at::Tensor> out_opt(out);
  c10::optional<at::Tensor> none_opt;
  std::vector<at::Tensor> result;
  try {
    result = fn(q, k_cache, v_cache, out_opt, cu_q,
                /*cu_seqlens_k*/ none_opt,
                /*seqused_k*/ seq_k,
                /*alibi_slopes*/ none_opt,
                /*block_table*/ bt, max_seqlen_q, max_seqlen_k,
                /*p_dropout*/ 0.0f, softmax_scale,
                /*zero_tensors*/ false, is_causal,
                /*window_size_left*/ -1,
                /*window_size_right*/ -1,
                /*softcap*/ 0.0f,
                /*return_softmax*/ false,
                /*layout BSHD*/ 1,
                /*scales_q*/ c10::nullopt,
                /*scales_k*/ c10::nullopt,
                /*scales_v*/ c10::nullopt,
                /*s_aux*/ c10::nullopt,
                /*is_bf16_output*/ dtype == HygonAttnDtype::kBf16);
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS hg_prefix_prefill_varlen_fwd threw: " << e.what();
    return false;
  }

  const size_t out_bytes = static_cast<size_t>(total_tokens) * num_heads * head_size * 2;  // fp16/bf16
  return FinalizeAttentionOutput(result, out_ptr, out_bytes, stream, "hg_prefix_prefill_varlen_fwd",
                                 /*output_was_provided=*/true);
}

bool InvokeDasMhaVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr, void* out_ptr,
                           void* cu_seqlens_q, void* cu_seqlens_k, void* block_table, int32_t batch_size,
                           int32_t total_tokens, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                           int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                           int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                           int32_t device_rank, hipStream_t stream) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend && backend->Ready() ? backend->mha_varlen_fwd() : nullptr;
  if (raw == nullptr) return false;
  auto* fn = reinterpret_cast<DasMhaVarlenFwdFn>(raw);

  // Bind the caller's hipStream as torch's current stream so DAS's internal
  // at::cuda::getCurrentCUDAStream() sees it. Without this DAS launches on the
  // default stream, racing against cu_seqlens / KV writes produced on `stream`
  // and returning zeros (model emits token 0 "!" repeatedly).
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);

  // Q is a strided view into packed QKV. DAS's flash_fwd_splitkv_kernel does
  // NOT tolerate strided Q (empirically VMFaults). Materialize a tight copy.
  at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype,
                                 device_rank)
                     .contiguous();
  // KV cache layout (from each per-layer pointer) is effectively
  // [num_logical_blocks, block_token_num, num_kv_heads, head_size] contiguous
  // — BuildFlatKVCacheBlkIds multiplies block_id by num_layers*2 so each
  // block_table entry already points into the correct per-layer slot.
  at::Tensor k = FromBlob(k_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype, device_rank);
  at::Tensor v = FromBlob(v_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype, device_rank);
  at::Tensor cu_q = FromBlobInt32(cu_seqlens_q, {batch_size + 1}, device_rank);
  at::Tensor cu_k = FromBlobInt32(cu_seqlens_k, {batch_size + 1}, device_rank);
  at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);

  // Pass out=None and memcpy result[0] back. Same reason as fwd_kvcache: DAS
  // runs a strict shape check on a caller-provided `out` that fails for the
  // `[total_tokens, num_heads, head_size]` view we'd construct.
  c10::optional<at::Tensor> out_opt;
  c10::optional<at::Tensor> bt_opt(bt);
  c10::optional<at::Tensor> none_opt;

  std::vector<at::Tensor> result;
  try {
    result = fn(q, k, v, out_opt, cu_q, cu_k,
                /*seqused_k*/ none_opt,
                /*leftpad_k*/ none_opt,
                /*block_table*/ bt_opt,
                /*alibi_slopes*/ none_opt, max_seqlen_q, max_seqlen_k,
                /*p_dropout*/ 0.0f, softmax_scale,
                /*zero_tensors*/ false, is_causal,
                /*window_size_left*/ -1,
                /*window_size_right*/ -1,
                /*softcap*/ 0.0f,
                /*return_softmax*/ false,
                /*q_descale*/ none_opt,
                /*k_descale*/ none_opt,
                /*v_descale*/ none_opt,
                /*gen*/ c10::nullopt,
                /*attn_mask*/ none_opt);
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS mha_varlen_fwd threw: " << e.what();
    return false;
  }

  const size_t out_bytes = static_cast<size_t>(total_tokens) * num_heads * head_size * 2;  // fp16/bf16
  return FinalizeAttentionOutput(result, out_ptr, out_bytes, stream, "mha_varlen_fwd",
                                 /*output_was_provided=*/false);
}

bool InvokeDasMhaFwdKvcache(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                            void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                            int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                            int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                            bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend && backend->Ready() ? backend->hg_prefix_decode_varlen_fwd() : nullptr;
  if (raw == nullptr) return false;
  auto* fn = reinterpret_cast<DasHgPrefixDecodeVarlenFwdFn>(raw);

  // Bind caller's hipStream as torch's current stream. See InvokeDasMhaVarlenFwd
  // for the rationale.
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);

  // q: [batch_size, num_heads, head_size] — one new token per sequence,
  // living in packed QKV (stride_per_token elements). Materialize a tight
  // copy to appease DAS's split-k kernel.
  at::Tensor q =
      FromBlobStrided(q_ptr, {batch_size, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype, device_rank)
          .contiguous();
  at::Tensor k_cache = FromBlob(k_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype, device_rank);
  at::Tensor v_cache = FromBlob(v_cache_ptr, {num_kv_blocks, block_size, num_kv_heads, head_size}, dtype, device_rank);
  at::Tensor cs = FromBlobInt32(cache_seqlens, {batch_size}, device_rank);
  at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);
  at::Tensor cu_q =
      torch::arange(0, batch_size + 1, at::TensorOptions().dtype(at::kInt).device(torch::kCUDA, device_rank));

  c10::optional<at::Tensor> out_opt;
  c10::optional<at::Tensor> none_opt;

  std::vector<at::Tensor> result;
  try {
    result = fn(q, k_cache, v_cache, out_opt, cu_q,
                /*cu_seqlens_k*/ none_opt,
                /*seqused_k*/ cs,
                /*alibi_slopes*/ none_opt,
                /*block_table*/ bt,
                /*max_seqlen_q*/ 1,
                /*max_seqlen_k*/ max_context_len,
                /*p_dropout*/ 0.0f, softmax_scale,
                /*zero_tensors*/ false, is_causal,
                /*window_size_left*/ -1,
                // DAS prefix-decode treats (-1, -1) as non-causal. Use right=0 for
                // unbounded causal decode.
                /*window_size_right*/ is_causal ? 0 : -1,
                /*softcap*/ 0.0f,
                /*return_softmax*/ false,
                /*layout BSHD*/ 1,
                /*scales_q*/ c10::nullopt,
                /*scales_k*/ c10::nullopt,
                /*scales_v*/ c10::nullopt,
                /*s_aux*/ c10::nullopt,
                /*is_bf16_output*/ dtype == HygonAttnDtype::kBf16);
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS hg_prefix_decode_varlen_fwd threw: " << e.what();
    return false;
  }

  const size_t out_bytes = static_cast<size_t>(batch_size) * num_heads * head_size * 2;  // fp16/bf16
  return FinalizeAttentionOutput(result, out_ptr, out_bytes, stream, "hg_prefix_decode_varlen_fwd",
                                 /*output_was_provided=*/false);
}

}  // namespace ksana_llm
