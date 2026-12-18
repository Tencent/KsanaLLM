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

#include "kernels/hygon/flash_attn_hygon_wrapper.h"

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <c10/util/Optional.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "profiler/profile_event.h"
#include "utils/attention_backend/hygon/hygon_flash_attention_backend.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

// 25-arg DAS prefill signature. See the docstring at the top of this file.
using DasMhaVarlenFwdFn = std::vector<at::Tensor> (*)(
    at::Tensor& q, const at::Tensor& k, const at::Tensor& v, c10::optional<at::Tensor>& out_,
    const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_k, c10::optional<at::Tensor>& seqused_k,
    c10::optional<at::Tensor>& leftpad_k_, c10::optional<at::Tensor>& block_table_,
    c10::optional<at::Tensor>& alibi_slopes_, int max_seqlen_q, int max_seqlen_k, float p_dropout, float softmax_scale,
    bool zero_tensors, bool is_causal, int window_size_left, int window_size_right, float softcap, bool return_softmax,
    c10::optional<at::Tensor>& q_descale_, c10::optional<at::Tensor>& k_descale_, c10::optional<at::Tensor>& v_descale_,
    c10::optional<at::Generator> gen_, c10::optional<at::Tensor>& attn_mask_);

// Graph-safe DAS decode entry point from libflash_attention.so. Unlike
// mha_fwd_kvcache, it accepts an explicit max_seqlen_k bucket and is the path
// used by xLLM's DCU full graph executor.
using DasHgPrefixDecodeVarlenFwdFn = std::vector<at::Tensor> (*)(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache, c10::optional<at::Tensor>& out_,
    const at::Tensor& cu_seqlens_q, c10::optional<at::Tensor>& cu_seqlens_k_, at::Tensor& seqused_k,
    c10::optional<at::Tensor>& alibi_slopes_, at::Tensor& block_table, int max_seqlen_q, int max_seqlen_k,
    float p_dropout, float softmax_scale, bool zero_tensors, bool is_causal, int window_size_left,
    int window_size_right, float softcap, bool return_softmax, int layout, c10::optional<at::Tensor> scales_q_,
    c10::optional<at::Tensor> scales_k_, c10::optional<at::Tensor> scales_v_, c10::optional<at::Tensor> s_aux_,
    bool is_bf16_output);

// Graph-safe paged-KV prefill entry point. Graph coverage and KV-cache
// policy are intentionally independent configuration axes.
using DasHgPrefixPrefillVarlenFwdFn = std::vector<at::Tensor> (*)(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache, c10::optional<at::Tensor>& out_,
    const at::Tensor& cu_seqlens_q, c10::optional<at::Tensor>& cu_seqlens_k_, at::Tensor& seqused_k,
    c10::optional<at::Tensor>& alibi_slopes_, at::Tensor& block_table, int max_seqlen_q, int max_seqlen_k,
    float p_dropout, float softmax_scale, bool zero_tensors, bool is_causal, int window_size_left,
    int window_size_right, float softcap, bool return_softmax, int layout, c10::optional<at::Tensor> scales_q_,
    c10::optional<at::Tensor> scales_k_, c10::optional<at::Tensor> scales_v_, c10::optional<at::Tensor> s_aux_,
    bool is_bf16_output);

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
  size_t q_capacity = 0;
  int q_heads = 0;
  int q_head_size = 0;
  at::Tensor q;
  std::vector<at::Tensor> retired;

  bool Fits(size_t tokens, int heads, int dim, int batch) const {
    return k.defined() && capacity >= tokens && kv_heads == heads && head_size == dim && cu_k.numel() >= batch + 1;
  }

  void Reserve(size_t tokens, int heads, int dim, int batch, int device) {
    if (Fits(tokens, heads, dim, batch)) return;

    const bool kv_shape_changed = !k.defined() || capacity < tokens || kv_heads != heads || head_size != dim;
    if (kv_shape_changed) {
      // Old graph instances can retain the old addresses. Keep their owners alive.
      if (k.defined()) {
        retired.push_back(k);
        retired.push_back(v);
      }
      capacity = capacity < tokens ? std::max(tokens, capacity * 2) : capacity;
      kv_heads = heads;
      head_size = dim;
      const auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(torch::kCUDA, device);
      k = at::empty({static_cast<int64_t>(capacity), heads, dim}, bf16);
      v = at::empty({static_cast<int64_t>(capacity), heads, dim}, bf16);
    }

    // Growing the batch metadata must not also double the much larger K/V
    // buffers. Startup decode capture walks batch sizes in ascending order.
    if (!cu_k.defined() || cu_k.numel() < batch + 1) {
      if (cu_k.defined()) {
        retired.push_back(cu_k);
      }
      cu_k = at::empty({batch + 1}, at::TensorOptions().dtype(at::kInt).device(torch::kCUDA, device));
    }
  }

  bool QFits(size_t tokens, int heads, int dim) const {
    return q.defined() && q_capacity >= tokens && q_heads == heads && q_head_size == dim;
  }

  void ReserveQ(size_t tokens, int heads, int dim, int device) {
    if (QFits(tokens, heads, dim)) return;
    if (q.defined()) retired.push_back(q);
    q_capacity = q_capacity < tokens ? std::max(tokens, q_capacity * 2) : q_capacity;
    q_heads = heads;
    q_head_size = dim;
    const auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(torch::kCUDA, device);
    q = at::empty({static_cast<int64_t>(q_capacity), heads, dim}, bf16);
  }
};

CompactKvScratch& GetCompactKvScratch(int device) {
  // Init/prewarm and request execution run on different host threads.  The
  // scratch owns graph-stable device addresses and therefore must be shared
  // process-wide rather than hidden in the reserving thread's TLS.  Each
  // executor process owns one DCU and finishes reservation before workers
  // start issuing attention calls, so subsequent access is read/stream use.
  static std::unordered_map<int, CompactKvScratch> by_device;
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

at::Tensor FromKvCacheBlob(void* ptr, at::IntArrayRef sizes, HygonAttnDtype activation_dtype,
                           HygonKvCacheDtype cache_dtype, int device_rank) {
  const at::ScalarType scalar_type =
      cache_dtype == HygonKvCacheDtype::kFp8E5M2 ? at::kFloat8_e5m2 : ScalarType(activation_dtype);
  auto options = at::TensorOptions().dtype(scalar_type).device(torch::kCUDA, device_rank);
  return torch::from_blob(ptr, sizes, options);
}

bool FromKvCacheBlobsClamped(void* k_cache_ptr, void* v_cache_ptr, int32_t num_kv_blocks, int32_t block_size,
                             int32_t num_kv_heads, int32_t head_size, HygonAttnDtype activation_dtype,
                             HygonKvCacheDtype cache_dtype, int device_rank, const char* caller,
                             at::Tensor* k_cache_out, at::Tensor* v_cache_out) {
  const char* caller_name = caller != nullptr ? caller : "<unknown>";
  if (k_cache_ptr == nullptr || v_cache_ptr == nullptr || k_cache_out == nullptr || v_cache_out == nullptr) {
    KLLM_LOG_ERROR << "Invalid null KV cache pointer in " << caller_name << ": k_cache_ptr=" << k_cache_ptr
                   << ", v_cache_ptr=" << v_cache_ptr << ", k_cache_out=" << k_cache_out
                   << ", v_cache_out=" << v_cache_out << ".";
    return false;
  }
  int64_t view_kv_blocks = 0;
  if (!ComputeDasPagedViewBlocks(num_kv_blocks, block_size, num_kv_heads, head_size, caller_name, &view_kv_blocks)) {
    KLLM_LOG_ERROR << "Failed to build DAS KV cache view in " << caller_name << ": num_kv_blocks=" << num_kv_blocks
                   << ", block_size=" << block_size << ", num_kv_heads=" << num_kv_heads << ", head_size=" << head_size
                   << ".";
    return false;
  }
  *k_cache_out = FromKvCacheBlob(k_cache_ptr, {view_kv_blocks, block_size, num_kv_heads, head_size}, activation_dtype,
                                 cache_dtype, device_rank);
  *v_cache_out = FromKvCacheBlob(v_cache_ptr, {view_kv_blocks, block_size, num_kv_heads, head_size}, activation_dtype,
                                 cache_dtype, device_rank);
  return true;
}

// Strided variant — use when the input is a view into a larger packed buffer
// (e.g. Q inside a packed QKV block) so the outer stride isn't
// num_heads*head_size elements but the full packed stride.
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

// Maximum elements representable with 32-bit tensor indexing in DAS.
// Returns the clamped block count in `out_view_blocks`, or false if the shape
// is invalid or a single KV block exceeds INT32_MAX elements (caller must fall
// back rather than construct a 0-page view).
bool ComputeDasPagedViewBlocks(int32_t num_kv_blocks, int32_t block_size, int32_t num_kv_heads, int32_t head_size,
                               const char* caller, int64_t* out_view_blocks) {
  const char* caller_name = caller != nullptr ? caller : "<unknown>";
  if (out_view_blocks == nullptr || num_kv_blocks <= 0 || block_size <= 0 || num_kv_heads <= 0 || head_size <= 0) {
    KLLM_LOG_ERROR << "Invalid DAS paged KV view parameters in " << caller_name << ": num_kv_blocks=" << num_kv_blocks
                   << ", block_size=" << block_size << ", num_kv_heads=" << num_kv_heads << ", head_size=" << head_size
                   << ", out_view_blocks_null=" << (out_view_blocks == nullptr) << ".";
    return false;
  }
  constexpr int64_t kMaxViewElems = std::numeric_limits<int32_t>::max();
  if (static_cast<int64_t>(block_size) * num_kv_heads > kMaxViewElems) {
    KLLM_LOG_ERROR << "DAS paged KV view rejected in " << caller_name
                   << ": block_size * num_kv_heads exceeds INT32_MAX (block_size=" << block_size
                   << ", num_kv_heads=" << num_kv_heads << ", head_size=" << head_size
                   << ", num_kv_blocks=" << num_kv_blocks << "); falling back to non-DAS path.";
    return false;
  }
  const int64_t per_block_elems = static_cast<int64_t>(block_size) * num_kv_heads * head_size;
  const int64_t max_view_blocks = kMaxViewElems / per_block_elems;
  if (max_view_blocks <= 0) {
    KLLM_LOG_ERROR << "DAS paged KV view rejected in " << caller_name << ": per_block_elems=" << per_block_elems
                   << " exceeds INT32_MAX (num_kv_blocks=" << num_kv_blocks << "); falling back to non-DAS path.";
    return false;
  }
  const int64_t view_kv_blocks = std::min<int64_t>(num_kv_blocks, max_view_blocks);
  if (view_kv_blocks < num_kv_blocks) {
    static std::once_flag info_clamp_once;
    std::call_once(info_clamp_once, [&]() {
      KLLM_LOG_INFO << "Clamping DAS paged KV cache tensor view in " << caller_name
                    << ": num_kv_blocks=" << num_kv_blocks << ", per_block_elems=" << per_block_elems
                    << ", view_kv_blocks=" << view_kv_blocks << ".";
    });
  }
  *out_view_blocks = view_kv_blocks;
  return true;
}

bool HasDasPagedKvContiguous() {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  return backend != nullptr && backend->pagedkv_to_contiguouskv() != nullptr && backend->mha_varlen_fwd() != nullptr;
}

bool ReserveDasContiguousKvScratch(size_t token_capacity, int32_t batch_size, int32_t num_kv_heads, int32_t head_size,
                                   int32_t device_rank, hipStream_t stream) {
  if (token_capacity == 0 || batch_size <= 0 || num_kv_heads <= 0 || head_size <= 0) return false;
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  try {
    GetCompactKvScratch(device_rank).Reserve(token_capacity, num_kv_heads, head_size, batch_size, device_rank);
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS compact KV scratch reservation failed: " << e.what();
    return false;
  }
}

bool ReserveDasPagedBlockQScratch(size_t token_capacity, int32_t num_heads, int32_t head_size, int32_t device_rank,
                                  hipStream_t stream) {
  if (token_capacity == 0 || num_heads <= 0 || head_size <= 0) return false;
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  try {
    GetCompactKvScratch(device_rank).ReserveQ(token_capacity, num_heads, head_size, device_rank);
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS paged block Q scratch reservation failed: " << e.what();
    return false;
  }
}

bool InvokeDasPagedBlockAttention(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                  void* out_ptr, void* seqused_k, void* block_table, int32_t batch_size,
                                  int32_t total_tokens, int32_t q_len, int32_t max_context_len, int32_t num_heads,
                                  int32_t num_kv_heads, int32_t head_size, int32_t num_kv_blocks, int32_t block_size,
                                  int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                                  HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream,
                                  int32_t window_size_left) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  if (!backend || !backend->paged_attention() || dtype != HygonAttnDtype::kBf16 || block_size != 64 ||
      batch_size <= 0 || q_len <= 0 || total_tokens != batch_size * q_len || head_size != 128) {
    return false;
  }
  CompactKvScratch& scratch = GetCompactKvScratch(device_rank);
  if (!scratch.QFits(total_tokens, num_heads, head_size)) {
    KLLM_LOG_ERROR << "DAS paged block Q graph scratch is not reserved";
    return false;
  }
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  try {
    const size_t row_bytes = static_cast<size_t>(num_heads) * head_size * sizeof(uint16_t);
    const hipError_t copy_status = hipMemcpy2DAsync(scratch.q.data_ptr(), row_bytes, q_ptr,
                                                    static_cast<size_t>(q_stride_per_token) * sizeof(uint16_t),
                                                    row_bytes, total_tokens, hipMemcpyDeviceToDevice, stream);
    if (copy_status != hipSuccess) {
      KLLM_LOG_ERROR << "DAS paged block Q compaction failed: " << hipGetErrorString(copy_status);
      return false;
    }
    at::Tensor q = scratch.q.narrow(0, 0, total_tokens).view({batch_size, q_len, num_heads, head_size});
    at::Tensor kc;
    at::Tensor vc;
    if (!FromKvCacheBlobsClamped(k_cache_ptr, v_cache_ptr, num_kv_blocks, block_size, num_kv_heads, head_size, dtype,
                                 cache_dtype, device_rank, "InvokeDasPagedBlockAttention", &kc, &vc)) {
      return false;
    }
    at::Tensor out = FromBlob(out_ptr, {batch_size, q_len, num_heads, head_size}, dtype, device_rank);
    at::Tensor lengths = FromBlobInt32(seqused_k, {batch_size}, device_rank);
    at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);
    auto* fn = reinterpret_cast<DasPagedAttentionFn>(backend->paged_attention());
    PROFILE_EVENT_SCOPE(fa_draft, "FA.DFlashDraftPagedForward", device_rank);
    fn(out, q, kc, vc, softmax_scale, bt, lengths, c10::nullopt, "", c10::nullopt, c10::nullopt, c10::nullopt,
       max_context_len, c10::nullopt, /*layout=*/2, window_size_left, is_causal ? 0 : -1, is_causal);
    return true;
  } catch (const std::exception& e) {
    KLLM_LOG_ERROR << "DAS paged block attention failed: " << e.what();
    return false;
  }
}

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
    at::Tensor q = at::zeros({1, 1, num_heads, head_size}, bf16);
    at::Tensor k = at::zeros({1, 64, num_kv_heads, head_size}, bf16);
    at::Tensor v = at::zeros_like(k);
    if (cache_dtype == HygonKvCacheDtype::kFp8E5M2) {
      k = k.to(at::kFloat8_e5m2);
      v = v.to(at::kFloat8_e5m2);
    }
    at::Tensor out = at::empty({1, 1, num_heads, head_size}, bf16);
    at::Tensor bt = at::zeros({1, 1}, i32);
    at::Tensor lengths = at::ones({1}, i32);
    int layout = 2;
    if (num_kv_heads == 1) {
      k = k.permute({0, 2, 1, 3});
      v = v.permute({0, 2, 1, 3});
      layout = 1;
    }
    auto* fn = reinterpret_cast<DasPagedAttentionFn>(backend->paged_attention());
    fn(out, q, k, v, 1.0 / std::sqrt(static_cast<double>(head_size)), bt, lengths, c10::nullopt, "", c10::nullopt,
       c10::nullopt, c10::nullopt, 64, c10::nullopt, layout, -1, -1, true);
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      KLLM_LOG_ERROR << "DAS paged_attention prewarm failed: " << hipGetErrorString(status);
      return false;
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
                                         HygonKvCacheDtype cache_dtype, int32_t device_rank, hipStream_t stream,
                                         int32_t window_size_left) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  if (!backend || !backend->pagedkv_to_contiguouskv() || !backend->mha_varlen_fwd()) return false;
  if (dtype != HygonAttnDtype::kBf16 || block_size != 64 || (head_size != 128 && head_size != 256) || batch_size <= 0 ||
      (!graph_capture && total_k_tokens < static_cast<size_t>(total_tokens)) ||
      max_seqlen_k > max_blocks_per_seq * block_size)
    return false;

  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  const size_t required_capacity = graph_capture ? static_cast<size_t>(batch_size) * max_seqlen_k : total_k_tokens;
  CompactKvScratch& scratch = GetCompactKvScratch(device_rank);
  if (graph_capture && !scratch.Fits(required_capacity, num_kv_heads, head_size, batch_size)) {
    KLLM_LOG_ERROR << "DAS compact KV graph scratch is not reserved: need=" << required_capacity;
    return false;
  }
  try {
    if (!graph_capture) scratch.Reserve(required_capacity, num_kv_heads, head_size, batch_size, device_rank);
    at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {q_stride_per_token, head_size, 1},
                                   dtype, device_rank);
    at::Tensor kc;
    at::Tensor vc;
    if (!FromKvCacheBlobsClamped(k_cache_ptr, v_cache_ptr, num_kv_blocks, block_size, num_kv_heads, head_size, dtype,
                                 cache_dtype, device_rank, "InvokeDasPagedKvContiguousVarlenFwd", &kc, &vc)) {
      return false;
    }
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
                       0.0f, softmax_scale, false, is_causal, window_size_left, is_causal ? 0 : -1, 0.0f, false, none,
                       none, none, c10::nullopt, none);
    }
    if (result.empty() || !result[0].defined()) return false;
    if (result[0].data_ptr() != out_ptr) {
      PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_PagedAttentionOutput,
                          "D2D.CommunicationStaging.PagedAttentionOutput", device_rank);
      hipMemcpyAsync(out_ptr, result[0].data_ptr(), static_cast<size_t>(total_tokens) * num_heads * head_size * 2,
                     hipMemcpyDeviceToDevice, stream);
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
                             hipStream_t stream, int32_t window_size_left) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  if (!backend || !backend->paged_attention() || dtype != HygonAttnDtype::kBf16 || block_size != 64 ||
      head_size != 256 || batch_size <= 0)
    return false;
  {
    std::lock_guard<std::mutex> lock(PagedAttentionWarmupMutex());
    if (!PagedAttentionWarmKeys().count(PagedAttentionWarmKey(device_rank, cache_dtype))) return false;
  }
  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
  try {
    at::Tensor q = FromBlobStrided(q_ptr, {batch_size, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype,
                                   device_rank);
    if (!q.is_contiguous()) {
      KLLM_LOG_ERROR << "DAS paged_attention requires pre-compacted Q for graph-safe decode.";
      return false;
    }
    q = q.view({batch_size, 1, num_heads, head_size});
    at::Tensor kc;
    at::Tensor vc;
    if (!FromKvCacheBlobsClamped(k_cache_ptr, v_cache_ptr, num_kv_blocks, block_size, num_kv_heads, head_size, dtype,
                                 cache_dtype, device_rank, "InvokeDasPagedAttention", &kc, &vc)) {
      return false;
    }
    at::Tensor out = FromBlob(out_ptr, {batch_size, 1, num_heads, head_size}, dtype, device_rank);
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
         max_context_len, c10::nullopt, layout, window_size_left, -1, is_causal);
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
                                bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                                int32_t window_size_left) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend ? backend->mha_varlen_fwd() : nullptr;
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
    PROFILE_EVENT_SCOPE(fa_forward, "FA.DensePrefillForward", device_rank);
    result = fn(q, k, v,
                /*out*/ out_opt, cu, cu,
                /*seqused_k*/ none_opt,
                /*leftpad_k*/ none_opt,
                /*block_table*/ none_opt,
                /*alibi_slopes*/ none_opt, max_seqlen, max_seqlen,
                /*p_dropout*/ 0.0f, softmax_scale,
                /*zero_tensors*/ false, is_causal,
                /*window_size_left*/ window_size_left,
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

  if (result.empty() || !result[0].defined()) {
    KLLM_LOG_ERROR << "DAS dense mha_varlen_fwd returned empty result";
    return false;
  }
  // Older DAS builds may ignore a caller-provided output tensor. Preserve
  // compatibility without charging the copy on builds that honor it.
  if (result[0].data_ptr() != out_ptr) {
    const size_t out_bytes = static_cast<size_t>(total_tokens) * num_heads * head_size * 2;
    PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_DenseAttentionOutput, "D2D.CommunicationStaging.DenseAttentionOutput",
                        device_rank);
    hipMemcpyAsync(out_ptr, result[0].data_ptr(), out_bytes, hipMemcpyDeviceToDevice, stream);
  }
  return true;
}

bool InvokeDasHgPrefixPrefillVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                                       void* out_ptr, void* cu_seqlens_q, void* seqused_k, void* block_table,
                                       int32_t batch_size, int32_t total_tokens, int32_t num_heads,
                                       int32_t num_kv_heads, int32_t head_size, int32_t max_seqlen_q,
                                       int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                                       int32_t max_blocks_per_seq, float softmax_scale, bool is_causal,
                                       HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                                       int32_t window_size_left) {
  // Match DAS's public dispatcher: short-query prefill uses its decode path,
  // and 256-wide heads use varlen_fwd_unified instead of the HG prefix kernel.
  if (max_seqlen_q < 16 || head_size == 256) return false;
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend ? backend->hg_prefix_prefill_varlen_fwd() : nullptr;
  if (raw == nullptr) return false;
  auto* fn = reinterpret_cast<DasHgPrefixPrefillVarlenFwdFn>(raw);

  auto torch_stream =
      c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
  c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);

  // HG prefix prefill expects a compact Q tensor. The allocation is managed by
  // ATen and therefore belongs to the program's graph pool during full capture.
  at::Tensor k_cache;
  at::Tensor v_cache;
  if (!FromKvCacheBlobsClamped(k_cache_ptr, v_cache_ptr, num_kv_blocks, block_size, num_kv_heads, head_size, dtype,
                               HygonKvCacheDtype::kActivation, device_rank, "InvokeDasHgPrefixPrefillVarlenFwd",
                               &k_cache, &v_cache)) {
    return false;
  }
  at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype,
                                 device_rank)
                     .contiguous();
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
                /*window_size_left*/ window_size_left,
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

  if (result.empty() || !result[0].defined()) {
    KLLM_LOG_ERROR << "DAS hg_prefix_prefill_varlen_fwd returned empty result";
    return false;
  }
  if (result[0].data_ptr() != out_ptr) {
    const size_t out_bytes = static_cast<size_t>(total_tokens) * num_heads * head_size * 2;
    PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_PrefixPrefillAttentionOutput,
                        "D2D.CommunicationStaging.PrefixPrefillAttentionOutput", device_rank);
    hipMemcpyAsync(out_ptr, result[0].data_ptr(), out_bytes, hipMemcpyDeviceToDevice, stream);
  }
  return true;
}

bool InvokeDasMhaVarlenFwd(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr, void* out_ptr,
                           void* cu_seqlens_q, void* cu_seqlens_k, void* block_table, int32_t batch_size,
                           int32_t total_tokens, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                           int32_t max_seqlen_q, int32_t max_seqlen_k, int32_t num_kv_blocks, int32_t block_size,
                           int32_t max_blocks_per_seq, float softmax_scale, bool is_causal, HygonAttnDtype dtype,
                           int32_t device_rank, hipStream_t stream, int32_t window_size_left) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend ? backend->mha_varlen_fwd() : nullptr;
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
  // KV cache layout (from each per-layer pointer) is effectively
  // [num_logical_blocks, block_token_num, num_kv_heads, head_size] contiguous
  // — BuildFlatKVCacheBlkIds multiplies block_id by num_layers*2 so each
  // block_table entry already points into the correct per-layer slot.
  at::Tensor k;
  at::Tensor v;
  if (!FromKvCacheBlobsClamped(k_cache_ptr, v_cache_ptr, num_kv_blocks, block_size, num_kv_heads, head_size, dtype,
                               HygonKvCacheDtype::kActivation, device_rank, "InvokeDasMhaVarlenFwd", &k, &v)) {
    return false;
  }
  at::Tensor q = FromBlobStrided(q_ptr, {total_tokens, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype,
                                 device_rank)
                     .contiguous();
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
                /*window_size_left*/ window_size_left,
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

  if (result.empty() || !result[0].defined()) {
    KLLM_LOG_ERROR << "DAS mha_varlen_fwd returned empty result";
    return false;
  }
  // result[0] is [total_tokens, num_heads, head_size] contiguous; the caller's
  // out_ptr treats the same memory as [total_tokens, num_heads*head_size].
  const size_t out_bytes = static_cast<size_t>(total_tokens) * num_heads * head_size * 2;  // fp16/bf16
  PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_VarlenAttentionOutput, "D2D.CommunicationStaging.VarlenAttentionOutput",
                      device_rank);
  hipMemcpyAsync(out_ptr, result[0].data_ptr(), out_bytes, hipMemcpyDeviceToDevice, stream);
  return true;
}

bool InvokeDasMhaFwdKvcache(void* q_ptr, int32_t q_stride_per_token, void* k_cache_ptr, void* v_cache_ptr,
                            void* out_ptr, void* cache_seqlens, void* block_table, int32_t batch_size,
                            int32_t max_context_len, int32_t num_heads, int32_t num_kv_heads, int32_t head_size,
                            int32_t num_kv_blocks, int32_t block_size, int32_t max_blocks_per_seq, float softmax_scale,
                            bool is_causal, HygonAttnDtype dtype, int32_t device_rank, hipStream_t stream,
                            int32_t window_size_left) {
  auto* backend = HygonFlashAttentionBackend::GetInstance();
  void* raw = backend ? backend->hg_prefix_decode_varlen_fwd() : nullptr;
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
  at::Tensor k_cache;
  at::Tensor v_cache;
  if (!FromKvCacheBlobsClamped(k_cache_ptr, v_cache_ptr, num_kv_blocks, block_size, num_kv_heads, head_size, dtype,
                               HygonKvCacheDtype::kActivation, device_rank, "InvokeDasMhaFwdKvcache", &k_cache,
                               &v_cache)) {
    return false;
  }
  at::Tensor q =
      FromBlobStrided(q_ptr, {batch_size, num_heads, head_size}, {q_stride_per_token, head_size, 1}, dtype, device_rank)
          .contiguous();
  at::Tensor cs = FromBlobInt32(cache_seqlens, {batch_size}, device_rank);
  at::Tensor bt = FromBlobInt32(block_table, {batch_size, max_blocks_per_seq}, device_rank);
  at::Tensor cu_q =
      torch::arange(0, batch_size + 1, at::TensorOptions().dtype(at::kInt).device(torch::kCUDA, device_rank));

  // Passing out=None and copying the result back matches xLLM's DCU DAS path
  // and keeps KsanaLLM's preallocated output pointer stable across replay.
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
                /*window_size_left*/ window_size_left,
                // DAS prefix-decode treats (-1, -1) as non-causal. Use right=0 for
                // unbounded causal decode, matching the xLLM integration.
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

  if (result.empty() || !result[0].defined()) {
    KLLM_LOG_ERROR << "DAS hg_prefix_decode_varlen_fwd returned empty result";
    return false;
  }
  // result[0] is the attention output with shape [batch, num_heads, head_size],
  // contiguous. Copy into the caller's buffer (which is also contiguous with the
  // same element count) via memcpyAsync on the same HIP stream.
  const size_t out_bytes = static_cast<size_t>(batch_size) * num_heads * head_size *
                           (dtype == HygonAttnDtype::kFp16 ? 2 : 2);  // fp16/bf16 both 2 bytes
  PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_PrefixDecodeAttentionOutput,
                      "D2D.CommunicationStaging.PrefixDecodeAttentionOutput", device_rank);
  hipMemcpyAsync(out_ptr, result[0].data_ptr(), out_bytes, hipMemcpyDeviceToDevice, stream);

  return true;
}

}  // namespace ksana_llm
