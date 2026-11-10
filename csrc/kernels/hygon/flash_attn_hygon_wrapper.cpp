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

#include <cstddef>
#include <cstring>
#include <optional>
#include <vector>

#include "csrc/kernels/hygon/attention/dcu_attention_bridge.h"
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
