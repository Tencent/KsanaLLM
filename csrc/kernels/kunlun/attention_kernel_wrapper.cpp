/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "kernels/kunlun/attention_kernel_wrapper.h"

// XPU 基础头单独成块，确保排在 xfa/infer_ops 之前（.clang-format 里 IncludeBlocks: Preserve，
// 块内排序、块间不重排）。flash_api.h 来自 XMLIR SDK 且未验证自包含，不要与本块合并。
#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <flash_api.h>       // xfa::flash_attention_context_vllm, xfa::paged_attention
#include <infer_ops.h>       // infer_ops::reshape_and_cache
#include <infer_ops_rope.h>  // infer_ops::rotary_embedding_neox

#include <algorithm>
#include <array>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "device/kunlun/xpu_utils.h"
#include "klx/hybrid_attention_multistream.h"
#include "utils/logger.h"
#include "utils/utils.h"

namespace xfa = baidu::xpu::xfa;

namespace infer_ops {
// page_table and cu_seqlens are fixed int32. T1 is the top-k index type.
template <typename T1, typename T2>
int transform_index_page_table_prefill(baidu::xpu::api::Context* ctx, const int* page_table, const T1* topk_indices,
                                       const int* cu_seqlens_q, T2* result, int64_t num_rows, int64_t num_cols,
                                       int64_t topk, int64_t real_num_tokens, int64_t page_table_is_expanded,
                                       int64_t bs);
}  // namespace infer_ops

namespace ksana_llm {

namespace {

// ── flash-attention maxptr scratch (reused, not malloc'd per call) ───────────
//
// flash_attention_context_vllm takes q/k maxptr buffers that xdnn::findmax fills with the per-tensor
// absmax used to rescale fp16/xbf16 attention. They are tiny — ctx->max_ptr_size() floats, at most a
// few dozen bytes — and identical on every call, so they are allocated once per (Context, slot) and
// reused instead of being xpu_malloc'd and xpu_free'd twice per attention layer.
//
// Why reuse is safe: findmax writes the buffer and the attention kernel reads it, and the two are
// enqueued on ctx->xpu_stream in that order. A stream is FIFO, so call N's attention has finished
// reading before call N+1's findmax writes. (This is the same reasoning that was wrongly used to
// justify removing the fusion-GEMM xpu_wait — but there the producer and consumer were not both on
// one stream. Here they are.)
//
// The buffer is zeroed once at allocation, so any entry findmax leaves unwritten reads back as 0
// rather than as uninitialised memory.
//
// Not thread-safe across host threads that share one Context: the Kunlun backend drives a
// given context from a single host thread, which is what makes the unsynchronised map safe.
constexpr size_t kAttnMaxPtrSlots = 2;  // 0 = q, 1 = k

float* AcquireAttnMaxPtr(xdnn::Context* ctx, size_t slot) {
  const size_t bytes = static_cast<size_t>(ctx->max_ptr_size()) * sizeof(float);
  if (bytes == 0 || slot >= kAttnMaxPtrSlots) return nullptr;

  struct Slot {
    void* buffer = nullptr;
    size_t bytes = 0;
  };
  static std::mutex mutex;
  static std::unordered_map<xdnn::Context*, std::array<Slot, kAttnMaxPtrSlots>> cache;

  std::lock_guard<std::mutex> guard(mutex);
  Slot& entry = cache[ctx][slot];
  if (entry.buffer != nullptr && entry.bytes >= bytes) {
    return reinterpret_cast<float*>(entry.buffer);
  }

  // Allocate, or reallocate if the required size grew.
  const size_t grown = bytes + std::max<size_t>(bytes / 2, 4096);
  if (entry.buffer != nullptr) {
    // findmax kernels already queued on ctx->xpu_stream may still read the cached
    // block, and the Kunlun runtime has no stream-ordered free, so drain before
    // the block can go back to the allocator (same guard as GrowDevice and
    // EnsureScratch in the sparse MLA layer). If the wait fails the cached buffer
    // is left alone: returning a fresh block here would lose the old one.
    if (xpu_wait(ctx->xpu_stream) != 0) {
      KLLM_LOG_ERROR << "Kunlun attention: could not drain the stream before growing the maxptr buffer";
      return nullptr;
    }
    xpu_free(entry.buffer);
    entry.buffer = nullptr;
    entry.bytes = 0;
  }
  void* buffer = nullptr;
  if (xpu_malloc(&buffer, grown) != 0 || buffer == nullptr) {
    KLLM_LOG_ERROR << "Kunlun attention: failed to allocate the reusable maxptr buffer (" << grown << " bytes)";
    return nullptr;
  }
  std::vector<char> zeros(grown, 0);
  if (xpu_memcpy(buffer, zeros.data(), grown, XPU_HOST_TO_DEVICE) != 0) {
    KLLM_LOG_ERROR << "Kunlun attention: failed to zero the reusable maxptr buffer";
    xpu_free(buffer);
    return nullptr;
  }
  entry.buffer = buffer;
  entry.bytes = grown;
  return reinterpret_cast<float*>(buffer);
}

}  // namespace

// ── RoPE ─────────────────────────────────────────────────────────────────────

template <typename T>
int XpuRotaryEmbeddingNeox(xdnn::Context* ctx, const int64_t* positions, T* query, T* key, const T* cos_sin_cache,
                           int rot_dim, int num_heads, int num_kv_heads, int head_size, int num_tokens) {
  return infer_ops::rotary_embedding_neox<xdnn_t<T>, xdnn_t<T>, int64_t>(
      ctx, positions, xcast_m(query), xcast_m(key), xcast(cos_sin_cache), static_cast<int64_t>(rot_dim),
      static_cast<int64_t>(num_heads), static_cast<int64_t>(num_kv_heads), static_cast<int64_t>(head_size),
      static_cast<int64_t>(num_tokens));
}

template int XpuRotaryEmbeddingNeox<float16>(xdnn::Context*, const int64_t*, float16*, float16*, const float16*, int,
                                             int, int, int, int);
template int XpuRotaryEmbeddingNeox<bfloat16>(xdnn::Context*, const int64_t*, bfloat16*, bfloat16*, const bfloat16*,
                                              int, int, int, int, int);

template <typename T>
int XpuRotaryEmbedding(xdnn::Context* ctx, const int64_t* positions, T* query, T* key, const T* cos_sin_cache,
                       int rot_dim, int64_t query_stride, int64_t key_stride, int64_t head_stride, int num_heads,
                       int num_kv_heads, int head_size, int64_t num_tokens, int64_t max_position, bool is_neox) {
  return infer_ops::rotary_embedding<xdnn_t<T>, int64_t, xdnn_t<T>>(
      ctx, positions, xcast_m(query), xcast_m(key), xcast(cos_sin_cache), rot_dim, query_stride, key_stride,
      head_stride, num_heads, num_kv_heads, head_size, num_tokens, max_position, is_neox);
}

template int XpuRotaryEmbedding<float16>(xdnn::Context*, const int64_t*, float16*, float16*, const float16*, int,
                                         int64_t, int64_t, int64_t, int, int, int, int64_t, int64_t, bool);
template int XpuRotaryEmbedding<float>(xdnn::Context*, const int64_t*, float*, float*, const float*, int, int64_t,
                                       int64_t, int64_t, int, int, int, int64_t, int64_t, bool);
template int XpuRotaryEmbedding<bfloat16>(xdnn::Context*, const int64_t*, bfloat16*, bfloat16*, const bfloat16*, int,
                                          int64_t, int64_t, int64_t, int, int, int, int64_t, int64_t, bool);

// ── Fused Split + Norm + RoPE ────────────────────────────────────────────────

template <typename T>
int XpuSplitNormRopeNeox(xdnn::Context* ctx, const T* qkv, const T* rotary_pos_emb, const T* q_norm_weight,
                         const T* k_norm_weight, const int64_t* positions, T* q_out, T* k_out, T* v_out,
                         int64_t num_tokens, int64_t max_seqlen, int64_t head_num, int64_t kv_head_num,
                         int64_t head_dim, int64_t rotary_dim, float eps) {
  return infer_ops::split_norm_rope_neox<xdnn_t<T>, int64_t>(
      ctx, xcast(qkv), xcast(rotary_pos_emb), xcast(q_norm_weight), xcast(k_norm_weight), positions, xcast_m(q_out),
      xcast_m(k_out), xcast_m(v_out), num_tokens, /*emb_batch_size=*/1, max_seqlen, head_num, kv_head_num, head_dim,
      rotary_dim,
      /*cache_align_to_gpu=*/false,
      /*t_value=*/-1, /*h_value=*/-1, /*w_value=*/-1,
      /*mrope_use_interleave=*/false, eps);
}

template int XpuSplitNormRopeNeox<float16>(xdnn::Context*, const float16*, const float16*, const float16*,
                                           const float16*, const int64_t*, float16*, float16*, float16*, int64_t,
                                           int64_t, int64_t, int64_t, int64_t, int64_t, float);
template int XpuSplitNormRopeNeox<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, const bfloat16*,
                                            const bfloat16*, const int64_t*, bfloat16*, bfloat16*, bfloat16*, int64_t,
                                            int64_t, int64_t, int64_t, int64_t, int64_t, float);

// ── Fused Split + RoPE (no QK-Norm) ──────────────────────────────────────────

template <typename T>
int XpuSplitRopeNeox(xdnn::Context* ctx, const T* qkv, const T* cos_sin_cache, const int64_t* positions, T* q_out,
                     T* k_out, T* v_out, int64_t num_tokens, int64_t max_seqlen, int64_t head_num, int64_t kv_head_num,
                     int64_t head_dim, int64_t rotary_dim) {
  return infer_ops::split_rotary_embedding<xdnn_t<T>, xdnn_t<T>, int64_t>(
      ctx, xcast(qkv), xcast(cos_sin_cache), positions, xcast_m(q_out), xcast_m(k_out), xcast_m(v_out), num_tokens,
      max_seqlen, head_num, kv_head_num, head_dim, rotary_dim,
      /*is_neox=*/true);
}

template int XpuSplitRopeNeox<float16>(xdnn::Context*, const float16*, const float16*, const int64_t*, float16*,
                                       float16*, float16*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
template int XpuSplitRopeNeox<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, const int64_t*, bfloat16*,
                                        bfloat16*, bfloat16*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

// ── Flash Attention Context ───────────────────────────────────────────────────

// Extend / prefix-cache contract (EAGLE3 draft draft_step=0, q_seq_len != kv_seq_len):
// When flash_attention_context_vllm runs with a block_table, q = the new tokens and kv = cached prefix
// (in the paged pool) + new tokens. Our callers pass the NEW-token cumsum in qlod and the FULL
// (prefix+new) cumsum in kvlod; the xfa kernel derives per-seq prefix = kvlod-qlod, reads that prefix
// from k_cache/v_cache via block_table (non-causal) and fuses it with the inline new k/v (causal). The
// only extra signal it needs is prefill_len = max new-q length, which tells it how to tile the new
// (prefill) stage. This matches the sibling KsanaLLM extend layer, which links the same xfa build and
// likewise passes kvlod = qlod+cachelod (full) with prefill_len = max_seq_q.

template <typename T, typename TCACHE, typename TID>
int XpuFlashAttentionContext(xdnn::Context* ctx, const T* q, const T* k, const T* v, const TCACHE* k_cache,
                             const TCACHE* v_cache, T* output, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                             int64_t max_seq_cache, int64_t head_num, int64_t kv_head_num, int64_t head_dim,
                             bool is_causal, float softmax_scale, const TID* qlod, int qlod_len, const TID* kvlod,
                             int kvlod_len, const TID* cachelod, int cachelod_len, const TID* block_table,
                             int64_t block_size, int64_t max_blocks_per_seq, const TID* qlod_device,
                             const TID* kvlod_device) {
  using xfa_t = xdnn_t<T>;
  using xfa_cache_t = xdnn_t<TCACHE>;

  // Passing the pre-uploaded device lod (qlod_device/kvlod_device) lets VectorParam::to_xpu()
  // skip its per-forward H2D copy; nullptr falls back to the legacy in-kernel H2D path.
  xdnn::VectorParam<TID> qlod_param = {qlod, qlod_len, const_cast<TID*>(qlod_device)};
  xdnn::VectorParam<TID> kvlod_param = {kvlod, kvlod_len, const_cast<TID*>(kvlod_device)};
  // Extend / prefix-cache: block_table set => qlod is the NEW-token lod, kvlod is the FULL (prefix+new)
  // lod. The kernel derives per-seq prefix = kvlod-qlod, reads that prefix from k_cache/v_cache via
  // block_table (non-causal), fuses with the new k/v (causal). prefill_len = max new-q length tells the
  // kernel how to tile the new (prefill) stage. Pure prefill (block_table==nullptr) keeps prefill_len=-1
  // and kvlod==qlod — byte-identical to the pre-extend call.
  int64_t prefill_len = (block_table != nullptr) ? max_seq_q : -1;
  std::vector<int64_t> mask_bias_shape = {};
  std::vector<int64_t> alibi_slopes_shape = {};
  int64_t vo_head_dim = head_dim;

  // Compute q_maxptr via xdnn::findmax (matches xsglang klx_attention_extend.cc reference).
  // The buffer is reused per (Context, slot) — see AcquireAttnMaxPtr.
  float* q_maxptr_dev = AcquireAttnMaxPtr(ctx, /*slot=*/0);
  int64_t total_tokens_q = (qlod != nullptr && qlod_len >= 2) ? qlod[qlod_len - 1] : (batch_num * max_seq_q);
  int64_t q_total_elems = total_tokens_q * head_num * head_dim;
  if (q_maxptr_dev != nullptr &&
      xdnn::findmax<xfa_t>(ctx, reinterpret_cast<const xfa_t*>(q), q_maxptr_dev, q_total_elems) != 0) {
    q_maxptr_dev = nullptr;  // fall back to the no-maxptr path
  }

  // Template args: <T_Q, T_KV, T_KV_C, T_BIAS, T_O, T_GEMM0, T_GEMM1, T_EW, TID, quant_mode>
  // fp16 variant: all-fp16 (verified working).
  int ret = xfa::flash_attention_context_vllm<xfa_t, xfa_t, xfa_cache_t, xfa_t, xfa_t, xfa_t, xfa_t, xfa_t, TID, 0>(
      ctx, reinterpret_cast<const xfa_t*>(q), reinterpret_cast<const xfa_t*>(k), reinterpret_cast<const xfa_t*>(v),
      /*mask_bias=*/nullptr, reinterpret_cast<xfa_t*>(output), batch_num, max_seq_q, max_seq_kv, head_num, head_dim,
      kv_head_num,
      /*alibi_slopes=*/nullptr, qlod_param, kvlod_param, mask_bias_shape, alibi_slopes_shape, is_causal,
      /*is_qkv_fusion=*/false,
      /*qkv_layout=*/0x0010,  // ATTN_BLHD
      /*vsl_type=*/0x10,      // ATTN_LVSL：按 qlod/kvlod 划界的 packed 变长输入
      /*q_maxptr=*/q_maxptr_dev, /*k_maxptr=*/nullptr, /*v_maxptr=*/nullptr, /*o_maxptr=*/nullptr, vo_head_dim,
      reinterpret_cast<const xfa_cache_t*>(k_cache), reinterpret_cast<const xfa_cache_t*>(v_cache),
      /*k_cache_maxptr=*/nullptr, /*v_cache_maxptr=*/nullptr, block_size, max_blocks_per_seq, prefill_len, block_table,
      softmax_scale, /*swa_left_size=*/-1, /*swa_right_size=*/-1,
      /*softmax_lse=*/nullptr, /*unpadded_lse=*/false, /*attn_sink=*/nullptr);

  return ret;
}

template int XpuFlashAttentionContext<float16, float16, int32_t>(
    xdnn::Context*, const float16*, const float16*, const float16*, const float16*, const float16*, float16*, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, float, const int32_t*, int, const int32_t*, int,
    const int32_t*, int, const int32_t*, int64_t, int64_t, const int32_t*, const int32_t*);

// bf16: align with xsglang FA_CONTEXT<bfloat16> — T_BIAS=float, T_GEMM0/1=float, T_EW=float
// (full fp32 accumulator; "tfloat32 miss accuracy in xhpc0204" per xsglang comment).
template <>
int XpuFlashAttentionContext<bfloat16, bfloat16, int32_t>(
    xdnn::Context* ctx, const bfloat16* q, const bfloat16* k, const bfloat16* v, const bfloat16* k_cache,
    const bfloat16* v_cache, bfloat16* output, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
    int64_t max_seq_cache, int64_t head_num, int64_t kv_head_num, int64_t head_dim, bool is_causal, float softmax_scale,
    const int32_t* qlod, int qlod_len, const int32_t* kvlod, int kvlod_len, const int32_t* /*cachelod*/,
    int /*cachelod_len*/, const int32_t* block_table, int64_t block_size, int64_t max_blocks_per_seq,
    const int32_t* qlod_device, const int32_t* kvlod_device) {
  // Passing the pre-uploaded device lod lets VectorParam::to_xpu() skip its per-forward H2D copy.
  xdnn::VectorParam<int32_t> qlod_param = {qlod, qlod_len, const_cast<int32_t*>(qlod_device)};
  xdnn::VectorParam<int32_t> kvlod_param = {kvlod, kvlod_len, const_cast<int32_t*>(kvlod_device)};
  // Extend / prefix-cache: block_table set => qlod is NEW-token lod, kvlod is FULL (prefix+new) lod; the
  // kernel derives prefix=kvlod-qlod and reads it from cache via block_table. prefill_len = max new-q
  // length. Pure prefill keeps kvlod==qlod and prefill_len=-1 (see fp16 path for the full rationale).
  int64_t prefill_len = (block_table != nullptr) ? max_seq_q : -1;
  std::vector<int64_t> mask_bias_shape = {};
  std::vector<int64_t> alibi_slopes_shape = {};
  int64_t vo_head_dim = head_dim;

  // Reused per (Context, slot) — see AcquireAttnMaxPtr.
  float* q_maxptr_dev = AcquireAttnMaxPtr(ctx, /*slot=*/0);
  int64_t total_tokens_q = (qlod != nullptr && qlod_len >= 2) ? qlod[qlod_len - 1] : (batch_num * max_seq_q);
  int64_t q_total_elems = total_tokens_q * head_num * head_dim;
  if (q_maxptr_dev != nullptr && xdnn::findmax<xdnn_bf16>(ctx, xcast(q), q_maxptr_dev, q_total_elems) != 0) {
    q_maxptr_dev = nullptr;  // fall back to the no-maxptr path
  }

  int ret = xfa::flash_attention_context_vllm<xdnn_bf16, xdnn_bf16, xdnn_bf16, float, xdnn_bf16, float, float, float,
                                              int32_t, 0>(
      ctx, xcast(q), xcast(k), xcast(v),
      /*mask_bias=*/nullptr, xcast_m(output), batch_num, max_seq_q, max_seq_kv, head_num, head_dim, kv_head_num,
      /*alibi_slopes=*/nullptr, qlod_param, kvlod_param, mask_bias_shape, alibi_slopes_shape, is_causal,
      /*is_qkv_fusion=*/false,
      /*qkv_layout=*/0x0010, /*vsl_type=*/0x10,  // ATTN_LVSL：按 qlod/kvlod 划界的 packed 变长输入
      /*q_maxptr=*/q_maxptr_dev, nullptr, nullptr, nullptr, vo_head_dim, xcast(k_cache), xcast(v_cache), nullptr,
      nullptr, block_size, max_blocks_per_seq, prefill_len, block_table, softmax_scale, /*swa_left_size=*/-1,
      /*swa_right_size=*/-1,
      /*softmax_lse=*/nullptr, /*unpadded_lse=*/false, /*attn_sink=*/nullptr);

  (void)max_seq_cache;
  return ret;
}

// fp32 stub: DISPATCH_BY_DTYPE_AND_KVTYPE expands TYPE_FP32 unconditionally; never called at runtime.
template <>
int XpuFlashAttentionContext<float, float, int32_t>(xdnn::Context*, const float*, const float*, const float*,
                                                    const float*, const float*, float*, int64_t, int64_t, int64_t,
                                                    int64_t, int64_t, int64_t, int64_t, bool, float, const int32_t*,
                                                    int, const int32_t*, int, const int32_t*, int, const int32_t*,
                                                    int64_t, int64_t, const int32_t*, const int32_t*) {
  KLLM_LOG_ERROR << "XpuFlashAttentionContext<float>: fp32 attention not supported on Kunlun";
  return -1;
}

// ── KV Cache Scatter ──────────────────────────────────────────────────────────

// NOTE ON THE SLOT-MAPPING INDEX TYPE — do NOT "align" this with xsglang.
//
// xsglang instantiates reshape_and_cache<bfloat16, long> while we use
// reshape_and_cache<bfloat16, int32_t>. A trace comparison of the two on the
// same workload shows the int32_t instantiation is dramatically faster:
//
//   ksana    reshape_and_cache<bfloat16, int>   28043 calls /   30.3ms  (1.08us avg)
//   xsglang  reshape_and_cache<bfloat16, long>  20520 calls / 5761.5ms  (280.77us avg)
//
// i.e. ~260x faster per call, and the single largest win we hold over xsglang.
// The int64_t instantiation appears to miss the vectorised scatter path.
//
// int32_t is also safe for addressing: slot ids are bounded by
// num_blocks * block_size (total KV slots), far below INT32_MAX for any
// configuration we can actually allocate on device.
template <typename T>
int XpuReshapeCachedKV(xdnn::Context* ctx, const T* k, const T* v, T* k_cache, T* v_cache, int32_t* slot_mapping,
                       int64_t num_tokens, int64_t num_blocks, int64_t num_heads, int64_t head_size,
                       int64_t block_size) {
  KLLM_LOG_DEBUG << "XpuReshapeCachedKV: tokens=" << num_tokens << " blocks=" << num_blocks << " heads=" << num_heads
                 << " head_size=" << head_size << " block_size=" << block_size;
  int ret = infer_ops::reshape_and_cache<xdnn_t<T>, int32_t>(
      ctx, reinterpret_cast<const xdnn_t<T>*>(k), reinterpret_cast<const xdnn_t<T>*>(v),
      reinterpret_cast<xdnn_t<T>*>(k_cache), reinterpret_cast<xdnn_t<T>*>(v_cache), slot_mapping, num_tokens,
      num_blocks, num_heads,
      /*k_head_size=*/head_size, /*v_head_size=*/head_size, block_size);
  KLLM_LOG_DEBUG << "XpuReshapeCachedKV returned: " << ret;
  return ret;
}

template int XpuReshapeCachedKV<float16>(xdnn::Context*, const float16*, const float16*, float16*, float16*, int32_t*,
                                         int64_t, int64_t, int64_t, int64_t, int64_t);
template int XpuReshapeCachedKV<bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, bfloat16*, bfloat16*,
                                          int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t);

// fp32 stub: reachable only via DISPATCH_BY_DTYPE_AND_KVTYPE TYPE_FP32 branch (never at runtime).
template <>
int XpuReshapeCachedKV<float>(xdnn::Context*, const float*, const float*, float*, float*, int32_t*, int64_t, int64_t,
                              int64_t, int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuReshapeCachedKV<float>: fp32 KV cache not supported on Kunlun";
  return -1;
}

// ── Paged Attention ───────────────────────────────────────────────────────────

// Per-T trait for xfa::paged_attention template args.
// fp16: all-fp16 variant (verified working).
// bf16: align with xsglang FA_DECODE<bfloat16> — TL/TGEMM=float (full fp32 accumulator).
template <typename T>
struct PagedAttnTrait {
  using TQ = xdnn_t<T>;
  using TKV = xdnn_t<T>;
  using TO = xdnn_t<T>;
  using TL = xdnn_t<T>;
  using TGEMM0 = xdnn_t<T>;
  using TGEMM1 = xdnn_t<T>;
  using TEW = xdnn_t<T>;
};
template <>
struct PagedAttnTrait<bfloat16> {
  using TQ = xdnn_bf16;
  using TKV = xdnn_bf16;
  using TO = xdnn_bf16;
  using TL = float;
  using TGEMM0 = float;
  using TGEMM1 = float;
  using TEW = float;
};

// KUNLUN kernel标准输入：构造包含host和device tensor的xdnn::VectorParam。
// xfa::paged_attention较为特殊：对齐vllm算子输入，所以可以只接受device tensor，kernel内不会H2D拷贝。
template <typename T, typename TID>
int XpuPagedAttention(xdnn::Context* ctx, T* output, const T* query, const T* k_cache, const T* v_cache,
                      int64_t num_kv_heads, float scale, const TID* block_table, const TID* context_len,
                      int64_t block_size, int64_t max_context_len, int64_t batch_num, int64_t head_num,
                      int64_t head_dim, int64_t max_num_blocks_per_seq) {
  KLLM_LOG_DEBUG << "XpuPagedAttention: batch=" << batch_num << " heads=" << head_num << " kv_heads=" << num_kv_heads
                 << " head_dim=" << head_dim << " block_size=" << block_size << " max_ctx=" << max_context_len
                 << " max_blocks=" << max_num_blocks_per_seq;

  using Tr = PagedAttnTrait<T>;
  using xfa_t = xdnn_t<T>;
  int ret = xfa::paged_attention<typename Tr::TQ, typename Tr::TKV, typename Tr::TO, typename Tr::TL,
                                 typename Tr::TGEMM0, typename Tr::TGEMM1, typename Tr::TEW, TID, 0>(
      ctx, reinterpret_cast<xfa_t*>(output), reinterpret_cast<const xfa_t*>(query),
      reinterpret_cast<const xfa_t*>(k_cache), reinterpret_cast<const xfa_t*>(v_cache), num_kv_heads, scale,
      block_table, context_len, block_size, max_context_len,
      /*alibi_slopes=*/nullptr, batch_num, head_num, head_dim, max_num_blocks_per_seq);
  KLLM_LOG_DEBUG << "XpuPagedAttention returned: " << ret;
  return ret;
}

template int XpuPagedAttention<float16, int32_t>(xdnn::Context*, float16*, const float16*, const float16*,
                                                 const float16*, int64_t, float, const int32_t*, const int32_t*,
                                                 int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

template int XpuPagedAttention<bfloat16, int32_t>(xdnn::Context*, bfloat16*, const bfloat16*, const bfloat16*,
                                                  const bfloat16*, int64_t, float, const int32_t*, const int32_t*,
                                                  int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

// fp32 stub: DISPATCH_BY_DTYPE_AND_KVTYPE expands TYPE_FP32; never called at runtime.
template <>
int XpuPagedAttention<float, int32_t>(xdnn::Context*, float*, const float*, const float*, const float*, int64_t, float,
                                      const int32_t*, const int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                      int64_t) {
  KLLM_LOG_ERROR << "XpuPagedAttention<float>: fp32 attention not supported on Kunlun";
  return -1;
}

// ── MLA: dpsk_prefill_rotary_embedding ───────────────────────────────────────

template <typename T, typename TR, typename TID>
int XpuDpskPrefillRotaryEmbedding(xdnn::Context* ctx, const T* kv, const TR* rotary_pos_emb, T* q, T* latent_cache,
                                  T* k, T* v, const TID* positions, int64_t q_head_num, int64_t kv_head_num,
                                  int64_t q_head_dim, int64_t kv_head_dim, int64_t latent_cache_dim, int64_t rot_dim,
                                  int64_t num_tokens) {
  using xfa_t = xdnn_t<T>;
  using xfa_tr = xdnn_t<TR>;
  using xfa_tid = TID;
  xdnn::ctx_guard guard(ctx);
  // TC template param: use same type as TR (cos_sin cache type)
  return infer_ops::dpsk_prefill_rotary_embedding<xfa_t, xfa_tr, xfa_tr, xfa_tid>(
      ctx, reinterpret_cast<const xfa_t*>(kv), reinterpret_cast<const xfa_tr*>(rotary_pos_emb),
      reinterpret_cast<xfa_t*>(q), reinterpret_cast<xfa_t*>(latent_cache), reinterpret_cast<xfa_t*>(k),
      reinterpret_cast<xfa_t*>(v), positions, q_head_num, kv_head_num, q_head_dim, kv_head_dim, latent_cache_dim,
      rot_dim, num_tokens);
}

template int XpuDpskPrefillRotaryEmbedding<float16, float, int64_t>(xdnn::Context*, const float16*, const float*,
                                                                    float16*, float16*, float16*, float16*,
                                                                    const int64_t*, int64_t, int64_t, int64_t, int64_t,
                                                                    int64_t, int64_t, int64_t);
template int XpuDpskPrefillRotaryEmbedding<bfloat16, float, int64_t>(xdnn::Context*, const bfloat16*, const float*,
                                                                     bfloat16*, bfloat16*, bfloat16*, bfloat16*,
                                                                     const int64_t*, int64_t, int64_t, int64_t, int64_t,
                                                                     int64_t, int64_t, int64_t);

// ── MLA: dpsk_decode_rotary_embedding ────────────────────────────────────────

template <typename T, typename TR, typename TID>
int XpuDpskDecodeRotaryEmbedding(xdnn::Context* ctx, T* query, T* key, const TR* rotary_pos_emb, const TID* positions,
                                 int64_t max_seq_len, int64_t rot_dim, int64_t query_stride, int64_t key_stride,
                                 int64_t query_offset, int64_t key_offset, int64_t num_heads, int64_t num_kv_heads,
                                 int64_t num_tokens) {
  using xfa_t = xdnn_t<T>;
  using xfa_tr = xdnn_t<TR>;
  xdnn::ctx_guard guard(ctx);
  // TC = TR, TK = T (same key type as query)
  return infer_ops::dpsk_decode_rotary_embedding<xfa_t, xfa_tr, TID, xfa_tr, xfa_t>(
      ctx, reinterpret_cast<xfa_t*>(query), reinterpret_cast<xfa_t*>(key),
      reinterpret_cast<const xfa_tr*>(rotary_pos_emb), positions, max_seq_len, rot_dim, query_stride, key_stride,
      query_offset, key_offset, num_heads, num_kv_heads, num_tokens);
}

template int XpuDpskDecodeRotaryEmbedding<float16, float, int64_t>(xdnn::Context*, float16*, float16*, const float*,
                                                                   const int64_t*, int64_t, int64_t, int64_t, int64_t,
                                                                   int64_t, int64_t, int64_t, int64_t, int64_t);
template int XpuDpskDecodeRotaryEmbedding<bfloat16, float, int64_t>(xdnn::Context*, bfloat16*, bfloat16*, const float*,
                                                                    const int64_t*, int64_t, int64_t, int64_t, int64_t,
                                                                    int64_t, int64_t, int64_t, int64_t, int64_t);

// ── MLA: dpsk_decode_rotary_embedding_v2 (mixed dtype) ───────────────────────

template <typename T_IN, typename T_OUT, typename TR, typename TID>
int XpuDpskDecodeRotaryEmbeddingV2(xdnn::Context* ctx, const T_IN* query_in, T_OUT* query_out, T_IN* key_inplace,
                                   const TR* rotary_pos_emb, const TID* positions, int64_t max_seq_len,
                                   int64_t rope_dim, int64_t nope_dim, int64_t kv_lora_rank, int64_t num_heads,
                                   int64_t num_kv_heads, int64_t num_of_tokens) {
  using xin_t = xdnn_t<T_IN>;
  using xout_t = xdnn_t<T_OUT>;
  using xr_t = xdnn_t<TR>;
  xdnn::ctx_guard guard(ctx);
  // query out-of-place (xin_t → xout_t), key in-place (xin_t → xin_t).
  return infer_ops::dpsk_decode_rotary_embedding_v2<xin_t, xout_t, xr_t, TID>(
      ctx, reinterpret_cast<const xin_t*>(query_in), reinterpret_cast<xout_t*>(query_out),
      reinterpret_cast<xin_t*>(key_inplace), reinterpret_cast<const xr_t*>(rotary_pos_emb), positions, max_seq_len,
      rope_dim, nope_dim, kv_lora_rank, num_heads, num_kv_heads, num_of_tokens);
}

template int XpuDpskDecodeRotaryEmbeddingV2<bfloat16, xbfloat16_t, float, int64_t>(xdnn::Context*, const bfloat16*,
                                                                                   xbfloat16_t*, bfloat16*,
                                                                                   const float*, const int64_t*,
                                                                                   int64_t, int64_t, int64_t, int64_t,
                                                                                   int64_t, int64_t, int64_t);

// ── xbfloat16 ("fast bf16") cast helpers ─────────────────────────────────────
// Both wrap xdnn::init_te (baidu::xpu::api::init_te<TX, TY>), in-place.

template <typename T_IN, typename T_OUT>
int XpuBf16ToXbf16(xdnn::Context* ctx, const T_IN* in, T_OUT* out, int64_t len) {
  return xdnn::init_te<xdnn_t<T_IN>, xdnn_t<T_OUT>>(ctx, xcast(in), xcast_m(out), len);
}

template <typename T_IN, typename T_OUT>
int XpuXbf16ToBf16(xdnn::Context* ctx, const T_IN* in, T_OUT* out, int64_t len) {
  return xdnn::init_te<xdnn_t<T_IN>, xdnn_t<T_OUT>>(ctx, xcast(in), xcast_m(out), len);
}

template int XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xdnn::Context*, const bfloat16*, xbfloat16_t*, int64_t);
template int XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xdnn::Context*, const xbfloat16_t*, bfloat16*, int64_t);

// ── MLA: KV Cache Write ──────────────────────────────────────────────────────

extern "C" int launch_sparse_mla_store_kernel(const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                                              const int32_t* seq_lens, int64_t batch, int64_t num_blocks,
                                              int64_t table_cols, int64_t block_token_num, int64_t kv_lora_rank,
                                              int64_t block_stride_elems, void* stream);

int XpuMlaStorePackedKv(xdnn::Context* ctx, const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                        const int32_t* seq_lens, int64_t batch, int64_t num_blocks, int64_t table_cols,
                        int64_t block_token_num, int64_t kv_lora_rank, int64_t block_stride_elems) {
  if (ctx == nullptr || packed == nullptr || cache == nullptr || block_table == nullptr || seq_lens == nullptr ||
      batch <= 0 || num_blocks <= 0 || table_cols <= 0 || block_token_num <= 0 || kv_lora_rank <= 0 ||
      block_stride_elems < block_token_num * kv_lora_rank) {
    return -1;
  }
  return launch_sparse_mla_store_kernel(packed, cache, block_table, seq_lens, batch, num_blocks, table_cols,
                                        block_token_num, kv_lora_rank, block_stride_elems, ctx->xpu_stream);
}

extern "C" int launch_sparse_mla_store_chain_kernel(const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                                                    const int32_t* seq_lens, int64_t tokens_per_seq, int64_t batch,
                                                    int64_t num_blocks, int64_t table_cols, int64_t block_token_num,
                                                    int64_t kv_lora_rank, int64_t block_stride_elems, void* stream);

int XpuMlaStoreChainKv(xdnn::Context* ctx, const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                       const int32_t* seq_lens, int64_t tokens_per_seq, int64_t batch, int64_t num_blocks,
                       int64_t table_cols, int64_t block_token_num, int64_t kv_lora_rank, int64_t block_stride_elems) {
  return launch_sparse_mla_store_chain_kernel(packed, cache, block_table, seq_lens, tokens_per_seq, batch, num_blocks,
                                              table_cols, block_token_num, kv_lora_rank, block_stride_elems,
                                              ctx->xpu_stream);
}

extern "C" int launch_sparse_mla_prefill_store_kernel(const uint16_t* packed, uint16_t* cache,
                                                      const int32_t* block_table, const int32_t* qlod, int64_t tokens,
                                                      int64_t batch, int64_t num_blocks, int64_t table_cols,
                                                      int64_t block_tokens, int64_t width, int64_t block_stride,
                                                      void* stream);

extern "C" int launch_sparse_mla_prefill_store_prefix_kernel(const uint16_t* packed, uint16_t* cache,
                                                             const int32_t* block_table, const int32_t* qlod,
                                                             int64_t tokens, int64_t batch, int64_t num_blocks,
                                                             int64_t table_cols, int64_t block_tokens, int64_t width,
                                                             int64_t block_stride, const uint64_t* prefix_lod,
                                                             void* stream);

int XpuMlaStorePrefillKv(xdnn::Context* ctx, const uint16_t* packed, uint16_t* cache, const int32_t* block_table,
                         const int32_t* qlod, int64_t tokens, int64_t batch, int64_t num_blocks, int64_t table_cols,
                         int64_t block_token_num, int64_t kv_lora_rank, int64_t block_stride_elems,
                         const uint64_t* prefix_lod) {
  if (ctx == nullptr || packed == nullptr || cache == nullptr || block_table == nullptr || qlod == nullptr ||
      tokens <= 0 || batch <= 0 || num_blocks <= 0 || table_cols <= 0 || block_token_num <= 0 || kv_lora_rank <= 0 ||
      block_stride_elems / block_token_num < kv_lora_rank) {
    return -1;
  }
  // Whole-step sanity bound only: a row needs ceil(len / block_token_num) pages,
  // so batch * table_cols blocks covers the step. A single over-long request still
  // gets past this, and the kernel then skips that row silently (page >= table_cols
  // -> continue); the per-request check that rejects it lives in StorePackedKv,
  // which has the host LoD.
  if (tokens > batch * table_cols * block_token_num) {
    return -1;
  }
  if (prefix_lod == nullptr) {
    return launch_sparse_mla_prefill_store_kernel(packed, cache, block_table, qlod, tokens, batch, num_blocks,
                                                  table_cols, block_token_num, kv_lora_rank, block_stride_elems,
                                                  ctx->xpu_stream);
  }
  return launch_sparse_mla_prefill_store_prefix_kernel(packed, cache, block_table, qlod, tokens, batch, num_blocks,
                                                       table_cols, block_token_num, kv_lora_rank, block_stride_elems,
                                                       prefix_lod, ctx->xpu_stream);
}

extern "C" int launch_glm5_int8_prefill_loc_kernel(int32_t* loc, const int32_t* block_table, const int32_t* qlod,
                                                   const uint64_t* prefix_lod, int64_t tokens, int64_t batch,
                                                   int64_t num_blocks, int64_t table_cols, int64_t block_tokens,
                                                   void* stream);
extern "C" int launch_glm5_int8_decode_loc_kernel(int32_t* loc, const int32_t* block_table, const int32_t* seq_lens,
                                                  int64_t batch, int64_t num_blocks, int64_t table_cols,
                                                  int64_t block_tokens, void* stream);
extern "C" int launch_glm5_int8_paged_indices_kernel(const int32_t* local, int32_t* physical,
                                                     const int32_t* block_table, const int32_t* qlod,
                                                     const int32_t* kvlod, int64_t queries, int64_t width,
                                                     int64_t out_width, int64_t batch, int64_t table_cols,
                                                     int64_t block_tokens, int64_t num_blocks, void* stream);
extern "C" int launch_glm5_int8_dequant_gather_kernel(const int8_t* cache, uint16_t* dense, const int32_t* block_table,
                                                      const int32_t* kvlod, int64_t batch, int64_t table_cols,
                                                      int64_t block_tokens, int64_t num_blocks, int64_t kv_lora,
                                                      void* stream);
extern "C" int launch_glm5_int8_expand_slots_kernel(int32_t* slots, const int32_t* block_table, const int32_t* kvlod,
                                                    int64_t batch, int64_t num_cols, int64_t table_cols,
                                                    int64_t block_tokens, int64_t num_blocks, void* stream);
extern "C" int launch_glm5_int8_fold_slots_kernel(const int32_t* in, int32_t* out, int64_t rows, int64_t in_width,
                                                  int64_t out_width, int64_t num_slots, void* stream);
extern "C" int launch_glm5_int8_zero_bytes_kernel(uint8_t* dst, int64_t bytes, void* stream);
extern "C" int launch_sparse_mla_global_indices_kernel(const int32_t* local, int32_t* global, const int32_t* qlod,
                                                       const int32_t* kvlod, int64_t queries, int64_t width,
                                                       int64_t batch, void* stream);

int XpuGlm5Int8PrefillLoc(void* stream, int32_t* loc, const int32_t* block_table, const int32_t* qlod,
                          const uint64_t* prefix_lod, int64_t tokens, int64_t batch, int64_t num_blocks,
                          int64_t table_cols, int64_t block_tokens) {
  if (loc == nullptr || block_table == nullptr || qlod == nullptr || tokens <= 0 || batch <= 0 || num_blocks <= 1 ||
      block_tokens <= 0) {
    return -1;
  }
  return launch_glm5_int8_prefill_loc_kernel(loc, block_table, qlod, prefix_lod, tokens, batch, num_blocks, table_cols,
                                             block_tokens, stream);
}

int XpuGlm5Int8DecodeLoc(void* stream, int32_t* loc, const int32_t* block_table, const int32_t* seq_lens, int64_t batch,
                         int64_t num_blocks, int64_t table_cols, int64_t block_tokens) {
  if (loc == nullptr || block_table == nullptr || seq_lens == nullptr || batch <= 0 || num_blocks <= 1 ||
      block_tokens <= 0) {
    return -1;
  }
  return launch_glm5_int8_decode_loc_kernel(loc, block_table, seq_lens, batch, num_blocks, table_cols, block_tokens,
                                            stream);
}

int XpuGlm5Int8PagedIndices(void* stream, const int32_t* local, int32_t* physical, const int32_t* block_table,
                            const int32_t* qlod, const int32_t* kvlod, int64_t queries, int64_t width, int64_t batch,
                            int64_t table_cols, int64_t block_tokens, int64_t num_blocks, int64_t out_width) {
  if (local == nullptr || physical == nullptr || local == physical || block_table == nullptr || qlod == nullptr ||
      kvlod == nullptr || queries <= 0 || width <= 0 || batch <= 0 || num_blocks <= 1 || block_tokens <= 0) {
    return -1;
  }
  if (out_width == 0) out_width = width;
  // Never widen a caller-supplied width: the caller sized `physical` with it.
  if (out_width < width) return -1;
  return launch_glm5_int8_paged_indices_kernel(local, physical, block_table, qlod, kvlod, queries, width, out_width,
                                               batch, table_cols, block_tokens, num_blocks, stream);
}

int XpuGlm5Int8DequantGather(void* stream, const int8_t* cache, uint16_t* dense, const int32_t* block_table,
                             const int32_t* kvlod, int64_t batch, int64_t table_cols, int64_t block_tokens,
                             int64_t num_blocks, int64_t kv_lora) {
  if (cache == nullptr || dense == nullptr || block_table == nullptr || kvlod == nullptr || batch <= 0 ||
      kv_lora <= 0 || kv_lora % 128 != 0 || num_blocks <= 1 || block_tokens <= 0) {
    return -1;
  }
  return launch_glm5_int8_dequant_gather_kernel(cache, dense, block_table, kvlod, batch, table_cols, block_tokens,
                                                num_blocks, kv_lora, stream);
}

int XpuGlm5Int8FoldSlots(void* stream, const int32_t* in, int32_t* out, int64_t rows, int64_t in_width,
                         int64_t out_width, int64_t num_slots) {
  if (in == nullptr || out == nullptr || rows <= 0 || in_width <= 0 || out_width < in_width || num_slots <= 0) {
    return -1;
  }
  return launch_glm5_int8_fold_slots_kernel(in, out, rows, in_width, out_width, num_slots, stream);
}

int XpuMlaGlobalIndices(void* stream, const int32_t* local, int32_t* global, const int32_t* qlod, const int32_t* kvlod,
                        int64_t queries, int64_t width, int64_t batch) {
  if (local == nullptr || global == nullptr || local == global || qlod == nullptr || kvlod == nullptr || queries <= 0 ||
      width <= 0 || batch <= 0) {
    return -1;
  }
  return launch_sparse_mla_global_indices_kernel(local, global, qlod, kvlod, queries, width, batch, stream);
}

template <typename T, typename TCACHE>
int XpuMlaReshapeCachedKV(xdnn::Context* ctx, const T* kv_data, TCACHE* kv_cache, int32_t* slot_mapping,
                          int64_t num_tokens, int64_t num_blocks, int64_t kv_cache_dim, int64_t block_size) {
  // MLA stores compressed [latent|k_pe] as a single head: num_heads=1, k_head_size=kv_cache_dim, v=nullptr.
  // Align with xsglang: v_head_size = kv_cache_dim, block_size = 1.
  (void)block_size;
  using xin_t = xdnn_t<T>;
  using xcache_t = xdnn_t<TCACHE>;
  if constexpr (std::is_same<xin_t, xcache_t>::value) {
    // Same dtype (bf16→bf16 / xbf16→xbf16 / fp16→fp16): direct copy.
    const xcache_t* v_null = nullptr;
    xcache_t* v_cache_null = nullptr;
    return infer_ops::reshape_and_cache<xcache_t, int32_t>(
        ctx, reinterpret_cast<const xcache_t*>(kv_data), /*v=*/v_null, reinterpret_cast<xcache_t*>(kv_cache),
        /*v_cache=*/v_cache_null, slot_mapping, num_tokens, num_blocks, /*num_heads=*/1,
        /*k_head_size=*/kv_cache_dim, /*v_head_size=*/kv_cache_dim, /*block_size=*/1);
  } else if constexpr (std::is_same<xin_t, xdnn_fp16>::value && std::is_same<xcache_t, xbfloat16_t>::value) {
    // fp16 input → xbf16 cache: the SDK has no reshape_and_cache_cast<fp16, xbf16>, and this
    // combination never actually runs at inference time (only bf16 models enable the xbf16 fast
    // path — see enable_fast_xbfp16_attn_). It only needs to link for the fp16 layer instantiation.
    // fp16 and xbf16 share a 2-byte width and reshape_and_cache is a value-agnostic copy-only
    // scatter, so reinterpret the xbf16 cache as fp16 and do a direct copy — bit-identical and safe.
    //
    // SDK dependency: this instantiation relies on infer_ops::reshape_and_cache<fp16, int32_t>
    // being linked in the SDK binary. If a future SDK upgrade drops that instance, this will fail
    // at link time with an undefined symbol referencing XpuMlaReshapeCachedKV<float16, xbfloat16_t>.
    const xin_t* v_null = nullptr;
    xin_t* v_cache_null = nullptr;
    return infer_ops::reshape_and_cache<xin_t, int32_t>(
        ctx, reinterpret_cast<const xin_t*>(kv_data), /*v=*/v_null, reinterpret_cast<xin_t*>(kv_cache),
        /*v_cache=*/v_cache_null, slot_mapping, num_tokens, num_blocks, /*num_heads=*/1,
        /*k_head_size=*/kv_cache_dim, /*v_head_size=*/kv_cache_dim, /*block_size=*/1);
  } else {
    // Mixed dtype (bf16 input → xbf16 cache): fused cast + write. `if constexpr` keeps the
    // invalid reshape_and_cache_cast<T,T> specialization out of the same-dtype instantiations.
    const xin_t* v_null = nullptr;
    xcache_t* v_cache_null = nullptr;
    return infer_ops::reshape_and_cache_cast<xin_t, xcache_t, int32_t>(
        ctx, reinterpret_cast<const xin_t*>(kv_data), /*v=*/v_null, reinterpret_cast<xcache_t*>(kv_cache),
        /*v_cache=*/v_cache_null, slot_mapping, num_tokens, num_blocks, /*num_heads=*/1,
        /*k_head_size=*/kv_cache_dim, /*v_head_size=*/kv_cache_dim, /*block_size=*/1);
  }
}

template int XpuMlaReshapeCachedKV<float16>(xdnn::Context*, const float16*, float16*, int32_t*, int64_t, int64_t,
                                            int64_t, int64_t);
template int XpuMlaReshapeCachedKV<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, int32_t*, int64_t, int64_t,
                                             int64_t, int64_t);
// xbf16 cache: xbf16 input → direct copy; bf16 input → fused cast+write.
template int XpuMlaReshapeCachedKV<xbfloat16_t>(xdnn::Context*, const xbfloat16_t*, xbfloat16_t*, int32_t*, int64_t,
                                                int64_t, int64_t, int64_t);
// fp16 input → xbf16 cache: copy-only reinterpret (no fp16→xbf16 cast in SDK; only links for the
// fp16 layer instantiation, never runs — xbf16 fast path is bf16-only).
template int XpuMlaReshapeCachedKV<float16, xbfloat16_t>(xdnn::Context*, const float16*, xbfloat16_t*, int32_t*,
                                                         int64_t, int64_t, int64_t, int64_t);
template int XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t>(xdnn::Context*, const bfloat16*, xbfloat16_t*, int32_t*,
                                                          int64_t, int64_t, int64_t, int64_t);

// ── MLA Flash Attention Trait ─────────────────────────────────────────────────
// Encodes per-dtype accumulator configuration for xfa::flash_attention_context_vllm.
// fp16: all-fp16 (TBIAS/TGEMM0/TGEMM1 = xdnn_fp16, TEW = float) via the primary template.
// bf16: fp32 accumulator (TBIAS/TGEMM0/TGEMM1/TEW = float), matching xsglang convention.
// xbf16: all-xbf16 (TBIAS/TGEMM0/TGEMM1 = ::xbfloat16, TEW = float) via the primary
//        template — this is exactly the linked flash_attention_context_vllm<xbf16 x7, float>
//        instance, so no <xbfloat16_t> specialization is needed.
template <typename T>
struct FlashMlaAttnTrait {
  using TQ = xdnn_t<T>;
  using TK = xdnn_t<T>;
  using TV = xdnn_t<T>;
  using TBIAS = xdnn_t<T>;
  using TO = xdnn_t<T>;
  using TGEMM0 = xdnn_t<T>;
  using TGEMM1 = xdnn_t<T>;
  using TEW = float;
};
template <>
struct FlashMlaAttnTrait<bfloat16> {
  using TQ = xdnn_bf16;
  using TK = xdnn_bf16;
  using TV = xdnn_bf16;
  using TBIAS = float;
  using TO = xdnn_bf16;
  using TGEMM0 = float;
  using TGEMM1 = float;
  using TEW = float;
};

// ── MLA: Flash Attention (prefill, with vo_head_dim) ─────────────────────────

template <typename T, typename TID>
int XpuFlashMlaAttention(xdnn::Context* ctx, const T* q, const T* k, const T* v, T* output, int64_t batch_num,
                         int64_t max_seq_q, int64_t max_seq_kv, int64_t head_num, int64_t kv_head_num,
                         int64_t qk_head_dim, int64_t v_head_dim, bool is_causal, float softmax_scale, const TID* qlod,
                         int qlod_len, const TID* kvlod, int kvlod_len, int64_t block_size, const TID* qlod_device,
                         const TID* kvlod_device) {
  using Tr = FlashMlaAttnTrait<T>;
  using xfa_t = xdnn_t<T>;

  xdnn::VectorParam<TID> qlod_param = {qlod, qlod_len, const_cast<TID*>(qlod_device)};
  xdnn::VectorParam<TID> kvlod_param = {kvlod, kvlod_len, const_cast<TID*>(kvlod_device)};
  std::vector<int64_t> mask_bias_shape = {};
  std::vector<int64_t> alibi_slopes_shape = {};

  // Compute q_maxptr and k_maxptr.
  // findmax is only required for float16 and xbfloat16 inputs (matches xsglang
  // klx_attention_extend.cc, which gates on T_EW ∈ {float16, xbfloat16}). xbfloat16 shares
  // float16's 2-byte layout and has no xdnn::findmax instance, so both dispatch through
  // xdnn::findmax<xdnn_fp16>. bfloat16 uses a full fp32 accumulator path and needs no maxptr.
  // Both buffers are reused per (Context, slot) — see AcquireAttnMaxPtr. Slot 0 is q, 1 is k, so
  // the two never share a buffer.
  float* q_maxptr_dev = nullptr;
  float* k_maxptr_dev = nullptr;
  if constexpr (std::is_same<T, float16>::value || std::is_same<T, xbfloat16_t>::value) {
    int64_t total_tokens_q = (qlod != nullptr && qlod_len >= 2) ? qlod[qlod_len - 1] : (batch_num * max_seq_q);
    int64_t q_total_elems = total_tokens_q * head_num * qk_head_dim;
    int64_t total_tokens_kv = (kvlod != nullptr && kvlod_len >= 2) ? kvlod[kvlod_len - 1] : (batch_num * max_seq_kv);
    int64_t k_total_elems = total_tokens_kv * kv_head_num * qk_head_dim;
    q_maxptr_dev = AcquireAttnMaxPtr(ctx, /*slot=*/0);
    if (q_maxptr_dev != nullptr &&
        xdnn::findmax<xdnn_fp16>(ctx, reinterpret_cast<const xdnn_fp16*>(q), q_maxptr_dev, q_total_elems) != 0) {
      q_maxptr_dev = nullptr;  // fall back to the no-maxptr path
    }
    k_maxptr_dev = AcquireAttnMaxPtr(ctx, /*slot=*/1);
    if (k_maxptr_dev != nullptr &&
        xdnn::findmax<xdnn_fp16>(ctx, reinterpret_cast<const xdnn_fp16*>(k), k_maxptr_dev, k_total_elems) != 0) {
      k_maxptr_dev = nullptr;  // fall back to the no-maxptr path
    }
  }

  int ret = xfa::flash_attention_context_vllm<typename Tr::TQ, typename Tr::TK, typename Tr::TV, typename Tr::TBIAS,
                                              typename Tr::TO, typename Tr::TGEMM0, typename Tr::TGEMM1,
                                              typename Tr::TEW, TID, 0>(
      ctx, reinterpret_cast<const xfa_t*>(q), reinterpret_cast<const xfa_t*>(k), reinterpret_cast<const xfa_t*>(v),
      /*mask_bias=*/nullptr, reinterpret_cast<xfa_t*>(output), batch_num, max_seq_q, max_seq_kv, head_num, qk_head_dim,
      kv_head_num,
      /*alibi_slopes=*/nullptr, qlod_param, kvlod_param, mask_bias_shape, alibi_slopes_shape, is_causal,
      /*is_qkv_fusion=*/false,
      /*qkv_layout=*/0x0010,  // ATTN_BLHD
      /*vsl_type=*/0x10,      // ATTN_LVSL
      q_maxptr_dev, k_maxptr_dev, nullptr, nullptr,
      /*vo_head_dim=*/v_head_dim,
      /*k_cache=*/nullptr, /*v_cache=*/nullptr, nullptr, nullptr,
      /*block_size=*/block_size, /*max_blocks_per_seq=*/-1, /*prefill_len=*/-1, /*block_tables=*/nullptr, softmax_scale,
      /*swa_left_size=*/-1, /*swa_right_size=*/-1,
      /*softmax_lse=*/nullptr, /*unpadded_lse=*/false, /*attn_sink=*/nullptr);

  return ret;
}

template int XpuFlashMlaAttention<float16, int32_t>(xdnn::Context*, const float16*, const float16*, const float16*,
                                                    float16*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                    int64_t, bool, float, const int32_t*, int, const int32_t*, int,
                                                    int64_t, const int32_t*, const int32_t*);
template int XpuFlashMlaAttention<bfloat16, int32_t>(xdnn::Context*, const bfloat16*, const bfloat16*, const bfloat16*,
                                                     bfloat16*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                     int64_t, bool, float, const int32_t*, int, const int32_t*, int,
                                                     int64_t, const int32_t*, const int32_t*);
template int XpuFlashMlaAttention<xbfloat16_t, int32_t>(xdnn::Context*, const xbfloat16_t*, const xbfloat16_t*,
                                                        const xbfloat16_t*, xbfloat16_t*, int64_t, int64_t, int64_t,
                                                        int64_t, int64_t, int64_t, int64_t, bool, float, const int32_t*,
                                                        int, const int32_t*, int, int64_t, const int32_t*,
                                                        const int32_t*);

// ── MLA: Paged Attention (decode on compressed cache) ────────────────────────

// ── MLA Paged Attention Trait ────────────────────────────────────────────────
// Differs from PagedAttnTrait: TEW=float for fp16 (matches xsglang speculative_multi_latent_attention).
// xbf16 uses the primary template (all-xbf16 accumulators, TEW=float) — exactly the linked
// speculative_multi_latent_attention<xbf16 x5, float> instance, so no specialization is needed.
template <typename T>
struct MlaPagedAttnTrait {
  using TQ = xdnn_t<T>;
  using TKV = xdnn_t<T>;
  using TO = xdnn_t<T>;
  using TGEMM0 = xdnn_t<T>;
  using TGEMM1 = xdnn_t<T>;
  using TEW = float;  // xfa MLA kernel uses float for element-wise accumulation
};
template <>
struct MlaPagedAttnTrait<bfloat16> {
  using TQ = xdnn_bf16;
  using TKV = xdnn_bf16;
  using TO = xdnn_bf16;
  using TGEMM0 = float;
  using TGEMM1 = float;
  using TEW = float;
};

template <typename T, typename TID>
int XpuPagedMlaAttention(xdnn::Context* ctx, T* output, const T* query, const T* kv_cache, const TID* block_table,
                         const TID* context_len_device, const TID* context_len_host, const TID* valid_batch_host,
                         const TID* valid_batch_device, int64_t batch_num, int64_t q_seq_len, int64_t num_heads,
                         int64_t kv_lora_rank, int64_t qk_rope_head_dim, float scale, int64_t block_size,
                         int64_t max_context_len, int64_t max_num_blocks_per_seq) {
  using Tr = MlaPagedAttnTrait<T>;

  // VectorParam requires both host and device pointers for context_len
  xdnn::VectorParam<TID> seq_lengths = {const_cast<TID*>(context_len_host), batch_num,
                                        const_cast<TID*>(context_len_device)};

  // valid_batch: [0, 1, ..., batch_num-1] prefix sequence, pre-built once per batch in
  // ModelInput::PrepareATBKVCache (host + device mirrors). Passing the device pointer lets
  // VectorParam::to_xpu() skip its per-forward H2D copy — the previous thread_local buffer +
  // nullptr device pointer forced an auto-alloc+copy on every layer forward.
  xdnn::VectorParam<TID> valid_batch = {const_cast<TID*>(valid_batch_host), batch_num,
                                        const_cast<TID*>(valid_batch_device)};

  int ret = xfa::speculative_multi_latent_attention<typename Tr::TQ, typename Tr::TKV, typename Tr::TO,
                                                    typename Tr::TGEMM0, typename Tr::TGEMM1, typename Tr::TEW, TID, 0>(
      ctx, reinterpret_cast<typename Tr::TO*>(output), reinterpret_cast<const typename Tr::TQ*>(query),
      /*kv=*/nullptr, reinterpret_cast<const typename Tr::TKV*>(kv_cache), block_table, seq_lengths, valid_batch,
      batch_num, q_seq_len, max_context_len, num_heads, kv_lora_rank, qk_rope_head_dim,
      /*attn_mask=*/nullptr, scale, block_size, max_num_blocks_per_seq,
      /*max_window_size=*/-1,
      /*q_maxptr=*/nullptr, /*kv_cache_maxptr=*/nullptr, /*o_maxptr=*/nullptr);

  return ret;
}

template int XpuPagedMlaAttention<float16, int32_t>(xdnn::Context*, float16*, const float16*, const float16*,
                                                    const int32_t*, const int32_t*, const int32_t*, const int32_t*,
                                                    const int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t, float,
                                                    int64_t, int64_t, int64_t);
template int XpuPagedMlaAttention<bfloat16, int32_t>(xdnn::Context*, bfloat16*, const bfloat16*, const bfloat16*,
                                                     const int32_t*, const int32_t*, const int32_t*, const int32_t*,
                                                     const int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t, float,
                                                     int64_t, int64_t, int64_t);
template int XpuPagedMlaAttention<xbfloat16_t, int32_t>(xdnn::Context*, xbfloat16_t*, const xbfloat16_t*,
                                                        const xbfloat16_t*, const int32_t*, const int32_t*,
                                                        const int32_t*, const int32_t*, const int32_t*, int64_t,
                                                        int64_t, int64_t, int64_t, int64_t, float, int64_t, int64_t,
                                                        int64_t);

// ── RMSNorm Split Col ────────────────────────────────────────────────────────

template <typename T, typename TW>
int XpuRmsnormSplitCol(xdnn::Context* ctx, const T* input, const TW* weight0, const TW* weight1, T* output_q,
                       T* output_kv, T* output_latent, int64_t rows, int64_t q_dim, int64_t kv_dim, int64_t rot_dim,
                       float eps) {
  int64_t n = q_dim + kv_dim + rot_dim;
  int64_t latent_dim = kv_dim + rot_dim;
  return infer_ops::rmsnorm_split_col<xdnn_t<T>, xdnn_t<TW>>(
      ctx, xcast(input), xcast(weight0), xcast(weight1),
      /*m=*/rows, /*n=*/n, /*weight0_dim=*/q_dim, /*weight1_dim=*/kv_dim,
      /*q=*/xcast_m(output_q), /*k=*/xcast_m(output_kv), /*v=*/xcast_m(output_latent),
      /*q_dim=*/q_dim, /*k_dim=*/kv_dim, /*v_dim=*/latent_dim, eps, /*force_sdnn=*/false);
}

// TW=float variants: retained for fp32 norm weights (e.g. unit tests / legacy paths).
template int XpuRmsnormSplitCol<float16, float>(xdnn::Context*, const float16*, const float*, const float*, float16*,
                                                float16*, float16*, int64_t, int64_t, int64_t, int64_t, float);
template int XpuRmsnormSplitCol<bfloat16, float>(xdnn::Context*, const bfloat16*, const float*, const float*, bfloat16*,
                                                 bfloat16*, bfloat16*, int64_t, int64_t, int64_t, int64_t, float);
// TW=T (16-bit) variants: used by KunlunRmsnormSplitColLayer now that norm weights keep
// their native bf16/fp16 dtype. Backed by infer_ops::rmsnorm_split_col<{float16,bfloat16}, same>.
template int XpuRmsnormSplitCol<float16, float16>(xdnn::Context*, const float16*, const float16*, const float16*,
                                                  float16*, float16*, float16*, int64_t, int64_t, int64_t, int64_t,
                                                  float);
template int XpuRmsnormSplitCol<bfloat16, bfloat16>(xdnn::Context*, const bfloat16*, const bfloat16*, const bfloat16*,
                                                    bfloat16*, bfloat16*, bfloat16*, int64_t, int64_t, int64_t, int64_t,
                                                    float);

// ── MLA Prefix Cache: Gather from paged cache ───────────────────────────────

template <typename T, typename TID>
int XpuGatherMlaCache(xdnn::Context* ctx, const T* kv_cache, T* kv_c_out, T* k_pe_out, int64_t kv_lora_rank,
                      int64_t qk_rope_dim, const TID* seq_lod, int seq_lod_len, const TID* seq_lod_device,
                      const TID* block_table, int64_t block_size, int64_t max_num_blocks_per_seq) {
  using xfa_t = xdnn_t<T>;
  xdnn::VectorParam<TID> seq_lod_param = {const_cast<TID*>(seq_lod), seq_lod_len, const_cast<TID*>(seq_lod_device)};

  return infer_ops::gather_cache<xfa_t, TID>(ctx, reinterpret_cast<const xfa_t*>(kv_cache),
                                             reinterpret_cast<xfa_t*>(kv_c_out), reinterpret_cast<xfa_t*>(k_pe_out),
                                             kv_lora_rank, qk_rope_dim, seq_lod_param, block_table, block_size,
                                             max_num_blocks_per_seq);
}

template int XpuGatherMlaCache<float16, int32_t>(xdnn::Context*, const float16*, float16*, float16*, int64_t, int64_t,
                                                 const int32_t*, int, const int32_t*, const int32_t*, int64_t, int64_t);
template int XpuGatherMlaCache<bfloat16, int32_t>(xdnn::Context*, const bfloat16*, bfloat16*, bfloat16*, int64_t,
                                                  int64_t, const int32_t*, int, const int32_t*, const int32_t*, int64_t,
                                                  int64_t);

// ── MLA Prefix Cache: Flash Attention with LSE ──────────────────────────────

template <typename T, typename TID>
int XpuFlashMlaAttentionWithLse(xdnn::Context* ctx, const T* q, const T* k, const T* v, T* output, float* softmax_lse,
                                bool unpadded_lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv,
                                int64_t head_num, int64_t kv_head_num, int64_t qk_head_dim, int64_t v_head_dim,
                                bool is_causal, float softmax_scale, const TID* qlod, int qlod_len, const TID* kvlod,
                                int kvlod_len, int64_t block_size, const TID* qlod_device, const TID* kvlod_device) {
  using Tr = FlashMlaAttnTrait<T>;
  using xfa_t = xdnn_t<T>;

  xdnn::VectorParam<TID> qlod_param = {qlod, qlod_len, const_cast<TID*>(qlod_device)};
  xdnn::VectorParam<TID> kvlod_param = {kvlod, kvlod_len, const_cast<TID*>(kvlod_device)};
  std::vector<int64_t> mask_bias_shape = {};
  std::vector<int64_t> alibi_slopes_shape = {};

  // Compute q_maxptr and k_maxptr.
  // findmax is only required for float16 and xbfloat16 inputs (matches xsglang
  // klx_attention_extend.cc, which gates on T_EW ∈ {float16, xbfloat16}). xbfloat16 shares
  // float16's 2-byte layout and has no xdnn::findmax instance, so both dispatch through
  // xdnn::findmax<xdnn_fp16>. bfloat16 uses a full fp32 accumulator path and needs no maxptr.
  // Both buffers are reused per (Context, slot) — see AcquireAttnMaxPtr. Slot 0 is q, 1 is k, so
  // the two never share a buffer.
  float* q_maxptr_dev = nullptr;
  float* k_maxptr_dev = nullptr;
  if constexpr (std::is_same<T, float16>::value || std::is_same<T, xbfloat16_t>::value) {
    int64_t total_tokens_q = (qlod != nullptr && qlod_len >= 2) ? qlod[qlod_len - 1] : (batch_num * max_seq_q);
    int64_t q_total_elems = total_tokens_q * head_num * qk_head_dim;
    int64_t total_tokens_kv = (kvlod != nullptr && kvlod_len >= 2) ? kvlod[kvlod_len - 1] : (batch_num * max_seq_kv);
    int64_t k_total_elems = total_tokens_kv * kv_head_num * qk_head_dim;
    q_maxptr_dev = AcquireAttnMaxPtr(ctx, /*slot=*/0);
    if (q_maxptr_dev != nullptr &&
        xdnn::findmax<xdnn_fp16>(ctx, reinterpret_cast<const xdnn_fp16*>(q), q_maxptr_dev, q_total_elems) != 0) {
      q_maxptr_dev = nullptr;  // fall back to the no-maxptr path
    }
    k_maxptr_dev = AcquireAttnMaxPtr(ctx, /*slot=*/1);
    if (k_maxptr_dev != nullptr &&
        xdnn::findmax<xdnn_fp16>(ctx, reinterpret_cast<const xdnn_fp16*>(k), k_maxptr_dev, k_total_elems) != 0) {
      k_maxptr_dev = nullptr;  // fall back to the no-maxptr path
    }
  }

  int ret = xfa::flash_attention_context_vllm<typename Tr::TQ, typename Tr::TK, typename Tr::TV, typename Tr::TBIAS,
                                              typename Tr::TO, typename Tr::TGEMM0, typename Tr::TGEMM1,
                                              typename Tr::TEW, TID, 0>(
      ctx, reinterpret_cast<const xfa_t*>(q), reinterpret_cast<const xfa_t*>(k), reinterpret_cast<const xfa_t*>(v),
      /*mask_bias=*/nullptr, reinterpret_cast<xfa_t*>(output), batch_num, max_seq_q, max_seq_kv, head_num, qk_head_dim,
      kv_head_num,
      /*alibi_slopes=*/nullptr, qlod_param, kvlod_param, mask_bias_shape, alibi_slopes_shape, is_causal,
      /*is_qkv_fusion=*/false,
      /*qkv_layout=*/0x0010,  // ATTN_BLHD
      /*vsl_type=*/0x10,      // ATTN_LVSL
      q_maxptr_dev, k_maxptr_dev, nullptr, nullptr,
      /*vo_head_dim=*/v_head_dim,
      /*k_cache=*/nullptr, /*v_cache=*/nullptr, nullptr, nullptr,
      /*block_size=*/block_size, /*max_blocks_per_seq=*/-1, /*prefill_len=*/-1, /*block_tables=*/nullptr, softmax_scale,
      /*swa_left_size=*/-1, /*swa_right_size=*/-1,
      /*softmax_lse=*/softmax_lse, /*unpadded_lse=*/unpadded_lse, /*attn_sink=*/nullptr);

  return ret;
}

template int XpuFlashMlaAttentionWithLse<float16, int32_t>(xdnn::Context*, const float16*, const float16*,
                                                           const float16*, float16*, float*, bool, int64_t, int64_t,
                                                           int64_t, int64_t, int64_t, int64_t, int64_t, bool, float,
                                                           const int32_t*, int, const int32_t*, int, int64_t,
                                                           const int32_t*, const int32_t*);
template int XpuFlashMlaAttentionWithLse<bfloat16, int32_t>(xdnn::Context*, const bfloat16*, const bfloat16*,
                                                            const bfloat16*, bfloat16*, float*, bool, int64_t, int64_t,
                                                            int64_t, int64_t, int64_t, int64_t, int64_t, bool, float,
                                                            const int32_t*, int, const int32_t*, int, int64_t,
                                                            const int32_t*, const int32_t*);
template int XpuFlashMlaAttentionWithLse<xbfloat16_t, int32_t>(xdnn::Context*, const xbfloat16_t*, const xbfloat16_t*,
                                                               const xbfloat16_t*, xbfloat16_t*, float*, bool, int64_t,
                                                               int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                               bool, float, const int32_t*, int, const int32_t*, int,
                                                               int64_t, const int32_t*, const int32_t*);

// ── MLA Prefix Cache: Attention Merge State ─────────────────────────────────

template <typename T>
int XpuAttentionMergeState(xdnn::Context* ctx, const T* v_a, const float* s_a, const T* v_b, const float* s_b,
                           T* v_merged, float* s_merged, int64_t num_tokens, int64_t num_heads, int64_t head_dim) {
  using xfa_t = xdnn_t<T>;
  return xfa::attention_merge_stage<xfa_t, float>(
      ctx, reinterpret_cast<const xfa_t*>(v_a), s_a, reinterpret_cast<const xfa_t*>(v_b), s_b,
      reinterpret_cast<xfa_t*>(v_merged), s_merged, num_tokens, num_heads, head_dim);
}

template int XpuAttentionMergeState<float16>(xdnn::Context*, const float16*, const float*, const float16*, const float*,
                                             float16*, float*, int64_t, int64_t, int64_t);
template int XpuAttentionMergeState<bfloat16>(xdnn::Context*, const bfloat16*, const float*, const bfloat16*,
                                              const float*, bfloat16*, float*, int64_t, int64_t, int64_t);
template int XpuAttentionMergeState<xbfloat16_t>(xdnn::Context*, const xbfloat16_t*, const float*, const xbfloat16_t*,
                                                 const float*, xbfloat16_t*, float*, int64_t, int64_t, int64_t);

// ── MLA Prefix Cache: K_PE Expand ──────────────────────────────────────────

template <typename T>
int XpuKpeExpand(xdnn::Context* ctx, const T* k_pe, T* v_k, int64_t tokens, int64_t head_num, int64_t v_head_dim,
                 int64_t k_nope_dim, int64_t k_rope_dim) {
  using xfa_t = xdnn_t<T>;
  return infer_ops::k_pe_expand<xfa_t>(ctx, reinterpret_cast<const xfa_t*>(k_pe), reinterpret_cast<xfa_t*>(v_k), tokens,
                                       head_num, v_head_dim, k_nope_dim, k_rope_dim);
}

template int XpuKpeExpand<float16>(xdnn::Context*, const float16*, float16*, int64_t, int64_t, int64_t, int64_t,
                                   int64_t);
template int XpuKpeExpand<bfloat16>(xdnn::Context*, const bfloat16*, bfloat16*, int64_t, int64_t, int64_t, int64_t,
                                    int64_t);
template int XpuKpeExpand<xbfloat16_t>(xdnn::Context*, const xbfloat16_t*, xbfloat16_t*, int64_t, int64_t, int64_t,
                                       int64_t, int64_t);

// ── MLA: fp32 stubs (never called at runtime, required by DISPATCH_BY_DTYPE_AND_KVTYPE) ──

template <>
int XpuDpskPrefillRotaryEmbedding<float, float, int64_t>(xdnn::Context*, const float*, const float*, float*, float*,
                                                         float*, float*, const int64_t*, int64_t, int64_t, int64_t,
                                                         int64_t, int64_t, int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuDpskPrefillRotaryEmbedding<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuDpskDecodeRotaryEmbedding<float, float, int64_t>(xdnn::Context*, float*, float*, const float*, const int64_t*,
                                                        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                        int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuDpskDecodeRotaryEmbedding<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuMlaReshapeCachedKV<float, float>(xdnn::Context*, const float*, float*, int32_t*, int64_t, int64_t, int64_t,
                                        int64_t) {
  KLLM_LOG_ERROR << "XpuMlaReshapeCachedKV<float>: fp32 not supported on Kunlun";
  return -1;
}

// fp32 → xbf16 cache: unreachable stub. The FP32 branch of DISPATCH_BY_DTYPE_AND_KVTYPE implicitly
// instantiates ForwardT<float, ...>, whose xbf16 fast-path lambda references this combination; fp32 is
// not supported on Kunlun, so it only needs to link, never run. Mirrors XpuMlaReshapeCachedKV<float, float>.
template <>
int XpuMlaReshapeCachedKV<float, xbfloat16_t>(xdnn::Context*, const float*, xbfloat16_t*, int32_t*, int64_t, int64_t,
                                              int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuMlaReshapeCachedKV<float, xbf16>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuFlashMlaAttention<float, int32_t>(xdnn::Context*, const float*, const float*, const float*, float*, int64_t,
                                         int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, float,
                                         const int32_t*, int, const int32_t*, int, int64_t, const int32_t*,
                                         const int32_t*) {
  KLLM_LOG_ERROR << "XpuFlashMlaAttention<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuPagedMlaAttention<float, int32_t>(xdnn::Context*, float*, const float*, const float*, const int32_t*,
                                         const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t,
                                         int64_t, int64_t, int64_t, int64_t, float, int64_t, int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuPagedMlaAttention<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuRmsnormSplitCol<float, float>(xdnn::Context*, const float*, const float*, const float*, float*, float*, float*,
                                     int64_t, int64_t, int64_t, int64_t, float) {
  KLLM_LOG_ERROR << "XpuRmsnormSplitCol<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuGatherMlaCache<float, int32_t>(xdnn::Context*, const float*, float*, float*, int64_t, int64_t, const int32_t*,
                                      int, const int32_t*, const int32_t*, int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuGatherMlaCache<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuFlashMlaAttentionWithLse<float, int32_t>(xdnn::Context*, const float*, const float*, const float*, float*,
                                                float*, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                int64_t, bool, float, const int32_t*, int, const int32_t*, int, int64_t,
                                                const int32_t*, const int32_t*) {
  KLLM_LOG_ERROR << "XpuFlashMlaAttentionWithLse<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuAttentionMergeState<float>(xdnn::Context*, const float*, const float*, const float*, const float*, float*,
                                  float*, int64_t, int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuAttentionMergeState<float>: fp32 not supported on Kunlun";
  return -1;
}

template <>
int XpuKpeExpand<float>(xdnn::Context*, const float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t) {
  KLLM_LOG_ERROR << "XpuKpeExpand<float>: fp32 not supported on Kunlun";
  return -1;
}

// ── DeepSeek-V4.1 SWA attention over an indexed window cache ──────────────────

bool IsXpuHybridAttentionDualLaunchEnabled() {
  static const bool enabled = !IsEnvEnabled("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH");
  return enabled;
}

template <typename T, typename TID>
int XpuHybridAttention(xdnn::Context* ctx, const T* q, const T* win_kv_cache, const TID* win_indices,
                       const T* com_kv_cache, const TID* com_indices,
                       std::conditional_t<std::is_same_v<T, xbfloat16_t>, bfloat16, T>* o, float* max_logits,
                       float* lse, int64_t batch_num, int64_t max_seq_q, int64_t max_seq_kv, int64_t max_seq_com_kv,
                       int64_t head_num, int64_t head_dim, const TID* qlod, int qlod_len, const TID* qlod_device,
                       const TID* kvseqlen, int kvseqlen_len, const TID* kvseqlen_device, float softmax_scale,
                       bool is_causal, int64_t max_window_size, int64_t compress_ratio, int64_t com_topk,
                       const float* attn_sink, int64_t total_win_cache_token_num, int64_t total_com_cache_token_num,
                       HybridAttentionWorkspace* workspace) {
  using Tr = MlaPagedAttnTrait<T>;
  using TO = std::conditional_t<std::is_same_v<T, xbfloat16_t>, xdnn_bf16, typename Tr::TO>;

  // Uniform host-only offsets are derived by the kernels (PCP uses this path).
  // Ragged host-only offsets use the SDK fallback, which owns their device staging.
  const bool dual_launch =
      IsXpuHybridAttentionDualLaunchEnabled() && std::is_same_v<T, xbfloat16_t> && workspace != nullptr &&
      com_kv_cache != nullptr && com_indices != nullptr && compress_ratio > 0 && com_topk > 0 && max_seq_com_kv > 0 &&
      batch_num > 0 && batch_num <= 4096 && head_dim == 512 && total_win_cache_token_num > 0 &&
      total_com_cache_token_num > 0 && kvseqlen_device != nullptr && qlod != nullptr && qlod_len == batch_num + 1 &&
      (qlod_device != nullptr ||
       (qlod[0] == 0 && std::adjacent_find(qlod, qlod + qlod_len, [max_seq_q](TID prev, TID next) {
                          return static_cast<int64_t>(next) - prev != max_seq_q;
                        }) == qlod + qlod_len));
  if (dual_launch) {
    using namespace baidu::xpu::custom_op;
    return hybrid_attention_multistream<Dtype::kXbf16, Dtype::kXbf16, Dtype::kBf16, Dtype::kXbf16, Dtype::kF32>(
        ctx, q, win_kv_cache, win_indices, o, softmax_scale, batch_num, max_seq_q, max_seq_kv, max_seq_com_kv, head_num,
        head_dim, is_causal, max_window_size, compress_ratio, com_topk, com_kv_cache, com_indices, qlod_device,
        kvseqlen_device, /*win_kvseqlen=*/nullptr, attn_sink, max_logits, lse, head_dim * sizeof(T),
        head_dim * sizeof(T), /*packed_kv=*/false, qlod[qlod_len - 1], total_win_cache_token_num,
        total_com_cache_token_num, workspace->signals, workspace->signal_elems, workspace->gathered,
        workspace->gathered_elems);
  }
  xdnn::VectorParam<TID> qlod_param = {const_cast<TID*>(qlod), qlod_len, const_cast<TID*>(qlod_device)};
  xdnn::VectorParam<TID> kvseqlen_param = {const_cast<TID*>(kvseqlen), kvseqlen_len, const_cast<TID*>(kvseqlen_device)};
  return xfa::hybrid_attention<typename Tr::TQ, typename Tr::TKV, TO, typename Tr::TGEMM0, float, TID, 0>(
      ctx, reinterpret_cast<const typename Tr::TQ*>(q), reinterpret_cast<const typename Tr::TKV*>(win_kv_cache),
      win_indices, reinterpret_cast<const typename Tr::TKV*>(com_kv_cache), com_indices, xcast_m(o), max_logits, lse,
      batch_num, max_seq_q, max_seq_kv, max_seq_com_kv, head_num, head_dim, qlod_param, kvseqlen_param, softmax_scale,
      is_causal, max_window_size, compress_ratio, com_topk, attn_sink, /*q_maxptr=*/nullptr,
      /*kv_cache_maxptr=*/nullptr, /*o_maxptr=*/nullptr, nullptr, total_win_cache_token_num, total_com_cache_token_num);
}

template int XpuHybridAttention<bfloat16, int32_t>(xdnn::Context*, const bfloat16*, const bfloat16*, const int32_t*,
                                                   const bfloat16*, const int32_t*, bfloat16*, float*, float*, int64_t,
                                                   int64_t, int64_t, int64_t, int64_t, int64_t, const int32_t*, int,
                                                   const int32_t*, const int32_t*, int, const int32_t*, float, bool,
                                                   int64_t, int64_t, int64_t, const float*, int64_t, int64_t,
                                                   HybridAttentionWorkspace*);
template int XpuHybridAttention<xbfloat16_t, int32_t>(xdnn::Context*, const xbfloat16_t*, const xbfloat16_t*,
                                                      const int32_t*, const xbfloat16_t*, const int32_t*, bfloat16*,
                                                      float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                                      int64_t, const int32_t*, int, const int32_t*, const int32_t*, int,
                                                      const int32_t*, float, bool, int64_t, int64_t, int64_t,
                                                      const float*, int64_t, int64_t, HybridAttentionWorkspace*);

}  // namespace ksana_llm
