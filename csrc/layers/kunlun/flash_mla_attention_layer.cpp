/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/flash_mla_attention_layer.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "device/device_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/quant_gemm_wrapper.h"
#include "kernels/permute.h"
#include "layers/attention_layer.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {

// ════════════════════════════════════════════════════════════════════════════
// Buffer Layout Overview
// ════════════════════════════════════════════════════════════════════════════
//
// Independent buffers (never conflict):
//   q_ptr          = q_nope_rope_tensor    (mla_buffers.kv_lora_or_q_nope_rope_buffer)
//   latent_cache   = k_rope_buffer         (mla_buffers.k_rope_buffer, also LSE storage)
//   kv_compressed  = kv_buffer_tensor      (mla_buffers.kv_buffer, Step 0 input only)
//
// Swappable buffers (the two large hidden buffers + reduce buffer):
//   hidden_buffer_0 = output tensor        (from multihead_latent_attention.cpp attn_output_tensors)
//   hidden_buffer_1 = k_buffer             (from multihead_latent_attention.cpp hidden_buffer_tensors_1)
//   reduce_buffer   = v_buffer             (from multihead_latent_attention.cpp reduce_buffer_tensors / shared_buffer)
//
// layer_workspace (workspace_buffer_) — one contiguous buffer, two regions (see GetWorkspaceSize):
//   [ Region A: prefix temporaries | Region B: o_new_ws (front) + o_prefix_ws (back) ]
//   (No Region C: the prefix pipeline runs entirely in xbf16, so there is no bf16→xbf16 prefix cast.)
//
// Step 0 (flash_mla_attention.cpp, before layer) — UNIFIED:
//   kv_b_proj_combined_(kv_compressed → hidden_buffer_0)   (both prefix and no-prefix)
//
// Step 1 (ForwardT, rope) — UNIFIED (no prefix/no-prefix divergence):
//   Input:  kv (hidden_buffer_0), q_ptr, latent_cache (independent)
//   Output: new_k → hidden_buffer_1, new_v → reduce_buffer
//   Constraint: kv input (hidden_buffer_0) ≠ k/v output (hidden_buffer_1 / reduce_buffer) ✓
//   hidden_buffer_0 is freed after the RoPE read and stays free until the final merge output — the
//   xbf16 cast chain deliberately keeps out of it (k_xbf16 goes to reduce_buffer, not hb0).
//
// Step 2 (ForwardT, cache write):
//   Input:  latent_cache (independent, roped)   Output: paged cache blocks (independent)
//
// ── xbf16 "fast bf16" cast chain (ForwardT, bf16 template only, enable_fast_xbfp16_attn_) ──
//   Casts the full-batch new q/k/v bf16 → xbf16 in a reuse order where each cast frees the next's
//   destination (xbf16 shares bf16's 2-byte width, so xbf16 lands in these T*(=bf16) buffers). The
//   chain rotates v→o_prefix_ws, k→v's slot, q→k's slot (so only "which buffer holds v" is special):
//     ① new_v (reduce_buffer)   → o_prefix_ws (Region B back)  [v_xbf16]
//     ② new_k (hidden_buffer_1) → reduce_buffer (new_v slot)   [k_xbf16]  (reduce free: new_v consumed by ①)
//     ③ q     (q_nope_rope)     → hidden_buffer_1 (k_buffer)   [q_xbf16]  (hb1 free: new_k consumed by ②)
//   Resolved attention inputs — non-fast: q_ptr / new_k(hb1) / new_v(reduce);
//                               fast:     q_xbf16(hb1) / k_xbf16(reduce) / v_xbf16(o_prefix_ws).
//   The whole cast chain stays out of hidden_buffer_0: hb0 holds only the Step-1 kv input (dead after
//   RoPE) and, later, the final merge output — no cast output ever aliases the output buffer.
//
// ── No prefix path (Step 2.5) ──
//   non-fast: q_ptr × new_k(hb1) × new_v(reduce) → output (hidden_buffer_0)  [XpuFlashMlaAttention<T>]
//   fast:     q/k/v xbf16 → o_new_ws (Region B, xbf16) [XpuFlashMlaAttention<xbf16>], then
//             XpuXbf16ToBf16(o_new_ws → output).
//   Constraint: q/k/v inputs (hb1/reduce/o_prefix_ws) ≠ output (hb0) ✓ — the cast chain never touches
//               hb0, so the xbf16→bf16 write to output cannot alias a live attention input.
//
// ── Prefix path (self-attn + merge full-batch in ForwardT; cross-attn per-chunk in ForwardMlaChunk) ──
//   Self-attention (new Q × new K/V) and the final merge do NOT depend on the prefix/KV chunking, so
//   they run ONCE over the full batch in ForwardT — fewer kernel launches, and lse_new needs only a
//   single permute. Only the prefix pipeline + cross-attention against the chunked prefix KV is
//   per-chunk (ForwardMlaChunk).
//
//   On the fast path the whole prefix pipeline runs in xbf16 with NO bf16→xbf16 cast: the paged KV
//   cache is written as xbf16 (Step 2), and Phases 3-6 consume it in place. Since gather/kv_b_proj/
//   split have no xbf16 kernel instance, they run via float16-reinterpret (::xbfloat16 shares the
//   2-byte layout of float16); Phase 6 kpe uses the native xbf16 instance. prefix_k/prefix_v are
//   therefore xbf16 (fast) or bf16 (non-fast) in Region A.
//
//   LSE lives in latent_cache (float view), 4 full-batch zones of total_q*H floats each:
//       [0] lse_new [H,total_q]     [1] lse_new_T [total_q,H]     (ForwardT: self-attn + 1 permute)
//       [2] lse_prefix (per-chunk)  [3] lse_prefix_T (per-chunk)  (ForwardMlaChunk, at token offset)
//
//   ForwardT (full batch, BEFORE the chunk loop):
//     Self-attention with LSE (causal): attn_q/attn_k/attn_v → o_new_ws (Region B front) + lse_new [0].
//       KV side uses qlod (self-attn KV = NEW tokens), NOT kvlod (which includes the prefix). Then ONE
//       permute lse_new [0] → lse_new_T [1].
//
//   ForwardMlaChunk (per chunk):
//     Phase 3 (Gather):  paged cache → Region A [prefix_kv_c: T_p_ch*kv_lora_rank][prefix_k_pe: T_p_ch*qk_rope]
//                        fast: XpuGatherMlaCache<float16> (reinterpret); non-fast: <T>
//     Phase 4 (kv_b_proj): prefix_kv_c → Region A prefix_kv_proj [T_p_ch * H*(qk_nope+v_head)]  (prefix_kv_c freed)
//                        fast: FORCED XpuInt8ScaledMM<float16> (int8 weight is dtype-agnostic); non-fast: int8 or fc
//     Phase 5 (Split):   prefix_kv_proj → prefix_k [T_p_ch*H*qk_head] (gap at qk_nope) + prefix_v [T_p_ch*H*v_head]
//                        fast: XpuCopy2d<float16> (reinterpret); non-fast: <T>
//     Phase 6 (k_pe expand): prefix_k_pe → fills prefix_k gap at offset qk_nope
//                        fast: XpuKpeExpand<xbf16> (native); non-fast: <T>
//     Phase 8 (Cross-attention with LSE, non-causal): chunk_attn_q × prefix_k / prefix_v →
//                        chunk_o_prefix → Region B back (o_prefix_ws) + lse_prefix [2], both at this
//                        chunk's token offset. (fast) o_prefix_ws aliases v_xbf16, but ForwardT's
//                        full-batch self-attention already consumed ALL of v_xbf16 before the loop, so
//                        overwriting it per chunk is safe.
//     Phase 9 (Permute lse_prefix [H,q_i]→[q_i,H]): lse_prefix [2] → lse_prefix_T [3] (at token offset).
//
//   ForwardT (full batch, AFTER the chunk loop) — deferred merge (all paths):
//     non-fast: XpuAttentionMergeState<T>(o_new_ws, lse_new_T, o_prefix_ws, lse_prefix_T) → output.
//     fast:     o_prefix_ws is packed right after o_new_ws, so the two xbf16 outputs are one contiguous
//               2*total_q*H*v_head block — cast them to bf16 in a SINGLE kernel into hidden_buffer_1
//               (o_new_bf16 front + o_prefix_bf16 back), then XpuAttentionMergeState<bf16> →
//               hidden_buffer_0 (= output).
//     By here q_xbf16 (hb1) is dead (consumed by the loop's last cross-attn) and k_xbf16 (reduce) is
//     dead (consumed by the full-batch self-attn before the loop), so hb0 / hb1 / reduce are all free.
// ════════════════════════════════════════════════════════════════════════════

Status FlashMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
  max_step_token_num_ = runtime_config.max_step_token_num;
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens;
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

size_t FlashMlaAttentionLayer::GetWorkspaceSize() {
  // The layer workspace is one contiguous buffer split into two regions:
  //
  //   [ Region A: prefix temporaries ][ Region B: attention outputs ]
  //
  // No cast scratch is needed on the xbf16 fast path: the prefix pipeline (Phase 3-6) runs entirely
  // in xbf16 (the paged KV cache is written as xbf16, and gather/kv_b_proj/split/kpe consume it in
  // place), and the deferred full-batch merge casts the (contiguously packed) xbf16 attention outputs
  // back to bf16 into the already-dead hidden_buffer_1 (no extra workspace). Element size = inter_data_type_;
  // xbf16 shares bf16's 2-byte width, so the fast path reuses these T*(=bf16) regions bit-for-bit.
  size_t elem_size = GetTypeSize(inter_data_type_);
  const size_t qk_head_dim = static_cast<size_t>(qk_nope_head_dim_) + qk_rope_head_dim_;

  // ── Region A: prefix-cache temporaries (Phase 3-6), sized by max_chunked_kv_tokens_ ───────────
  // Sequential layout (no compaction of freed regions):
  //   [prefix_kv_c][prefix_k_pe][prefix_kv_proj][prefix_k][prefix_v]
  //    kv_lora_rank  qk_rope    H*(qk_nope+v_head) H*qk_head_dim H*v_head
  // Phase-5 peak (all live): prefix_k_pe + prefix_kv_proj + prefix_k + prefix_v; the layout total
  // additionally carries prefix_kv_c (freed after Phase 4 but not compacted).
  size_t region_a_per_token = kv_lora_rank_ + qk_rope_head_dim_ +              // latent_cache: kv_c + k_pe
                              num_heads_ * (qk_nope_head_dim_ + v_head_dim_ +  // prefix_kv_proj
                                            qk_head_dim +                      // prefix_k
                                            v_head_dim_);                      // prefix_v
  size_t region_a_elems = max_chunked_kv_tokens_ * region_a_per_token;

  // ── Region B: attention outputs o_new + o_prefix ──────────────────────────────────────────────
  // UNCONDITIONAL. After the module-side buffer unification (kv_b_proj → hidden_buffer_0, new_k →
  // hidden_buffer_1), Step-1's new_k occupies hidden_buffer_1 for the WHOLE batch, so the prefix
  // path can no longer stash o_new/o_prefix there — both live here regardless of the fast path.
  // Sized for the worst case (2 * max_step_token_num_ * H * v_head); at runtime ForwardT packs them
  // contiguously by total_q (o_prefix right after o_new), which is ≤ this reservation.
  size_t region_b_elems = 2 * max_step_token_num_ * num_heads_ * v_head_dim_;

  return (region_a_elems + region_b_elems) * elem_size;
}

namespace {
// Per-chunk prefix-cache helper. Kept as a file-local free function (rather than a member) so the
// shared flash_mla_attention_layer.h never references xdnn::Context in non-Kunlun builds. Layer
// state that the body needs is passed in explicitly (parameter names mirror the member names so the
// body reads identically to the original member function).
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status ForwardMlaChunk(const FlashMlaAttentionInputs& inputs, int chunk_start, int chunk_end, int batch_size,
                       int max_tokens, int total_prefix_tokens, int max_prefix_per_req, int total_q_tokens,
                       SCALAR_T* q_ptr, SCALAR_T* latent_cache_ptr, SCALAR_T* k_workspace, SCALAR_T* v_workspace,
                       xdnn::Context* xctx, SCALAR_T* kv_cache_layer_ptr, SCALAR_T* output_ptr,
                       const std::shared_ptr<Context>& context_, const std::shared_ptr<Tensor>& workspace_buffer_,
                       int num_heads_, uint32_t qk_nope_head_dim_, uint32_t qk_rope_head_dim_, uint32_t v_head_dim_,
                       uint32_t kv_lora_rank_, int block_token_num_, float attn_scale_, bool enable_fast_xbfp16_attn,
                       SCALAR_T* o_new_ws, SCALAR_T* o_prefix_ws);
}  // namespace

Status FlashMlaAttentionLayer::Forward(const FlashMlaAttentionInputs& inputs, Tensor* output) {
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, inputs, output);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashMlaAttentionLayer::ForwardT(const FlashMlaAttentionInputs& inputs, Tensor* output) {
  using T = SCALAR_T;

  const Tensor& dp_input_offset_int32 = *inputs.dp_input_offset_int32;
  const Tensor& dp_prefill_q_offset_int32 = *inputs.dp_prefill_q_offset_int32;
  const Tensor& rotary_embedding_pos = *inputs.rotary_embedding_pos;
  const Tensor& forward_shape = *inputs.forward_shape;
  const Tensor& layer_kv_cache = *inputs.layer_kv_cache;
  const Tensor& q_nope_rope_tensor = *inputs.q_nope_rope;
  const Tensor& k_rope_buffer = *inputs.k_rope_buffer;
  const Tensor& k_buffer = *inputs.k_buffer;  // hidden_buffer_1
  const Tensor& v_buffer = *inputs.v_buffer;  // reduce_buffer
  const Tensor& qlod_host_tensor = *inputs.qlod_host_tensor;
  const Tensor& kvlod_host_tensor = *inputs.kvlod_host_tensor;
  const Tensor& layers_slot_mapping = *inputs.layers_slot_mapping;
  const Tensor& atb_attention_attr = *inputs.atb_attention_attr;

  const int batch_size = static_cast<int>(forward_shape.shape[7]);
  const int max_tokens = static_cast<int>(forward_shape.shape[8]);
  const int total_prefix_tokens = static_cast<int>(forward_shape.shape[11]);
  const int max_prefix_per_req = static_cast<int>(forward_shape.shape[13]);
  const int total_q_tokens = q_nope_rope_tensor.shape[0];

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // ── Step 1 input/output buffer assignment (UNIFIED) ────────────────────
  // The module (flash_mla_attention.cpp) now always writes kv_b_proj_combined's output to
  // hidden_buffer_0 (= output tensor). So Step 1 always reads kv from hidden_buffer_0 and writes
  // new_k to hidden_buffer_1 (k_buffer), new_v to reduce_buffer — no prefix/no-prefix divergence.
  // hidden_buffer_0 is freed after the RoPE read and stays free through the xbf16 cast chain and
  // attention; it is written again only by the final merge output (see the cast chain below).
  T* q_ptr = q_nope_rope_tensor.GetPtr<T>();
  T* latent_cache_ptr = k_rope_buffer.GetPtr<T>();
  int64_t* positions = rotary_embedding_pos.GetPtr<int64_t>();
  T* v_workspace = v_buffer.GetPtr<T>();  // reduce_buffer: new_v
  T* kv_ptr = output->GetPtr<T>();        // hidden_buffer_0: Step 1 input (升维 new kv)
  T* k_workspace = k_buffer.GetPtr<T>();  // hidden_buffer_1: Step 1 output (new k)

  // ── layer_workspace region pointers (must match GetWorkspaceSize layout exactly) ──────────────
  const int64_t qk_head_dim = static_cast<int64_t>(qk_nope_head_dim_) + qk_rope_head_dim_;
  T* ws = workspace_buffer_->GetPtr<T>();
  const size_t region_a_elems =
      max_chunked_kv_tokens_ *
      (kv_lora_rank_ + qk_rope_head_dim_ +
       num_heads_ * (qk_nope_head_dim_ + v_head_dim_ + static_cast<uint32_t>(qk_head_dim) + v_head_dim_));
  T* o_new_ws = ws + region_a_elems;  // Region B front: o_new  [total_q * H * v_head]
  // Region B back: o_prefix / v_xbf16. Packed immediately after o_new's live data (total_q, NOT the
  // max_step half-boundary Region B is sized for) so the deferred fast-path merge can cast the
  // o_new‖o_prefix xbf16 pair back to bf16 in ONE contiguous kernel. Worst case 2*total_q ≤ 2*max_step
  // still fits Region B. All o_prefix_ws consumers index relative to this base, so the offset is safe.
  T* o_prefix_ws = o_new_ws + static_cast<size_t>(total_q_tokens) * num_heads_ * v_head_dim_;

  const float* cos_sin_cache = reinterpret_cast<const float*>(cos_sin_cache_ptr_);

  // ── Step 1: dpsk_prefill_rotary_embedding (full batch) ─────────────────
  // Input:  kv_ptr (升维 kv), q_ptr, latent_cache_ptr (all independent or different buffer)
  // Output: k_workspace (new_k), v_workspace (new_v, reduce_buffer)
  // Constraint 1: kv input ≠ k/v output ✓ (hidden_buffer_0 ≠ hidden_buffer_1 / reduce_buffer)
  const int64_t mla_kv_head_dim = (qk_nope_head_dim_ + v_head_dim_) / 2;
  XPU_CHECK(XpuDpskPrefillRotaryEmbedding<T, float, int64_t>(
      xctx, kv_ptr, cos_sin_cache, q_ptr, latent_cache_ptr, k_workspace, v_workspace, positions,
      static_cast<int64_t>(num_heads_), static_cast<int64_t>(num_heads_), static_cast<int64_t>(qk_nope_head_dim_),
      mla_kv_head_dim, static_cast<int64_t>(kv_lora_rank_), static_cast<int64_t>(qk_rope_head_dim_),
      static_cast<int64_t>(total_q_tokens)));

  // ── Step 2: KV cache write (latent_cache roped → paged cache) ──────────
  uint64_t slot_mapping_dim_1 = atb_attention_attr.GetPtr<uint64_t>()[0];
  int32_t* slot_mapping = layers_slot_mapping.GetPtr<int32_t>() + this->layer_index_ * slot_mapping_dim_1;
  // ── MLA paged cache 指针体系（写入 vs 读取路径的等价性说明）──────────────
  //
  // 物理内存布局（由 schedule_config_parser 计算 / model_input 构造）：
  //   k_cache_base_ptr 指向 [device_block_num, layer_num_on_node, block_token_num, kv_cache_dim]
  //   每个 block 字节数 = block_token_num * kv_cache_dim * sizeof(T) * layer_num_on_node
  //   （MLA 下 K/V 共享同一区域，kv_multiplier=1；见 schedule_config_parser.cpp:882）
  //
  // 两个指针语义不同，请勿混用：
  //   - kv_cache_base       : layer_kv_cache[1] = k_cache_base_ptr + 0（无 layer 偏移）。
  //                           用于 XpuMlaReshapeCachedKV 写入当前 layer 的 latent_cache。
  //                           写入路径（reshape_and_cache）内部 block_size=1，每 token 一 slot，
  //                           layer 偏移编码在 slot_mapping 中：
  //                             slot = (adjusted_blk + layer_idx) * block_token_num + inner_offset
  //                           其中 adjusted_blk = original_block_id * layer_num（atb_block_ids / 2）。
  //                           写入位置 = slot * kv_cache_dim
  //                                   = ((orig_blk*layer_num + layer_idx)*block_token_num + inner) * kv_cache_dim
  //
  //   - kv_cache_layer_ptr  : layer_kv_cache[1 + layer_idx*2]
  //                         = k_cache_base_ptr + layer_idx * block_size_per_layer（字节偏移）
  //                         = k_cache_base_ptr + layer_idx * block_token_num * kv_cache_dim * sizeof(T)
  //                           即偏移 layer_idx * block_token_num 个 token。
  //                           用于 XpuGatherMlaCache 从 paged cache gather 前缀 KV。
  //                           读取路径（gather_cache fused 版本）block_size = block_token_num_，
  //                           block_table 值 = original_block_id * layer_num（不含 layer_idx）。
  //                           读取位置（相对 kv_cache_layer_ptr）
  //                             = block_idx * block_token_num * kv_cache_dim + t * kv_cache_dim
  //                             = orig_blk*layer_num*block_token_num*kv_cache_dim + t*kv_cache_dim
  //                           换算到相对 k_cache_base_ptr（补上 layer_idx 偏移）：
  //                             = (orig_blk*layer_num + layer_idx)*block_token_num*kv_cache_dim + t*kv_cache_dim
  //
  // 当 t == inner_offset 时，写入位置 == 读取位置 ✓
  // 两条路径在物理地址上完全等价，只是 layer 偏移的承载方式不同：
  //   写入：layer 偏移在 slot_mapping 里（指针无偏移）
  //   读取：layer 偏移在指针里（block_table 无 layer_idx）
  // 混用两个指针会导致跨层读写错误。
  T* kv_cache_base = reinterpret_cast<T*>(layer_kv_cache.GetPtr<void*>()[1]);
  T* kv_cache_layer_ptr = reinterpret_cast<T*>(layer_kv_cache.GetPtr<void*>()[1 + this->layer_index_ * 2]);
  int64_t num_blocks = layer_kv_cache.GetPtr<int64_t>()[0];
  int64_t kv_cache_dim = kv_lora_rank_ + qk_rope_head_dim_;

  KLLM_LOG_DEBUG << "FlashMlaAttentionLayer layer=" << this->layer_index_ << " total_q_tokens=" << total_q_tokens
                 << " total_prefix_tokens=" << total_prefix_tokens;

  // Fast path writes the paged cache in xbf16 (fused bf16→xbf16 cast+write via reshape_and_cache_cast)
  // so the prefix pipeline (Phase 3-6) can read it back and run entirely in xbf16 with no extra cast.
  // The cache blocks are allocated as bf16 (2 bytes); xbf16 shares that width, so we reinterpret the
  // block base. Non-fast (and fp16/fp32) keep the direct bf16→bf16 copy via reshape_and_cache.
  // ── Unified: if-branch only selects the cache template type (xbf16 cast vs direct copy). ──
  // All kernel params use reinterpret_cast to fixed types, so plain if suffices.
  auto run_reshape_cache = [&](auto* cache_base_ptr) {
    using CacheDType = std::remove_pointer_t<decltype(cache_base_ptr)>;
    XPU_CHECK(XpuMlaReshapeCachedKV<T, CacheDType>(xctx, latent_cache_ptr, cache_base_ptr, slot_mapping,
                                                   static_cast<int64_t>(total_q_tokens), num_blocks, kv_cache_dim,
                                                   static_cast<int64_t>(block_token_num_)));
  };
  if (enable_fast_xbfp16_attn_) {
    run_reshape_cache(reinterpret_cast<xbfloat16_t*>(kv_cache_base));
  } else {
    run_reshape_cache(kv_cache_base);
  }

  // ── xbf16 fast-path cast chain (full batch; dormant unless enable_fast_xbfp16_attn_) ───────────
  // Cast new q/k/v bf16 → xbf16. Only the bf16 template instantiates this (fp16/fp32 discard it via
  // `if constexpr`, since XpuBf16ToXbf16<float16/float,...> do not exist). Buffer-reuse order
  // matters — the chain rotates v→o_prefix_ws, k→v's slot, q→k's slot, so each cast frees the buffer
  // the next overwrites (and only "which buffer holds v" is special to remember):
  //   ① new_v (reduce_buffer)   → o_prefix_ws (Region B back)  [v_xbf16]
  //   ② new_k (hidden_buffer_1) → reduce_buffer (new_v slot)   [k_xbf16]  (reduce free: new_v consumed by ①)
  //   ③ q     (q_nope_rope)     → hidden_buffer_1 (k_buffer)   [q_xbf16]  (hb1 free: new_k consumed by ②)
  // xbf16 shares bf16's 2-byte width, so xbf16 data lands in these T*(=bf16) buffers via
  // reinterpret_cast. The cast chain deliberately never writes hidden_buffer_0, which holds only the
  // Step-1 kv input (dead after RoPE) and later the final merge output — so no cast output can alias
  // the output buffer. attn_* below are the resolved attention inputs (bf16 buffers normally;
  // xbf16-in-bf16 buffers on the fast path).
  // All kernel params use reinterpret_cast to fixed types (bfloat16*/xbfloat16_t*), so plain if
  // suffices — no if constexpr needed.
  T* attn_q = q_ptr;
  T* attn_k = k_workspace;
  T* attn_v = v_workspace;
  if (enable_fast_xbfp16_attn_) {
    const int64_t q_elems = static_cast<int64_t>(total_q_tokens) * num_heads_ * qk_head_dim;
    const int64_t v_elems = static_cast<int64_t>(total_q_tokens) * num_heads_ * v_head_dim_;
    XPU_CHECK(XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(v_workspace),
                                                    reinterpret_cast<xbfloat16_t*>(o_prefix_ws), v_elems));
    XPU_CHECK(XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(k_workspace),
                                                    reinterpret_cast<xbfloat16_t*>(v_workspace), q_elems));
    XPU_CHECK(XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(q_ptr),
                                                    reinterpret_cast<xbfloat16_t*>(k_workspace), q_elems));
    attn_q = k_workspace;  // q_xbf16 (hidden_buffer_1)
    attn_k = v_workspace;  // k_xbf16 (reduce_buffer, new_v slot)
    attn_v = o_prefix_ws;  // v_xbf16 (Region B back)
  }

  // qlod/kvlod (full batch, for no-prefix path)
  int32_t* qlod = qlod_host_tensor.GetPtr<int32_t>();
  int qlod_len = batch_size + 1;
  int32_t* kvlod = kvlod_host_tensor.GetPtr<int32_t>();
  int kvlod_len = batch_size + 1;
  const int32_t* qlod_dev = dp_prefill_q_offset_int32.GetPtr<int32_t>();
  const int32_t* kvlod_dev = dp_input_offset_int32.GetPtr<int32_t>();

  float prefill_alpha = attn_scale_ * std::sqrt(static_cast<float>(qk_nope_head_dim_ + qk_rope_head_dim_));

  if (total_prefix_tokens == 0) {
    // ── Step 2.5: No prefix cache — single self-attention ─────────────────
    // Input:  attn_q (independent), attn_k (new_k), attn_v (new_v)  — all resolved above
    // Output: hidden_buffer_0 (output)
    // ── Unified: if-branch only selects the attention template type (xbf16 vs T) and output ──
    // target. Fast path writes xbf16 to o_new_ws then casts back to bf16 output; non-fast writes
    // T directly to output. The XpuFlashMlaAttention call itself is identical apart from T.
    auto run_self_attn = [&](auto* q_p, auto* k_p, auto* v_p, auto* out_p) {
      using AttnDType = std::remove_pointer_t<decltype(q_p)>;
      XPU_CHECK(XpuFlashMlaAttention<AttnDType, int32_t>(
          xctx, q_p, k_p, v_p, out_p, static_cast<int64_t>(batch_size), static_cast<int64_t>(max_tokens),
          static_cast<int64_t>(max_tokens), static_cast<int64_t>(num_heads_), static_cast<int64_t>(num_heads_),
          qk_head_dim, static_cast<int64_t>(v_head_dim_), is_causal_, prefill_alpha, qlod, qlod_len, kvlod, kvlod_len,
          static_cast<int64_t>(block_token_num_), qlod_dev, kvlod_dev));
    };
    // All kernel params use reinterpret_cast to fixed types (xbfloat16_t*/bfloat16*), so plain if
    // suffices — no if constexpr needed. Upper layer guarantees enable_fast_xbfp16_attn_ is true
    // only when T == bfloat16, so fp16/fp32 instantiations never execute this branch at runtime.
    if (enable_fast_xbfp16_attn_) {
      // xbf16 self-attention → o_new_ws (Region B front, xbf16), then cast xbf16 → bf16 output.
      run_self_attn(reinterpret_cast<xbfloat16_t*>(attn_q), reinterpret_cast<xbfloat16_t*>(attn_k),
                    reinterpret_cast<xbfloat16_t*>(attn_v), reinterpret_cast<xbfloat16_t*>(o_new_ws));
      XPU_CHECK(XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xctx, reinterpret_cast<xbfloat16_t*>(o_new_ws),
                                                      reinterpret_cast<bfloat16*>(output->GetPtr<T>()),
                                                      static_cast<int64_t>(total_q_tokens) * num_heads_ * v_head_dim_));
    } else {
      run_self_attn(attn_q, attn_k, attn_v, output->GetPtr<T>());
    }
  } else {
    // ── Prefix cache path ─────────────────────────────────────────────────
    // Self-attention (new Q × new K/V) is independent of the KV/prefix chunking, so it runs ONCE over
    // the full batch here (like the no-prefix path) — producing o_new + a single contiguous lse_new
    // [H, total_q] that permutes in ONE call. Only the cross-attention against the chunked prefix KV
    // stays per-chunk (ForwardMlaChunk). The merge (and the fast-path xbf16→bf16 output cast) is then
    // deferred to a single full-batch call after the chunk loop — for ALL paths.
    //
    // LSE layout in latent_cache (float view): 4 full-batch zones of total_q*H floats each (fits the
    // k_rope_buffer 4*max_token_num*H budget, since one of its two sizing terms is exactly max_token*H*4):
    //   [0] lse_new [H,total_q]     [1] lse_new_T [total_q,H]      ← this function (self-attn + permute)
    //   [2] lse_prefix (per-chunk)  [3] lse_prefix_T (per-chunk)   ← ForwardMlaChunk, at token offsets
    float* lse_base = reinterpret_cast<float*>(latent_cache_ptr);
    const int64_t total_q_H = static_cast<int64_t>(total_q_tokens) * num_heads_;
    float* lse_new = lse_base;
    float* lse_new_T = lse_base + total_q_H;
    float* lse_prefix_T_all = lse_base + 3 * total_q_H;

    // ── Full-batch self-attention with LSE (new Q × new K/V, causal) ──────
    // Output: o_new_ws (Region B front) + lse_new (zone [0]). KV side uses qlod (self-attention KV is
    // the NEW tokens, NOT kvlod which includes the prefix). attn_q/attn_k/attn_v were resolved above —
    // xbf16 on the fast path, bf16 otherwise.
    {
      // ── Unified: if-branch only selects the attention template type (xbf16 vs T). ──
      // The XpuFlashMlaAttentionWithLse call itself is identical apart from T (all scalar args
      // and the lse_new float* output are dtype-agnostic). No pre/post cast needed here.
      auto run_self_attn_lse = [&](auto* q_p, auto* k_p, auto* v_p, auto* out_p) {
        using AttnDType = std::remove_pointer_t<decltype(q_p)>;
        XPU_CHECK(XpuFlashMlaAttentionWithLse<AttnDType, int32_t>(
            xctx, q_p, k_p, v_p, out_p, lse_new, /*unpadded_lse=*/true, static_cast<int64_t>(batch_size),
            static_cast<int64_t>(max_tokens), static_cast<int64_t>(max_tokens), static_cast<int64_t>(num_heads_),
            static_cast<int64_t>(num_heads_), qk_head_dim, static_cast<int64_t>(v_head_dim_), is_causal_, prefill_alpha,
            qlod, qlod_len, qlod, qlod_len, static_cast<int64_t>(block_token_num_), qlod_dev, qlod_dev));
      };
      // Plain if — all pointers are reinterpret_cast into auto* params, and
      // XpuFlashMlaAttentionWithLse<xbfloat16_t> is explicitly instantiated.
      if (enable_fast_xbfp16_attn_) {
        run_self_attn_lse(reinterpret_cast<xbfloat16_t*>(attn_q), reinterpret_cast<xbfloat16_t*>(attn_k),
                          reinterpret_cast<xbfloat16_t*>(attn_v), reinterpret_cast<xbfloat16_t*>(o_new_ws));
      } else {
        run_self_attn_lse(attn_q, attn_k, attn_v, o_new_ws);
      }
    }

    // ── Single permute lse_new [H, total_q] → lse_new_T [total_q, H] ───────
    {
      Stream& permute_stream = context_->device->GetPrimaryComputeStream();
      Tensor lse_new_in(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                        {static_cast<size_t>(num_heads_), static_cast<size_t>(total_q_tokens)}, lse_new, "lse_new_in");
      Tensor lse_new_out(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                         {static_cast<size_t>(total_q_tokens), static_cast<size_t>(num_heads_)}, lse_new_T,
                         "lse_new_out");
      STATUS_CHECK_RETURN(Permute(lse_new_in, lse_new_out, {1, 0}, permute_stream, xctx));
    }

    // ── Chunk loop: prefix pipeline (Phase 3-6) + cross-attention (Phase 8) + lse_prefix permute ──
    // Each chunk writes its o_prefix slice (Region B back) and lse_prefix_T slice (zone [3]) at its
    // own token offset; together they tile the full batch in token order, ready for the merge below.
    const Tensor& chunk_kv_batch_starts_host = *inputs.chunk_kv_batch_starts_host;
    const int* chunk_kv_batch_starts_ptr = chunk_kv_batch_starts_host.GetPtr<int>();
    const size_t num_chunks =
        chunk_kv_batch_starts_host.shape[0] > 0 ? static_cast<size_t>(chunk_kv_batch_starts_host.shape[0]) - 1 : 0;

    if (num_chunks == 0) {
      // Fallback: single chunk = entire batch
        STATUS_CHECK_RETURN((ForwardMlaChunk<SCALAR_T, CACHE_T, KV_DTYPE>(
          inputs, 0, batch_size, batch_size, max_tokens, total_prefix_tokens, max_prefix_per_req, total_q_tokens, q_ptr,
          latent_cache_ptr, k_workspace, v_workspace, xctx, kv_cache_layer_ptr, output->GetPtr<T>(), context_,
          workspace_buffer_, num_heads_, qk_nope_head_dim_, qk_rope_head_dim_, v_head_dim_, kv_lora_rank_,
          block_token_num_, attn_scale_, enable_fast_xbfp16_attn_, o_new_ws, o_prefix_ws)));
    } else {
      for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const int chunk_start = chunk_kv_batch_starts_ptr[chunk_idx];
        const int chunk_end = chunk_kv_batch_starts_ptr[chunk_idx + 1];
        STATUS_CHECK_RETURN((ForwardMlaChunk<SCALAR_T, CACHE_T, KV_DTYPE>(
            inputs, chunk_start, chunk_end, batch_size, max_tokens, total_prefix_tokens, max_prefix_per_req,
            total_q_tokens, q_ptr, latent_cache_ptr, k_workspace, v_workspace, xctx, kv_cache_layer_ptr,
            output->GetPtr<T>(), context_, workspace_buffer_, num_heads_, qk_nope_head_dim_, qk_rope_head_dim_,
            v_head_dim_, kv_lora_rank_, block_token_num_, attn_scale_, enable_fast_xbfp16_attn_, o_new_ws,
            o_prefix_ws)));
      }
    }

    // ── Deferred full-batch merge (o_new ⊕ o_prefix, weighted by LSE) ─────
    // By here the fast-path scratch buffers are all dead: the full-batch self-attention consumed
    // k_xbf16 (reduce_buffer) before the loop, and the loop's last cross-attention consumed q_xbf16
    // (hb1 = k_workspace). Since o_prefix_ws is packed right after o_new_ws, the two xbf16 outputs are
    // one contiguous block — the fast path casts them back to bf16 in a SINGLE kernel into
    // hidden_buffer_1 (k_workspace; q_xbf16 dead), o_new_bf16 front + o_prefix_bf16 back, then merges
    // into hidden_buffer_0 (= output). Merge runs in bf16. Non-fast merges the bf16 outputs directly.
    // The merge reads o_new_ws + lse_new_T (this function) and o_prefix_ws + lse_prefix_T_all (loop).
    {
      const int64_t merge_elems = static_cast<int64_t>(total_q_tokens) * num_heads_ * v_head_dim_;
      // ── Unified: if-branch only sets the merge input pointers. ──
      // Fast path casts the contiguous xbf16 o_new_ws‖o_prefix_ws pair back to bf16 into
      // hidden_buffer_1 (k_workspace; q_xbf16 dead), then merges from there. Non-fast merges
      // the T outputs in place. The XpuAttentionMergeState call is identical apart from T.
      // Plain if — all pointers are reinterpret_cast into the lambda's auto*
      // params and XpuXbf16ToBf16's params, and both template instantiations exist in the wrapper .cpp.
      T* merge_a = o_new_ws;
      T* merge_b = o_prefix_ws;
      if (enable_fast_xbfp16_attn_) {
        // o_new_ws‖o_prefix_ws are contiguous xbf16 (o_prefix_ws packed right after o_new_ws), so a
        // SINGLE cast of 2*merge_elems lands both outputs in hidden_buffer_1 (q_xbf16 dead):
        // o_new_bf16 front, o_prefix_bf16 back — the fused output cast the plan calls for.
        merge_a = k_workspace;                // hidden_buffer_1 front (o_new_bf16)
        merge_b = k_workspace + merge_elems;  // hidden_buffer_1 back  (o_prefix_bf16)
        XPU_CHECK(XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xctx, reinterpret_cast<xbfloat16_t*>(o_new_ws),
                                                        reinterpret_cast<bfloat16*>(merge_a), 2 * merge_elems));
      }
      // Common merge call — merge_a/merge_b were resolved above (xbf16-cast or direct T).
      // Fast path always merges as bfloat16 (cast just happened); non-fast merges as T.
      auto run_merge = [&](auto* a_p, auto* b_p, auto* out_p) {
        using MergeDType = std::remove_pointer_t<decltype(a_p)>;
        XPU_CHECK(XpuAttentionMergeState<MergeDType>(
            xctx, a_p, lse_new_T, b_p, lse_prefix_T_all, out_p, /*s_merged=*/nullptr,
            static_cast<int64_t>(total_q_tokens), static_cast<int64_t>(num_heads_), static_cast<int64_t>(v_head_dim_)));
      };
      if (enable_fast_xbfp16_attn_) {
        run_merge(reinterpret_cast<bfloat16*>(merge_a), reinterpret_cast<bfloat16*>(merge_b),
                  reinterpret_cast<bfloat16*>(output->GetPtr<T>()));
      } else {
        run_merge(merge_a, merge_b, output->GetPtr<T>());
      }
    }
  }

  output->shape = {static_cast<size_t>(total_q_tokens), static_cast<size_t>(num_heads_ * v_head_dim_)};
  return Status();
}

namespace {
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status ForwardMlaChunk(const FlashMlaAttentionInputs& inputs, int chunk_start, int chunk_end, int batch_size,
                       int max_tokens, int total_prefix_tokens, int max_prefix_per_req, int total_q_tokens,
                       SCALAR_T* q_ptr, SCALAR_T* latent_cache_ptr, SCALAR_T* k_workspace, SCALAR_T* v_workspace,
                       xdnn::Context* xctx, SCALAR_T* kv_cache_layer_ptr, SCALAR_T* output_ptr,
                       const std::shared_ptr<Context>& context_, const std::shared_ptr<Tensor>& workspace_buffer_,
                       int num_heads_, uint32_t qk_nope_head_dim_, uint32_t qk_rope_head_dim_, uint32_t v_head_dim_,
                       uint32_t kv_lora_rank_, int block_token_num_, float attn_scale_, bool enable_fast_xbfp16_attn,
                       SCALAR_T* o_new_ws, SCALAR_T* o_prefix_ws) {
  using T = SCALAR_T;

  // On the xbf16 fast path (bf16 template only), ForwardT has already cast the full-batch q to xbf16
  // and left it in k_workspace (hidden_buffer_1) [total_q, H, qk_head]; this chunk reads only that
  // query (chunk_attn_q below) for the prefix cross-attention. new_k / new_v (k_xbf16 in v_workspace /
  // reduce_buffer, v_xbf16 in o_prefix_ws) were already consumed by ForwardT's full-batch self-
  // attention, so they are NOT read here — the cross-attention output simply overwrites o_prefix_ws
  // (the now-dead v_xbf16). o_new_ws / v_workspace / output_ptr are unused in this function (self-
  // attention and the merge are hoisted to ForwardT). fp16/fp32 discard the fast-path branches entirely.
  // Upper layer guarantees enable_fast_xbfp16_attn is true only when T == bfloat16, so fast_path is
  // always false for fp16/fp32 instantiations at runtime. The if (fast_path) branches below use
  // reinterpret_cast into auto* lambda params (or explicitly instantiated xbf16/float16 templates),
  // so they compile cleanly under all instantiations — no if constexpr needed in the chunk body.
  // All kernel params use reinterpret_cast to fixed types (xbfloat16_t*/float16*/bfloat16*).
  bool fast_path = enable_fast_xbfp16_attn;

  // ── Chunk-scoped offsets ───────────────────────────────────────────────
  const size_t* dp_prefill_q_offset_uint64_ptr = inputs.dp_prefill_q_offset_host->GetPtr<size_t>();

  const size_t chunk_q_tokens_offset = dp_prefill_q_offset_uint64_ptr[chunk_start];
  const size_t chunk_q_tokens = dp_prefill_q_offset_uint64_ptr[chunk_end] - chunk_q_tokens_offset;
  // BUGFIX: inputs.dp_input_prefix aliases dp_input_prefix_uint64_tensor, which is LOCATION_DEVICE.
  // Dereferencing it on the host (as the old code did) reads garbage prefix token counts, which
  // then corrupt every workspace offset, the GEMM M dim, and the gather bounds below → NaN/OOB.
  // Use the host int32 copy (prefix_kvlod_host_tensor == dp_input_prefix_int32_host_tensor), which
  // holds the identical cumulative prefix lengths [0, p0, p0+p1, ...] — the same array indexed at
  // line ~333 for chunk_prefix_kvlod.
  const int32_t* prefix_kvlod_host_ptr = inputs.prefix_kvlod_host_tensor->GetPtr<int32_t>();
  const size_t chunk_prefix_tokens_offset = static_cast<size_t>(prefix_kvlod_host_ptr[chunk_start]);
  const size_t chunk_prefix_tokens = static_cast<size_t>(prefix_kvlod_host_ptr[chunk_end]) - chunk_prefix_tokens_offset;
  const int chunk_batch_size = chunk_end - chunk_start;

  // Build chunk-local qlod/kvlod/prefix_kvlod (shift to 0-based)
  const Tensor& qlod_host_tensor = *inputs.qlod_host_tensor;
  const Tensor& kvlod_host_tensor = *inputs.kvlod_host_tensor;
  const Tensor& prefix_kvlod_host_tensor = *inputs.prefix_kvlod_host_tensor;
  const int32_t* qlod = qlod_host_tensor.GetPtr<int32_t>();
  const int32_t* kvlod = kvlod_host_tensor.GetPtr<int32_t>();
  const int32_t* prefix_kvlod_full = prefix_kvlod_host_tensor.GetPtr<int32_t>();

  std::vector<int32_t> chunk_qlod(chunk_batch_size + 1);
  std::vector<int32_t> chunk_kvlod(chunk_batch_size + 1);
  std::vector<int32_t> chunk_prefix_kvlod(chunk_batch_size + 1);
  for (int i = 0; i <= chunk_batch_size; ++i) {
    chunk_qlod[i] = qlod[chunk_start + i] - qlod[chunk_start];
    chunk_kvlod[i] = kvlod[chunk_start + i] - kvlod[chunk_start];
    chunk_prefix_kvlod[i] = prefix_kvlod_full[chunk_start + i] - prefix_kvlod_full[chunk_start];
  }

  // Device lod pointers (offset into full device array)
  const Tensor& dp_prefill_q_offset_int32 = *inputs.dp_prefill_q_offset_int32;
  const Tensor& dp_input_offset_int32 = *inputs.dp_input_offset_int32;
  const Tensor& prefix_kvlod_dev_tensor = *inputs.prefix_kvlod_dev_tensor;
  const int32_t* chunk_qlod_dev = dp_prefill_q_offset_int32.GetPtr<int32_t>() + chunk_start;
  const int32_t* chunk_kvlod_dev = dp_input_offset_int32.GetPtr<int32_t>() + chunk_start;
  const int32_t* chunk_prefix_kvlod_dev = prefix_kvlod_dev_tensor.GetPtr<int32_t>() + chunk_start;

  const int64_t qk_head_dim = qk_nope_head_dim_ + qk_rope_head_dim_;

  const int chunk_max_seq_q = chunk_qlod[chunk_batch_size];
  const int chunk_max_prefix_per_req = chunk_prefix_kvlod[chunk_batch_size];
  float prefill_alpha = attn_scale_ * std::sqrt(static_cast<float>(qk_head_dim));

  KLLM_LOG_DEBUG << "ForwardChunkT chunk=[" << chunk_start << "," << chunk_end << ")"
                 << " batch=" << chunk_batch_size << " q_tokens=" << chunk_q_tokens
                 << " prefix_tokens=" << chunk_prefix_tokens;

  // ── Buffer pointers (chunk-local offsets) ──────────────────────────────
  // This chunk runs ONLY the prefix cross-attention (Phase 8). Self-attention (new Q × new K/V) and
  // the final merge are hoisted to full-batch calls in ForwardT, so new_k/new_v (k_xbf16/v_xbf16) are
  // never read here — only the new-token query. Non-fast: new_q in q_nope_rope (q_ptr). Fast: q_xbf16
  // left by ForwardT's cast chain in hidden_buffer_1 (k_workspace). Both share the qk_head per-token
  // stride, so the same chunk offset indexes either.
  T* chunk_attn_q = fast_path ? (k_workspace + chunk_q_tokens_offset * num_heads_ * qk_head_dim)  // q_xbf16 (hb1)
                              : (q_ptr + chunk_q_tokens_offset * num_heads_ * qk_head_dim);       // new_q

  // Cross-attention output → Region B back (o_prefix_ws), at this chunk's token offset. On the fast
  // path this buffer aliases v_xbf16, but ForwardT's full-batch self-attention has ALREADY consumed
  // all of v_xbf16 before this loop begins, so overwriting it per chunk is safe.
  T* chunk_o_prefix = o_prefix_ws + chunk_q_tokens_offset * num_heads_ * v_head_dim_;

  // ── layer_workspace layout (sequential, per chunk) ─────────────────────
  // [prefix_kv_c][prefix_k_pe][prefix_kv_proj][prefix_k][prefix_v]
  T* ws = workspace_buffer_->GetPtr<T>();
  T* prefix_kv_c = ws;                                        // Phase 3 output: [T_p_ch * kv_lora_rank]
  T* prefix_k_pe = ws + chunk_prefix_tokens * kv_lora_rank_;  // Phase 3 output: [T_p_ch * qk_rope]
  T* prefix_kv_proj =                                         // Phase 4 output: [T_p_ch * H*(qk_nope+v_head)]
      ws + chunk_prefix_tokens * (kv_lora_rank_ + qk_rope_head_dim_);
  T* prefix_k =  // Phase 5 output: [T_p_ch * H*qk_head_dim] (gap at qk_nope for k_pe)
      ws + chunk_prefix_tokens * (kv_lora_rank_ + qk_rope_head_dim_ + num_heads_ * (qk_nope_head_dim_ + v_head_dim_));
  T* prefix_v = prefix_k + chunk_prefix_tokens * num_heads_ * qk_head_dim;  // Phase 5 output: [T_p_ch * H*v_head]

  // ── Phase 3: Gather prefix compressed KV from paged cache ──────────────
  // Input:  paged cache blocks (kv_cache_layer_ptr)
  // Output: layer_workspace prefix_kv_c [T_p_ch * kv_lora_rank]
  //         layer_workspace prefix_k_pe [T_p_ch * qk_rope]
  // ── Unified: if-branch only selects the Gather template type (float16-reinterpret vs T). ──
  // Fast path: paged cache is xbf16; XpuGatherMlaCache has no xbf16 instance, so reinterpret as
  // float16* (::xbfloat16 shares float16's 2-byte layout). Non-fast: use <T> directly.
  const Tensor& atb_attention_attr = *inputs.atb_attention_attr;
  const Tensor& block_table = *inputs.block_table;
  const Tensor& kv_b_proj_combined_weight = *inputs.kv_b_proj_combined_weight;
  uint64_t max_num_blocks_per_query = atb_attention_attr.GetPtr<uint64_t>()[1];
  const int32_t* block_table_ptr = block_table.GetPtr<int32_t>() + chunk_start * max_num_blocks_per_query;
  {
    auto run_gather = [&](const auto* cache_p, auto* kv_c_p, auto* k_pe_p) {
      using GatherDType = std::remove_pointer_t<decltype(kv_c_p)>;
      XPU_CHECK(XpuGatherMlaCache<GatherDType, int32_t>(
          xctx, cache_p, kv_c_p, k_pe_p, static_cast<int64_t>(kv_lora_rank_), static_cast<int64_t>(qk_rope_head_dim_),
          chunk_prefix_kvlod.data(), static_cast<int>(chunk_prefix_kvlod.size()),
          /*seq_lod_device=*/nullptr, block_table_ptr, static_cast<int64_t>(block_token_num_),
          static_cast<int64_t>(max_num_blocks_per_query)));
    };
    if (fast_path) {
      run_gather(reinterpret_cast<const float16*>(kv_cache_layer_ptr), reinterpret_cast<float16*>(prefix_kv_c),
                 reinterpret_cast<float16*>(prefix_k_pe));
    } else {
      run_gather(kv_cache_layer_ptr, prefix_kv_c, prefix_k_pe);
    }
  }

  // ── Phase 4: kv_b_proj for prefix (prefix_kv_c → prefix_kv_proj) ───────
  // Input:  layer_workspace prefix_kv_c [T_p_ch * kv_lora_rank]
  // Output: layer_workspace prefix_kv_proj [T_p_ch * H * (qk_nope + v_head)]
  // (prefix_kv_c freed after matmul)
  {
    const int64_t M = chunk_prefix_tokens;
    const int64_t K = kv_lora_rank_;
    const int64_t N = num_heads_ * (qk_nope_head_dim_ + v_head_dim_);

    if (fast_path) {
      // kv_b_proj is a real numeric matmul. On the fast path the activation prefix_kv_c is xbf16;
      // the fp16-compatible instance is used by reinterpreting it (and the output) as float16*. To
      // keep the weight side numerically correct without a separate fp16/xbf16 weight copy, the fast
      // path REQUIRES the int8-quantized weight: XpuInt8ScaledMM's int8 weight + fp32 per-channel
      // scales are dtype-agnostic, so only the fp16-reinterpreted activation/output participate.
      if (kv_b_proj_combined_weight.weight_scales == nullptr) {
        KLLM_LOG_ERROR << "FlashMlaAttentionLayer: fast bf16 (xbf16) attention requires an int8-quantized "
                          "kv_b_proj weight, but weight_scales is null.";
        return Status(RET_INVALID_ARGUMENT, "xbf16 attention requires int8 kv_b_proj weight");
      }
      XPU_CHECK(XpuInt8ScaledMM<float16>(xctx, reinterpret_cast<const float16*>(prefix_kv_c),
                                         kv_b_proj_combined_weight.GetPtr<int8_t>(),
                                         kv_b_proj_combined_weight.weight_scales->GetPtr<float>(),
                                         reinterpret_cast<float16*>(prefix_kv_proj), M, N, K));
    } else if (kv_b_proj_combined_weight.weight_scales != nullptr) {
      XPU_CHECK(XpuInt8ScaledMM<T>(xctx, prefix_kv_c, kv_b_proj_combined_weight.GetPtr<int8_t>(),
                                   kv_b_proj_combined_weight.weight_scales->GetPtr<float>(), prefix_kv_proj, M, N, K));
    } else {
      XPU_CHECK(XpuFcFusion<T, T, T>(xctx, prefix_kv_c, kv_b_proj_combined_weight.GetPtr<T>(), prefix_kv_proj, M, N, K,
                                     /*x_trans=*/false, /*w_trans=*/true,
                                     /*x_maxptr=*/nullptr, /*w_maxptr=*/nullptr, /*y_maxptr=*/nullptr));
    }
  }

  // ── Phase 5: Split prefix_kv_proj → prefix_k (k_nope) + prefix_v ───────
  // Input:  layer_workspace prefix_kv_proj [T_p_ch * H * (qk_nope + v_head)]
  // Output: layer_workspace prefix_k [T_p_ch * H * qk_head_dim]  (only k_nope filled, gap at [qk_nope:qk_head_dim])
  //         layer_workspace prefix_v [T_p_ch * H * v_head_dim]
  // (prefix_kv_proj freed after split)
  {
    auto* xpuctx = static_cast<xpukernel::Context*>(
        context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
    int64_t outer = static_cast<int64_t>(chunk_prefix_tokens) * num_heads_;
    int64_t src_stride = qk_nope_head_dim_ + v_head_dim_;

    // Split is a pure strided copy (format-agnostic) and XpuCopy2d has no xbf16 instance, so the fast
    // path reinterprets the xbf16 buffers as float16* and uses the <float16> instance. prefix_k /
    // prefix_v therefore stay xbf16. (prefix_kv_proj + qk_nope_head_dim_ is the same byte offset under
    // either element type, both 2 bytes wide.)
    // ── Unified: if-branch only selects the Copy2d template type (float16-reinterpret vs T). ──
    auto do_split = [&](auto* proj_ptr, auto* k_ptr, auto* v_ptr) {
      using CopyDType = std::remove_pointer_t<decltype(proj_ptr)>;
      // Copy k_nope columns [0:qk_nope] from prefix_kv_proj into prefix_k[:, 0:qk_nope]
      XPU_CHECK(XpuCopy2d<CopyDType>(xpuctx, proj_ptr, k_ptr, outer, src_stride, qk_head_dim, qk_nope_head_dim_));
      // Copy v columns [qk_nope:qk_nope+v_head] from prefix_kv_proj into prefix_v
      XPU_CHECK(XpuCopy2d<CopyDType>(xpuctx, proj_ptr + qk_nope_head_dim_, v_ptr, outer, src_stride, v_head_dim_,
                                     v_head_dim_));
    };
    if (fast_path) {
      do_split(reinterpret_cast<float16*>(prefix_kv_proj), reinterpret_cast<float16*>(prefix_k),
               reinterpret_cast<float16*>(prefix_v));
    } else {
      do_split(prefix_kv_proj, prefix_k, prefix_v);
    }
  }

  // ── Phase 6: k_pe expand (prefix_k_pe → fill prefix_k gap) ─────────────
  // Input:  layer_workspace prefix_k_pe [T_p_ch * qk_rope]  (xbf16 on the fast path)
  // Output: fills prefix_k[:, qk_nope:qk_head_dim] (broadcast over heads)
  // (prefix_k_pe freed after expand)
  // Unlike gather/kv_b_proj/split, XpuKpeExpand HAS an xbf16 instance, so the fast path uses it
  // natively (prefix_k_pe / prefix_k are already xbf16 from Phases 3-5). prefix_k then stays xbf16
  // for the all-xbf16 cross-attention in Phase 8 — no bf16→xbf16 cast anywhere in the prefix pipeline.
  // ── Unified: if-branch only selects the KpeExpand template type (xbf16 vs T). ──
  {
    auto run_kpe_expand = [&](auto* kpe_p, auto* k_p) {
      using KpeDType = std::remove_pointer_t<decltype(kpe_p)>;
      XPU_CHECK(XpuKpeExpand<KpeDType>(
          xctx, kpe_p, k_p, static_cast<int64_t>(chunk_prefix_tokens), static_cast<int64_t>(num_heads_),
          /*v_head_dim=*/0, static_cast<int64_t>(qk_nope_head_dim_), static_cast<int64_t>(qk_rope_head_dim_)));
    };
    if (fast_path) {
      run_kpe_expand(reinterpret_cast<xbfloat16_t*>(prefix_k_pe), reinterpret_cast<xbfloat16_t*>(prefix_k));
    } else {
      run_kpe_expand(prefix_k_pe, prefix_k);
    }
  }

  // ── LSE zones in latent_cache (float view) ─────────────────────────────
  // 4 full-batch zones of total_q*H floats each (fits k_rope_buffer's 4*max_token_num*H budget). LSE
  // is ALWAYS float regardless of the attention dtype. ForwardT owns zones [0] lse_new and [1]
  // lse_new_T (full-batch self-attention + its single permute). This chunk writes ONLY the prefix
  // zones, each sliced at its own token offset so chunks never overlap: [2] lse_prefix [H, q_i]
  // (cross-attn out) and [3] lse_prefix_T [q_i, H] (permute out). total_q_H is a full-batch stride,
  // NOT chunk-local, so a chunk's slices land at the same token offset in every zone.
  float* lse_base = reinterpret_cast<float*>(latent_cache_ptr);
  const int64_t total_q_H = static_cast<int64_t>(total_q_tokens) * num_heads_;
  float* lse_prefix = lse_base + 2 * total_q_H + chunk_q_tokens_offset * num_heads_;

  // ── Phase 8: Cross-attention with LSE (new Q × prefix K/V, non-causal) ─
  // Input:  chunk_attn_q, prefix_k/prefix_v (layer_workspace Region A; xbf16 on the fast path)
  // Output: chunk_o_prefix → Region B back [T_q_ch * H * v_head]
  //         lse_prefix → latent_cache zone [2] (float, at this chunk's token offset)
  // ── Unified: if-branch only selects the attention template type (xbf16 vs T). ──
  // The XpuFlashMlaAttentionWithLse call is identical apart from T — all scalar args and the
  // float* lse output are dtype-agnostic. No pre/post cast needed (prefix KV is already xbf16).
  {
    auto run_cross_attn = [&](auto* q_ptr_la, auto* k_ptr_la, auto* v_ptr_la, auto* out_ptr_la) {
      using AttnDType = std::remove_pointer_t<decltype(q_ptr_la)>;
      XPU_CHECK(XpuFlashMlaAttentionWithLse<AttnDType, int32_t>(
          xctx, q_ptr_la, k_ptr_la, v_ptr_la, out_ptr_la, lse_prefix, /*unpadded_lse=*/true,
          static_cast<int64_t>(chunk_batch_size), static_cast<int64_t>(chunk_max_seq_q),
          static_cast<int64_t>(chunk_max_prefix_per_req), static_cast<int64_t>(num_heads_),
          static_cast<int64_t>(num_heads_), qk_head_dim, static_cast<int64_t>(v_head_dim_),
          /*is_causal=*/false, prefill_alpha, chunk_qlod.data(), static_cast<int>(chunk_qlod.size()),
          chunk_prefix_kvlod.data(), static_cast<int>(chunk_prefix_kvlod.size()),
          static_cast<int64_t>(block_token_num_), chunk_qlod_dev, chunk_prefix_kvlod_dev));
    };
    if (fast_path) {
      // prefix_k/prefix_v are ALREADY xbf16 — the entire prefix pipeline ran in xbf16: the paged KV
      // cache is written as xbf16 (Step 2 reshape_and_cache_cast), gather/kv_b_proj/split consumed it
      // via float16-reinterpret, and Phase 6 kpe used the native xbf16 instance. No cast is needed
      // (the prefix KV needs none — matching the self-attention path); just reinterpret Region A as
      // xbf16 and run cross-attention all-xbf16.
      run_cross_attn(reinterpret_cast<xbfloat16_t*>(chunk_attn_q), reinterpret_cast<xbfloat16_t*>(prefix_k),
                     reinterpret_cast<xbfloat16_t*>(prefix_v), reinterpret_cast<xbfloat16_t*>(chunk_o_prefix));
    } else {
      run_cross_attn(chunk_attn_q, prefix_k, prefix_v, chunk_o_prefix);
    }
  }

  // ── Phase 9: Permute lse_prefix [H, q_i] → [q_i, H] (per chunk) ────────
  // lse_new is permuted full-batch in ForwardT (single call); only lse_prefix is per-chunk here. The
  // result lands in the full-batch lse_prefix_T zone [3] at this chunk's token offset, ready for the
  // deferred full-batch merge in ForwardT.
  float* lse_prefix_T = lse_base + 3 * total_q_H + chunk_q_tokens_offset * num_heads_;
  {
    Stream& permute_stream = context_->device->GetPrimaryComputeStream();
    Tensor lse_prefix_in(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                         {static_cast<size_t>(num_heads_), static_cast<size_t>(chunk_q_tokens)}, lse_prefix,
                         "lse_prefix_in");
    Tensor lse_prefix_out(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                          {static_cast<size_t>(chunk_q_tokens), static_cast<size_t>(num_heads_)}, lse_prefix_T,
                          "lse_prefix_out");
    STATUS_CHECK_RETURN(Permute(lse_prefix_in, lse_prefix_out, {1, 0}, permute_stream, xctx));
  }

  return Status();
}
}  // namespace

// Explicit instantiations for fp16 and bf16. KV_DTYPE=kAuto is the only path on Kunlun.
// ForwardMlaChunk (file-local) instantiates implicitly through these ForwardT instantiations.
template Status FlashMlaAttentionLayer::ForwardT<float16, float16, llm_kernels::utils::KVCacheType::kAuto>(
    const FlashMlaAttentionInputs&, Tensor*);
template Status FlashMlaAttentionLayer::ForwardT<bfloat16, bfloat16, llm_kernels::utils::KVCacheType::kAuto>(
    const FlashMlaAttentionInputs&, Tensor*);

}  // namespace ksana_llm
