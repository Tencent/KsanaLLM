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
// layer_workspace (workspace_buffer_) — one contiguous buffer, single region (see GetWorkspaceSize):
//   [ Region A: prefix temporaries ]
//
// Step 0 (flash_mla_attention.cpp, before layer) — UNIFIED:
//   kv_b_proj_combined_(kv_compressed → hidden_buffer_0)   (both prefix and no-prefix)
//
// Step 1 (ForwardT, rope) — UNIFIED (no prefix/no-prefix divergence):
//   Input:  kv (hidden_buffer_0), q_ptr, latent_cache (independent)
//   Output: new_k → reduce_buffer, new_v → hidden_buffer_1 FRONT half
//   (k/v output targets are SWAPPED vs. the module-side k_buffer/v_buffer naming: k fits reduce's
//    H*(qk_nope+qk_rope)/token floor; v takes half of hb1's H*(qk_nope+v_head)/token capacity,
//    leaving hb1's BACK half free for o_new. XpuDpskPrefillRotaryEmbedding takes independent
//    k/v out pointers, so the swap is just a call-site change.)
//   Constraint: kv input (hidden_buffer_0) ≠ k/v output (reduce_buffer / hidden_buffer_1) ✓
//   hidden_buffer_0 is freed after the RoPE read and stays free until the final attention output
//   (no-prefix self-attn / prefix merge) — the in-place cast chain never touches it.
//
// Step 2 (ForwardT, cache write):
//   Input:  latent_cache (independent, roped)   Output: paged cache blocks (independent)
//
// ── xbf16 "fast bf16" cast chain (ForwardT, bf16 template only, enable_fast_xbfp16_attn_) ──
//   Casts the full-batch new q/k/v bf16 → xbf16, ALL IN-PLACE (input == output pointer).
//   Every buffer keeps its address and simply becomes xbf16 — no rotation, no workspace:
//     ① q     (q_nope_rope buffer)     → q_xbf16 (same buffer)
//     ② new_k (reduce_buffer)          → k_xbf16 (same buffer)
//     ③ new_v (hidden_buffer_1 front)  → v_xbf16 (same buffer)
//   Resolved attention inputs — non-fast: q_ptr / new_k(reduce) / new_v(hb1 front);
//                               fast:     q_xbf16(q_ptr) / k_xbf16(reduce) / v_xbf16(hb1 front).
//   The cast chain never touches hidden_buffer_0: hb0 holds only the Step-1 kv input (dead after
//   RoPE) and, later, the final attention output — no cast output ever aliases the output buffer.
//
// ── No prefix path (Step 2.5) ──
//   non-fast: q_ptr × new_k(reduce) × new_v(hb1 front) → output (hidden_buffer_0)  [XpuFlashMlaAttention<T>]
//   fast:     q/k/v xbf16 → output (hidden_buffer_0) directly in xbf16 [XpuFlashMlaAttention<xbf16>],
//             then XpuXbf16ToBf16 IN-PLACE on output (Step-1 kv input is dead after RoPE).
//   Constraint: q/k/v inputs (q_ptr/reduce/hb1 front) ≠ output (hb0) ✓ — no aliasing anywhere.
//   This path uses NO layer workspace at all.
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
//   Attention outputs o_new / o_prefix BOTH live in hidden_buffer_1 (XpuAttentionMergeState is not
//   in-place, so they must not share hidden_buffer_0 with the merge output):
//       hb1 = [ o_prefix (front, total_q*H*v_head) | o_new (back, total_q*H*v_head) ]
//   Capacity: 2*total_q*H*v_head ≤ hb1's max_step_token_num*H*(qk_nope+v_head) size floor
//   because total_q ≤ max_step_token_num and this MLA prefill path requires qk_nope == v_head
//   (XpuDpskPrefillRotaryEmbedding sizes v by (qk_nope+v_head)/2).
//   The pair is contiguous, so the fast path casts o_prefix‖o_new back to bf16 in ONE kernel.
//
//   LSE lives in latent_cache (float view), 4 full-batch zones of total_q*H floats each:
//       [0] lse_new [H,total_q]     [1] lse_new_T [total_q,H]     (ForwardT: self-attn + 1 permute)
//       [2] lse_prefix (per-chunk)  [3] lse_prefix_T (per-chunk)  (ForwardMlaChunk, at token offset)
//
//   ForwardT (full batch, BEFORE the chunk loop):
//     Self-attention with LSE (causal): attn_q/attn_k/attn_v → o_new (hb1 back) + lse_new [0].
//       Inputs sit in q_ptr / reduce / hb1 FRONT — none overlaps o_new (hb1 back). KV side uses
//       qlod (self-attn KV = NEW tokens), NOT kvlod (which includes the prefix). Then ONE permute
//       lse_new [0] → lse_new_T [1].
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
//     Phase 8 (Cross-attention with LSE, non-causal): chunk_attn_q (q_nope_rope buffer) × prefix_k / prefix_v
//                        → chunk_o_prefix → o_prefix (hb1 FRONT, at this chunk's token offset) + lse_prefix [2].
//                        (fast) hb1 front held v_new, but ForwardT's full-batch self-attention already consumed
//                        ALL of v_new before the loop, so overwriting it per chunk is safe.
//     Phase 9 (Permute lse_prefix [H,q_i]→[q_i,H]): lse_prefix [2] → lse_prefix_T [3] (at token offset).
//
//   ForwardT (full batch, AFTER the chunk loop) — deferred merge (all paths):
//     non-fast: XpuAttentionMergeState<T>(o_new, lse_new_T, o_prefix, lse_prefix_T) → output.
//     fast:     o_prefix (hb1 front) ‖ o_new (hb1 back) are one contiguous 2*total_q*H*v_head xbf16 block
//               — cast them back to bf16 in a SINGLE IN-PLACE kernel on hb1, then XpuAttentionMergeState<bf16>
//               (o_new_bf16 = hb1 back, o_prefix_bf16 = hb1 front) → hidden_buffer_0 (= output).
// ════════════════════════════════════════════════════════════════════════════

Status FlashMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
  max_step_token_num_ = runtime_config.max_step_token_num;
  max_chunked_kv_tokens_ = runtime_config.max_chunked_kv_tokens;
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

size_t FlashMlaAttentionLayer::GetWorkspaceSize() {
  // The layer workspace is one contiguous buffer holding ONLY the prefix-cache temporaries:
  //
  //   [ Region A: prefix temporaries ]
  //
  // No attention-output workspace (the old Region B) is needed on ANY path: o_new/o_prefix live in
  // hidden_buffer_1's front/back halves, and the xbf16 cast chain runs in-place (the paged KV cache
  // is written as xbf16 in Step 2 and Phase 3-6 consume it in place). Element size =
  // inter_data_type_; xbf16 shares bf16's 2-byte width, so the fast path reuses these T*(=bf16)
  // regions bit-for-bit.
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

  return region_a_elems * elem_size;
}

namespace {
// Per-chunk prefix-cache helper. Kept as a file-local free function (rather than a member) so the
// shared flash_mla_attention_layer.h never references xdnn::Context in non-Kunlun builds. Layer
// state that the body needs is passed in explicitly (parameter names mirror the member names so the
// body reads identically to the original member function).
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status ForwardMlaChunk(const FlashMlaAttentionInputs& inputs, int chunk_idx, int chunk_start, int chunk_end,
                       int total_q_tokens, SCALAR_T* q_ptr, SCALAR_T* latent_cache_ptr, xdnn::Context* xctx,
                       SCALAR_T* kv_cache_layer_ptr, const std::shared_ptr<Context>& context_,
                       const std::shared_ptr<Tensor>& workspace_buffer_, int num_heads_, uint32_t qk_nope_head_dim_,
                       uint32_t qk_rope_head_dim_, uint32_t v_head_dim_, uint32_t kv_lora_rank_, int block_token_num_,
                       float attn_scale_, bool enable_fast_xbfp16_attn, SCALAR_T* o_prefix);
}  // namespace

Status FlashMlaAttentionLayer::Forward(const FlashMlaAttentionInputs& inputs, Tensor* output) {
  // Fail loudly instead of silently ignoring CP: the shared MLA module only populates these when
  // cp_size > 1, and the Kunlun path below has no PCP branches -- running it anyway
  // would produce plausible-looking but wrong output (partial attention over a sharded KV pool).
  KLLM_CHECK_WITH_INFO(inputs.cp_communicator == nullptr,
                       "FlashMlaAttentionLayer: context parallelism (PCP) is not implemented on Kunlun yet");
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
  // Self-attention (both no-prefix and prefix paths) runs over NEW tokens only, so its xfa max_seq_q/kv
  // hint is the flash dp group's max q_len = forward_shape[14] (dp_multi_token_request_max_new_tokens),
  // NOT the max total_len (shape[8]); the two differ once any flash request carries a cached prefix.
  const int max_new_tokens = static_cast<int>(forward_shape.shape[14]);
  const int total_prefix_tokens = static_cast<int>(forward_shape.shape[11]);
  const int max_prefix_per_req = static_cast<int>(forward_shape.shape[13]);
  const int total_q_tokens = q_nope_rope_tensor.shape[0];

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // ── Step 1 input/output buffer assignment (UNIFIED) ────────────────────
  // The module (flash_mla_attention.cpp) always writes kv_b_proj_combined's output to
  // hidden_buffer_0 (= output tensor). So Step 1 always reads kv from hidden_buffer_0 and writes
  // new_k to reduce_buffer / new_v to hidden_buffer_1 — no prefix/no-prefix divergence.
  // hidden_buffer_0 is freed after the RoPE read and stays free through the xbf16 cast chain and
  // attention; it is written again only by the final output.
  // k/v output SWAP (vs. the module-side k_buffer/v_buffer naming): XpuDpskPrefillRotaryEmbedding's
  // k lands in reduce_buffer (fits: reduce_buffer ≥ H*(qk_nope+qk_rope)/token) and v lands in
  // hidden_buffer_1's FRONT half (H*v_head/token = half of hb1's H*(qk_nope+v_head)/token
  // capacity). This keeps hb1's BACK half free for o_new: the attention inputs q(k_buffer-
  // independent)/k(reduce)/v(hb1 front) never overlap o_new, and after self-attn consumes v,
  // o_prefix takes over hb1's front — putting both merge inputs contiguous in hb1.
  T* q_ptr = q_nope_rope_tensor.GetPtr<T>();
  T* latent_cache_ptr = k_rope_buffer.GetPtr<T>();
  int64_t* positions = rotary_embedding_pos.GetPtr<int64_t>();
  T* k_out = v_buffer.GetPtr<T>();  // reduce_buffer: new_k
  T* v_out = k_buffer.GetPtr<T>();  // hidden_buffer_1 FRONT: new_v
  T* kv_ptr = output->GetPtr<T>();  // hidden_buffer_0: Step 1 input (升维 new kv)

  // ── Attention outputs inside hidden_buffer_1 (merge is NOT in-place → never in hb0) ───────────
  // hb1 = [ o_prefix (front, total_q*H*v_head) | o_new (back, total_q*H*v_head) ].
  // Capacity: 2*total_q*H*v_head ≤ hb1's max_step_token_num*H*(qk_nope+v_head) size floor
  // (forwarding_context.cpp) because total_q ≤ max_step_token_num and this MLA prefill path
  // requires qk_nope == v_head (XpuDpskPrefillRotaryEmbedding sizes v by (qk_nope+v_head)/2).
  // o_prefix reuses new_v's slot (hb1 front) after self-attn consumed v; the contiguous
  // o_prefix‖o_new pair lets the fast path cast both back to bf16 in ONE in-place kernel.
  const int64_t qk_head_dim = static_cast<int64_t>(qk_nope_head_dim_) + qk_rope_head_dim_;
  const int64_t merge_elems = static_cast<int64_t>(total_q_tokens) * num_heads_ * v_head_dim_;
  T* o_prefix = v_out;                // hb1 front (new_v's slot, reused after self-attn)
  T* o_new = o_prefix + merge_elems;  // hb1 back

  const float* cos_sin_cache =
      rotary_embedding_klx_ ? reinterpret_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()) : nullptr;

  // ── Step 1: split kv, and apply RoPE when the model has a rope tail ────
  // Input:  kv_ptr (升维 kv), q_ptr, latent_cache_ptr (all independent or different buffer)
  // Output: k_out (new_k, reduce_buffer), v_out (new_v, hidden_buffer_1 front)
  // Constraint 1: kv input ≠ k/v output ✓ (hidden_buffer_0 ≠ reduce_buffer / hidden_buffer_1)
  // GLM-5-next is pure-nope (qk_rope_head_dim == 0). dpsk_prefill_rotary_embedding
  // rejects rot_dim 0, so split [k_nope | v] directly and leave q / latent unchanged.
  if (qk_rope_head_dim_ == 0) {
    auto* xpuctx = static_cast<xpukernel::Context*>(
        context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));
    const int64_t rows = static_cast<int64_t>(total_q_tokens) * num_heads_;
    const int64_t nope = static_cast<int64_t>(qk_nope_head_dim_);
    const int64_t vdim = static_cast<int64_t>(v_head_dim_);
    const int64_t stride = nope + vdim;
    if (XpuCopy2d<T>(xpuctx, kv_ptr, k_out, rows, stride, nope, nope) != 0 ||
        XpuCopy2d<T>(xpuctx, kv_ptr + nope, v_out, rows, stride, vdim, vdim) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun pure-nope kv split failed");
    }
  } else {
    const int64_t mla_kv_head_dim = (qk_nope_head_dim_ + v_head_dim_) / 2;
    XPU_CHECK(XpuDpskPrefillRotaryEmbedding<T, float, int64_t>(
        xctx, kv_ptr, cos_sin_cache, q_ptr, latent_cache_ptr, k_out, v_out, positions, static_cast<int64_t>(num_heads_),
        static_cast<int64_t>(num_heads_), static_cast<int64_t>(qk_nope_head_dim_), mla_kv_head_dim,
        static_cast<int64_t>(kv_lora_rank_), static_cast<int64_t>(qk_rope_head_dim_),
        static_cast<int64_t>(total_q_tokens)));
  }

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
  // Pure-nope models never run dpsk_prefill_rotary_embedding, so the rope buffer
  // does not hold the latent. The compressed kv is the cache row.
  T* cache_src = latent_cache_ptr;
  if (qk_rope_head_dim_ == 0 && inputs.kv_buffer != nullptr && inputs.kv_buffer->GetPtr<T>() != nullptr) {
    cache_src = inputs.kv_buffer->GetPtr<T>();
  }
  auto run_reshape_cache = [&](auto* cache_base_ptr) {
    using CacheDType = std::remove_pointer_t<decltype(cache_base_ptr)>;
    XPU_CHECK(XpuMlaReshapeCachedKV<T, CacheDType>(xctx, cache_src, cache_base_ptr, slot_mapping,
                                                   static_cast<int64_t>(total_q_tokens), num_blocks, kv_cache_dim,
                                                   static_cast<int64_t>(block_token_num_)));
  };
  if (enable_fast_xbfp16_attn_) {
    run_reshape_cache(reinterpret_cast<xbfloat16_t*>(kv_cache_base));
  } else {
    run_reshape_cache(kv_cache_base);
  }

  // ── xbf16 fast-path cast chain (full batch; dormant unless enable_fast_xbfp16_attn_) ───────────
  // Cast new q/k/v bf16 → xbf16, ALL IN-PLACE (input == output pointer).
  // Every buffer keeps its address and simply becomes xbf16 — no rotation, no workspace:
  //   ① q     (q_nope_rope buffer)     → q_xbf16 (same buffer)
  //   ② new_k (reduce_buffer)          → k_xbf16 (same buffer)
  //   ③ new_v (hidden_buffer_1 front)  → v_xbf16 (same buffer)
  // xbf16 shares bf16's 2-byte width, so xbf16 data stays in these T*(=bf16) buffers via
  // reinterpret_cast. The cast chain never touches hidden_buffer_0, which holds only the Step-1
  // kv input (dead after RoPE) and later the final attention output — so no cast can alias the
  // output buffer. attn_* below are the resolved attention inputs; on the fast path they point at
  // the SAME addresses (now holding xbf16), so no reassignment is needed.
  // All kernel params use reinterpret_cast to fixed types (bfloat16*/xbfloat16_t*), so plain if
  // suffices — no if constexpr needed.
  T* attn_q = q_ptr;
  T* attn_k = k_out;
  T* attn_v = v_out;
  if (enable_fast_xbfp16_attn_) {
    const int64_t qk_elems = static_cast<int64_t>(total_q_tokens) * num_heads_ * qk_head_dim;
    const int64_t v_elems = static_cast<int64_t>(total_q_tokens) * num_heads_ * v_head_dim_;
    XPU_CHECK(XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(q_ptr),
                                                    reinterpret_cast<xbfloat16_t*>(q_ptr), qk_elems));
    XPU_CHECK(XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(k_out),
                                                    reinterpret_cast<xbfloat16_t*>(k_out), qk_elems));
    XPU_CHECK(XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(v_out),
                                                    reinterpret_cast<xbfloat16_t*>(v_out), v_elems));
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
    // Input:  attn_q (q_nope_rope buffer), attn_k (reduce_buffer), attn_v (hb1 front) — resolved above
    // Output: hidden_buffer_0 (output). hb0 held only the Step-1 kv input, dead after RoPE — free.
    // ── Unified: if-branch only selects the attention template type (xbf16 vs T) and the fast ──
    // path's in-place output cast. Non-fast writes T directly to output; fast writes xbf16
    // straight into output and casts back IN-PLACE (same pointer). No workspace on this path.
    auto run_self_attn = [&](auto* q_p, auto* k_p, auto* v_p, auto* out_p) {
      using AttnDType = std::remove_pointer_t<decltype(q_p)>;
      XPU_CHECK(XpuFlashMlaAttention<AttnDType, int32_t>(
          xctx, q_p, k_p, v_p, out_p, static_cast<int64_t>(batch_size), static_cast<int64_t>(max_new_tokens),
          static_cast<int64_t>(max_new_tokens), static_cast<int64_t>(num_heads_), static_cast<int64_t>(num_heads_),
          qk_head_dim, static_cast<int64_t>(v_head_dim_), is_causal_, prefill_alpha, qlod, qlod_len, kvlod, kvlod_len,
          /*block_size=*/-1, qlod_dev, kvlod_dev));
    };
    // All kernel params use reinterpret_cast to fixed types (xbfloat16_t*/bfloat16*), so plain if
    // suffices — no if constexpr needed. Upper layer guarantees enable_fast_xbfp16_attn_ is true
    // only when T == bfloat16, so fp16/fp32 instantiations never execute this branch at runtime.
    if (enable_fast_xbfp16_attn_) {
      // xbf16 self-attention → output (hidden_buffer_0) directly, then IN-PLACE cast xbf16 → bf16.
      run_self_attn(reinterpret_cast<xbfloat16_t*>(attn_q), reinterpret_cast<xbfloat16_t*>(attn_k),
                    reinterpret_cast<xbfloat16_t*>(attn_v), reinterpret_cast<xbfloat16_t*>(output->GetPtr<T>()));
      XPU_CHECK(XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xctx, reinterpret_cast<xbfloat16_t*>(output->GetPtr<T>()),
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
    // Output: o_new (hb1 back) + lse_new (zone [0]). KV side uses qlod (self-attention KV is
    // the NEW tokens, NOT kvlod which includes the prefix). attn_q/attn_k/attn_v were resolved above —
    // xbf16 on the fast path, bf16 otherwise. Inputs sit in q_ptr / reduce / hb1 FRONT; o_new in
    // hb1 BACK — same buffer, disjoint halves, no overlap.
    {
      // ── Unified: if-branch only selects the attention template type (xbf16 vs T). ──
      // The XpuFlashMlaAttentionWithLse call itself is identical apart from T (all scalar args
      // and the lse_new float* output are dtype-agnostic). No pre/post cast needed here.
      auto run_self_attn_lse = [&](auto* q_p, auto* k_p, auto* v_p, auto* out_p) {
        using AttnDType = std::remove_pointer_t<decltype(q_p)>;
        XPU_CHECK(XpuFlashMlaAttentionWithLse<AttnDType, int32_t>(
            xctx, q_p, k_p, v_p, out_p, lse_new, /*unpadded_lse=*/true, static_cast<int64_t>(batch_size),
            static_cast<int64_t>(max_new_tokens), static_cast<int64_t>(max_new_tokens),
            static_cast<int64_t>(num_heads_), static_cast<int64_t>(num_heads_), qk_head_dim,
            static_cast<int64_t>(v_head_dim_), is_causal_, prefill_alpha, qlod, qlod_len, qlod, qlod_len,
            static_cast<int64_t>(block_token_num_), qlod_dev, qlod_dev));
      };
      // Plain if — all pointers are reinterpret_cast into auto* params, and
      // XpuFlashMlaAttentionWithLse<xbfloat16_t> is explicitly instantiated.
      if (enable_fast_xbfp16_attn_) {
        run_self_attn_lse(reinterpret_cast<xbfloat16_t*>(attn_q), reinterpret_cast<xbfloat16_t*>(attn_k),
                          reinterpret_cast<xbfloat16_t*>(attn_v), reinterpret_cast<xbfloat16_t*>(o_new));
      } else {
        run_self_attn_lse(attn_q, attn_k, attn_v, o_new);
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
    // Each chunk writes its o_prefix slice (hb1 front) and lse_prefix_T slice (zone [3]) at its
    // own token offset; together they tile the full batch in token order, ready for the merge below.
    const Tensor& chunk_kv_batch_starts_host = *inputs.chunk_kv_batch_starts_host;
    const int* chunk_kv_batch_starts_ptr = chunk_kv_batch_starts_host.GetPtr<int>();
    const size_t num_chunks =
        chunk_kv_batch_starts_host.shape[0] > 0 ? static_cast<size_t>(chunk_kv_batch_starts_host.shape[0]) - 1 : 0;

    // PrepareChunkKV (attention-meta builder) always runs before this layer on the Kunlun flash MLA
    // path — dp_reqs is non-empty here (total_prefix_tokens > 0 ⇒ at least one prefill req), so
    // num_chunks ≥ 1 and the per-chunk hint arrays are populated for this batch.
    for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      const int chunk_start = chunk_kv_batch_starts_ptr[chunk_idx];
      const int chunk_end = chunk_kv_batch_starts_ptr[chunk_idx + 1];
      STATUS_CHECK_RETURN((ForwardMlaChunk<SCALAR_T, CACHE_T, KV_DTYPE>(
          inputs, static_cast<int>(chunk_idx), chunk_start, chunk_end, total_q_tokens, q_ptr, latent_cache_ptr, xctx,
          kv_cache_layer_ptr, context_, workspace_buffer_, num_heads_, qk_nope_head_dim_, qk_rope_head_dim_,
          v_head_dim_, kv_lora_rank_, block_token_num_, attn_scale_, enable_fast_xbfp16_attn_, o_prefix)));
    }

    // ── Deferred full-batch merge (o_new ⊕ o_prefix, weighted by LSE) ─────
    // By here the attention inputs are all dead: the full-batch self-attention consumed k_xbf16
    // (reduce_buffer) and v_xbf16 (hb1 front) before the loop, and the loop's last cross-attention
    // consumed q_xbf16 (q_nope_rope buffer). o_prefix (hb1 front) ‖ o_new (hb1 back) are contiguous
    // xbf16 — the fast path casts the pair back to bf16 in a SINGLE IN-PLACE kernel on hb1 itself,
    // then merges (bf16) from hb1 into hidden_buffer_0 (= output). Non-fast merges the T outputs
    // directly. The merge reads o_new + lse_new_T (this function) and o_prefix + lse_prefix_T_all.
    {
      // ── Unified: if-branch only casts the contiguous xbf16 pair in-place. ──
      // merge inputs stay at their hb1 addresses; the XpuAttentionMergeState call is identical
      // apart from T. Plain if — all pointers are reinterpret_cast into the lambda's auto*
      // params and XpuXbf16ToBf16's params, and both template instantiations exist in the wrapper .cpp.
      T* merge_a = o_new;     // hb1 back  (o_new)
      T* merge_b = o_prefix;  // hb1 front (o_prefix)
      if (enable_fast_xbfp16_attn_) {
        // SINGLE in-place cast of the contiguous pair: o_prefix_bf16 (hb1 front) + o_new_bf16 (hb1
        // back). Nothing in hb1 is live anymore, so overwriting it in place is safe.
        XPU_CHECK(XpuXbf16ToBf16<xbfloat16_t, bfloat16>(xctx, reinterpret_cast<xbfloat16_t*>(o_prefix),
                                                        reinterpret_cast<bfloat16*>(o_prefix), 2 * merge_elems));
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

// The chunk-scoped token offsets and the three chunk-local LoDs every per-chunk
// pass indexes by. Pure host work: the offsets come from the host copies the
// module supplies, and the device LoDs are only offset into, never rebuilt.
struct MlaChunkLods {
  size_t q_tokens_offset{0};
  size_t q_tokens{0};
  size_t prefix_tokens_offset{0};
  size_t prefix_tokens{0};
  int batch_size{0};
  std::vector<int32_t> qlod;
  std::vector<int32_t> kvlod;
  std::vector<int32_t> prefix_kvlod;
};

Status BuildMlaChunkLods(const FlashMlaAttentionInputs& inputs, int chunk_start, int chunk_end, MlaChunkLods* out) {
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
  out->q_tokens_offset = chunk_q_tokens_offset;
  out->q_tokens = chunk_q_tokens;
  out->prefix_tokens_offset = chunk_prefix_tokens_offset;
  out->prefix_tokens = chunk_prefix_tokens;
  out->batch_size = chunk_batch_size;
  out->qlod = std::move(chunk_qlod);
  out->kvlod = std::move(chunk_kvlod);
  out->prefix_kvlod = std::move(chunk_prefix_kvlod);
  return Status();
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status ForwardMlaChunk(const FlashMlaAttentionInputs& inputs, int chunk_idx, int chunk_start, int chunk_end,
                       int total_q_tokens, SCALAR_T* q_ptr, SCALAR_T* latent_cache_ptr, xdnn::Context* xctx,
                       SCALAR_T* kv_cache_layer_ptr, const std::shared_ptr<Context>& context_,
                       const std::shared_ptr<Tensor>& workspace_buffer_, int num_heads_, uint32_t qk_nope_head_dim_,
                       uint32_t qk_rope_head_dim_, uint32_t v_head_dim_, uint32_t kv_lora_rank_, int block_token_num_,
                       float attn_scale_, bool enable_fast_xbfp16_attn, SCALAR_T* o_prefix) {
  using T = SCALAR_T;

  // On the xbf16 fast path (bf16 template only), ForwardT has already cast the full-batch q to xbf16
  // IN-PLACE in the q_nope_rope buffer — this chunk reads only that query (chunk_attn_q below) for
  // the prefix cross-attention. new_k / new_v (k_xbf16 in reduce_buffer, v_xbf16 in hidden_buffer_1's
  // front) were already consumed by ForwardT's full-batch self-attention, so they are NOT read here —
  // the cross-attention output simply overwrites o_prefix (hb1 front, the now-dead v_xbf16). The
  // prefix pipeline temporaries live in the layer_workspace (Region A). fp16/fp32 discard the
  // fast-path branches entirely. Upper layer guarantees enable_fast_xbfp16_attn is true only when
  // T == bfloat16, so fast_path is always false for fp16/fp32 instantiations at runtime. The
  // if (fast_path) branches below use reinterpret_cast into auto* lambda params (or explicitly
  // instantiated xbf16/float16 templates), so they compile cleanly under all instantiations — no if
  // constexpr needed in the chunk body. All kernel params use reinterpret_cast to fixed types
  // (xbfloat16_t*/float16*/bfloat16*).
  bool fast_path = enable_fast_xbfp16_attn;

  MlaChunkLods lods;
  STATUS_CHECK_RETURN(BuildMlaChunkLods(inputs, chunk_start, chunk_end, &lods));
  const size_t chunk_q_tokens_offset = lods.q_tokens_offset;
  const size_t chunk_q_tokens = lods.q_tokens;
  const size_t chunk_prefix_tokens_offset = lods.prefix_tokens_offset;
  const size_t chunk_prefix_tokens = lods.prefix_tokens;
  const int chunk_batch_size = lods.batch_size;
  auto& chunk_qlod = lods.qlod;
  auto& chunk_kvlod = lods.kvlod;
  auto& chunk_prefix_kvlod = lods.prefix_kvlod;

  // Device lod pointers (offset into full device array)
  const Tensor& dp_prefill_q_offset_int32 = *inputs.dp_prefill_q_offset_int32;
  const Tensor& dp_input_offset_int32 = *inputs.dp_input_offset_int32;
  const Tensor& prefix_kvlod_dev_tensor = *inputs.prefix_kvlod_dev_tensor;
  const int32_t* chunk_qlod_dev = dp_prefill_q_offset_int32.GetPtr<int32_t>() + chunk_start;
  const int32_t* chunk_kvlod_dev = dp_input_offset_int32.GetPtr<int32_t>() + chunk_start;
  const int32_t* chunk_prefix_kvlod_dev = prefix_kvlod_dev_tensor.GetPtr<int32_t>() + chunk_start;

  const int64_t qk_head_dim = qk_nope_head_dim_ + qk_rope_head_dim_;

  // Per-chunk cross-attention max_seq hints. q side = max q_len (new tokens) in the chunk; kv side =
  // max PREFIX length in the chunk (cross-attn attends prefix-only KV). Precomputed in PrepareChunkKV
  // (indexed by chunk_idx), which the attention-meta builder always runs before this layer on the
  // Kunlun flash MLA path — the hint arrays are allocated in MLASharedAttentionMeta::Init and filled
  // for this batch whenever dp_reqs is non-empty (num_chunks ≥ 1). Must be per-request MAX, NOT the
  // lod末项 (which is the chunk-wide SUM) — the old code passed the sum, grossly over-hinting xfa tiles.
  int chunk_max_seq_q = inputs.chunk_kv_max_q_host->GetPtr<int>()[chunk_idx];
  int chunk_max_prefix_per_req = inputs.chunk_kv_max_prefix_host->GetPtr<int>()[chunk_idx];
  float prefill_alpha = attn_scale_ * std::sqrt(static_cast<float>(qk_head_dim));

  KLLM_LOG_DEBUG << "ForwardChunkT chunk=[" << chunk_start << "," << chunk_end << ")"
                 << " batch=" << chunk_batch_size << " q_tokens=" << chunk_q_tokens
                 << " prefix_tokens=" << chunk_prefix_tokens;

  // ── Buffer pointers (chunk-local offsets) ──────────────────────────────
  // This chunk runs ONLY the prefix cross-attention (Phase 8). Self-attention (new Q × new K/V) and
  // the final merge are hoisted to full-batch calls in ForwardT, so new_k/new_v (k_xbf16/v_xbf16) are
  // never read here — only the new-token query. q was cast to xbf16 IN-PLACE on the fast path, so
  // q_xbf16 sits in the SAME q_nope_rope buffer as bf16 q (no hidden_buffer_1 detour): fast and
  // non-fast index the same q_ptr with the same per-token qk_head stride.
  T* chunk_attn_q = q_ptr + chunk_q_tokens_offset * num_heads_ * qk_head_dim;

  // Cross-attention output → o_prefix (hidden_buffer_1 FRONT), at this chunk's token offset. On the
  // fast path this region held v_xbf16, but ForwardT's full-batch self-attention has ALREADY consumed
  // all of v_xbf16 before this loop begins, so overwriting it per chunk is safe.
  T* chunk_o_prefix = o_prefix + chunk_q_tokens_offset * num_heads_ * v_head_dim_;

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
  const Tensor& block_table = *inputs.block_table;
  const Tensor& kv_b_proj_combined_weight = *inputs.kv_b_proj_combined_weight;
  // flash prefix gather 必须用 flash block_table 自身的行宽作为 stride。
  uint64_t max_num_blocks_per_query = block_table.shape[1];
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
  // Output: chunk_o_prefix → o_prefix (hb1 front) [T_q_ch * H * v_head]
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
