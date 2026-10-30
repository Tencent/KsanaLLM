/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/paged_mla_attention_layer.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#include "device/device_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "device/kunlun/xpu_utils.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "layers/attention_layer.h"
#include "utils/logger.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {

Status PagedMlaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                    std::shared_ptr<Context> context, int rank) {
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

Status PagedMlaAttentionLayer::Forward(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, inputs, output);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedMlaAttentionLayer::ForwardT(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  using T = SCALAR_T;

  // Parse inputs — Kunlun protocol (differs from NVIDIA):
  // Kunlun passes HOST seq_len, per-token slot_mapping, per-layer block_table, and atb_attention_attr.
  const Tensor& hidden_buffer_1 = *inputs.hidden_buffer_1;        // [0] workspace
  const Tensor& context_len_host = *inputs.context_len_host;        // [1] HOST: context lengths [batch_size], int32
  const Tensor& context_len_device = *inputs.context_len_device;  // [15] DEVICE mirror of context_len_host
  const Tensor& valid_batch_host = *inputs.valid_batch_host;      // [16] HOST: [0,1,...,batch_size-1]
  const Tensor& valid_batch_device = *inputs.valid_batch_device;  // [17] DEVICE mirror of valid_batch_host
  const Tensor& k_cache_blocks_base =
      *inputs.k_cache_blocks_base;  // [2] kv_cache global base (NO layer offset), DEVICE
  const Tensor& layers_slot_mapping =
      *inputs.layers_slot_mapping;  // [3] per-token slot mapping, DEVICE [layer_num * dim_1]
  const Tensor& rotary_embedding_pos = *inputs.rotary_embedding_pos;
  const Tensor& rotary_embedding_mask = *inputs.rotary_embedding_mask;
  const Tensor& layer_kv_cache = *inputs.layer_kv_cache;  // [6] layer_kv_cache metadata (block_num + per-layer ptrs)
  const Tensor& layers_block_table =
      *inputs.layers_block_table;                // [7] per-layer block table, DEVICE (values include layer offset)
  const Tensor& q_nope_tensor = *inputs.q_nope;  // [8] [batch*q_seq_len, num_heads, kv_lora_rank]
  // [9] Non-fast path: q_pe carries the RAW q (un-roped), [batch*q_seq_len, num_heads,
  //   qk_nope_head_dim + qk_rope_head_dim] — but the non-fast RoPE reads its rope tail from q_nope
  //   (copy2d'd there by the w_uk_t bmm), so q_pe is only consumed by the fast path.
  // Fast-bf16 path REUSES this slot the same way: RoPE v2 reads it as query_in and writes the roped
  //   rope tail into q_nope's tail [..., kv_lora_rank:] (whose nope was set by the w_uk_t bmm).
  const Tensor& q_pe_tensor = *inputs.q_pe;
  const Tensor& compressed_kv_tensor = *inputs.compressed_kv;               // [10] [batch*q_seq_len, kv_lora_rank]
  const Tensor& k_pe_tensor = *inputs.k_pe;                                 // [11] [batch*q_seq_len, qk_rope_head_dim]
  const Tensor& tile_scheduler_metadata = *inputs.tile_scheduler_metadata;  // [12] NVIDIA-specific, Kunlun ignores
  const Tensor& num_splits = *inputs.num_splits;                            // [13] NVIDIA-specific, Kunlun ignores
  const Tensor& atb_attention_attr =
      *inputs.atb_attention_attr;                       // [14] HOST: [slot_mapping_dim_1, max_num_blocks_per_query]
  const Tensor& forward_shape = *inputs.forward_shape;  // [18] HOST scalar vector: shape[10]=decode max_context_len

  (void)tile_scheduler_metadata;
  (void)num_splits;
  (void)rotary_embedding_mask;

  // In decode phase each sequence carries q_seq_len query tokens: total_tokens = batch_size * q_seq_len.
  // Plain decode has q_seq_len == 1, but in MTP / EAGLE3 target verification a single sequence carries
  // multiple query tokens (draft_len + 1), so q_seq_len > 1 and total_tokens > batch_size.
  //
  // batch_size here MUST be the real decode *sequence* count, NOT the token count. The kernel walks
  //   block_table + real_batch_id * max_num_blocks_per_seq   for real_batch_id in [0, batch_size)
  // and the host fills layers_block_table with exactly dp_single_token_request_num rows per layer
  // (PrepareMixedDecodeBlockTable and the pure-decode branch both stride by that request count). The old
  // q_seq_len==1 assumption set batch_size = total_tokens, so on an MTP verify (e.g. 1 seq x 4 tokens) the
  // kernel indexed 4 phantom rows past the single filled row and read adjacent activation memory as block
  // ids — the source of "flash_attention_infer_decoder kernel error! block_id must be non-negtive".
  //
  // forward_shape.shape[9] = dp_single_token_request_num is that request count (the SAME quantity the host
  // fill strides by), so the layer's block-table index stride and the fill stride always agree.
  // NOTE: context_len_host.shape[0] is max_batch_size (pre-allocated), NOT the actual batch_size.
  const size_t total_tokens = k_pe_tensor.shape[0];
  const size_t batch_size = static_cast<size_t>(forward_shape.shape[9]);
  KLLM_CHECK_WITH_INFO(batch_size > 0, "PagedMlaAttentionLayer: shape[9] (dp_single_token_request_num) must be > 0.");
  KLLM_CHECK_WITH_INFO(
      total_tokens % batch_size == 0,
      fmt::format("PagedMlaAttentionLayer: total_tokens {} not divisible by batch_size {}.", total_tokens, batch_size));
  const size_t q_seq_len = total_tokens / batch_size;

  xdnn::Context* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  auto* xpuctx = static_cast<xpukernel::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetPrimaryComputeStream().Get()));

  // Workspace layout in hidden_buffer_1:
  // [q region: total_tokens * num_heads * (kv_lora_rank + qk_rope_head_dim)]  (unused: q lives in
  //   inputs.q_nope directly — the w_uk_t stride bmm wrote nope + copy2d'd/RoPE'd the rope tail)
  // [k_concat: total_tokens * 1 * (kv_lora_rank + qk_rope_head_dim)]
  const int64_t q_head_dim = kv_lora_rank_ + qk_rope_head_dim_;
  const int64_t k_head_dim = kv_lora_rank_ + qk_rope_head_dim_;

  // Compute softmax scale: attn_scale_ is pre-computed in Init (DeepSeek yarn mscale).
  float softmax_scale = attn_scale_;
  T* workspace = hidden_buffer_1.GetPtr<T>();
  T* k_workspace = workspace + total_tokens * num_heads_ * q_head_dim;

  const T* q_nope_ptr = q_nope_tensor.GetPtr<T>();
  const T* q_pe_ptr = q_pe_tensor.GetPtr<T>();
  const T* compressed_kv_ptr = compressed_kv_tensor.GetPtr<T>();
  const T* k_pe_ptr = k_pe_tensor.GetPtr<T>();
  int64_t* positions = rotary_embedding_pos.GetPtr<int64_t>();

  // No q concat: for BOTH paths the w_uk_t stride bmm already laid out inputs.q_nope as
  // [tokens, heads, kv_lora_rank + qk_rope_head_dim] with the nope region [..., :kv_lora_rank]
  // written by the bmm. The rope tail [..., kv_lora_rank:] is filled either by the bmm's copy2d
  // from the raw q (non-fast, same-type) or by RoPE v2 (fast, bf16->xbf16). Step 3 then rotates
  // that rope tail in place. So the attention query is inputs.q_nope itself, never a workspace concat.
  int ret = 0;

  // Step 2: Prepare k = [total_tokens, kv_lora_rank + qk_rope_head_dim]
  // Pure-nope (GLM-5-next): the compressed latent is already the full key.
  if (qk_rope_head_dim_ == 0) {
    k_workspace = const_cast<T*>(compressed_kv_ptr);
  } else if (k_pe_tensor.shape[1] == kv_lora_rank_ + qk_rope_head_dim_) {
    // rmsnorm_split_col path: k_pe_tensor is already the full latent_cache [tokens, kv_lora+rope]
    // Safe to use in-place: prefill already consumed the buffer, decode pages don't overlap.
    k_workspace = const_cast<T*>(k_pe_tensor.GetPtr<T>());
  } else {
    // Original path: concat compressed_kv and k_pe
    // compressed_kv: [total_tokens, kv_lora_rank]
    // k_pe: [total_tokens, qk_rope_head_dim]
    // → k_workspace: [total_tokens, kv_lora_rank + qk_rope_head_dim]
    const int64_t outer = static_cast<int64_t>(total_tokens);
    const int64_t c1 = static_cast<int64_t>(kv_lora_rank_);
    const int64_t c2 = static_cast<int64_t>(qk_rope_head_dim_);
    std::vector<const T*> x_list = {compressed_kv_ptr, k_pe_ptr};
    std::vector<std::vector<int64_t>> xshape_list = {{outer, c1}, {outer, c2}};
    ret = XpuConcat<T>(xpuctx, x_list, k_workspace, xshape_list, /*axis=*/1);
    if (ret != 0) {
      KLLM_LOG_ERROR << "PagedMlaAttentionLayer: XpuConcat for k failed, ret=" << ret;
      return Status(RET_RUNTIME_FAILED, "XpuConcat k failed");
    }
  }

  // Step 3: dpsk_decode_rotary_embedding (in-place on q and k's last rope dims)
  const float* cos_sin_cache =
      rotary_embedding_klx_ ? reinterpret_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()) : nullptr;
  // query: [total_tokens, num_heads, kv_lora_rank + qk_rope_head_dim]
  //   stride = kv_lora_rank + qk_rope_head_dim, offset = kv_lora_rank
  // key: [total_tokens, 1, kv_lora_rank + qk_rope_head_dim]
  //   stride = kv_lora_rank + qk_rope_head_dim, offset = kv_lora_rank
  int64_t max_seq_len = 0;  // Will be derived from cos_sin_cache shape; use a large value
  // The cos_sin_cache is [max_position_embeddings, rot_dim] stored during init
  max_seq_len = static_cast<int64_t>(max_position_embeddings_);

  // Fast-bf16 path uses RoPE v2 (mixed dtype, out-of-place query): the RAW q (bf16, carried in
  // the q_pe slot as [tokens, heads, qk_nope_head_dim + qk_rope_head_dim]) is query_in; its roped
  // rope tail is written into q_nope's tail [..., kv_lora_rank:] as xbf16 (query_out); q_nope's
  // nope [..., :kv_lora_rank] was already stride-written by w_uk_t bmm and is left untouched. The
  // key rope is rotated in place on k_workspace (bf16). Non-fast keeps the single-type in-place RoPE.
  // All kernel params use reinterpret_cast to fixed types, so plain if suffices — no if constexpr
  // needed. Upper layer guarantees enable_fast_xbfp16_attn_ is true only when T == bfloat16.
  if (qk_rope_head_dim_ == 0) {
    ret = 0;
  } else if (enable_fast_xbfp16_attn_) {
    ret = XpuDpskDecodeRotaryEmbeddingV2<bfloat16, xbfloat16_t, float, int64_t>(
        xctx, reinterpret_cast<const bfloat16*>(q_pe_ptr),          // query_in: raw q (bf16)
        reinterpret_cast<xbfloat16_t*>(q_nope_tensor.GetPtr<T>()),  // query_out: q_nope (xbf16), rope tail
        reinterpret_cast<bfloat16*>(k_workspace),                   // key_inplace (bf16)
        cos_sin_cache, positions, max_seq_len,
        static_cast<int64_t>(qk_rope_head_dim_),  // rope_dim
        static_cast<int64_t>(qk_nope_head_dim_),  // nope_dim: query_in's nope (raw q)
        static_cast<int64_t>(kv_lora_rank_),      // kv_lora_rank: query_out nope offset & key nope
        static_cast<int64_t>(num_heads_),
        1,  // num_kv_heads = 1 (compressed cache has single "head")
        static_cast<int64_t>(total_tokens));
  } else {
    // Non-fast: rotate q_nope's rope tail [..., kv_lora_rank:] in place (the tail was copy2d'd
    // from the raw q by the w_uk_t bmm). query_stride = q_head_dim, query_offset = kv_lora_rank_.
    ret = XpuDpskDecodeRotaryEmbedding<T, float, int64_t>(
        xctx, const_cast<T*>(q_nope_ptr), k_workspace, cos_sin_cache, positions, max_seq_len,
        static_cast<int64_t>(qk_rope_head_dim_),  // rot_dim
        static_cast<int64_t>(q_head_dim),         // query_stride
        static_cast<int64_t>(k_head_dim),         // key_stride
        static_cast<int64_t>(kv_lora_rank_),      // query_offset (rope starts after nope)
        static_cast<int64_t>(kv_lora_rank_),      // key_offset
        static_cast<int64_t>(num_heads_),
        1,  // num_kv_heads = 1 (compressed cache has single "head")
        static_cast<int64_t>(total_tokens));
  }
  if (ret != 0) {
    KLLM_LOG_ERROR << "PagedMlaAttentionLayer: dpsk_decode_rotary_embedding failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "dpsk_decode_rotary_embedding failed");
  }

  // Step 4: KV cache write using per-token slot_mapping from layers_slot_mapping
  // slot_mapping values are absolute slot offsets (include layer offset),
  // so kv_cache base must be the global base (NO layer offset).
  uint64_t slot_mapping_dim_1 = atb_attention_attr.GetPtr<uint64_t>()[0];
  // Mixed prefill+decode single forward: the per-layer slot row is laid out req-major as
  // [prefill new tokens ... | decode new tokens ...] (BuildPerTokenSlotRows + ReorderInferRequests put
  // prefill first), while this layer only writes the decode segment (total_tokens = k_pe.shape[0], the
  // decode-view token count, = batch*q_seq_len on an MTP verify). Skip the prefill head so decode KV
  // lands on its own slots, mirroring paged_attention_layer.cpp's decode_slot_off. Pure-decode batches
  // (incl. verify) keep slot_mapping_dim_1 == total_tokens, so the offset is 0 and behavior is unchanged.
  const uint64_t decode_slot_off =
      (slot_mapping_dim_1 > static_cast<uint64_t>(total_tokens)) ? (slot_mapping_dim_1 - total_tokens) : 0;
  int32_t* slot_mapping =
      layers_slot_mapping.GetPtr<int32_t>() + this->layer_index_ * slot_mapping_dim_1 + decode_slot_off;
  const int64_t kv_cache_block_num = *(layer_kv_cache.GetPtr<int64_t>());
  T* kv_cache_base = k_cache_blocks_base.GetPtr<T>();
  int64_t kv_cache_dim = kv_lora_rank_ + qk_rope_head_dim_;

  // Fast-bf16 path writes the paged cache in xbf16 (fused bf16→xbf16 cast+write via
  // reshape_and_cache_cast) so decode attention reads it back entirely in xbf16 with no extra cast.
  // The cache blocks are allocated as bf16 (2 bytes); xbf16 shares that width, so we reinterpret the
  // block base. Non-fast keeps the direct copy (TCACHE == T). All kernel params use reinterpret_cast
  // to fixed types, so plain if suffices — upper layer guarantees T == bfloat16 when the switch is on.
  if (enable_fast_xbfp16_attn_) {
    ret = XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t>(xctx, reinterpret_cast<const bfloat16*>(k_workspace),
                                                       reinterpret_cast<xbfloat16_t*>(kv_cache_base), slot_mapping,
                                                       static_cast<int64_t>(total_tokens), kv_cache_block_num,
                                                       kv_cache_dim, static_cast<int64_t>(block_token_num_));
  } else {
    ret =
        XpuMlaReshapeCachedKV<T, T>(xctx, k_workspace, kv_cache_base, slot_mapping, static_cast<int64_t>(total_tokens),
                                    kv_cache_block_num, kv_cache_dim, static_cast<int64_t>(block_token_num_));
  }
  if (ret != 0) {
    KLLM_LOG_ERROR << "PagedMlaAttentionLayer: XpuMlaReshapeCachedKV failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "XpuMlaReshapeCachedKV failed");
  }

  // Step 5: MLA decode attention (XpuPagedMlaAttention)
  // max_context_len = decode-batch max total_len (= dp_single_token_request_max_tokens), stashed at
  // forward_shape[10] by UpdateBeforeForward. This replaces the old shape[14]=max_context_len, which
  // was max over the WHOLE batch (prefill+decode) and in a mixed prefill+decode forward got polluted by
  // long prefill requests. paged_mla only attends decode requests' paged KV, so the decode-scoped
  // shape[10] is the precise bound. It is a tile/softmax hint (per-seq KV length still comes from
  // context_len), so this is purely a correctness/precision fix, not a behavior change for pure decode.
  int64_t max_context_len = static_cast<int64_t>(forward_shape.shape[10]);

  // Block table: per-layer offset from layers_block_table
  // Values in block_table already contain layer offset, so kv_cache must be global base.
  uint64_t max_num_blocks_per_query = atb_attention_attr.GetPtr<uint64_t>()[1];
  const int32_t* block_table_ptr =
      layers_block_table.GetPtr<int32_t>() + this->layer_index_ * batch_size * max_num_blocks_per_query;
  const int max_blocks_per_seq = static_cast<int>(max_num_blocks_per_query);

  // Debug: print parameters for layer 0 only
  if (this->layer_index_ == 0) {
    KLLM_LOG_DEBUG << "PagedMlaAttention DEBUG layer=0"
                   << " batch_size=" << batch_size << " q_seq_len=" << q_seq_len << " num_heads=" << num_heads_
                   << " kv_lora_rank=" << kv_lora_rank_ << " qk_rope_head_dim=" << qk_rope_head_dim_
                   << " block_token_num=" << block_token_num_ << " max_context_len=" << max_context_len
                   << " max_blocks_per_seq=" << max_blocks_per_seq << " kv_cache_block_num=" << kv_cache_block_num
                   << " softmax_scale=" << softmax_scale;
  }

  // Fast-bf16 path runs decode attention entirely in xbf16: query is inputs.q_nope (xbf16, nope
  // from w_uk_t bmm + rope from RoPE v2), the KV cache is xbf16 (Step 4), and the output is written
  // as xbf16 into output (whose block is bf16-width; xbf16 shares it). The w_uv bmm downstream reads
  // it back as xbf16. Non-fast keeps the single-type T path; the query is inputs.q_nope (nope from
  // the w_uk_t bmm + rope tail rotated in place by Step 3), same buffer the fast path uses.
  // Plain if + reinterpret_cast suffices — upper layer guarantees T == bfloat16 when the switch is on.
  if (enable_fast_xbfp16_attn_) {
    ret = XpuPagedMlaAttention<xbfloat16_t, int32_t>(
        xctx, reinterpret_cast<xbfloat16_t*>(output->GetPtr<T>()),
        reinterpret_cast<const xbfloat16_t*>(q_nope_tensor.GetPtr<T>()),
        reinterpret_cast<const xbfloat16_t*>(kv_cache_base), block_table_ptr, context_len_device.GetPtr<int32_t>(),
        context_len_host.GetPtr<int32_t>(), valid_batch_host.GetPtr<int32_t>(), valid_batch_device.GetPtr<int32_t>(),
        static_cast<int64_t>(batch_size), static_cast<int64_t>(q_seq_len), static_cast<int64_t>(num_heads_),
        static_cast<int64_t>(kv_lora_rank_), static_cast<int64_t>(qk_rope_head_dim_), softmax_scale,
        static_cast<int64_t>(block_token_num_), max_context_len, static_cast<int64_t>(max_blocks_per_seq));
  } else {
    ret = XpuPagedMlaAttention<T, int32_t>(
        xctx, output->GetPtr<T>(), q_nope_ptr, kv_cache_base, block_table_ptr, context_len_device.GetPtr<int32_t>(),
        context_len_host.GetPtr<int32_t>(), valid_batch_host.GetPtr<int32_t>(), valid_batch_device.GetPtr<int32_t>(),
        static_cast<int64_t>(batch_size), static_cast<int64_t>(q_seq_len), static_cast<int64_t>(num_heads_),
        static_cast<int64_t>(kv_lora_rank_), static_cast<int64_t>(qk_rope_head_dim_), softmax_scale,
        static_cast<int64_t>(block_token_num_), max_context_len, static_cast<int64_t>(max_blocks_per_seq));
  }
  if (ret != 0) {
    KLLM_LOG_ERROR << "PagedMlaAttentionLayer: XpuPagedMlaAttention failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "XpuPagedMlaAttention failed");
  }

  // Output shape: [total_tokens, num_heads, kv_lora_rank]
  output->shape = {total_tokens, static_cast<size_t>(num_heads_), static_cast<size_t>(kv_lora_rank_)};
  // Fast path emits xbf16 data, marked TYPE_FP16 (same 2-byte width as bf16/fp16) so the downstream
  // w_uv bmm dispatches to the mixed xbf16→bf16 path. This is a LOCAL convention of the Kunlun
  // fast-bf16 decode path — see the centralized "xbf16 marker convention" block in
  // batched_matmul_layer.cpp::ForwardT for legal dtype pairs, dispatch direction, and the caller's
  // obligation to RESET the marker dtype after consuming it (e.g. multihead_latent_attention.cpp
  // resets reduce_buffer_tensors[0].dtype right after the w_uv bmm).
  // Non-fast leaves output.dtype as set by the caller (bf16/fp16).
  if (enable_fast_xbfp16_attn_) {
    output->dtype = TYPE_FP16;
  }
  return Status();
}

// Explicit instantiations for fp16 and bf16. KV_DTYPE=kAuto is the only path on Kunlun.
template Status PagedMlaAttentionLayer::ForwardT<float16, float16, llm_kernels::utils::KVCacheType::kAuto>(
    const PagedMlaAttentionInputs&, Tensor*);
template Status PagedMlaAttentionLayer::ForwardT<bfloat16, bfloat16, llm_kernels::utils::KVCacheType::kAuto>(
    const PagedMlaAttentionInputs&, Tensor*);

}  // namespace ksana_llm
