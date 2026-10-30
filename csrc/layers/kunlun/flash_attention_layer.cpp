/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/flash_attention_layer.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "device/device_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "layers/attention_layer.h"  // DISPATCH_BY_DTYPE_AND_KVTYPE

namespace ksana_llm {

Status FlashAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                 std::shared_ptr<Context> context, int rank) {
  return AttentionLayer::Init(parameters, runtime_config, context, rank);
}

template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashAttentionLayer::ForwardT(const KunlunForwardParams& p, Tensor* output) {
  using T = SCALAR_T;
  // KunlunForwardParams fields (mirrors AclForwardParams + QK Norm weights + qlod):
  //   p.qkv                  : qkv_tensor shape [total_token_num, (num_heads + 2*num_kv_heads) * head_size]
  //   p.rotary_embedding_pos : shape [total_token_num], type int64_t
  //   p.layers_slot_mapping   : shape [layer_num * slot_mapping_dim_1], type int32_t
  //   p.k_cache_blocks_base   : k_cache shape [max_block_num, block_token_num, num_kv_heads, head_size]
  //   p.v_cache_blocks_base   : v_cache shape [max_block_num, block_token_num, num_kv_heads, head_size]
  //   p.batch_size / p.max_tokens / p.layer_block_num: scalars from forward_shape
  //     batch_size corresponds to forward_shape[7] = dp_multi_token_request_num
  //     (CUDA 13D + Kunlun [13] layout, see forwarding_context.cpp UpdateBeforeForward)
  //   p.atb_attention_attr    : shape [2], content: 0: layers_slot_mapping_dim_1; 1: max_num_blocks_per_query
  //   p.query_layernorm_weight / p.key_layernorm_weight: optional QK norm weights (may be nullptr)
  //   p.qlod                  : HOST int32 cumulative q offsets [batch_size+1] (avoids per-layer D2H cumsum)
  // output:
  //   output[0]: flash_attention_output

  // 混部 prefill+decode：decode token 打在 QKV 尾巴（NVIDIA layout）。裁掉尾部 decode 段用 TOKEN 数
  // （dp_decode_tokens, forward_shape[12]），对齐 CUDA 分支；plain decode 时它等于请求数，verify(q>1) 时才正确。
  int32_t total_token_num = static_cast<int32_t>(p.qkv->shape[0]);
  if (p.decode_token_num > 0 && total_token_num > p.decode_token_num) {
    total_token_num -= p.decode_token_num;
  }
  int64_t batch_size = static_cast<int64_t>(p.batch_size);

  output->shape[0] = total_token_num;
  output->shape[1] = this->num_heads_ * this->head_size_;
  output->dtype = p.qkv->dtype;

  namespace xpukernel = xpytorch::xpu::api;
  void* stream = context_->device->GetPrimaryComputeStream().Get();
  xdnn::Context* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));
  auto* xpuctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));

  T* qkv_ptr = p.qkv->GetPtr<T>();
  int64_t* positions = p.rotary_embedding_pos->GetPtr<int64_t>();
  T* k_cache = p.k_cache_blocks_base->GetPtr<T>();
  T* v_cache = p.v_cache_blocks_base->GetPtr<T>();
  T* output_ptr = output->GetPtr<T>();

  uint64_t* atb_attention_attr_ptr = p.atb_attention_attr->GetPtr<uint64_t>();
  uint64_t slot_mapping_dim_1 = atb_attention_attr_ptr[0];
  int32_t* slot_mapping = p.layers_slot_mapping->GetPtr<int32_t>() + this->layer_index_ * slot_mapping_dim_1;

  int q_dim = num_heads_ * head_size_;
  int kv_dim = num_kv_heads_ * head_size_;
  int qkv_stride = q_dim + 2 * kv_dim;

  size_t q_bytes = static_cast<size_t>(total_token_num) * q_dim * sizeof(T);
  size_t kv_bytes = static_cast<size_t>(total_token_num) * kv_dim * sizeof(T);

  T* workspace = workspace_buffer_->GetPtr<T>();
  T* q_cont = workspace;
  T* k_cont = reinterpret_cast<T*>(reinterpret_cast<char*>(workspace) + q_bytes);
  T* v_cont = reinterpret_cast<T*>(reinterpret_cast<char*>(workspace) + q_bytes + kv_bytes);

  const void* cos_sin_cache = rotary_embedding_klx_ ? rotary_embedding_klx_->GetCosSinCache() : nullptr;
  const bool use_neox_cache = rotary_embedding_klx_.has_value() &&
                              rotary_embedding_klx_->GetCosSinCacheLayout() == kunlun::CosSinCacheLayout::kNeox;

  // Fused path: split(QKV) + RMSNorm(Q,K) + RoPE(Q,K) in one kernel when qk_norm enabled.
  // Norm weights are kept in original dtype (T) — no fp32 cast needed.
  bool use_fused_split_norm_rope = false;
  if constexpr (std::is_same_v<T, float16> || std::is_same_v<T, bfloat16>) {
    if (!no_rope_ && use_neox_cache && p.query_layernorm_weight != nullptr && p.key_layernorm_weight != nullptr) {
      const T* q_norm_weight = p.query_layernorm_weight->GetPtr<T>(/*check_nullptr=*/false);
      const T* k_norm_weight = p.key_layernorm_weight->GetPtr<T>(/*check_nullptr=*/false);
      if (q_norm_weight != nullptr && k_norm_weight != nullptr) {
        int fused_ret = XpuSplitNormRopeNeox<T>(
            xctx, qkv_ptr, reinterpret_cast<const T*>(cos_sin_cache), q_norm_weight, k_norm_weight, positions, q_cont,
            k_cont, v_cont, static_cast<int64_t>(total_token_num), static_cast<int64_t>(max_position_embeddings_),
            static_cast<int64_t>(num_heads_), static_cast<int64_t>(num_kv_heads_), static_cast<int64_t>(head_size_),
            static_cast<int64_t>(EffRotaryDim()), layernorm_eps_);
        if (fused_ret == 0) {
          use_fused_split_norm_rope = true;
        } else {
          return Status(RET_RUNTIME_FAILED,
                        "FlashAttentionLayer: fused split_norm_rope_neox failed, ret=" + std::to_string(fused_ret));
        }
      }
    }

    // Models WITHOUT QK-Norm: still fuse split(QKV)+RoPE into a single kernel.
    // Replaces 3x copy2d + 1x rotary_embedding_neox with one launch.
    if (!use_fused_split_norm_rope && !split_rope_fusion_failed_ && IsSplitRopeFusionEnabled() && !use_qk_norm_ &&
        !enable_qk_pre_norm_before_rotary_pos_ && !no_rope_ && rotary_embedding_klx_.has_value()) {
      int fused_ret = XpuSplitRopeNeox<T>(xctx, qkv_ptr, reinterpret_cast<const T*>(cos_sin_cache), positions, q_cont,
                                          k_cont, v_cont, static_cast<int64_t>(total_token_num),
                                          static_cast<int64_t>(max_position_embeddings_),
                                          static_cast<int64_t>(num_heads_), static_cast<int64_t>(num_kv_heads_),
                                          static_cast<int64_t>(head_size_), static_cast<int64_t>(EffRotaryDim()));
      if (fused_ret == 0) {
        use_fused_split_norm_rope = true;
      } else {
        split_rope_fusion_failed_ = true;
        KLLM_LOG_WARNING << "FlashAttentionLayer: fused split_rotary_embedding failed (ret=" << fused_ret
                         << "), permanently falling back to separate kernels for this layer";
      }
    }
  }

  // The single NeoX table cannot be read by the compact-cache fallback kernel.
  if (!use_fused_split_norm_rope && !no_rope_ && use_neox_cache) {
    return Status(RET_RUNTIME_FAILED, "FlashAttentionLayer: NeoX cos/sin layout requires QK-norm fusion weights");
  }

  if (!use_fused_split_norm_rope) {
    // 1. QKV split: split the packed [total_token_num, qkv_stride] tensor into
    //    contiguous Q/K/V outputs along axis=1 (one launch, equivalent to the
    //    3x XpuCopy2d above). XpuSplit is the canonical Kunlun split used in
    //    SplitLayer; split_list sums to qkv_stride (= q_dim + 2*kv_dim).
    if (XpuSplit<T>(xpuctx, qkv_ptr, {q_cont, k_cont, v_cont},
                    {static_cast<int64_t>(total_token_num), static_cast<int64_t>(qkv_stride)},
                    {static_cast<int64_t>(q_dim), static_cast<int64_t>(kv_dim), static_cast<int64_t>(kv_dim)},
                    /*axis=*/1) != 0) {
      return Status(RET_RUNTIME_FAILED, "split QKV failed");
    }

    // 1.5 QK Norm: apply RMSNorm per-head to Q and K before RoPE.
    // Norm weights are kept in original dtype (T) — no fp32 cast on load (load_attn_norm just
    // MoveToDevice), so read them as T and use the TW=T kernel instantiation. This matches the
    // fused split_norm_rope path above and the decode path in paged_attention_layer.cpp; the
    // XpuRmsLayerNorm kernel only provides TW==T instantiations (no fp32-weight fallback).
    if ((use_qk_norm_ || enable_qk_pre_norm_before_rotary_pos_) && p.query_layernorm_weight != nullptr &&
        p.key_layernorm_weight != nullptr) {
      const T* q_norm = p.query_layernorm_weight->GetPtr<T>(/*check_nullptr=*/false);
      const T* k_norm = p.key_layernorm_weight->GetPtr<T>(/*check_nullptr=*/false);
      if (q_norm != nullptr && k_norm != nullptr) {
        int64_t q_rows = static_cast<int64_t>(total_token_num) * num_heads_;
        int64_t k_rows = static_cast<int64_t>(total_token_num) * num_kv_heads_;
        int64_t cols = head_size_;
        XpuRmsLayerNorm<T, T, T>(xctx, q_cont, q_cont, q_rows, cols, layernorm_eps_, q_norm, /*bias=*/nullptr,
                                 /*var=*/nullptr);
        XpuRmsLayerNorm<T, T, T>(xctx, k_cont, k_cont, k_rows, cols, layernorm_eps_, k_norm, /*bias=*/nullptr,
                                 /*var=*/nullptr);
      } else {
        KLLM_LOG_WARNING << "FlashAttentionLayer: QK norm enabled but weights are null";
      }
    }

    // 2. RoPE: infer_ops::rotary_embedding_neox (fp16+bf16 device-side).
    //    cos_sin_cache stores [max_pos, rot_dim] with [cos_half | sin_half] in T.
    if constexpr (std::is_same_v<T, float16> || std::is_same_v<T, bfloat16>) {
      if (!no_rope_ && rotary_embedding_klx_.has_value() && !use_neox_cache) {
        // rot_dim is the RoPE width, NOT head_size_: for partial-rotary models (Qwen3.5,
        // rotary_dim = head_dim * partial_rotary_factor) the cos_sin_cache is only rotary_dim
        // wide, so passing head_size_ would over-read the cache (device fault).
        const int rot_dim = EffRotaryDim();
        int rope_ret =
            XpuRotaryEmbeddingNeox<T>(xctx, positions, q_cont, k_cont, reinterpret_cast<const T*>(cos_sin_cache),
                                      rot_dim, num_heads_, num_kv_heads_, head_size_, total_token_num);
        KLLM_CHECK_WITH_INFO(rope_ret == 0,
                             fmt::format("FlashAttentionLayer: XpuRotaryEmbeddingNeox failed, ret={}", rope_ret));
      }
    }
  }

  // 3. Flash Attention
  // Reuse the xdnn Context already obtained at function top (xctx): GetXdnnContext on the
  // primary compute stream returns the same handle, so the previous separate xctx_attn was
  // a redundant re-fetch.

  // Use pre-computed qlod host tensor (p.qlod).
  int32_t* qlod_ptr = p.qlod->GetPtr<int32_t>();
  int32_t* qlod_dev_ptr = p.qlod_device->GetPtr<int32_t>();
  // qlod_len 必须是 batch_size+1（flash 请求数+1），不能用 p.qlod->shape[0]。qlod
  // (dp_prefill_q_offset) 的 shape 在 model_input 里被设成 forward_reqs.size()+1（含 decode 请求），
  // 但 PrepareInputIds::process_func 只在 kFlash 分支推进指针，故混部 batch 里只有前 batch_size+1 项
  // 被写满，其余尾部残留上一批的脏偏移（如上批 [...,147]）。纯 prefill 批 forward_reqs.size()==flash 数，
  // shape[0] 恰等于 batch_size+1 才一直没暴露；混部时 shape[0]>batch_size+1，把脏尾和错误长度一起喂给 xfa
  // (len 与 batch_num 不一致) → ret=1，并令 wrapper 的 total_tokens_q=qlod[len-1] 读到脏值、findmax 越界。
  int qlod_len = static_cast<int>(batch_size) + 1;

  // EXTEND vs pure prefill. p.block_table != nullptr marks the EAGLE3 draft draft_step=0 batch:
  // kv = cached prefix (in the paged draft pool) + new tokens; q = the new-token suffix. The kernel
  // (flash_attention_context_kv_cache) derives prefix_len = kvlod[i]-qlod[i] per seq, reads that
  // prefix from k_cache/v_cache via block_table (non-causal), takes the new k/v from k_cont/v_cont
  // (causal), and fuses the two by LSE. Pure prefill keeps kvlod==qlod, block_table==nullptr — the
  // call is then byte-identical to the pre-extend behaviour.
  const bool extend = (p.block_table != nullptr);

  int32_t* kvlod_ptr;
  int32_t* kvlod_dev_ptr;
  int kvlod_len;
  int64_t max_seq_q;
  int64_t max_seq_kv;
  const T* k_cache_arg = nullptr;
  const T* v_cache_arg = nullptr;
  const int32_t* block_table_arg = nullptr;
  int64_t block_size_arg = -1;
  int64_t max_blocks_arg = -1;

  if (extend) {
    kvlod_ptr = p.kvlod->GetPtr<int32_t>();
    kvlod_dev_ptr = p.kvlod_device->GetPtr<int32_t>();
    // 同 qlod_len：kvlod (dp_input_offset) 也只在 kFlash 分支推进，shape[0] 在混部时会多算 decode 请求。
    kvlod_len = static_cast<int>(batch_size) + 1;
    k_cache_arg = k_cache;  // draft pool K base (p.k_cache_blocks_base, routed by use_draft_kv_pool_)
    v_cache_arg = v_cache;  // draft pool V base
    block_table_arg = p.block_table->GetPtr<int32_t>();
    block_size_arg = static_cast<int64_t>(block_token_num_);
    max_blocks_arg = static_cast<int64_t>(atb_attention_attr_ptr[1]);  // max_num_blocks_per_query
  } else {
    // 纯 prefill：kvlod 别名 qlod（无前缀，kv 跨度==q 跨度）。
    kvlod_ptr = qlod_ptr;
    kvlod_dev_ptr = qlod_dev_ptr;
    kvlod_len = qlod_len;
  }
  // max_seq_q / max_seq_kv are precomputed in model_input (flash dp group) and passed via
  // KunlunForwardParams, replacing the old per-forward HOST lod 逐差分 here:
  //   max_seq_q  = forward_shape[14] = dp_multi_token_request_max_new_tokens (max q_len / new tokens)
  //   max_seq_kv = extend ? forward_shape[8] (max total_len, prefix+new) : forward_shape[14]
  max_seq_q = static_cast<int64_t>(p.max_seq_q);
  max_seq_kv = static_cast<int64_t>(p.max_seq_kv);
  // alpha = 1.0 because the xfa kernel internally applies 1/sqrt(head_dim).
  // See history note in xsglang reference: passing 1/sqrt(d) here would double-scale.
  float softmax_scale = 1.0f;

  int ret = XpuFlashAttentionContext<T, T, int32_t>(
      xctx, q_cont, k_cont, v_cont, k_cache_arg, v_cache_arg, output_ptr, batch_size, max_seq_q, max_seq_kv,
      /*max_seq_cache=*/0, num_heads_, num_kv_heads_, head_size_, is_causal_, softmax_scale, qlod_ptr, qlod_len,
      kvlod_ptr, kvlod_len,
      /*cachelod=*/nullptr, /*cachelod_len=*/0, block_table_arg, block_size_arg, max_blocks_arg,
      /*qlod_device=*/qlod_dev_ptr, /*kvlod_device=*/kvlod_dev_ptr);
  if (ret != 0) {
    KLLM_LOG_ERROR << "FlashAttentionLayer: XpuFlashAttentionContext failed, ret=" << ret;
    return Status(RET_RUNTIME_FAILED, "XpuFlashAttentionContext failed");
  }

  // 4. KV cache scatter — gated by use_cache.
  if (p.use_cache) {
    int64_t num_blocks = p.k_cache_blocks_base->shape[0];
    int kv_ret = XpuReshapeCachedKV<T>(
        xctx, k_cont, v_cont, k_cache, v_cache, slot_mapping, static_cast<int64_t>(total_token_num), num_blocks,
        static_cast<int64_t>(num_kv_heads_), static_cast<int64_t>(head_size_), static_cast<int64_t>(block_token_num_));
    if (kv_ret != 0) {
      KLLM_LOG_ERROR << "FlashAttentionLayer: reshape_cached_kv failed, ret=" << kv_ret;
    }
  }
  return Status();
}

Status FlashAttentionLayer::Forward(const KunlunForwardParams& p, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, p, output);
}

// Explicit instantiations for fp16 and bf16. KV_DTYPE=kAuto is the only path on Kunlun.
template Status FlashAttentionLayer::ForwardT<float16, float16, llm_kernels::utils::KVCacheType::kAuto>(
    const KunlunForwardParams&, Tensor*);
template Status FlashAttentionLayer::ForwardT<bfloat16, bfloat16, llm_kernels::utils::KVCacheType::kAuto>(
    const KunlunForwardParams&, Tensor*);

}  // namespace ksana_llm
