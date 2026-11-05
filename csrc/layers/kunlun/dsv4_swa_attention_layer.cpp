/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <infer_ops_fusion.h>
#include <infer_ops_rope.h>

#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/kunlun/dsv41_mqa_meta.h"
#include "layers/paged_dsv4_attention_layer.h"

namespace ksana_llm {
namespace {

Status ForwardDsv4Swa(const Dsv4AttentionInputs& inputs, Tensor* output, Context* context, int layer_index,
                      int num_heads, int head_dim, int rope_dim, int max_position, float scale,
                      const float* cos_sin_cache) {
  const int64_t token_num = inputs.q->shape[0];
  if (token_num == 0) return Status();

  const auto& meta = *inputs.mqa_meta;
  const auto& layer = meta.layers->at(layer_index);
  KLLM_CHECK(meta.token_num == size_t(token_num));
  KLLM_CHECK_WITH_INFO(!meta.noncausal || layer.compress_ratio == 0,
                       "DSpark noncausal attention requires SWA-only draft layers");

  auto* xctx = static_cast<xdnn::Context*>(
      context->device->ext->GetXdnnContext(context->device->GetPrimaryComputeStream().Get()));
  auto* q = inputs.q->GetPtr<bfloat16>();
  auto* kv = inputs.kv->GetPtr<bfloat16>();
  const auto* positions = meta.positions_tensor.GetPtr<int64_t>();
  KLLM_CHECK_WITH_INFO(head_dim == 512 && rope_dim == 64 && num_heads != 2,
                       "Fused SWA RoPE requires head_dim=512, rope_dim=64 and num_heads!=2");

  // Q is already normalized. Fuse RoPE, in-place XB Q output and the paged XB KV write.
  int ret = infer_ops::fused_deepseek_v4_qnorm_rope_kv_insert<xdnn_t<bfloat16>, xbfloat16_t, xbfloat16_t>(
      xctx, xcast(q), xcast(kv), cos_sin_cache, positions, meta.slot_mapping_tensor.GetPtr<int64_t>(),
      reinterpret_cast<xbfloat16_t*>(q), reinterpret_cast<xbfloat16_t*>(layer.swa_cache), token_num, token_num,
      num_heads, /*cache_block_size=*/1, /*kv_block_stride=*/head_dim * sizeof(uint16_t),
      /*eps=*/1e-6f, /*scale=*/nullptr, /*force_sdnn=*/false, /*is_compress=*/false, /*apply_qnorm=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED,
                  fmt::format("Dsv4SwaAttentionLayer: fused RoPE and cache write failed, ret={}", ret));
  }

  const bool has_compressed_kv = layer.compress_ratio > 0 && inputs.extra_indices != nullptr;
  const int64_t topk_columns = has_compressed_kv ? inputs.extra_indices->shape[1] : 0;
  // Bounded replay points its below-floor window columns at this layer's row 0 of the reserved physical SWA
  // block 0. That block is never bound to a request and only this clear writes it, so the row stays zero for the
  // rest of the process: each layer clears its own row exactly once. Clearing per step (or per batch) would add
  // one kernel launch per late layer per step for a row that is already zero.
  if (meta.zero_floor_row && !layer.zero_row_cleared) {
    auto* zero_ctx = static_cast<xpytorch::xpu::api::Context*>(
        context->device->ext->GetXpuKernelContext(context->device->GetPrimaryComputeStream().Get()));
    const int zero_ret = XpuConstant<bfloat16>(zero_ctx, static_cast<bfloat16*>(layer.swa_cache), head_dim,
                                               static_cast<bfloat16>(0));
    if (zero_ret != 0) {
      return Status(RET_INFER_FAILED,
                    fmt::format("Dsv4SwaAttentionLayer: clearing replay zero SWA row failed, ret={}", zero_ret));
    }
    layer.zero_row_cleared = true;
  }
  const int64_t batch_num = meta.kv_len_host.size();
  auto* attn_ctx = static_cast<xdnn::Context*>(context->device->ext->GetMultiStreamContext());
  // One joint softmax includes the sink once. DSpark uses one query per draft
  // token and a wider, noncausal window prepared by the metadata.
  ret = XpuHybridAttention<xbfloat16_t, int32_t>(
      attn_ctx, reinterpret_cast<const xbfloat16_t*>(q), reinterpret_cast<const xbfloat16_t*>(layer.swa_cache),
      meta.window_indices_tensor.GetPtr<int32_t>(),
      has_compressed_kv ? reinterpret_cast<const xbfloat16_t*>(layer.compressed_cache) : nullptr,
      has_compressed_kv ? inputs.extra_indices->GetPtr<int32_t>() : nullptr, output->GetPtr<bfloat16>(),
      /*max_logits=*/nullptr, /*lse=*/nullptr, batch_num, meta.max_seq_q, meta.max_seq_kv,
      /*max_seq_com_kv=*/topk_columns, num_heads, head_dim, meta.query_start_loc_host.data(),
      static_cast<int>(batch_num + 1), meta.query_start_loc_tensor.GetPtr<int32_t>(), meta.kv_len_host.data(),
      static_cast<int>(batch_num), meta.kv_len_tensor.GetPtr<int32_t>(), scale, !meta.noncausal, meta.window_width,
      /*compress_ratio=*/std::max(layer.compress_ratio, uint32_t{1}), /*com_topk=*/topk_columns,
      inputs.attn_sink->GetPtr<float>(), layer.swa_rows, has_compressed_kv ? layer.compressed_rows : -1,
      context->device->GetSecondaryComputeStream().Get());
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("Dsv4SwaAttentionLayer: hybrid attention failed, ret={}", ret));
  }

  // Undo the absorbed output's rotation on the same GPT-J rope tail.
  ret = infer_ops::rotary_embedding<xdnn_t<bfloat16>, int64_t, float>(
      xctx, positions, reinterpret_cast<xdnn_t<bfloat16>*>(output->GetPtr<void>()), /*key=*/nullptr, cos_sin_cache,
      rope_dim, /*query_stride=*/static_cast<int64_t>(num_heads) * head_dim, /*key_stride=*/0,
      /*head_stride=*/head_dim, num_heads, /*num_kv_heads=*/0, head_dim, token_num, max_position,
      /*is_neox=*/false, head_dim - rope_dim, /*inverse=*/true, /*force_sdnn=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("Dsv4SwaAttentionLayer: output inverse RoPE failed, ret={}", ret));
  }
  return Status();
}

}  // namespace

Status FlashDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  KLLM_CHECK_WITH_INFO(rotary_embedding_klx_.has_value(), "Dsv4SwaAttentionLayer requires a RoPE cache");
  return Status();
}

Status FlashDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  return ForwardDsv4Swa(inputs, output, context_.get(), layer_index_, num_heads_, head_size_, qk_rope_head_dim_,
                        max_position_embeddings_, attn_scale_,
                        static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()));
}

Status PagedDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  KLLM_CHECK_WITH_INFO(rotary_embedding_klx_.has_value(), "Dsv4SwaAttentionLayer requires a RoPE cache");
  return Status();
}

Status PagedDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  return ForwardDsv4Swa(inputs, output, context_.get(), layer_index_, num_heads_, head_size_, qk_rope_head_dim_,
                        max_position_embeddings_, attn_scale_,
                        static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()));
}

}  // namespace ksana_llm
