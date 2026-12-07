/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/compressor_layer.h"

#include <fmt/core.h>
#include <infer_ops.h>
#include <infer_ops_rope.h>

#include "configure/model_structures.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/compressor_kernels_launcher.h"
#include "layers/attention_layer.h"
#include "layers/position_encoding.h"
#include "utils/logger.h"

namespace ksana_llm {

Status CompressorLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                             std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  KLLM_CHECK_WITH_INFO(inter_data_type_ == DataType::TYPE_BF16,
                       fmt::format("CompressorLayer: unsupported inter_data_type {}", GetTypeString(inter_data_type_)));

  int param_idx = 0;
  compress_ratio_ = std::any_cast<uint32_t>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(
      compress_ratio_ == 1 || compress_ratio_ == 2,
      fmt::format("CompressorLayer: the Kunlun V4.1 compressor supports ratio 1/2, got {}", compress_ratio_));
  const int n_heads = std::any_cast<int>(parameters[param_idx++]);
  head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(head_dim_ == 512,
                       fmt::format("CompressorLayer: C1/C2 requires head_dim 512, got {}", head_dim_));
  rope_head_dim_ = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(rope_head_dim_ == 64,
                       fmt::format("CompressorLayer: C1/C2 requires a 64-wide rope tail, got {}", rope_head_dim_));
  rms_norm_eps_ = std::any_cast<float>(parameters[param_idx++]);
  layer_idx_ = std::any_cast<int>(parameters[param_idx++]);
  is_overlap_ = false;

  const PositionEncoding position_encoding = std::any_cast<PositionEncoding>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(position_encoding == PositionEncoding::ROPE,
                       fmt::format("CompressorLayer: unsupported position encoding {}", position_encoding));
  const float compress_rope_theta = std::any_cast<float>(parameters[param_idx++]);
  freqs_cis_ = std::any_cast<void*>(parameters[param_idx++]);
  indexer_freqs_cis_ = std::any_cast<void*>(parameters[param_idx++]);
  const auto rope_scaling_factor_config = std::any_cast<RoPEScalingFactor>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(rope_scaling_factor_config.type == "yarn",
                       fmt::format("CompressorLayer: unsupported rope type {}", rope_scaling_factor_config.type));
  max_position_embeddings_ = std::any_cast<int>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(max_position_embeddings_ > 0, "CompressorLayer: max_position_embeddings is required");

  const int block_token_num = std::any_cast<int>(parameters[param_idx++]);
  const uint32_t compressed_page_size = static_cast<uint32_t>(block_token_num) / compress_ratio_;
  KLLM_CHECK(compressed_page_size > 0 && (compressed_page_size & (compressed_page_size - 1)) == 0);
  compressed_page_bits_ = __builtin_ctz(compressed_page_size);
  page_stride_ = std::any_cast<int64_t>(parameters[param_idx++]);
  kv_cache_dtype_ = std::any_cast<DataType>(parameters[param_idx++]);
  compressor_dtype_ = std::any_cast<DataType>(parameters[param_idx++]);
  KLLM_CHECK_WITH_INFO(compressor_dtype_ == TYPE_FP32,
                       fmt::format("CompressorLayer: the Kunlun compressor requires an fp32 state, got {}",
                                   GetTypeString(compressor_dtype_)));

  Stream& stream = context_->device->GetPrimaryComputeStream();
  STATUS_CHECK_RETURN(InitYarnRotaryEmbedding(rotary_embedding_klx_, rope_scaling_factor_config, freqs_cis_,
                                              compress_rope_theta, rope_head_dim_, max_position_embeddings_, head_dim_,
                                              n_heads, /*is_neox=*/false, stream));
  return Status();
}

// ── ratio 1 ────────────────────────────────────────────────────────────────

Status CompressorLayer::ForwardC1(const Tensor* kv_score_input, const Tensor* norm_weight, const Tensor* positions,
                                  const Tensor* layer_kv_cache_ptr, const Tensor* compressed_out_loc, Tensor* output) {
  KLLM_CHECK(compress_ratio_ == 1);
  KLLM_CHECK_WITH_INFO(kv_score_input->dtype == TYPE_BF16, "ForwardC1 requires a BF16 kv_score_input");
  KLLM_CHECK_WITH_INFO(norm_weight->dtype == TYPE_BF16, "ForwardC1 requires a BF16 norm_weight");
  KLLM_CHECK_WITH_INFO(positions->dtype == TYPE_INT64, "ForwardC1 requires INT64 positions");
  KLLM_CHECK(rotary_embedding_klx_.has_value());
  STATUS_CHECK_RETURN(NormalizeC1(*kv_score_input, *norm_weight, *output));
  return StoreCompressed(*output, *positions, *layer_kv_cache_ptr, *compressed_out_loc);
}

Status CompressorLayer::NormalizeC1(const Tensor& input, const Tensor& norm_weight, Tensor& latent) {
  KLLM_CHECK(compress_ratio_ == 1 && input.dtype == TYPE_BF16 && norm_weight.dtype == TYPE_BF16);
  const size_t rows = input.shape[0];
  latent.shape = {rows, static_cast<size_t>(head_dim_)};
  latent.dtype = TYPE_BF16;
  if (rows == 0) return Status();

  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  const int ret = XpuRmsLayerNorm<bfloat16, bfloat16, bfloat16>(
      xctx, input.GetPtr<bfloat16>(), latent.GetPtr<bfloat16>(), rows, head_dim_, rms_norm_eps_,
      norm_weight.GetPtr<bfloat16>(), /*bias=*/nullptr, /*var=*/nullptr);
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("ForwardC1: RMSNorm failed, ret={}", ret));
  return Status();
}

Status CompressorLayer::StoreCompressed(const Tensor& latent, const Tensor& positions, const Tensor& layer_kv_cache_ptr,
                                        const Tensor& slots) {
  KLLM_CHECK(latent.dtype == TYPE_BF16 && positions.dtype == TYPE_INT64 && slots.dtype == TYPE_INT64);
  const size_t rows = latent.shape[0];
  if (rows == 0) return Status();

  Stream& stream = context_->device->GetPrimaryComputeStream();
  auto* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));
  auto* cache = static_cast<xbfloat16_t*>(layer_kv_cache_ptr.GetPtr<void*>()[1 + layer_idx_ * 2]);
  const int ret = launch_compressor_rope_kv_insert(latent.GetPtr<void>(), static_cast<const float*>(freqs_cis_),
                                                   positions.GetPtr<int64_t>(), slots.GetPtr<int64_t>(), cache, rows,
                                                   int64_t{1} << compressed_page_bits_, page_stride_, compress_ratio_,
                                                   xctx->ncluster(), stream.Get());
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("Compressor: compressed-KV store failed, ret={}", ret));
  return Status();
}

// ── ratio 2 ────────────────────────────────────────────────────────────────

Status CompressorLayer::ForwardC2Decode(const Tensor* kv_score_input, const Tensor* norm_weight,
                                        const Tensor* layer_kv_cache_ptr, const CompressorBatchMeta& meta,
                                        Tensor* output) {
  STATUS_CHECK_RETURN(PoolC2(*kv_score_input, *norm_weight, meta, *output));
  return StoreCompressed(*output, meta.positions_tensor, *layer_kv_cache_ptr, meta.c2_out_loc_tensor);
}

Status CompressorLayer::PoolC2(const Tensor& input, const Tensor& norm_weight, const CompressorBatchMeta& meta,
                               Tensor& latent, const C2PcpRange* range) {
  static_assert(CompressorBatchMeta::type == CompressorBatchMeta::Type::kDecode);
  KLLM_CHECK(compress_ratio_ == 2 && input.dtype == TYPE_FP32 && input.dtype == compressor_dtype_);
  KLLM_CHECK(norm_weight.dtype == TYPE_BF16 && meta.positions_tensor.dtype == TYPE_INT64 &&
             meta.state_slot_tensor.dtype == TYPE_INT64);
  const uint32_t ring_size = meta.ring_size;
  KLLM_CHECK(ring_size >= 2 && (ring_size & (ring_size - 1)) == 0);
  const size_t begin = range ? range->begin : 0;
  const size_t rows = range ? range->count : input.shape[0];
  latent.shape = {rows, static_cast<size_t>(head_dim_)};
  latent.dtype = TYPE_BF16;
  if (rows == 0) return Status();

  const Tensor& query_start = range ? range->query_start_loc : meta.query_start_loc_tensor;
  const Tensor& token_to_req = range ? range->token_to_req : meta.token_to_req_tensor;
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));

  // The C2-state pool is [slot][layer][ring row] of [kv(512) | score(512)] fp32 rows, and the
  // per-layer base pointer already folds in this layer's offset inside a slot region scaled by
  // ring_size (CompressorMeta::Init). `indices[t]` names the cell as
  // `slot * ring_size + position % ring_size`, where `slot` is the flattened (request slot, layer)
  // index, so the op's BLOCK is one (slot, layer) pair: `ring_size` rows of ONE layer's
  // [kv | score]. Both strides are measured in fp32 elements.
  auto* const state = static_cast<float*>(meta.layer_state_ptr_tensor.GetPtr<void*>()[layer_idx_]);
  const int64_t state_stride1 = 2 * static_cast<int64_t>(head_dim_);
  const int64_t state_stride0 = static_cast<int64_t>(ring_size) * state_stride1;
  const int64_t num_reqs = static_cast<int64_t>(query_start.GetElementNumber()) - 1;
  const int ret = infer_ops::fused_save_compress_norm<xdnn_t<bfloat16>, xdnn_t<bfloat16>>(
      xctx, input.GetPtr<float>(), meta.positions_tensor.GetPtr<int64_t>() + begin, state,
      meta.state_slot_tensor.GetPtr<int64_t>() + begin, query_start.GetPtr<int32_t>(), token_to_req.GetPtr<int32_t>(),
      xcast(norm_weight.GetPtr<bfloat16>()), xcast_m(latent.GetPtr<bfloat16>()), rms_norm_eps_,
      /*compress_ratio=*/2, rows, num_reqs, meta.state_blocks, state_stride0, state_stride1,
      /*state_block=*/static_cast<int64_t>(ring_size));
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("ForwardC2: pooling failed, ret={}", ret));
  return Status();
}

Status CompressorLayer::RestorePcpC2State(const Tensor& input, const CompressorBatchMeta& meta) {
  KLLM_CHECK(input.dtype == TYPE_BF16);
  Stream& stream = context_->device->GetPrimaryComputeStream();
  auto* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));
  auto* state = meta.layer_state_ptr_tensor.GetPtr<float*>()[layer_idx_];
  const int ret = launch_pcp_c2_restore_state(input.GetPtr<uint16_t>(), meta.pcp_state_copies.GetPtr<int64_t>(), state,
                                              meta.pcp_state_copies.shape[0], xctx->ncluster(), stream.Get());
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("PCP C2 ring restore failed, ret={}", ret));
  return Status();
}

// ── indexer key store ──────────────────────────────────────────────────────

Status CompressorLayer::ForwardIndexerStore(const Tensor* k_input, const Tensor* norm_weight, float norm_eps,
                                            const Tensor* positions, const Tensor* layer_indexer_kv_cache_ptr,
                                            const Tensor* compressed_out_loc) {
  KLLM_CHECK(compress_ratio_ == 1 || compress_ratio_ == 2);
  KLLM_CHECK_WITH_INFO(k_input->dtype == TYPE_BF16, "ForwardIndexerStore requires a BF16 k_input");
  KLLM_CHECK_WITH_INFO(
      k_input->shape[1] == static_cast<size_t>(index_head_dim_),
      fmt::format("ForwardIndexerStore requires k_input head_dim {}, got {}", index_head_dim_, k_input->shape[1]));
  KLLM_CHECK_WITH_INFO(norm_weight->dtype == TYPE_BF16, "ForwardIndexerStore requires a BF16 norm_weight");
  KLLM_CHECK_WITH_INFO(positions->dtype == TYPE_INT64, "ForwardIndexerStore requires INT64 positions");
  KLLM_CHECK_WITH_INFO(compressed_out_loc->dtype == TYPE_INT64,
                       "ForwardIndexerStore requires INT64 compressed_out_loc");

  const size_t num_tokens = k_input->shape[0];
  if (num_tokens == 0) {
    return Status();
  }

  Stream& stream = context_->device->GetPrimaryComputeStream();
  auto* xctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream.Get()));

  // The const Tensor* does not make its backing buffer read-only. RMSNorm and RoPE below
  // overwrite the caller's writable scratch in place; the original K data must not be reused.
  int ret = XpuRmsLayerNorm<bfloat16, bfloat16, bfloat16>(
      xctx, k_input->GetPtr<bfloat16>(), k_input->GetPtr<bfloat16>(), num_tokens, index_head_dim_, norm_eps,
      norm_weight->GetPtr<bfloat16>(), /*bias=*/nullptr, /*var=*/nullptr);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("ForwardIndexerStore: indexer RMSNorm failed, ret={}", ret));
  }

  ret = infer_ops::rotary_embedding<xdnn_t<bfloat16>, int64_t, float>(
      xctx, positions->GetPtr<int64_t>(), xcast_m(k_input->GetPtr<bfloat16>()), /*key=*/nullptr,
      static_cast<const float*>(indexer_freqs_cis_), rope_head_dim_, /*query_stride=*/index_head_dim_,
      /*key_stride=*/0, /*head_stride=*/index_head_dim_, /*num_heads=*/1, /*num_kv_heads=*/0, index_head_dim_,
      num_tokens, max_position_embeddings_, /*is_neox=*/false, /*rot_offset=*/index_head_dim_ - rope_head_dim_,
      /*inverse=*/false, /*force_sdnn=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("ForwardIndexerStore: indexer RoPE failed, ret={}", ret));
  }

  auto* const cache = static_cast<xbfloat16_t*>(layer_indexer_kv_cache_ptr->GetPtr<void*>()[1 + layer_idx_ * 2]);
  const int64_t num_blocks = layer_indexer_kv_cache_ptr->GetPtr<int64_t>()[0];
  ret = infer_ops::reshape_and_cache_cast<xdnn_t<bfloat16>, xbfloat16_t, int64_t>(
      xctx, xcast(k_input->GetPtr<bfloat16>()), /*v=*/nullptr, cache, /*v_cache=*/nullptr,
      compressed_out_loc->GetPtr<int64_t>(), num_tokens, num_blocks, /*num_heads=*/1,
      /*k_head_size=*/index_head_dim_, /*v_head_size=*/index_head_dim_,
      /*block_size=*/int64_t{1} << compressed_page_bits_,
      /*block_stride=*/page_stride_ / static_cast<int64_t>(sizeof(xbfloat16_t)));
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("ForwardIndexerStore: indexer store failed, ret={}", ret));
  }
  return Status();
}

}  // namespace ksana_llm
