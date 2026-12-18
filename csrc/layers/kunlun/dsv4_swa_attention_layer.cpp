/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include <fmt/format.h>
#include <infer_ops.h>
#include <infer_ops_fusion.h>
#include <infer_ops_rope.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/environment.h"
#include "device/common_device.h"
#include "device/device_utils.h"
#include "device/kunlun/bkcl_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/attention_kernel_wrapper.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/indexer_kernels_launcher.h"
#include "layers/flash_dsv4_attention_layer.h"
#include "layers/kunlun/dsv41_mqa_meta.h"
#include "layers/paged_dsv4_attention_layer.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

namespace {

// Fused Q-norm + RoPE + XB Q output + paged SWA KV write over explicit positions and write slots. Q in-place XB cast.
Status FusedRopeKvWrite(const Dsv4AttentionInputs& inputs, void* swa_cache, const int64_t* positions,
                        const int64_t* slots, const float* cos_sin_cache, int num_heads, int head_dim,
                        int64_t token_num, Context* context) {
  auto* xctx = static_cast<xdnn::Context*>(
      context->device->ext->GetXdnnContext(context->device->GetPrimaryComputeStream().Get()));
  auto* q = inputs.q->GetPtr<bfloat16>();
  auto* kv = inputs.kv->GetPtr<bfloat16>();
  const int ret = infer_ops::fused_deepseek_v4_qnorm_rope_kv_insert<xdnn_t<bfloat16>, xbfloat16_t, xbfloat16_t>(
      xctx, xcast(q), xcast(kv), cos_sin_cache, positions, slots, reinterpret_cast<xbfloat16_t*>(q),
      reinterpret_cast<xbfloat16_t*>(swa_cache), token_num, token_num, num_heads, /*cache_block_size=*/1,
      /*kv_block_stride=*/head_dim * sizeof(uint16_t), /*eps=*/1e-6f, /*scale=*/nullptr, /*force_sdnn=*/false,
      /*is_compress=*/false, /*apply_qnorm=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED,
                  fmt::format("Dsv4SwaAttentionLayer: fused RoPE and cache write failed, ret={}", ret));
  }
  return Status();
}

// Step 1 of the single-phase path: positions and write slots come from the batch meta.
Status WriteSwaKv(const Dsv4AttentionInputs& inputs, const Dsv41MqaBatchMeta& meta, const Dsv41MqaLayerMeta& layer,
                  Context* context, int num_heads, int head_dim, const float* cos_sin_cache, int64_t token_num) {
  return FusedRopeKvWrite(inputs, layer.swa_cache, meta.positions_tensor.GetPtr<int64_t>(),
                          meta.slot_mapping_tensor.GetPtr<int64_t>(), cos_sin_cache, num_heads, head_dim, token_num,
                          context);
}

// Undoes the absorbed output's rotation on the rope tail, at the given per-token positions.
Status RopeAt(const int64_t* positions, Tensor* output, Context* context, int num_heads, int head_dim, int rope_dim,
              int max_position, const float* cos_sin_cache, int64_t token_num, bool inverse) {
  auto* xctx = static_cast<xdnn::Context*>(
      context->device->ext->GetXdnnContext(context->device->GetPrimaryComputeStream().Get()));
  const int ret = infer_ops::rotary_embedding<xdnn_t<bfloat16>, int64_t, float>(
      xctx, positions, reinterpret_cast<xdnn_t<bfloat16>*>(output->GetPtr<void>()), /*key=*/nullptr, cos_sin_cache,
      rope_dim, /*query_stride=*/static_cast<int64_t>(num_heads) * head_dim, /*key_stride=*/0,
      /*head_stride=*/head_dim, num_heads, /*num_kv_heads=*/0, head_dim, token_num, max_position,
      /*is_neox=*/false, head_dim - rope_dim, inverse, /*force_sdnn=*/false);
  if (ret != 0) {
    return Status(RET_INFER_FAILED,
                  fmt::format("Dsv4SwaAttentionLayer: RoPE failed, ret={}, inverse={}", ret, inverse));
  }
  return Status();
}

// Last step of the single-phase path: positions come from the batch meta.
Status InverseRope(const Dsv4AttentionInputs& inputs, Tensor* output, Context* context, int num_heads, int head_dim,
                   int rope_dim, int max_position, const float* cos_sin_cache, int64_t token_num) {
  return RopeAt(inputs.mqa_meta->positions_tensor.GetPtr<int64_t>(), output, context, num_heads, head_dim, rope_dim,
                max_position, cos_sin_cache, token_num, /*inverse=*/true);
}

Status ForwardDsv4Swa(const Dsv4AttentionInputs& inputs, Tensor* output, Context* context, int layer_index,
                      int num_heads, int head_dim, int rope_dim, int max_position, float scale,
                      const float* cos_sin_cache, size_t row_offset = 0) {
  const int64_t token_num = inputs.q->shape[0];
  if (token_num == 0) return Status();

  const auto& meta = *inputs.mqa_meta;
  const auto& layer = meta.layers->at(layer_index);
  KLLM_CHECK_WITH_INFO(row_offset + size_t(token_num) <= meta.token_num,
                       "SWA forward: row range does not match the batch meta token count");
  size_t request_offset = 0;
  size_t batch_num = meta.kv_len_host.GetElementNumber();
  int64_t max_seq_q = meta.max_seq_q;
  int64_t max_seq_kv = meta.max_seq_kv;
  std::vector<int32_t> q_lod;
  const int32_t* host_q_lod = meta.query_start_loc_host.GetPtr<int32_t>();
  if (row_offset != 0 || size_t(token_num) != meta.token_num) {
    // Splits are at request boundaries (prefill first, decode last). Normalize
    // only the host Q lod; all device fields remain zero-copy offset views.
    const auto q_lod_end = host_q_lod + meta.query_start_loc_host.GetElementNumber();
    const auto begin = std::lower_bound(host_q_lod, q_lod_end, row_offset);
    const auto end = std::lower_bound(begin, q_lod_end, row_offset + token_num);
    KLLM_CHECK_WITH_INFO(begin != q_lod_end && static_cast<size_t>(*begin) == row_offset &&
                             end != q_lod_end && static_cast<size_t>(*end) == row_offset + token_num,
                         "SWA forward: row splits must align with request boundaries in the batch meta");
    request_offset = begin - host_q_lod;
    batch_num = end - begin;
    max_seq_q = 1;
    for (auto it = begin; it != end; ++it) max_seq_q = std::max<int64_t>(max_seq_q, *(it + 1) - *it);
    max_seq_kv = *std::max_element(meta.kv_len_host.GetPtr<int32_t>() + request_offset,
                                   meta.kv_len_host.GetPtr<int32_t>() + request_offset + batch_num);
    if (row_offset > 0) {
      q_lod.assign(begin, end + 1);
      for (auto& value : q_lod) value -= row_offset;
      host_q_lod = q_lod.data();
    }
  }
  KLLM_CHECK_WITH_INFO(!meta.noncausal || layer.compress_ratio == 0,
                       "DSpark noncausal attention requires SWA-only draft layers");

  auto* q = inputs.q->GetPtr<bfloat16>();
  KLLM_CHECK_WITH_INFO(head_dim == 512 && rope_dim == 64 && num_heads != 2,
                       "Fused SWA RoPE requires head_dim=512, rope_dim=64 and num_heads!=2");

  // Q is already normalized. Fuse RoPE, in-place XB Q output and the paged XB KV write.
  if (row_offset == 0) {
    STATUS_CHECK_RETURN(WriteSwaKv(inputs, meta, layer, context, num_heads, head_dim, cos_sin_cache, token_num));
  } else {
    STATUS_CHECK_RETURN(FusedRopeKvWrite(inputs, layer.swa_cache, meta.positions_tensor.GetPtr<int64_t>() + row_offset,
                                         meta.slot_mapping_tensor.GetPtr<int64_t>() + row_offset, cos_sin_cache,
                                         num_heads, head_dim, token_num, context));
  }

  const bool has_compressed_kv = layer.compress_ratio > 0 && inputs.extra_indices != nullptr;
  const int64_t topk_columns = has_compressed_kv ? inputs.extra_indices->shape[1] : 0;
  // Bounded replay points its below-floor window columns at this layer's row 0 of the reserved physical SWA
  // block 0. That block is never bound to a request and only this clear writes it, so the row stays zero for the
  // rest of the process: each layer clears its own row exactly once. Clearing per step (or per batch) would add
  // one kernel launch per late layer per step for a row that is already zero.
  if (layer.zero_row_needs_clear) {
    auto* zero_ctx = static_cast<xpytorch::xpu::api::Context*>(
        context->device->ext->GetXpuKernelContext(context->device->GetPrimaryComputeStream().Get()));
    const int zero_ret =
        XpuConstant<bfloat16>(zero_ctx, static_cast<bfloat16*>(layer.swa_cache), head_dim, static_cast<bfloat16>(0));
    if (zero_ret != 0) {
      return Status(RET_INFER_FAILED,
                    fmt::format("Dsv4SwaAttentionLayer: clearing replay zero SWA row failed, ret={}", zero_ret));
    }
    layer.zero_row_needs_clear = false;
  }
  auto* attn_ctx = static_cast<xdnn::Context*>(context->device->ext->GetHybridAttentionContext());
  // One joint softmax includes the sink once. DSpark uses one query per draft
  // token and a wider, noncausal window prepared by the metadata.
  int ret = XpuHybridAttention<xbfloat16_t, int32_t>(
      attn_ctx, reinterpret_cast<const xbfloat16_t*>(q), reinterpret_cast<const xbfloat16_t*>(layer.swa_cache),
      meta.window_indices_tensor.GetPtr<int32_t>() + row_offset * meta.window_width,
      has_compressed_kv ? reinterpret_cast<const xbfloat16_t*>(layer.compressed_cache) : nullptr,
      has_compressed_kv ? inputs.extra_indices->GetPtr<int32_t>() : nullptr, output->GetPtr<bfloat16>(),
      /*max_logits=*/nullptr, /*lse=*/nullptr, batch_num, max_seq_q, max_seq_kv,
      /*max_seq_com_kv=*/topk_columns, num_heads, head_dim, host_q_lod, static_cast<int>(batch_num + 1),
      row_offset == 0 ? meta.query_start_loc_tensor.GetPtr<int32_t>() : nullptr,
      meta.kv_len_host.GetPtr<int32_t>() + request_offset, static_cast<int>(batch_num),
      meta.kv_len_tensor.GetPtr<int32_t>() + request_offset, scale, !meta.noncausal, meta.window_width,
      /*compress_ratio=*/std::max(layer.compress_ratio, uint32_t{1}), /*com_topk=*/topk_columns,
      inputs.attn_sink->GetPtr<float>(), layer.swa_rows, has_compressed_kv ? layer.compressed_rows : -1,
      IsXpuHybridAttentionDualLaunchEnabled() ? context->device->ext->GetHybridAttentionWorkspace() : nullptr);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("Dsv4SwaAttentionLayer: hybrid attention failed, ret={}", ret));
  }

  if (row_offset == 0) {
    return InverseRope(inputs, output, context, num_heads, head_dim, rope_dim, max_position, cos_sin_cache, token_num);
  }
  return RopeAt(meta.positions_tensor.GetPtr<int64_t>() + row_offset, output, context, num_heads, head_dim, rope_dim,
                max_position, cos_sin_cache, token_num, /*inverse=*/true);
}

}  // namespace

// ── Kunlun PCP two-phase (write / attend) ────────────────────────────────────
// The write covers the CP group's whole gathered new-token set: positions and write slots come from the batch meta. The
// attend covers this rank's zigzag rows. Their window rows and visible lengths are the batch's PCP plan
// (Dsv41MqaBatchMeta::pcp_*, built per step by the flash meta builder), so each layer only runs its kernels.

// Device scratch of the PCP attend: the local-width Q that XpuHybridAttention reads. Shared by the layers of ONE rank
// (same geometry, one stream, so they run one after another); never across ranks -- see AcquirePcpScratch.
struct Dsv4KunlunPcpScratch {
  std::shared_ptr<Tensor> q_compact;  // [max_rows, num_heads, head_dim] bf16
};

namespace {

// PCP attend scratch capacity, in rows: this rank's zigzag prefill share (max_step_token_num is the
// GLOBAL budget, so a rank's worst case is budget/cp_size + PartitionZigzag's 2*max_batch_size rounding
// slack) plus the batch's decode rows (max_batch_size * decode-token threshold), which every rank
// attends itself. Matches Dsv41Mqa::CreateBuffers' per_rank_max_tokens exactly.
size_t PcpScratchRows(const RuntimeConfig& runtime_config) {
  const size_t cp_size = runtime_config.parallel_basic_config.attn_cp_size;
  const size_t max_batch_size = static_cast<size_t>(runtime_config.max_batch_size);
  return DivRoundUp<size_t>(runtime_config.max_step_token_num, cp_size) + 2 * max_batch_size +
         max_batch_size * GetDecodeTokenNumThreshold();
}

std::shared_ptr<Dsv4KunlunPcpScratch> AcquirePcpScratch(int rank, int64_t max_rows, int64_t num_heads,
                                                        int64_t head_dim) {
  KLLM_CHECK_WITH_INFO(max_rows > 0, "PCP attend needs a positive row capacity");
  static std::mutex registry_mutex;
  static std::unordered_map<std::string, std::weak_ptr<Dsv4KunlunPcpScratch>> registry;
  // The key MUST carry the rank: every rank of this process runs its own layers concurrently, on its
  // OWN device, and all ranks share one geometry. A geometry-only key handed all of them the same
  // q_compact tensor -- one device's allocation, written and read by every rank at once, which is
  // exactly the nondeterministic PCP corruption. Sharing BETWEEN LAYERS of one rank stays correct:
  // those run one after another on that rank's single stream.
  const std::string key = fmt::format("{}/{}/{}/{}", rank, max_rows, num_heads, head_dim);
  std::lock_guard<std::mutex> lock(registry_mutex);
  if (auto live = registry[key].lock()) return live;

  auto scratch = std::make_shared<Dsv4KunlunPcpScratch>();
  scratch->q_compact =
      std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16,
                               std::vector<size_t>{static_cast<size_t>(max_rows), static_cast<size_t>(num_heads),
                                                   static_cast<size_t>(head_dim)});
  registry[key] = scratch;
  return scratch;
}

}  // namespace

// PCP write: the CP group's full gathered new-token set. Q is rotated in place, then repitched into the expanded buffer
// (kMinNumHeads pitch) that the shared callers slice.
Status ForwardPcpWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out, Context* context, int layer_index,
                           int num_heads, int head_dim, const float* cos_sin_cache) {
  constexpr int64_t kMinNumHeads = 64;
  const int64_t token_num = inputs.q->shape[0];
  if (token_num == 0) {
    return Status();
  }
  KLLM_CHECK_WITH_INFO(inputs.mqa_meta != nullptr && inputs.kv != nullptr, "PCP write needs the batch meta and kv");
  const auto& meta = *inputs.mqa_meta;
  const auto& layer = meta.layers->at(layer_index);
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(token_num) == meta.token_num,
                       "PCP write: the gathered token set must be the batch's full prefill set (no decode rows)");

  STATUS_CHECK_RETURN(FusedRopeKvWrite(inputs, layer.swa_cache, meta.positions_tensor.GetPtr<int64_t>(),
                                       meta.slot_mapping_tensor.GetPtr<int64_t>(), cos_sin_cache, num_heads, head_dim,
                                       token_num, context));
  Stream& stream = context->device->GetPrimaryComputeStream();
  const int ret = launch_copy_pitched_rows_u16_kernel(
      reinterpret_cast<const uint16_t*>(inputs.q->GetPtr<void>()),
      reinterpret_cast<uint16_t*>(expanded_q_out->GetPtr<void>()), token_num,
      /*src_pitch=*/static_cast<int64_t>(num_heads) * head_dim,
      /*dst_pitch=*/kMinNumHeads * head_dim, /*row_elems=*/static_cast<int64_t>(num_heads) * head_dim, stream.Get());
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("PCP write: Q expand copy failed, ret={}", ret));
  }
  return Status();
}

// PCP attend: one joint softmax over the window and local compressed rows includes the sink once.
Status AttendPcp(const Dsv4AttentionInputs& inputs, const Tensor& q, Tensor* output, Context* context, int layer_index,
                 int num_heads, int head_dim, int rope_dim, int max_position, float scale, const float* cos_sin_cache,
                 size_t row_offset = 0) {
  KLLM_CHECK_WITH_INFO(inputs.mqa_meta != nullptr && inputs.attn_sink != nullptr,
                       "PCP attend needs the batch meta and the attention sink");
  const auto& meta = *inputs.mqa_meta;
  KLLM_CHECK_WITH_INFO(!meta.noncausal, "PCP attend runs on causal batches only");
  const int64_t rows = static_cast<int64_t>(q.shape[0]);
  KLLM_CHECK_WITH_INFO(row_offset + size_t(rows) <= meta.pcp_rows, "PCP attend: local rows do not match the PCP plan");
  if (rows == 0) return Status();
  const auto& layer = meta.layers->at(layer_index);
  const bool has_com = layer.compress_ratio > 0 && inputs.extra_indices != nullptr;
  const int64_t topk_columns = has_com ? inputs.extra_indices->shape[1] : 0;
  auto* attn_ctx = static_cast<xdnn::Context*>(context->device->ext->GetHybridAttentionContext());
  const int64_t max_kv = (row_offset == 0 && size_t(rows) == meta.pcp_rows)
                             ? meta.pcp_max_kv
                             : *std::max_element(meta.pcp_kv_len_host.GetPtr<int32_t>() + row_offset,
                                                 meta.pcp_kv_len_host.GetPtr<int32_t>() + row_offset + rows);
  // The Q lod passes the base, not row_offset: valid only while pcp_q_lod_host stays one query per row.
  const int ret = XpuHybridAttention<xbfloat16_t, int32_t>(
      attn_ctx, q.GetPtr<xbfloat16_t>(), reinterpret_cast<const xbfloat16_t*>(layer.swa_cache),
      meta.pcp_win_indices_tensor.GetPtr<int32_t>() + row_offset * kDsv41SwaSize,
      has_com ? reinterpret_cast<const xbfloat16_t*>(layer.compressed_cache) : nullptr,
      has_com ? inputs.extra_indices->GetPtr<int32_t>() : nullptr, output->GetPtr<bfloat16>(),
      /*max_logits=*/nullptr, /*lse=*/nullptr, rows, /*max_seq_q=*/1, std::max<int64_t>(max_kv, 1),
      /*max_seq_com_kv=*/topk_columns, num_heads, head_dim, meta.pcp_q_lod_host.data(), static_cast<int>(rows + 1),
      /*qlod_device=*/nullptr, meta.pcp_kv_len_host.GetPtr<int32_t>() + row_offset, static_cast<int>(rows),
      meta.pcp_kv_len_tensor.GetPtr<int32_t>() + row_offset, scale, /*is_causal=*/true, kDsv41SwaSize,
      /*compress_ratio=*/std::max<int64_t>(layer.compress_ratio, 1), /*com_topk=*/topk_columns,
      inputs.attn_sink->GetPtr<float>(), layer.swa_rows,
      /*total_com_cache_token_num=*/has_com ? layer.compressed_rows : -1,
      IsXpuHybridAttentionDualLaunchEnabled() ? context->device->ext->GetHybridAttentionWorkspace() : nullptr);
  if (ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("PCP attend: hybrid attention failed, ret={}", ret));
  }

  return RopeAt(meta.pcp_positions_tensor.GetPtr<int64_t>() + row_offset, output, context, num_heads, head_dim,
                rope_dim, max_position, cos_sin_cache, rows, /*inverse=*/true);
}

Status ForwardPcpAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output,
                            Dsv4KunlunPcpScratch& scratch, Context* context, int layer_index, int num_heads,
                            int head_dim, int rope_dim, int max_position, float scale, const float* cos_sin_cache) {
  constexpr int64_t kMinNumHeads = 64;
  const size_t rows = expanded_q_in.shape[0];
  if (rows == 0) return Status();
  KLLM_CHECK_WITH_INFO(rows <= scratch.q_compact->shape[0], "PCP attend: local rows exceed scratch capacity");
  Stream& stream = context->device->GetPrimaryComputeStream();

  const int copy_ret = launch_copy_pitched_rows_u16_kernel(
      reinterpret_cast<const uint16_t*>(expanded_q_in.GetPtr<void>()),
      reinterpret_cast<uint16_t*>(scratch.q_compact->GetPtr<void>()), rows,
      /*src_pitch=*/kMinNumHeads * head_dim, /*dst_pitch=*/static_cast<int64_t>(num_heads) * head_dim,
      /*row_elems=*/static_cast<int64_t>(num_heads) * head_dim, stream.Get());
  if (copy_ret != 0) {
    return Status(RET_INFER_FAILED, fmt::format("PCP attend: Q compaction failed, ret={}", copy_ret));
  }

  auto q = scratch.q_compact->GetView({rows, static_cast<size_t>(num_heads * head_dim)});
  return AttendPcp(inputs, q, output, context, layer_index, num_heads, head_dim, rope_dim, max_position, scale,
                   cos_sin_cache);
}

// ── FlashDsv4AttentionLayer (prefill) ───────────────────────────────────────

Status FlashDsv4AttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  STATUS_CHECK_RETURN(AttentionLayer::Init(parameters, runtime_config, context, rank));
  KLLM_CHECK_WITH_INFO(rotary_embedding_klx_.has_value(), "Dsv4SwaAttentionLayer requires a RoPE cache");
  if (runtime_config.parallel_basic_config.attn_cp_size > 1) {
    kunlun_pcp_max_rows_ = PcpScratchRows(runtime_config);
  }
  return Status();
}

Status FlashDsv4AttentionLayer::Forward(const Dsv4AttentionInputs& inputs, Tensor* output) {
  return ForwardDsv4Swa(inputs, output, context_.get(), layer_index_, num_heads_, head_size_, qk_rope_head_dim_,
                        max_position_embeddings_, attn_scale_,
                        static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()));
}

Status FlashDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
  return ForwardPcpWriteOnly(inputs, expanded_q_out, context_.get(), layer_index_, num_heads_, head_size_,
                             static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()));
}

Status FlashDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in,
                                                  Tensor* output) {
  if (!kunlun_pcp_scratch_) {
    kunlun_pcp_scratch_ = AcquirePcpScratch(rank_, kunlun_pcp_max_rows_, num_heads_, head_size_);
  }
  return ForwardPcpAttendOnly(inputs, expanded_q_in, output, *kunlun_pcp_scratch_, context_.get(), layer_index_,
                              num_heads_, head_size_, qk_rope_head_dim_, max_position_embeddings_, attn_scale_,
                              static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()));
}

Status FlashDsv4AttentionLayer::ForwardPcpLocal(const Dsv4AttentionInputs& inputs, Tensor* output, size_t row_offset,
                                                bool write_kv) {
  const auto& meta = *inputs.mqa_meta;
  const auto& layer = meta.layers->at(layer_index_);
  const auto* cos_sin = static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache());
  auto* xctx = static_cast<xdnn::Context*>(
      context_->device->ext->GetXdnnContext(context_->device->GetPrimaryComputeStream().Get()));
  Tensor kv = *inputs.kv;
  const size_t rows = inputs.q->shape[0];
  KLLM_CHECK_WITH_INFO(kv.shape[0] == meta.token_num && row_offset + rows <= meta.pcp_rows,
                       "PCP local: kv rows do not match the batch meta or local rows do not match the PCP plan");
  if (write_kv && meta.token_num > 0) {
    STATUS_CHECK_RETURN(RopeAt(meta.positions_tensor.GetPtr<int64_t>(), &kv, context_.get(), 1, head_size_,
                               qk_rope_head_dim_, max_position_embeddings_, cos_sin, meta.token_num,
                               /*inverse=*/false));
    const int ret = infer_ops::reshape_and_cache_cast<xdnn_t<bfloat16>, xbfloat16_t, int64_t>(
        xctx, xcast(kv.GetPtr<bfloat16>()), /*v=*/nullptr, static_cast<xbfloat16_t*>(layer.swa_cache),
        /*v_cache=*/nullptr, meta.slot_mapping_tensor.GetPtr<int64_t>(), meta.token_num, layer.swa_rows,
        /*num_heads=*/1, head_size_, head_size_, /*block_size=*/1, /*block_stride=*/head_size_);
    if (ret != 0) {
      return Status(RET_INFER_FAILED, fmt::format("PCP SWA cache write failed, ret={}", ret));
    }
  }
  if (rows == 0) return Status();

  Tensor q = *inputs.q;
  STATUS_CHECK_RETURN(RopeAt(meta.pcp_positions_tensor.GetPtr<int64_t>() + row_offset, &q, context_.get(), num_heads_,
                             head_size_, qk_rope_head_dim_, max_position_embeddings_, cos_sin, rows,
                             /*inverse=*/false));
  const int ret =
      XpuBf16ToXbf16<bfloat16, xbfloat16_t>(xctx, q.GetPtr<bfloat16>(), q.GetPtr<xbfloat16_t>(), q.GetElementNumber());
  if (ret != 0) return Status(RET_INFER_FAILED, fmt::format("PCP Q conversion failed, ret={}", ret));
  return AttendPcp(inputs, q, output, context_.get(), layer_index_, num_heads_, head_size_, qk_rope_head_dim_,
                   max_position_embeddings_, attn_scale_, cos_sin, row_offset);
}

// ── PagedDsv4AttentionLayer (decode) ────────────────────────────────────────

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

Status PagedDsv4AttentionLayer::ForwardRows(const Dsv4AttentionInputs& inputs, Tensor* output, size_t row_offset) {
  return ForwardDsv4Swa(inputs, output, context_.get(), layer_index_, num_heads_, head_size_, qk_rope_head_dim_,
                        max_position_embeddings_, attn_scale_,
                        static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()), row_offset);
}

// DSpark split-group write: one split's own tokens, the same write as the PCP write.
Status PagedDsv4AttentionLayer::ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out) {
  return ForwardPcpWriteOnly(inputs, expanded_q_out, context_.get(), layer_index_, num_heads_, head_size_,
                             static_cast<const float*>(rotary_embedding_klx_->GetCosSinCache()));
}

// DSpark split-group attend. Not restored on Kunlun yet (see the Dsv41Mqa two-phase caller).
Status PagedDsv4AttentionLayer::ForwardAttendOnly(const Dsv4AttentionInputs&, Tensor&, Tensor*) {
  KLLM_THROW(
      "PagedDsv4AttentionLayer: DSpark noncausal split attend is not implemented on Kunlun yet (design pending "
      "with the Dsv41Mqa two-phase caller)");
}

}  // namespace ksana_llm
