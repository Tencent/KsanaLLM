/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/mla_attention_meta_builder.h"

#include <algorithm>

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/flash_mla/flash_mla.h"
#endif
#include "configure/environment.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"

namespace ksana_llm {

void PrepareFlashMla(MLAAttentionMeta& mla_meta, DSAAttentionMeta& dsa_meta, MLASharedAttentionMeta& mla_shared,
                     DSASharedAttentionMeta& dsa_shared, const StandardAttentionMeta& input,
                     const AttentionBuilderConfig& config) {
#ifdef ENABLE_CUDA
  if (input.dp_reqs.empty()) {
    return;
  }
  PROFILE_EVENT_SCOPE(PrepareFlashMla, "PrepareFlashMla", config.rank);
  const size_t batch_size = input.q_seq_len == 0 ? 1 : input.dp_reqs.size();
  mla_meta.tile_scheduler_metadata =
      mla_shared.tile_scheduler_metadatas[input.q_seq_len == 0 ? GetDecodeTokenNumThreshold() : input.q_seq_len - 1];
  mla_meta.num_splits = mla_shared.num_splits.GetView({batch_size + 1}, mla_shared.num_splits.shape[0]);
  mla_shared.num_splits.shape[0] += mla_meta.num_splits.GetElementNumber();
  if (config.model_config.dsa == nullptr) {
    llm_kernels::nvidia::FlashMlaWorkspaceMap flash_mla_workspace_map;
    flash_mla_workspace_map.num_sm_parts = mla_meta.tile_scheduler_metadata.shape[0];
    flash_mla_workspace_map.tile_scheduler_metadata_ptr = mla_meta.tile_scheduler_metadata.GetPtr<int>();
    flash_mla_workspace_map.num_splits_ptr = mla_meta.num_splits.GetPtr<int>();
    llm_kernels::nvidia::InvokeGetMlaMetadata(input.input_length.GetPtr<int>(), flash_mla_workspace_map, batch_size,
                                              config.context->device->GetH2DStream().Get());

    // DCP: a decode step runs one FlashMLA call at the expanded head count, which needs its own
    // scheduler table (see MLASharedAttentionMeta::dcp_tile_scheduler_metadata). DCP's decode path is
    // single-token, so the table generated for q_len == 1 applies. Content is filled the same way as
    // the regular table above -- only the num_sm_parts it is sized for differs.
    if (config.dcp_size > 1 && mla_shared.dcp_tile_scheduler_metadata.GetElementNumber() > 0) {
      llm_kernels::nvidia::FlashMlaWorkspaceMap dcp_workspace_map;
      dcp_workspace_map.num_sm_parts = mla_shared.dcp_tile_scheduler_metadata.shape[0];
      dcp_workspace_map.tile_scheduler_metadata_ptr = mla_shared.dcp_tile_scheduler_metadata.GetPtr<int>();
      dcp_workspace_map.num_splits_ptr = mla_meta.num_splits.GetPtr<int>();
      llm_kernels::nvidia::InvokeGetMlaMetadata(input.input_length.GetPtr<int>(), dcp_workspace_map, batch_size,
                                                config.context->device->GetH2DStream().Get());
      mla_meta.dcp_tile_scheduler_metadata = mla_shared.dcp_tile_scheduler_metadata;
    }
  } else {
    mla_meta.tile_scheduler_metadata.shape[2] = 0;  // mark meta as uninitialized; DSA kernel fills it
    if (input.q_seq_len > 0) {
      dsa_meta.paged_schedule_meta = dsa_shared.paged_schedule_metas[input.q_seq_len - 1];
      dsa_meta.paged_schedule_meta.shape[2] = 0;  // mark meta as uninitialized
    }
  }
#endif
}

void PrepareChunkKV(MLASharedAttentionMeta& mla_shared, const FlashAttentionMeta& flash_meta,
                    const AttentionBuilderConfig& config) {
// TODO(zhongzhicao): kunlun平台采用两步attention，可以按照prefix的长度调度
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN) || defined(ENABLE_DCU)
  const int max_chunked_kv_tokens = mla_shared.max_chunked_kv_tokens;

  size_t num_chunks = 0;
  int* batch_starts_ptr = mla_shared.chunk_kv_batch_starts_host.GetPtr<int>();
  mla_shared.chunk_kv_cu_extend_lens_list.clear();
  mla_shared.chunk_kv_cu_seq_lens_list.clear();
#ifdef ENABLE_KUNLUN
  // Per-chunk cross-attention max_seq hints (Kunlun two-step prefill). q side = max q_len (new) over
  // the chunk; kv side = max PREFIX length (= max(total_len - q_len)) over the chunk — Kunlun cross-attn
  // reads prefix-only KV. Filled per chunk below; consumed by FlashMlaAttentionLayer::ForwardMlaChunk.
  int* chunk_max_q_ptr = mla_shared.chunk_kv_max_q_host.GetPtr<int>();
  int* chunk_max_prefix_ptr = mla_shared.chunk_kv_max_prefix_host.GetPtr<int>();
#endif

  // PCP: a CP request contributes two disjoint zigzag chunks (flash_meta.slots), each with its own
  // causal extent (slot.causal_len), rather than one contiguous [0, seq_len) segment. The varlen
  // attention kernel (MlaAttenVarlenAbsorb) reads chunk_kv_cu_extend_lens/chunk_kv_cu_seq_lens
  // directly as its Q/KV cu_seqlens, so packing must happen at slot granularity here, or the two
  // chunks would be merged into one causal segment and the low chunk would see tokens past its
  // true absolute position.
  //
  // Unlike plain (non-CP) chunking, a slot's causal window is a *prefix* of the full gathered
  // sequence, not a disjoint range -- the low and high chunk of one request both read from the same
  // KV starting point, just to different depths. Packing more than one slot into a single varlen
  // call would require each slot's causal prefix to occupy its own, separately-materialized copy in
  // the packed KV buffer (the ranges overlap, so they cannot share one contiguous slice the way two
  // different requests' disjoint KV ranges can). No such duplication step exists today, so under CP
  // every chunk holds exactly one slot; ForwardT's chunk loop then reads a slot's KV as a single
  // contiguous prefix straight out of the gathered buffer.
  const bool cp_local_prefill = !flash_meta.slots.empty();
  const int unit_count =
      cp_local_prefill ? static_cast<int>(flash_meta.slots.size()) : static_cast<int>(flash_meta.dp_reqs.size());
  auto unit_extend_len = [&](int i) {
    return cp_local_prefill ? flash_meta.slots[i].local_tokens
                            : static_cast<int>(flash_meta.dp_reqs[i]->GetInputIdsLength());
  };
  auto unit_seq_len = [&](int i) {
    return cp_local_prefill ? flash_meta.slots[i].causal_len
                            : static_cast<int>(flash_meta.dp_reqs[i]->forwarding_tokens->size());
  };

  // Greedily pack consecutive units (requests) into the same chunk while the summed sequence length
  // fits within max_chunked_kv_tokens; start a new chunk when it would overflow. Under PCP, packing
  // is disabled (see comment above) so every chunk holds exactly one slot.
  for (int i = 0; i < unit_count;) {
#ifdef ENABLE_KUNLUN
    const size_t chunk_idx = num_chunks;  // chunk being opened (batch_starts_ptr written next line)
    int cur_max_q = 0;
    int cur_max_prefix = 0;
#endif
    batch_starts_ptr[num_chunks++] = i;

    int cur_extend_len_sum = 0;
    int cur_seq_len_sum = 0;
    mla_shared.chunk_kv_cu_extend_lens_list.push_back(0);
    mla_shared.chunk_kv_cu_seq_lens_list.push_back(0);

    do {
      const int req_q_len = unit_extend_len(i);      // new tokens (slot-local under CP)
      const int req_total_len = unit_seq_len(i);     // prefix + new (slot causal len under CP)
      cur_extend_len_sum += req_q_len;
      cur_seq_len_sum += req_total_len;
      mla_shared.chunk_kv_cu_extend_lens_list.push_back(cur_extend_len_sum);
      mla_shared.chunk_kv_cu_seq_lens_list.push_back(cur_seq_len_sum);
#ifdef ENABLE_KUNLUN
      cur_max_q = std::max(cur_max_q, req_q_len);
      cur_max_prefix = std::max(cur_max_prefix, req_total_len - req_q_len);  // prefix_len = total - q
#endif
      ++i;
    } while (!cp_local_prefill && i < unit_count && cur_seq_len_sum + unit_seq_len(i) <= max_chunked_kv_tokens);
#ifdef ENABLE_KUNLUN
    chunk_max_q_ptr[chunk_idx] = cur_max_q;
    chunk_max_prefix_ptr[chunk_idx] = cur_max_prefix;
#endif
  }
  // Sentinel: lets consumers compute the last chunk's size from consecutive differences.
  batch_starts_ptr[num_chunks++] = unit_count;
  mla_shared.chunk_kv_batch_starts_host.shape[0] = num_chunks;

  auto& stream = config.context->device->GetH2DStream();

  auto& extend_list = mla_shared.chunk_kv_cu_extend_lens_list;
  mla_shared.chunk_kv_cu_extend_lens_tensor.shape = {extend_list.size()};
  MemcpyAsync(mla_shared.chunk_kv_cu_extend_lens_tensor.GetPtr<void>(), extend_list.data(),
              extend_list.size() * sizeof(int), MEMCPY_HOST_TO_DEVICE, stream);

  auto& seq_list = mla_shared.chunk_kv_cu_seq_lens_list;
  mla_shared.chunk_kv_cu_seq_lens_tensor.shape = {seq_list.size()};
  MemcpyAsync(mla_shared.chunk_kv_cu_seq_lens_tensor.GetPtr<void>(), seq_list.data(), seq_list.size() * sizeof(int),
              MEMCPY_HOST_TO_DEVICE, stream);
#endif
}

}  // namespace ksana_llm
