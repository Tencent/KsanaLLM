/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/attention_meta_creator.h"

#include <algorithm>
#include <vector>

#include "models/base/attention_meta/flash_attention_meta_builder.h"
#include "models/base/attention_meta/paged_attention_meta_builder.h"

namespace ksana_llm {

void AttentionMetaCreator::InitStandardSharedAttentionMeta(StandardSharedAttentionMeta& shared_meta) {
  const RuntimeConfig& runtime_config = config_.runtime_config;
  const int layer_num_on_node = config_.layer_num_on_node;
  const int layer_num_per_block = runtime_config.attn_backend_config.layer_num_per_block > 0
                                      ? static_cast<int>(runtime_config.attn_backend_config.layer_num_per_block)
                                      : layer_num_on_node;
  const size_t max_table_block_num = config_.max_table_block_num;
  const size_t max_token_num = config_.max_token_num;
  const size_t max_batch_size = runtime_config.max_batch_size;

  // Sized for the B×N request-major metas produced by DCP+MTP splitting (same pattern as
  // kv_cache_offset): each of the B×N metas writes one input_length slot via the running-offset-view.
  shared_meta.input_length =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size * (config_.decode_token_num_threshold + 1)});
#ifndef ENABLE_KUNLUN
  shared_meta.kv_list = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_POINTER,
                               {static_cast<size_t>(layer_num_per_block), max_table_block_num, 2});
  // Sized for the kNextN verify worst case (multiple q buckets accumulate offsets into this
  // single buffer within one BuildModelInput), not just a single max_batch_size bucket.
  shared_meta.kv_cache_offset = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                       {attention_meta_builder_detail::GetKVCacheOffsetCapacity(runtime_config)});
#endif
  shared_meta.layer_kv_cache_ptr =
      Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1 + static_cast<size_t>(layer_num_per_block * 2)});
  shared_meta.rotary_embedding_pos = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  shared_meta.rotary_embedding_mask = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  shared_meta.cp_token_reverse_index = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  shared_meta.cp_local_abs_positions = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  shared_meta.dcp_batch_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num});
  shared_meta.decode_rotary_mask_ones_device = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
  // Written via a running-offset view, one slice per paged meta (PrepareDcpWriteBatch). Under
  // DCP+MTP/DSpark split there can be up to max_batch_size*(threshold+1) metas per decode step,
  // so sizing by bare max_batch_size lets the running offset run past the allocation.
  const size_t dcp_write_capacity = max_batch_size * (config_.decode_token_num_threshold + 1);
  shared_meta.dcp_write_row_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {dcp_write_capacity});
  shared_meta.dcp_write_cache_offset = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {dcp_write_capacity});
  shared_meta.dcp_write_input_length = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {dcp_write_capacity});
  shared_meta.block_table = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size * max_table_block_num});
  if (config_.runtime_config.eagle3_step_num > 0) {
    // Draft-local cache index is always zero, so both pointer tables contain
    // one physical layer regardless of its logical execution index.
    shared_meta.eagle3_draft_kv_list =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_POINTER, {1, max_table_block_num, 2});
    shared_meta.eagle3_draft_block_table =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size * max_table_block_num});
    shared_meta.eagle3_draft_layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
  }

  if (runtime_config.enable_flexible_caching) {
    shared_meta.dp_flexible_rotary_embedding_mask =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
    shared_meta.dp_src_flexible_rotary_embedding_pos =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {max_token_num});
    shared_meta.dp_flexible_offset_uint64_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1});

    shared_meta.dp_dst_flexible_kv_cache_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_POINTER, {max_token_num * max_batch_size});
    shared_meta.dp_src_flexible_kv_cache_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_POINTER, {max_token_num * max_batch_size});
    shared_meta.dp_dst_flexible_token_idx_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num * max_batch_size});
    shared_meta.dp_src_flexible_token_idx_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_token_num * max_batch_size});
  } else if (!config_.enable_blocked_multi_token_forwarding_kv) {
    shared_meta.dp_flexible_offset_uint64_tensor =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_batch_size + 1});
  }
}

std::unique_ptr<SharedAttentionMeta> AttentionMetaCreator::CreateSharedAttentionMeta() {
  auto shared_meta = std::make_unique<StandardSharedAttentionMeta>();
  InitStandardSharedAttentionMeta(*shared_meta);
  return shared_meta;
}

std::unique_ptr<FlashAttentionMeta> AttentionMetaCreator::CreateFlashAttentionMeta() {
  return std::make_unique<FlashAttentionMeta>();
}

std::unique_ptr<PagedAttentionMeta> AttentionMetaCreator::CreatePagedAttentionMeta() {
  return std::make_unique<PagedAttentionMeta>();
}

AttentionMetaCreator::MetaArrays AttentionMetaCreator::BuildAttentionMetas(
    const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id, SharedAttentionMeta& /*shared_meta*/) {
  MetaArrays result;
  result.flash_meta = CreateFlashAttentionMeta();
  auto& flash_meta = *result.flash_meta;
#ifdef ENABLE_KUNLUN
  // V4.1 Kunlun consumes request-major decode queries of different widths.
  const bool merge_paged = config_.model_config.dsv41_attn != nullptr;
#else
  constexpr bool merge_paged = false;
#endif

  // Prefill is GLOBAL only under add-card CP (every rank carries the full prefill sequence and
  // splits it via zigzag); other configs filter prefill by attn_dp_group_id like decode.
  const bool prefill_global = config_.runtime_config.parallel_basic_config.IsAddCardDpGrouping();

  for (const auto& req : forward_reqs) {
    const size_t input_ids_len = req.GetInputIdsLength();
    if (req.GetType() == ForwardRequestType::kFlash) {
      // multi_token_request_num stays global (it drives is_multi_token_forward); only
      // dp_multi_token_request_num and dp_reqs are filtered by the routing group.
      ++result.multi_token_request_num;
      if (!prefill_global && req.attn_dp_group_id != attn_dp_group_id) {
        continue;
      }
      ++result.dp_multi_token_request_num;
      flash_meta.dp_reqs.emplace_back(const_cast<ForwardRequest*>(&req));
      flash_meta.total_dp_input_ids_len += input_ids_len;
    } else {  // ForwardRequestType::kPage
      ++result.single_token_request_num;
      if (req.attn_dp_group_id == attn_dp_group_id) {
        ++result.dp_single_token_request_num;
        const int dcp_size = static_cast<int>(config_.runtime_config.parallel_basic_config.dcp_size);
        if (merge_paged) {
          if (result.page_metas.empty()) result.page_metas.emplace_back(CreatePagedAttentionMeta());
          auto& meta = *result.page_metas.front();
          meta.dp_reqs.emplace_back(const_cast<ForwardRequest*>(&req));
          meta.total_dp_input_ids_len += input_ids_len;
          meta.q_seq_len = std::max(meta.q_seq_len, input_ids_len);
        } else if (dcp_size > 1 && input_ids_len > 1) {
          // DCP + MTP: split into N single-token metas in request-major order so that each
          // meta's q_seq_len=1 Q slice aligns naturally with the request-major token buffer
          // layout ([req0_t0, req0_t1, ..., req1_t0, req1_t1, ...]). Each meta carries one
          // request and one token; dcp_mtp_token_index selects the exact global position.
          for (size_t k = 0; k < input_ids_len; ++k) {
            result.page_metas.emplace_back(CreatePagedAttentionMeta());
            auto& m = *result.page_metas.back();
            m.q_seq_len = 1;
            m.expanded_batch_size = 1;
            m.dcp_mtp_token_index = static_cast<int>(k);
            m.dp_reqs.emplace_back(const_cast<ForwardRequest*>(&req));
            m.total_dp_input_ids_len = 1;
          }
        } else {
          if (result.page_metas.empty() || result.page_metas.back()->q_seq_len != input_ids_len) {
            // Requests in the same dp group are sorted in descending order by token count,
            // so a new bucket is always created when q_seq_len decreases.
            result.page_metas.emplace_back(CreatePagedAttentionMeta());
            result.page_metas.back()->q_seq_len = input_ids_len;
            // Group queries only when the backend's row limit divides this bucket evenly.
            constexpr size_t max_queries_per_row = DSAAttentionMeta::kMaxQueriesPerBlockTableRow;
            const size_t queries_per_row = input_ids_len % max_queries_per_row == 0 ? max_queries_per_row : 1;
            result.page_metas.back()->expanded_batch_size = input_ids_len / queries_per_row;
          }
          result.page_metas.back()->dp_reqs.emplace_back(const_cast<ForwardRequest*>(&req));
          result.page_metas.back()->total_dp_input_ids_len += input_ids_len;
        }
      }
    }
  }

  flash_meta.use_cache = ShouldFlashUseCache(flash_meta);

  return result;
}

bool AttentionMetaCreator::ShouldFlashUseCache(const FlashAttentionMeta& flash_meta) const {
  return ShouldFlashUseCacheForLayout(flash_meta, config_.enable_blocked_multi_token_forwarding_kv,
                                      /*requires_complete_prefill=*/false);
}

bool AttentionMetaCreator::ShouldFlashUseCacheForLayout(const FlashAttentionMeta& flash_meta,
                                                        bool blocked_forward_requires_cache,
                                                        bool requires_complete_prefill) const {
  if (config_.runtime_config.enable_prefix_caching || config_.runtime_config.enable_flexible_caching ||
      config_.runtime_config.separate_prefill_decode || blocked_forward_requires_cache ||
      config_.runtime_config.attn_backend_config.use_flashinfer_for_decode) {
    return true;
  }

  if (requires_complete_prefill) {
    bool one_shot_prefill_only = !flash_meta.dp_reqs.empty();
    for (const auto* dp_req : flash_meta.dp_reqs) {
      if (dp_req->sampling_config == nullptr || dp_req->sampling_config->max_new_tokens != 1 ||
          !dp_req->is_last_prefill_step || dp_req->kv_cached_token_num != 0 || dp_req->prefix_cache_len != 0) {
        one_shot_prefill_only = false;
        break;
      }
    }
    // Chunked prefill must preserve KV for every chunk, including the final
    // chunk. Only a complete one-shot prompt can use the cache-free kernel.
    return !one_shot_prefill_only;
  }

  // Multi-token requests always use the cache when they will emit more than one token.
  for (const auto* dp_req : flash_meta.dp_reqs) {
    if (dp_req->sampling_config == nullptr || dp_req->sampling_config->max_new_tokens != 1) {
      return true;
    }
  }
  return false;
}

std::unique_ptr<FlashAttentionMetaBuilder> AttentionMetaCreator::CreateFlashBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<StandardFlashAttentionMetaBuilder>(config);
}

std::unique_ptr<PagedAttentionMetaBuilder> AttentionMetaCreator::CreatePagedBuilder(
    const AttentionBuilderConfig& config) {
  return std::make_unique<StandardPagedAttentionMetaBuilder>(config);
}

}  // namespace ksana_llm
