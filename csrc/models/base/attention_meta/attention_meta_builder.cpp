/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/attention_meta/attention_meta_builder.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#ifdef ENABLE_CUDA
#  include "kernels/nvidia/kernel_wrapper.h"
#endif
#include "configure/environment.h"
#include "models/base/cp_coordinator.h"
#include "profiler/profile_event.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

void StandardSharedAttentionMeta::PrepareCpLocalPositions(FlashAttentionMeta& flash,
                                                          const std::vector<std::unique_ptr<PagedAttentionMeta>>& pages,
                                                          const AttentionBuilderConfig& config) {
  flash.slots.clear();
  flash.local_abs_positions_host = Tensor{};
  flash.local_abs_positions = Tensor{};
  flash.local_abs_position_offsets.clear();
  flash.slot_q_offsets.clear();
  flash.slot_kv_offsets.clear();
  flash.cp_max_rank_tokens = 0;
  if (config.cp_size <= 1) {
    return;
  }

  std::vector<int> seq_lens;
  seq_lens.reserve(flash.dp_reqs.size());
  for (const auto* req : flash.dp_reqs) {
    // Split only this step's new tokens. Cached prefixes have no rows in the Q/KV input buffers.
    seq_lens.push_back(static_cast<int>(req->GetInputIdsLength()));
  }

  // Partition the whole batch once: the all-gather padding stride is shared by every request.
  // The returned local positions already include each request's sequence-major new-token base.
  std::vector<int> split_list, reverse_index, per_rank_logical_token, per_rank_actual_token;
  const size_t base = cp_local_abs_positions.shape[0];
  const size_t host_capacity = cp_local_abs_positions_host.GetElementNumber();
  KLLM_CHECK_WITH_INFO(base <= host_capacity, "CP index cursor exceeds the host tensor capacity");
  Tensor host_indices = cp_local_abs_positions_host.GetView({host_capacity - base}, base);
  std::vector<int> local_positions;
  const Status status =
      CpCoordinator::PartitionZigzag(seq_lens, config.cp_size, config.cp_rank, split_list, reverse_index,
                                     per_rank_logical_token, per_rank_actual_token, local_positions);
  KLLM_CHECK_WITH_INFO(status.OK(), "CpCoordinator::PartitionZigzag failed: " + status.GetMessage());
  const size_t prefill_rows = local_positions.size();
  KLLM_CHECK_WITH_INFO(prefill_rows <= host_indices.GetElementNumber(), "CP prefill indices exceed host capacity");
  std::copy(local_positions.begin(), local_positions.end(), host_indices.GetPtr<int>());
  flash.cp_max_rank_tokens = per_rank_actual_token.empty() ? 0 : static_cast<size_t>(per_rank_actual_token[0]);

  flash.local_abs_position_offsets.push_back(0);
  size_t running_q_offset = 0;
  size_t running_kv_offset = 0;
  for (size_t req_index = 0; req_index < flash.dp_reqs.size(); ++req_index) {
    const int seq_len = seq_lens[req_index];
    const int skip_len = static_cast<int>(flash.dp_reqs[req_index]->GetSkipTokenNum());
    int low_size = 0, high_size = 0, low_causal_len = 0, high_causal_len = 0;
    CpCoordinator::ZigzagChunkGeometry(seq_len, config.cp_size, config.cp_rank, low_size, high_size, low_causal_len,
                                       high_causal_len);
    // Each query slot sees the cached prefix plus the new tokens up to its own chunk end.
    flash.slots.push_back({req_index, low_size, skip_len + low_causal_len});
    flash.slots.push_back({req_index, high_size, skip_len + high_causal_len});
    // Both slots read the same gathered request KV; only their disjoint local Q ranges advance.
    flash.slot_q_offsets.push_back(running_q_offset);
    flash.slot_kv_offsets.push_back(running_kv_offset);
    running_q_offset += low_size;
    flash.slot_q_offsets.push_back(running_q_offset);
    flash.slot_kv_offsets.push_back(running_kv_offset);
    running_q_offset += high_size;
    flash.local_abs_position_offsets.push_back(static_cast<int>(running_q_offset));
    running_kv_offset += seq_len;
  }
  // Rotary metadata and Q buffers use this rank's local new-token count.
  flash.total_dp_input_ids_len = prefill_rows;

  Stream& stream = config.context->device->GetH2DStream();
  // Reuse the shared scratch allocation, advancing its cursor for subsequent metadata views.
  flash.token_reverse_index = cp_token_reverse_index.GetView({reverse_index.size()}, cp_token_reverse_index.shape[0]);
  cp_token_reverse_index.shape[0] += reverse_index.size();
  if (!reverse_index.empty()) {
    MemcpyAsync(flash.token_reverse_index.GetPtr<void>(), reverse_index.data(), reverse_index.size() * sizeof(int),
                MEMCPY_HOST_TO_DEVICE, stream);
  }

  flash.local_abs_positions = cp_local_abs_positions.GetView({prefill_rows}, base);
  int* indices = host_indices.GetPtr<int>(false);
  size_t local_rows = prefill_rows;
  // V4.1 mixed CP batches gather prefill and decode together in ForwardAttention using the shared tensor.
  // Other models scatter only flash rows; decode-only V4.1 batches do not enter that CP gather path.
  if (config.model_config.dsv41_attn != nullptr && !flash.dp_reqs.empty()) {
    size_t decode_offset = running_kv_offset;
    if (config.runtime_config.parallel_basic_config.IsAddCardDpGrouping()) {
      decode_offset += decode_group_offsets_host[config.attn_dp_group_id];
    }
    for (const auto& page : pages) {
      const size_t rows = page->total_dp_input_ids_len;
      KLLM_CHECK_WITH_INFO(rows <= host_indices.GetElementNumber() - local_rows,
                           "CP decode indices exceed the host tensor capacity");
      std::iota(indices + local_rows, indices + local_rows + rows, static_cast<int>(decode_offset));
      local_rows += rows;
      decode_offset += rows;
    }
  }
  flash.local_abs_positions_host = host_indices.GetView({prefill_rows});
  Tensor full_indices = cp_local_abs_positions.GetView({local_rows}, base);
  cp_local_abs_positions.shape[0] += local_rows;
  if (local_rows > 0) {
    MemcpyAsync(full_indices.GetPtr<void>(), indices, local_rows * sizeof(int), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

namespace attention_meta_builder_detail {

Status BuildDecodeGroupMergeHost(const std::vector<ForwardRequest>& requests, size_t token_capacity,
                                 std::vector<int>& offsets, std::vector<int>& reverse_index, size_t& max_group_tokens) {
  reverse_index.clear();
  max_group_tokens = 0;
  if (offsets.empty() || reverse_index.capacity() < token_capacity) {
    return Status(RET_INVALID_ARGUMENT, "Decode merge requires preallocated groups and token storage");
  }
  std::fill(offsets.begin(), offsets.end(), 0);
  const size_t max_index = static_cast<size_t>(std::numeric_limits<int>::max());
  size_t total = 0;
  for (const auto& request : requests) {
    if (request.GetType() != ForwardRequestType::kPage) continue;
    const size_t tokens = request.GetInputIdsLength();
    if (request.attn_dp_group_id >= offsets.size() || total > token_capacity || total > max_index ||
        tokens > token_capacity - total || tokens > max_index - total) {
      return Status(RET_INVALID_ARGUMENT, "Decode merge group or preallocated token capacity is invalid");
    }
    offsets[request.attn_dp_group_id] += static_cast<int>(tokens);
    total += tokens;
  }
  for (int count : offsets) max_group_tokens = std::max(max_group_tokens, static_cast<size_t>(count));
  if (max_group_tokens > max_index / offsets.size()) {
    return Status(RET_INVALID_ARGUMENT, "Decode merge padded indices exceed int32 capacity");
  }
  reverse_index.resize(total);
  size_t cursor = 0;
  for (size_t group = 0; group < offsets.size(); ++group) {
    const size_t count = static_cast<size_t>(offsets[group]);
    offsets[group] = static_cast<int>(cursor);
    for (size_t row = 0; row < count; ++row) {
      reverse_index[cursor + row] = static_cast<int>(group * max_group_tokens + row);
    }
    cursor += count;
  }
  return Status();
}

int32_t ConvertKvCacheBlockId(int32_t block_id, size_t source_stride, size_t destination_stride) {
  if (source_stride == 0 || destination_stride == 0 || source_stride == destination_stride) {
    return block_id;
  }
  if (block_id < 0 || static_cast<size_t>(block_id) % source_stride != 0) {
    throw std::invalid_argument(
        fmt::format("KV block ID {} is not aligned to external page stride {}.", block_id, source_stride));
  }
  return static_cast<int32_t>(static_cast<size_t>(block_id) / source_stride * destination_stride);
}

void EnsureBlockTableCapacity(Tensor& backing, size_t& capacity, std::vector<Tensor>& retired, size_t offset,
                              size_t elements, const AttentionBuilderConfig& config, const char* table_name) {
  if (backing.shape.empty()) {
    backing.shape = {0};
  }
  const size_t required = offset + elements;
  if (required > capacity) {
    // Graph capture and replay bind fixed device buffer addresses into graph nodes.
    // Reallocating backing mid-step would invalidate captured pointers, so any overflow in
    // graph-pinned mode is a fatal static capacity sizing bug that must fail fast before mutating state.
    // A fixed decode bucket layout also pins addresses between captures, while metadata is rebuilt.
    const bool graph_pinned =
        config.graph_capturing || config.xpu_graph_mode || config.decode_block_table_bucket != nullptr;
    KLLM_CHECK_WITH_INFO(
        !graph_pinned,
        fmt::format("{} overflow while graph-pinned: offset {} + elements {} = {} > capacity {}. "
                    "Graph capture/replay binds fixed device addresses; check ComputeMaxBlocksPerSeq static sizing.",
                    table_name, offset, elements, required, capacity));
  }
  if (offset == 0 && !retired.empty()) {
    retired.clear();
  }
  if (required <= capacity) {
    return;
  }
  const size_t grown_capacity = std::max(required, capacity * 2);
  KLLM_LOG_WARNING << table_name << " capacity " << capacity << " < required " << required << " (offset=" << offset
                   << ", elements=" << elements << "); growing fallback buffer to " << grown_capacity << ".";
  Tensor grown(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {grown_capacity});
  if (offset > 0) {
    MemcpyAsync(grown.GetPtr<void>(), backing.GetPtr<void>(), offset * sizeof(int32_t), MEMCPY_DEVICE_TO_DEVICE,
                config.context->device->GetH2DStream());
    // Tensor::GetView does not share reference_ ownership. Retain the previous backing Tensor for
    // the remainder of the current step so earlier buckets' views stay valid until the next step's
    // offset == 0 call clears retired.
    retired.push_back(backing);
  }
  backing = grown;
  backing.shape = {offset};
  capacity = grown_capacity;
}

void PrepareKVCacheBlocks(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                          const AttentionBuilderConfig& config) {
  if (config.model_config.dsv4_attn != nullptr) {  // dsv4 does not require non-contiguous KV lists
    return;
  }

  PROFILE_EVENT_SCOPE(PrepareKVCacheBlocks, "PrepareKVCacheBlocks", config.rank);
  const auto& reqs = meta.dp_reqs;
  const size_t layer_num_per_block = config.layer_num_per_block > 0 ? static_cast<size_t>(config.layer_num_per_block)
                                                                    : static_cast<size_t>(config.layer_num_on_node);

  std::vector<int> kv_cache_offset_host(reqs.size() + 1);
  kv_cache_offset_host[0] = 0;  // first is 0
  for (size_t i = 0; i < reqs.size(); ++i) {
    kv_cache_offset_host[i + 1] = reqs[i]->kv_cache_ptrs.size() + kv_cache_offset_host[i];
  }

  KLLM_LOG_DEBUG << "kv_cache_offset_host " << kv_cache_offset_host;

  meta.kv_cache_offset =
      shared_meta.kv_cache_offset.GetView({kv_cache_offset_host.size()}, shared_meta.kv_cache_offset.shape[0]);
  shared_meta.kv_cache_offset.shape[0] += meta.kv_cache_offset.GetElementNumber();
  MemcpyAsync(meta.kv_cache_offset.GetPtr<void>(), kv_cache_offset_host.data(),
              kv_cache_offset_host.size() * sizeof(decltype(kv_cache_offset_host)::value_type), MEMCPY_HOST_TO_DEVICE,
              config.context->device->GetH2DStream());

  const int total_block_num = kv_cache_offset_host.back();
#ifdef ENABLE_CUDA
  const bool host_fill_all_layers = config.model_config.use_linear_attn;
#endif
  for (const auto& kv_cache_type : config.kv_cache_types) {
    if (kv_cache_type != "attention") {
      continue;
    }

    const size_t kv_list_layer_count =
#ifdef ENABLE_CUDA
        host_fill_all_layers ? layer_num_per_block : 1;
#else
        layer_num_per_block;
#endif
    std::vector<void*> kv_list_host(kv_list_layer_count * total_block_num * 2);
    const auto& cached_layer_offsets = config.kv_cache_layer_offsets.at(kv_cache_type);
    for (size_t layer_i = 0; layer_i < kv_list_layer_count; ++layer_i) {
      const auto& layer_offsets = cached_layer_offsets[layer_i];
      void** k_ptr = kv_list_host.data() + layer_i * total_block_num * 2;
      void** v_ptr = kv_list_host.data() + layer_i * total_block_num * 2 + total_block_num;
      for (size_t req_i = 0; req_i < reqs.size(); ++req_i) {
        for (const auto& cache_ptr : reqs[req_i]->kv_cache_ptrs) {
          *k_ptr++ = static_cast<char*>(cache_ptr) + layer_offsets.k_offset;
          *v_ptr++ = static_cast<char*>(cache_ptr) + layer_offsets.v_offset;
        }
      }
    }

    Tensor* current_info_kv_list = &meta.kv_list;
    Tensor* current_kv_list = &shared_meta.kv_list;
    KLLM_LOG_DEBUG << kv_cache_type << " kv_list_host " << kv_list_host;
    *current_info_kv_list = current_kv_list->GetView({layer_num_per_block, static_cast<size_t>(total_block_num * 2)},
                                                     current_kv_list->shape[0]);
    current_kv_list->shape[0] += current_info_kv_list->GetElementNumber();
    MemcpyAsync(current_info_kv_list->GetPtr<void>(), kv_list_host.data(),
                kv_list_host.size() * sizeof(decltype(kv_list_host)::value_type), MEMCPY_HOST_TO_DEVICE,
                config.context->device->GetH2DStream());

#ifdef ENABLE_CUDA
    if (!host_fill_all_layers && total_block_num > 0 && layer_num_per_block > 1) {
      InvokeProcessKvList(current_info_kv_list->GetPtr<void*>(), layer_num_per_block, total_block_num * 2,
                          config.block_size, config.context->device->GetH2DStream().Get());
    }
#endif
  }

  if (config.runtime_config.eagle3_step_num > 0) {
    const auto& draft_offsets = config.draft_kv_cache_layer_offsets.front();
    std::vector<void*> draft_kv_list_host(static_cast<size_t>(total_block_num) * 2);
    void** draft_k_ptr = draft_kv_list_host.data();
    void** draft_v_ptr = draft_k_ptr + total_block_num;
    for (const auto* req : reqs) {
      const auto& draft_page_ids = req->eagle3_draft_kv_page_ids;
      for (const int32_t draft_page_id : draft_page_ids) {
        // Page id is the K page; block = page / 2.
        const int64_t draft_block_id = draft_page_id / 2;
        auto* draft_block_ptr =
            static_cast<uint8_t*>(req->draft_block_base_addr) + draft_block_id * config.draft_block_size;
        *draft_k_ptr++ = draft_block_ptr + draft_offsets.k_offset;
        *draft_v_ptr++ = draft_block_ptr + draft_offsets.v_offset;
      }
    }
    meta.eagle3_draft_kv_list = shared_meta.eagle3_draft_kv_list.GetView({1, static_cast<size_t>(total_block_num * 2)},
                                                                         shared_meta.eagle3_draft_kv_list.shape[0]);
    shared_meta.eagle3_draft_kv_list.shape[0] += meta.eagle3_draft_kv_list.GetElementNumber();
    MemcpyAsync(meta.eagle3_draft_kv_list.GetPtr<void>(), draft_kv_list_host.data(),
                draft_kv_list_host.size() * sizeof(void*), MEMCPY_HOST_TO_DEVICE,
                config.context->device->GetH2DStream());
  }

#if defined(ENABLE_ACL)
  StreamSynchronize(config.context->device->GetH2DStream());
#endif
  EventRecord(config.kvcache_offset_event, config.context->device->GetH2DStream());
}

void PrepareLayerKVCachePointers(const StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                                 const AttentionBuilderConfig& config, int layer_kv_cache_ptr_layer_factor,
                                 int layer_kv_cache_ptr_kv_factor) {
  if ((!config.enable_blocked_multi_token_forwarding_kv && !config.use_flashinfer_for_decode) || meta.dp_reqs.empty()) {
    return;
  }
  const auto& reqs = meta.dp_reqs;
  if (!shared_meta.layer_kv_cache_ptr_initialized) {
    const auto block_allocator_manager = reqs.front()->block_allocator_manager;
    const auto block_allocator_group = block_allocator_manager->GetBlockAllocatorGroup(config.kv_block_group_id);
    const auto device_allocator = block_allocator_group->GetDeviceBlockAllocator(config.kv_block_rank_id);

    for (const auto& kv_cache_type : config.kv_cache_types) {
      void** current_layer_kv_cache_ptr;
      if (kv_cache_type == "attention") {
        current_layer_kv_cache_ptr = shared_meta.layer_kv_cache_ptr.GetPtr<void*>();
      } else {  // kv_cache_type == "indexer"
        current_layer_kv_cache_ptr = shared_meta.GetDSA()->layer_indexer_kv_cache_ptr.GetPtr<void*>();
      }
      KLLM_CHECK_WITH_INFO(
          current_layer_kv_cache_ptr != nullptr,
          fmt::format("PrepareLayerKVCachePointers: {} layer KV cache pointer tensor is not bound", kv_cache_type));
      *reinterpret_cast<int64_t*>(current_layer_kv_cache_ptr) =
          block_allocator_group->GetBlockAllocatorGroupConfig().device_block_num * layer_kv_cache_ptr_layer_factor *
          layer_kv_cache_ptr_kv_factor;
      ++current_layer_kv_cache_ptr;

      void* const blocks_base_ptr = device_allocator->GetBlocksBasePtr();
      const auto& cached_layer_offsets = config.kv_cache_layer_offsets.at(kv_cache_type);
      const int layer_num_per_block =
          config.layer_num_per_block > 0 ? config.layer_num_per_block : config.layer_num_on_node;
      for (int layer_idx = 0; layer_idx < layer_num_per_block; ++layer_idx) {
        const auto& layer_offsets = cached_layer_offsets[layer_idx];
        *current_layer_kv_cache_ptr++ = static_cast<char*>(blocks_base_ptr) + layer_offsets.k_offset;
        *current_layer_kv_cache_ptr++ = static_cast<char*>(blocks_base_ptr) + layer_offsets.v_offset;
      }

      if (kv_cache_type == "attention" && config.runtime_config.eagle3_step_num > 0) {
        const auto& draft_req = *reqs.front();
        const auto& draft_offsets = config.draft_kv_cache_layer_offsets.front();
        void** draft_layer_kv_cache_ptr = shared_meta.eagle3_draft_layer_kv_cache_ptr.GetPtr<void*>();
        *reinterpret_cast<int64_t*>(draft_layer_kv_cache_ptr) = draft_req.draft_pool_block_num * 2;
        ++draft_layer_kv_cache_ptr;
        // Draft table has one layer; consumers index 0.
        *draft_layer_kv_cache_ptr++ = static_cast<uint8_t*>(draft_req.draft_block_base_addr) + draft_offsets.k_offset;
        *draft_layer_kv_cache_ptr++ = static_cast<uint8_t*>(draft_req.draft_block_base_addr) + draft_offsets.v_offset;
      }
    }
    shared_meta.layer_kv_cache_ptr_initialized = true;
  }
}

void PrepareKVCacheBlockTable(StandardAttentionMeta& meta, StandardSharedAttentionMeta& shared_meta,
                              const AttentionBuilderConfig& config, int layer_kv_cache_ptr_layer_factor,
                              int layer_kv_cache_ptr_kv_factor) {
  PROFILE_EVENT_SCOPE(PrepareKVCacheBlockTable, "PrepareKVCacheBlockTable", config.rank);
  if (!config.enable_blocked_multi_token_forwarding_kv && !config.use_flashinfer_for_decode) {
    return;
  }
  PrepareLayerKVCachePointers(meta, shared_meta, config, layer_kv_cache_ptr_layer_factor, layer_kv_cache_ptr_kv_factor);
  const auto& reqs = meta.dp_reqs;

  size_t max_num_blocks_per_query = 0;
  for (const auto& req : reqs) {
    max_num_blocks_per_query = std::max(max_num_blocks_per_query, req->atb_kv_cache_base_blk_ids.size());
  }

  const bool padded_decode = config.decode_block_table_bucket != nullptr && !reqs.empty() &&
                             reqs.front()->GetType() == ForwardRequestType::kPage;
  const size_t block_tokens = config.runtime_config.attn_backend_config.block_token_num;
  if (padded_decode) {
    KLLM_CHECK_WITH_INFO(block_tokens > 0, "Graph block size must be positive");
    for (const auto* req : reqs) {
      const size_t bucket = config.decode_block_table_bucket(req->forwarding_tokens->size());
      max_num_blocks_per_query = std::max(max_num_blocks_per_query, DivRoundUp(bucket, block_tokens));
    }
  }
  // The metadata object owns staging until the H2D stream consumes it.
  auto& block_table_host = meta.block_table_host;
  block_table_host.assign(reqs.size() * max_num_blocks_per_query, -1);
  for (size_t i = 0; i < reqs.size(); ++i) {
    const auto& block_ids = reqs[i]->atb_kv_cache_base_blk_ids;
    if (padded_decode) {
      KLLM_CHECK_WITH_INFO(block_ids.size() >= DivRoundUp(reqs[i]->forwarding_tokens->size(), block_tokens),
                           "Graph KV table does not cover the complete query");
    }
    for (size_t base_block_idx = 0; base_block_idx < block_ids.size(); ++base_block_idx) {
      const int32_t block_id =
          ConvertKvCacheBlockId(block_ids[base_block_idx], config.external_kv_cache_block_stride_in_pages,
                                config.kv_cache_block_stride_in_pages);
      block_table_host[i * max_num_blocks_per_query + base_block_idx] = block_id;
    }
    // Speculative page reads must stay valid even before the true length mask.
    if (padded_decode && !block_ids.empty()) {
      std::fill(block_table_host.begin() + i * max_num_blocks_per_query + block_ids.size(),
                block_table_host.begin() + (i + 1) * max_num_blocks_per_query, block_ids.back());
    }
  }
  KLLM_LOG_DEBUG << "block_table_host " << block_table_host;
  const size_t block_table_offset = shared_meta.block_table.shape.empty() ? 0 : shared_meta.block_table.shape[0];
  const size_t block_table_elements = reqs.size() * max_num_blocks_per_query;
  EnsureBlockTableCapacity(shared_meta.block_table, shared_meta.block_table_capacity, shared_meta.retired_block_tables,
                           block_table_offset, block_table_elements, config, "block_table");
  meta.block_table = shared_meta.block_table.GetView({reqs.size(), max_num_blocks_per_query}, block_table_offset);
  shared_meta.block_table.shape[0] += meta.block_table.GetElementNumber();
  MemcpyAsync(meta.block_table.GetPtr<void>(), block_table_host.data(), block_table_host.size() * sizeof(int32_t),
              MEMCPY_HOST_TO_DEVICE, config.context->device->GetH2DStream());

  if (config.runtime_config.eagle3_step_num > 0) {
    size_t max_draft_blocks_per_query = 0;
    for (const auto& req : reqs) {
      max_draft_blocks_per_query = std::max(max_draft_blocks_per_query, req->eagle3_draft_kv_page_ids.size());
    }
    std::vector<int32_t> draft_block_table_host(reqs.size() * max_draft_blocks_per_query, -1);
    for (size_t i = 0; i < reqs.size(); ++i) {
      const auto& block_ids = reqs[i]->eagle3_draft_kv_page_ids;
      std::copy(block_ids.begin(), block_ids.end(), draft_block_table_host.begin() + i * max_draft_blocks_per_query);
    }
    const size_t draft_table_offset =
        shared_meta.eagle3_draft_block_table.shape.empty() ? 0 : shared_meta.eagle3_draft_block_table.shape[0];
    const size_t draft_table_elements = reqs.size() * max_draft_blocks_per_query;
    EnsureBlockTableCapacity(shared_meta.eagle3_draft_block_table, shared_meta.eagle3_draft_block_table_capacity,
                             shared_meta.retired_draft_block_tables, draft_table_offset, draft_table_elements, config,
                             "eagle3_draft_block_table");
    meta.eagle3_draft_block_table =
        shared_meta.eagle3_draft_block_table.GetView({reqs.size(), max_draft_blocks_per_query}, draft_table_offset);
    shared_meta.eagle3_draft_block_table.shape[0] += meta.eagle3_draft_block_table.GetElementNumber();
    MemcpyAsync(meta.eagle3_draft_block_table.GetPtr<void>(), draft_block_table_host.data(),
                draft_block_table_host.size() * sizeof(decltype(draft_block_table_host)::value_type),
                MEMCPY_HOST_TO_DEVICE, config.context->device->GetH2DStream());
  }

#if defined(ENABLE_ACL)
  StreamSynchronize(config.context->device->GetH2DStream());
#endif
  // Event must live on H2DStream (where block_table's MemcpyAsync above ran),
  // not D2HStream — otherwise StreamWaitEvent on the compute stream returns
  // instantly and compute may read block_table before the copy completes.
  EventRecord(config.kvcache_offset_event, config.context->device->GetH2DStream());
}

}  // namespace attention_meta_builder_detail
}  // namespace ksana_llm
