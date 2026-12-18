/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv41_mqa_meta.h"

#include <algorithm>
#include <limits>
#include <numeric>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "models/base/attention_meta/attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h"
#include "utils/logger.h"

namespace ksana_llm {
void MqaV41SharedAttentionMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                                     int layer_num_on_node, int layer_start_on_node,
                                     BaseModelCacheLayout& cache_layout) {
  KLLM_CHECK(model_config.dsv41_attn && model_config.dsv4_attn);
  KLLM_CHECK(static_cast<size_t>(layer_start_on_node) + layer_num_on_node <=
             model_config.dsv4_attn->compress_ratios.size());
  KLLM_CHECK(model_config.dsv4_attn->sliding_window == kDsv41SwaSize);
  KLLM_CHECK_WITH_INFO(!runtime_config.enable_non_contiguous_swa_mode,
                       "MqaV41SharedAttentionMeta requires contiguous SWA block offsets");
  max_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = runtime_config.max_batch_size;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK(max_token_num_ > 0 && max_batch_size_ > 0 && block_token_num_ > 0);
  window_capacity_ = RoundUp(kDsv41SwaSize + runtime_config.mtp_step_num, size_t{64});
  // CacheManager reserves physical SWA block 0 as the replay zero row exactly when request-private SWA or
  // encoder replay is on; only then may below-floor window columns address row 0 and have it cleared.
  zero_row_reserved_ = runtime_config.enable_decoder_swa_bounded_replay || runtime_config.enable_swa_encoder_replay;

  // One owner serves one batch per ResetCursor(): the full model partitions once for MQA and once for the whole
  // indexer batch, while the replay tail owns separate MqaV41SharedAttentionMeta / Dsv4IndexerMeta instances.
  // No owner needs two full-size view sets, so the backing is sized for a single batch.
  // INT64 fields lead each nonempty bucket; reserve at most 4 padding bytes per
  // bucket, whose count is bounded by the cumulative token capacity.
  upload_.Init({{&positions_tensor_, TYPE_INT64, max_token_num_},
                {&slot_mapping_tensor_, TYPE_INT64, max_token_num_},
                {&raw_out_loc_tensor_, TYPE_INT32, max_token_num_},
                {&window_indices_tensor_, TYPE_INT32, max_token_num_ * window_capacity_},
                {&query_start_loc_tensor_, TYPE_INT32, max_batch_size_ * GetDecodeTokenNumThreshold() + 1},
                {&kv_len_tensor_, TYPE_INT32, max_token_num_}},
               sizeof(int32_t) * max_token_num_);
  // PCP attend plan storage is only written by PreparePcp, which runs when attn_cp_size > 1; skip it otherwise.
  pcp_enabled_ = runtime_config.parallel_basic_config.attn_cp_size > 1;
  if (pcp_enabled_) {
    pcp_upload_.Init({{&pcp_positions_tensor_, TYPE_INT64, max_token_num_},
                      {&pcp_win_indices_tensor_, TYPE_INT32, max_token_num_ * kDsv41SwaSize},
                      {&pcp_kv_len_tensor_, TYPE_INT32, max_token_num_}});
  }

  const size_t row_bytes = model_config.size_per_head * sizeof(uint16_t);
  const auto swa_layout = cache_layout.GetBlockCacheLayout("SWA-cache");
  KLLM_CHECK(swa_layout->GetBlockCacheSize() % row_bytes == 0);
  swa_rows_per_block_ = swa_layout->GetBlockCacheSize() / row_bytes;
  swa_block_bytes_ = swa_layout->GetBlockCacheSize();
  compressed_rows_per_block_ = runtime_config.attn_backend_config.block_size / row_bytes;
  KLLM_CHECK(swa_rows_per_block_ >= block_token_num_);
  layers_.assign(layer_num_on_node, {});
  swa_layer_offsets_.resize(layer_num_on_node);
  swa_pool_base_ = nullptr;
  for (int layer = 0; layer < layer_num_on_node; ++layer) {
    const auto offsets = swa_layout->GetKvCacheLayerOffsets(layer, "swa");
    KLLM_CHECK(offsets.k_offset == offsets.v_offset);
    swa_layer_offsets_[layer] = offsets.k_offset;
    // The pool is stable for this owner's lifetime; normal SWA has no reserved row to clear.
    layers_[layer].zero_row_needs_clear = zero_row_reserved_;
    layers_[layer].swa_block_bytes = swa_block_bytes_;
    layers_[layer].compress_ratio = model_config.dsv4_attn->compress_ratios[layer_start_on_node + layer];
    if (const auto compress_ratio = layers_[layer].compress_ratio; compress_ratio > 0) {
      KLLM_CHECK_WITH_INFO(
          block_token_num_ % compress_ratio == 0 && compressed_rows_per_block_ > 0,
          fmt::format(
              "MqaV41SharedAttentionMeta: layer {} requires block_token_num ({}) divisible by compress_ratio ({}) "
              "and positive compressed rows per block ({})",
              layer_start_on_node + layer, block_token_num_, compress_ratio, compressed_rows_per_block_));
      layers_[layer].compressed_block_token_num = static_cast<int64_t>(block_token_num_) / compress_ratio;
    }
  }
  ResetCursor();
}

Status MqaV41SharedAttentionMeta::ResolveSwaBasePointers(const void* pool_base, int64_t pool_block_num) {
  if (layers_.empty()) return Status();
  KLLM_CHECK_WITH_INFO(NeedsSwaBasePointers(), "MqaV41SharedAttentionMeta: SWA pool is already initialized");
  KLLM_CHECK_WITH_INFO(pool_base != nullptr && pool_block_num > 0 &&
                           pool_block_num <= std::numeric_limits<int32_t>::max() / swa_rows_per_block_,
                       "MqaV41SharedAttentionMeta: invalid SWA pool geometry");
  auto* base = static_cast<uint8_t*>(const_cast<void*>(pool_base));
  for (size_t layer = 0; layer < layers_.size(); ++layer) {
    layers_[layer].swa_cache = base + swa_layer_offsets_[layer];
    layers_[layer].swa_rows = pool_block_num * swa_rows_per_block_;
    layers_[layer].swa_blocks = pool_block_num;
  }
  swa_pool_base_ = pool_base;
  return Status();
}

Status MqaV41SharedAttentionMeta::BindSwaCacheFrom(const MqaV41SharedAttentionMeta& source) {
  if (!NeedsSwaBasePointers()) return Status();
  KLLM_CHECK_WITH_INFO(source.swa_pool_base_ != nullptr, "BindSwaCacheFrom: source SWA pool is not initialized");
  KLLM_CHECK_WITH_INFO(layers_.size() == source.layers_.size() && block_token_num_ == source.block_token_num_ &&
                           swa_rows_per_block_ == source.swa_rows_per_block_,
                       "BindSwaCacheFrom: incompatible SWA cache geometry");
  for (size_t layer = 0; layer < layers_.size(); ++layer) {
    layers_[layer].swa_cache = source.layers_[layer].swa_cache;
    layers_[layer].swa_rows = source.layers_[layer].swa_rows;
    layers_[layer].swa_blocks = source.layers_[layer].swa_blocks;
    layers_[layer].swa_block_bytes = source.layers_[layer].swa_block_bytes;
  }
  swa_pool_base_ = source.swa_pool_base_;
  return Status();
}

void MqaV41SharedAttentionMeta::ResetCursor() {
  batch.Reset();
  upload_.Reset({&positions_tensor_, &slot_mapping_tensor_, &raw_out_loc_tensor_, &window_indices_tensor_,
                 &query_start_loc_tensor_, &kv_len_tensor_});
}

void MqaV41SharedAttentionMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id,
                                          bool noncausal) {
  ResetCursor();
  auto& meta = batch;
  meta.noncausal = noncausal;
  size_t max_extend = 0;
  for (const auto& request : requests) {
    if (request.attn_dp_group_id != attn_dp_group_id) continue;
    meta.requests.push_back(&request);
    meta.token_num += request.GetInputIdsLength();
    max_extend = std::max(max_extend, request.GetInputIdsLength());
  }
  if (noncausal) {
    meta.window_width = RoundUp(kDsv41SwaSize + max_extend, size_t{64});
  } else {
    meta.window_width = kDsv41SwaSize;
  }
  // `backing.shape[0]` doubles as the write cursor (ResetCursor clears it), so the capacity has to be passed
  // in explicitly: Tensor::GetView performs no bounds check and an overflow would silently reuse the next
  // tensor's memory.
  auto view = [&](Tensor& backing, size_t capacity, const std::vector<size_t>& shape, auto& host) {
    size_t elements = 1;
    for (size_t dim : shape) {
      elements *= dim;
    }
    KLLM_CHECK_WITH_INFO(backing.shape[0] + elements <= capacity,
                         "MqaV41SharedAttentionMeta view cursor exceeds its backing capacity");
    Tensor result = upload_.GetView(backing, shape, host);
    backing.shape[0] += elements;
    return result;
  };
  const size_t query_count = noncausal ? meta.token_num : meta.requests.size();
  const size_t window_elements = max_token_num_ * window_capacity_;
  const size_t query_loc_elements = max_batch_size_ * GetDecodeTokenNumThreshold() + 1;
  meta.positions_tensor = view(positions_tensor_, max_token_num_, {meta.token_num}, meta.positions_host);
  meta.slot_mapping_tensor = view(slot_mapping_tensor_, max_token_num_, {meta.token_num}, meta.slot_mapping_host);
  meta.raw_out_loc_tensor = view(raw_out_loc_tensor_, max_token_num_, {meta.token_num}, meta.raw_out_loc_host);
  meta.window_indices_tensor = view(window_indices_tensor_, window_elements,
                                    {meta.token_num, static_cast<size_t>(meta.window_width)}, meta.window_indices_host);
  meta.query_start_loc_tensor =
      view(query_start_loc_tensor_, query_loc_elements, {query_count + 1}, meta.query_start_loc_host);
  meta.kv_len_tensor = view(kv_len_tensor_, max_token_num_, {query_count}, meta.kv_len_host);
  meta.pcp_rows = 0;
  meta.pcp_positions_tensor = pcp_positions_tensor_;
  meta.pcp_win_indices_tensor = pcp_win_indices_tensor_;
  meta.pcp_kv_len_tensor = pcp_kv_len_tensor_;
  meta.layers = &layers_;
}

void MqaV41SharedAttentionMeta::PartitionReplay(const std::vector<ForwardRequest*>& requests,
                                                const LateLayerTailLayout& layout, Dsv41MqaBatchMeta& meta,
                                                const std::vector<std::unique_ptr<PagedAttentionMeta>>* pages) {
  KLLM_CHECK(requests.size() == layout.tail_lens.size() && requests.size() == layout.query_starts.size());
  meta.Reset();
  auto append = [&](const ForwardRequest* request, int32_t start, int32_t length, int32_t floor) {
    meta.requests.push_back(request);
    meta.query_spans.push_back({start, length, floor});
    meta.token_num += static_cast<size_t>(length);
  };
  for (size_t r = 0; r < requests.size(); ++r) {
    append(requests[r], layout.query_starts[r], layout.tail_lens[r], layout.SwaFloor(r, *requests[r]));
  }
  if (pages) {
    for (const auto& page : *pages) {
      for (const auto* request : page->dp_reqs) {
        append(request, static_cast<int32_t>(request->GetSkipTokenNum()),
               static_cast<int32_t>(request->GetInputIdsLength()), 0);
      }
    }
  }
  meta.window_width = kDsv41SwaSize;
  // Same bounded cursor as Partition: the tail and the full batch share the *same owner* only when replay is
  // off, and each owner resets its cursor once per forward.
  auto view = [&](Tensor& backing, size_t capacity, const std::vector<size_t>& shape, auto& host) {
    size_t elements = 1;
    for (size_t dim : shape) {
      elements *= dim;
    }
    KLLM_CHECK_WITH_INFO(backing.shape[0] + elements <= capacity,
                         "MqaV41SharedAttentionMeta view cursor exceeds its backing capacity");
    Tensor result = upload_.GetView(backing, shape, host);
    backing.shape[0] += elements;
    return result;
  };
  const size_t window_elements = max_token_num_ * window_capacity_;
  const size_t query_loc_elements = max_batch_size_ * GetDecodeTokenNumThreshold() + 1;
  meta.positions_tensor = view(positions_tensor_, max_token_num_, {meta.token_num}, meta.positions_host);
  meta.slot_mapping_tensor = view(slot_mapping_tensor_, max_token_num_, {meta.token_num}, meta.slot_mapping_host);
  meta.raw_out_loc_tensor = view(raw_out_loc_tensor_, max_token_num_, {meta.token_num}, meta.raw_out_loc_host);
  meta.window_indices_tensor = view(window_indices_tensor_, window_elements,
                                    {meta.token_num, static_cast<size_t>(meta.window_width)}, meta.window_indices_host);
  meta.query_start_loc_tensor =
      view(query_start_loc_tensor_, query_loc_elements, {meta.requests.size() + 1}, meta.query_start_loc_host);
  meta.kv_len_tensor = view(kv_len_tensor_, max_token_num_, {meta.requests.size()}, meta.kv_len_host);
  meta.layers = &layers_;
}

int64_t MqaV41SharedAttentionMeta::PoolRow(const ForwardRequest& request, int position) const {
  const auto& blocks = request.swa_kv_cache_blocks;
  const auto& offsets = request.swa_kv_cache_block_idx_offsets;
  KLLM_CHECK(position >= 0 && blocks.size() == offsets.size() && !offsets.empty());
  const int block = position / block_token_num_ - static_cast<int>(offsets.front());
  KLLM_CHECK_WITH_INFO(block >= 0 && static_cast<size_t>(block) < blocks.size(),
                       "MqaV41SharedAttentionMeta: missing SWA cache block");
  return static_cast<int64_t>(blocks[block]) * swa_rows_per_block_ + position % block_token_num_;
}

void MqaV41SharedAttentionMeta::Prepare(const Tensor& compressed_cache_ptr_tensor, Stream& stream) {
  auto& meta = batch;
  if (meta.prepared) {
    return;
  }
  meta.host_q_lods.assign(1, 0);
  meta.host_prefix_lods.assign(1, 0);
  meta.host_prefix_tail_rows.clear();
  meta.max_seq_q = 1;
  meta.max_seq_kv = 0;
  meta.query_start_loc_host.GetPtr<int32_t>()[0] = 0;
  if (meta.requests.empty()) {
    meta.prepared = true;
    return;
  }

  KLLM_CHECK_WITH_INFO(swa_pool_base_ != nullptr,
                       "MqaV41SharedAttentionMeta: SWA pool must be initialized before Prepare");
  for (size_t layer = 0; layer < layers_.size(); ++layer) {
    auto& layer_meta = layers_[layer];
    if (layer_meta.compress_ratio > 0) {
      layer_meta.compressed_cache = compressed_cache_ptr_tensor.GetPtr<void*>()[1 + layer * 2];
      layer_meta.compressed_rows = compressed_cache_ptr_tensor.GetPtr<int64_t>()[0] * compressed_rows_per_block_;
      KLLM_CHECK(layer_meta.compressed_rows > 0 && layer_meta.compressed_rows <= std::numeric_limits<int32_t>::max());
    }
  }

  auto* positions = meta.positions_host.GetPtr<int64_t>();
  auto* slot_mapping = meta.slot_mapping_host.GetPtr<int64_t>();
  auto* raw_out_loc = meta.raw_out_loc_host.GetPtr<int32_t>();
  auto* query_start_loc = meta.query_start_loc_host.GetPtr<int32_t>();
  auto* kv_len = meta.kv_len_host.GetPtr<int32_t>();
  size_t token_offset = 0;
  size_t window_offset = 0;
  std::vector<int32_t> window_rows;
  for (size_t request_index = 0; request_index < meta.requests.size(); ++request_index) {
    const auto* request = meta.requests[request_index];
    KLLM_CHECK(request->swa_block_base_addr == swa_pool_base_ &&
               request->swa_pool_block_num == layers_.front().swa_blocks);
    const bool replay = !meta.query_spans.empty();
    const int extend = replay ? meta.query_spans[request_index].length : request->GetInputIdsLength();
    const int prefix = replay ? 0 : static_cast<int>(request->forwarding_tokens->size()) - extend;
    const int query_start = replay ? meta.query_spans[request_index].start : prefix;
    const auto& offsets = request->swa_kv_cache_block_idx_offsets;
    for (size_t b = 1; b < offsets.size(); ++b) KLLM_CHECK(offsets[b] == offsets[b - 1] + 1);
    // Encoder replay releases the leading SWA blocks of a cached prompt, so positions before the first bound
    // block are not addressable. Treat that point as the visible floor and let below-floor window columns read
    // the reserved zero row — but only when CacheManager actually reserved that row. Without the reservation
    // physical block 0 belongs to a live request, so pointing windows at it (or clearing it) would corrupt that
    // request's KV; keep the strict PoolRow check in that case instead.
    const int bound_floor = static_cast<int>(offsets.front()) * block_token_num_;
    const int replay_floor =
        replay ? meta.query_spans[request_index].replay_floor : (zero_row_reserved_ ? bound_floor : 0);
    KLLM_CHECK(prefix >= 0 && query_start >= replay_floor && extend > 0);
    // Adjacent queries share most of their window. Resolve each visible logical
    // position once, including discontinuities between physical SWA blocks, then
    // copy each query's slice instead of calling PoolRow for every window column.
    const int absolute_end = query_start + extend;
    const int window_begin = std::max(replay_floor, query_start - kDsv41SwaSize + !meta.noncausal);
    window_rows.resize(absolute_end - window_begin);
    for (int pos = window_begin; pos < absolute_end; ++pos) {
      window_rows[pos - window_begin] = static_cast<int32_t>(PoolRow(*request, pos));
    }
    if (pcp_enabled_ && !replay && !meta.noncausal) {
      // PCP attend geometry: cumulative lengths and this request's prefix-tail pool positions. Consumed only by
      // PreparePcp, so it is skipped on non-CP forwards together with the plan storage it feeds.
      meta.host_q_lods.push_back(meta.host_q_lods.back() + extend);
      meta.host_prefix_lods.push_back(meta.host_prefix_lods.back() + prefix);
      for (int m = 0; m < Dsv41MqaBatchMeta::kPrefixTailStride; ++m) {
        const int pos = prefix - (kDsv41SwaSize - 1) + m;
        int32_t tail_row = -1;
        if (pos >= 0 && pos < prefix) {
          // The prefix tail can reach below the floor set by encoder replay's released leading blocks. Those
          // positions are not addressable, so their tail rows read the reserved zero row, exactly like the
          // below-floor window columns above (PoolRow would abort on the released blocks).
          tail_row = pos < replay_floor ? 0 : static_cast<int32_t>(PoolRow(*request, pos));
        }
        meta.host_prefix_tail_rows.push_back(tail_row);
      }
    }
    if (!meta.noncausal) {
      query_start_loc[request_index + 1] = query_start_loc[request_index] + extend;
      // Keep XFA's absolute causal length. Columns below replay_floor are represented by the reserved zero row.
      kv_len[request_index] = absolute_end;
      meta.max_seq_q = std::max<int64_t>(meta.max_seq_q, extend);
    }
    for (int pos = query_start; pos < absolute_end; ++pos) {
      positions[token_offset] = pos;
      const int64_t write_slot = PoolRow(*request, pos);
      slot_mapping[token_offset] = write_slot;
      raw_out_loc[token_offset] = write_slot / swa_rows_per_block_ * block_token_num_ + pos % block_token_num_;
      const int visible_end = meta.noncausal ? absolute_end : pos + 1;
      const int logical_first = std::max(0, meta.noncausal ? query_start - kDsv41SwaSize : pos - kDsv41SwaSize + 1);
      if (meta.noncausal) kv_len[token_offset] = visible_end - logical_first;
      ++token_offset;
      auto* window = meta.window_indices_host.GetPtr<int32_t>() + window_offset;
      const int missing = std::max(0, replay_floor - logical_first);
      const int first = std::max(logical_first, replay_floor);
      const int visible_count = visible_end - first;
      // Kunlun XFA has no skip sentinel. Replay columns below the floor point at the reserved zero SWA row.
      std::fill_n(window, missing, 0);
      std::copy_n(window_rows.data() + first - window_begin, visible_count, window + missing);
      // Padding remains query-specific even when noncausal queries share the
      // same visible slice. kv_len excludes these valid write-slot rows.
      std::fill(window + missing + visible_count, window + meta.window_width, static_cast<int32_t>(write_slot));
      window_offset += meta.window_width;
    }
  }
  if (meta.noncausal) {
    std::iota(query_start_loc, query_start_loc + meta.token_num + 1, 0);
  }
  meta.max_seq_kv = *std::max_element(kv_len, kv_len + meta.kv_len_host.GetElementNumber());
  upload_.Upload({{meta.positions_tensor, meta.positions_host},
                  {meta.slot_mapping_tensor, meta.slot_mapping_host},
                  {meta.raw_out_loc_tensor, meta.raw_out_loc_host},
                  {meta.window_indices_tensor, meta.window_indices_host},
                  {meta.query_start_loc_tensor, meta.query_start_loc_host},
                  {meta.kv_len_tensor, meta.kv_len_host}},
                 stream);
  meta.prepared = true;
}

// Causal PCP attend plan of this rank: rows [0, local) are this rank's zigzag prefill rows (local_abs_positions are
// ascending indices into the batch's full gathered prefill set), rows [local, local + decode) are the batch's decode
// tokens, which every rank computes itself. The DP group lists its context (flash) requests before its decode (page)
// requests, so the context tokens are the leading token range and the decode tokens follow them. The context count is
// taken from the batch's own requests, not from this rank's zigzag count.
void MqaV41SharedAttentionMeta::PreparePcp(const std::vector<int>& local_abs_positions, Stream& stream) {
  auto& meta = batch;
  const size_t requests = meta.requests.size();
  const size_t local = local_abs_positions.size();
  KLLM_CHECK_WITH_INFO(!meta.noncausal && meta.window_width >= kDsv41SwaSize,
                       "PCP attend needs the causal decode window of the batch meta");
  KLLM_CHECK(meta.host_q_lods.size() == requests + 1 && meta.host_prefix_lods.size() == requests + 1);
  KLLM_CHECK(meta.host_prefix_tail_rows.size() == requests * Dsv41MqaBatchMeta::kPrefixTailStride);
  size_t context_requests = 0;
  while (context_requests < requests && meta.requests[context_requests]->GetType() == ForwardRequestType::kFlash) {
    ++context_requests;
  }
  for (size_t r = context_requests; r < requests; ++r) {
    KLLM_CHECK_WITH_INFO(meta.requests[r]->GetType() == ForwardRequestType::kPage,
                         "PCP: the DP group must list its context requests before its decode requests");
  }
  const size_t context_tokens = context_requests == 0 ? 0 : static_cast<size_t>(meta.host_q_lods[context_requests]);
  KLLM_CHECK_WITH_INFO(context_tokens <= meta.token_num, "PCP: context tokens exceed the batch tokens");
  const size_t decode = meta.token_num - context_tokens;
  KLLM_CHECK(local + decode <= max_token_num_);
  const size_t rows = local + decode;
  meta.pcp_rows = rows;
  meta.pcp_max_kv = 0;
  if (rows == 0) return;
  pcp_upload_.Reset();
  meta.pcp_positions_tensor = pcp_upload_.GetView(pcp_positions_tensor_, {rows}, meta.pcp_positions_host);
  meta.pcp_win_indices_tensor = pcp_upload_.GetView(pcp_win_indices_tensor_, {rows, static_cast<size_t>(kDsv41SwaSize)},
                                                    meta.pcp_win_indices_host);
  meta.pcp_kv_len_tensor = pcp_upload_.GetView(pcp_kv_len_tensor_, {rows}, meta.pcp_kv_len_host);

  // Local request boundaries: local rows ascend through the full set, so one scan splits them by request.
  std::vector<int32_t> local_q_lods(1, 0);
  size_t req = 0;
  for (size_t t = 0; t < local; ++t) {
    while (req < requests && local_abs_positions[t] >= meta.host_q_lods[req + 1]) {
      local_q_lods.push_back(static_cast<int32_t>(t));
      ++req;
    }
  }
  for (; req < requests; ++req) local_q_lods.push_back(static_cast<int32_t>(local));

  const int64_t stride = Dsv41MqaBatchMeta::kPrefixTailStride;
  meta.pcp_q_lod_host.resize(rows + 1);
  std::iota(meta.pcp_q_lod_host.begin(), meta.pcp_q_lod_host.end(), 0);
  // Window rows of a local row. Columns up to its own position read the full set's write slots (sibling tokens' slots
  // are valid here too: PCP replicates the pool); columns before the new tokens read the request's prefix tail. Columns
  // past the position repeat the row's own slot, so a count one too large still reads a valid row.
  for (size_t b = 0; b < requests; ++b) {
    const int64_t prefix = meta.host_prefix_lods[b + 1] - meta.host_prefix_lods[b];
    const int64_t full_begin = meta.host_q_lods[b];
    const int32_t* tail = meta.host_prefix_tail_rows.data() + static_cast<int64_t>(b) * stride;
    for (int32_t t = local_q_lods[b]; t < local_q_lods[b + 1]; ++t) {
      const int64_t pos = meta.positions_host.GetPtr<int64_t>()[local_abs_positions[t]];
      meta.pcp_positions_host.GetPtr<int64_t>()[t] = pos;
      meta.pcp_kv_len_host.GetPtr<int32_t>()[t] = static_cast<int32_t>(pos + 1);
      meta.pcp_max_kv = std::max<int64_t>(meta.pcp_max_kv, pos + 1);
      const int64_t first = std::max<int64_t>(0, pos - kDsv41SwaSize + 1);
      const int32_t own_row = meta.slot_mapping_host.GetPtr<int64_t>()[full_begin + pos - prefix];
      int32_t* row = meta.pcp_win_indices_host.GetPtr<int32_t>() + static_cast<int64_t>(t) * kDsv41SwaSize;
      for (int64_t k = 0; k < kDsv41SwaSize; ++k) {
        const int64_t position = first + k;
        if (position > pos) {
          row[k] = own_row;
        } else if (position < prefix) {
          const int64_t tail_index = position - (prefix - kDsv41SwaSize + 1);
          row[k] = tail_index >= 0 ? tail[tail_index] : own_row;
        } else {
          row[k] = meta.slot_mapping_host.GetPtr<int64_t>()[full_begin + position - prefix];
        }
      }
    }
  }

  // Decode rows: this step's own window rows and visible lengths, first kDsv41SwaSize columns (the rest is padding).
  for (size_t j = 0; j < decode; ++j) {
    const size_t m = context_tokens + j;
    const size_t t = local + j;
    const int64_t pos = meta.positions_host.GetPtr<int64_t>()[m];
    meta.pcp_positions_host.GetPtr<int64_t>()[t] = pos;
    meta.pcp_kv_len_host.GetPtr<int32_t>()[t] = static_cast<int32_t>(pos + 1);
    meta.pcp_max_kv = std::max<int64_t>(meta.pcp_max_kv, pos + 1);
    const int32_t* window = meta.window_indices_host.GetPtr<int32_t>() + m * meta.window_width;
    std::copy_n(window, kDsv41SwaSize, meta.pcp_win_indices_host.GetPtr<int32_t>() + t * kDsv41SwaSize);
  }

  pcp_upload_.Upload({{meta.pcp_positions_tensor, meta.pcp_positions_host},
                      {meta.pcp_win_indices_tensor, meta.pcp_win_indices_host},
                      {meta.pcp_kv_len_tensor, meta.pcp_kv_len_host}},
                     stream);
}

}  // namespace ksana_llm
