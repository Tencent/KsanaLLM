/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/compressor_v41_meta.h"

#include <algorithm>

#include "cache_manager/cache_layout/deepseek_v41_cache_layout.h"
#include "device/device_utils.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

int64_t StoreLoc(const ForwardRequest& request, int pos, int ratio, int block_token_num) {
  if (pos < request.fa_cached_token_num || (ratio == 2 && (pos & 1) == 0)) return -1;
  const auto& blocks = request.atb_kv_cache_base_blk_ids;
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(pos / block_token_num) < blocks.size(),
                       "CompressorMeta: missing KV block for token");
  return static_cast<int64_t>(blocks[pos / block_token_num]) * (block_token_num / ratio) +
         (pos / ratio) % (block_token_num / ratio);
}

template <typename T>
void Upload(const std::vector<T>& host, Tensor& tensor, Stream& stream) {
  if (!host.empty()) {
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

}  // namespace

void CompressorMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config,
                          int layer_num_on_node, int layer_start_on_node, BaseModelCacheLayout& cache_layout) {
  c2_layer_num_ = static_cast<int>(ComputeC2LayerNum(model_config, layer_start_on_node, layer_num_on_node));
  max_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = runtime_config.max_batch_size;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK(block_token_num_ >= 2 && block_token_num_ % 2 == 0);
  // INT64 fields lead each nonempty bucket: at most 4 padding bytes per bucket,
  // and the cumulative token capacity bounds the number of nonempty buckets.
  upload_.Init({{&positions_tensor_, TYPE_INT64, max_token_num_},
                {&positions_minus1_tensor_, TYPE_INT64, max_token_num_},
                {&state_slot_tensor_, TYPE_INT64, max_token_num_},
                {&c1_out_loc_tensor_, TYPE_INT64, max_token_num_},
                {&c2_out_loc_tensor_, TYPE_INT64, max_token_num_},
                {&query_start_loc_tensor_, TYPE_INT32, max_token_num_ + max_batch_size_ + 1},
                {&token_to_req_tensor_, TYPE_INT32, max_token_num_}},
               sizeof(int32_t) * max_token_num_);

  ring_size_ = ComputeC2RingSize();
  if (runtime_config.parallel_basic_config.attn_cp_size > 1 && c2_layer_num_ > 0) {
    pcp_query_start_loc_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {2 * (max_batch_size_ + 1)});
    pcp_token_to_req_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_});
    pcp_state_copies_tensor_ =
        Tensor(LOCATION_DEVICE, TYPE_INT64, {2 * std::min(max_token_num_, max_batch_size_ * ring_size_)});
  }
  const auto state_layout = cache_layout.GetBlockCacheLayout("C2-state");
  state_blocks_ = static_cast<int64_t>(runtime_config.SlotPoolCapacity()) * c2_layer_num_;
  layer_state_ptr_tensor_ = Tensor(LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(layer_num_on_node)});
  if (c2_layer_num_ > 0) {
    state_ring_buffer_tensor_ =
        Tensor(LOCATION_DEVICE, TYPE_BYTES,
               {runtime_config.SlotPoolCapacity(), ring_size_, state_layout->GetBlockCacheSize()});
  }
  for (int layer = 0; layer < layer_num_on_node; ++layer) {
    // The layer offset is within one ring row; each layer owns ring_size rows.
    layer_state_ptr_tensor_.GetPtr<void*>()[layer] =
        c2_layer_num_ == 0 ? nullptr
                           : state_ring_buffer_tensor_.GetPtr<uint8_t>() +
                                 state_layout->GetKvCacheLayerOffsets(layer, "attention").k_offset * ring_size_;
  }
  ResetCursor();
}

void CompressorMeta::ResetCursor() {
  batch.Reset();
  upload_.Reset({&positions_tensor_, &positions_minus1_tensor_, &state_slot_tensor_, &c1_out_loc_tensor_,
                 &c2_out_loc_tensor_, &query_start_loc_tensor_, &token_to_req_tensor_});
}

void CompressorMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id) {
  ResetCursor();
  auto& meta = batch;
  // The Kunlun C2 op handles multi-token and single-token requests together.
  for (const auto& request : requests) {
    if (request.attn_dp_group_id != attn_dp_group_id) continue;
    meta.requests.push_back(&request);
    meta.token_num += request.GetInputIdsLength();
  }
  // Reserve disjoint slices using cumulative element cursors, as in MQA and indexer metadata.
  auto view = [&](Tensor& backing, size_t count, auto& host) {
    Tensor result = upload_.GetView(backing, {count}, host);
    backing.shape[0] += count;
    return result;
  };
  meta.positions_tensor = view(positions_tensor_, meta.token_num, meta.positions_host);
  meta.positions_minus1_tensor = view(positions_minus1_tensor_, meta.token_num, meta.positions_minus1_host);
  meta.state_slot_tensor = view(state_slot_tensor_, meta.token_num, meta.state_slot_host);
  meta.c1_out_loc_tensor = view(c1_out_loc_tensor_, meta.token_num, meta.c1_out_loc_host);
  meta.c2_out_loc_tensor = view(c2_out_loc_tensor_, meta.token_num, meta.c2_out_loc_host);
  meta.query_start_loc_tensor = view(query_start_loc_tensor_, meta.requests.size() + 1, meta.query_start_loc_host);
  meta.token_to_req_tensor = view(token_to_req_tensor_, meta.token_num, meta.token_to_req_host);
  meta.layer_state_ptr_tensor = layer_state_ptr_tensor_.GetView(layer_state_ptr_tensor_.shape);
  meta.ring_size = ring_size_;
  meta.state_blocks = state_blocks_;
}

void CompressorMeta::Prepare(CompressorSlotResource* slot_resource, Stream& stream) {
  auto& meta = batch;
  if (meta.prepared) {
    return;
  }
  KLLM_CHECK_WITH_INFO(c2_layer_num_ == 0 || meta.requests.empty() || slot_resource,
                       "CompressorMeta: compressor_slot resource is not wired");

  auto* positions = meta.positions_host.GetPtr<int64_t>();
  auto* positions_minus1 = meta.positions_minus1_host.GetPtr<int64_t>();
  auto* state_slot = meta.state_slot_host.GetPtr<int64_t>();
  auto* c1_out_loc = meta.c1_out_loc_host.GetPtr<int64_t>();
  auto* c2_out_loc = meta.c2_out_loc_host.GetPtr<int64_t>();
  auto* query_start_loc = meta.query_start_loc_host.GetPtr<int32_t>();
  auto* token_to_req = meta.token_to_req_host.GetPtr<int32_t>();
  query_start_loc[0] = 0;
  int32_t row = 0;
  for (size_t req_index = 0; req_index < meta.requests.size(); ++req_index) {
    const auto& request = *meta.requests[req_index];
    const int seq_len = static_cast<int>(request.forwarding_tokens->size());
    const int prefix_len = seq_len - static_cast<int>(request.GetInputIdsLength());
    const int64_t flat_slot =
        c2_layer_num_ == 0 ? 0 : static_cast<int64_t>(slot_resource->Get(request.req_id)) * c2_layer_num_;
    KLLM_CHECK(c2_layer_num_ == 0 || (flat_slot >= 0 && flat_slot < state_blocks_));
    for (int pos = prefix_len; pos < seq_len; ++pos) {
      positions[row] = pos;
      positions_minus1[row] = pos - 1;
      state_slot[row] = flat_slot * ring_size_ + pos % ring_size_;
      c1_out_loc[row] = StoreLoc(request, pos, 1, block_token_num_);
      c2_out_loc[row] = StoreLoc(request, pos, 2, block_token_num_);
      token_to_req[row++] = static_cast<int32_t>(req_index);
    }
    query_start_loc[req_index + 1] = row;
  }
  upload_.Upload({{meta.positions_tensor, meta.positions_host},
                  {meta.positions_minus1_tensor, meta.positions_minus1_host},
                  {meta.state_slot_tensor, meta.state_slot_host},
                  {meta.c1_out_loc_tensor, meta.c1_out_loc_host},
                  {meta.c2_out_loc_tensor, meta.c2_out_loc_host},
                  {meta.query_start_loc_tensor, meta.query_start_loc_host},
                  {meta.token_to_req_tensor, meta.token_to_req_host}},
                 stream);
  meta.prepared = true;
}

void CompressorMeta::PreparePcp(size_t full_prefill, size_t cp_size, size_t cp_rank, Stream& stream) {
  auto& meta = batch;
  if (c2_layer_num_ == 0) return;
  KLLM_CHECK(meta.prepared && cp_rank < cp_size && full_prefill > 0 && full_prefill <= meta.token_num);

  // Contiguous compressor shards use the gathered projection. Include the preceding even token
  // if the shard starts midway through a pair in this step. A pair that spans steps uses the ring.
  meta.pcp_padded_rows = (full_prefill + cp_size - 1) / cp_size;
  meta.pcp_owned_begin = std::min(full_prefill, cp_rank * meta.pcp_padded_rows);
  meta.pcp_owned_rows = std::min(meta.pcp_padded_rows, full_prefill - meta.pcp_owned_begin);
  size_t begin = meta.pcp_owned_begin;
  const auto* positions = meta.positions_host.GetPtr<int64_t>();
  const auto* token_to_req = meta.token_to_req_host.GetPtr<int32_t>();
  const auto* query_start_loc = meta.query_start_loc_host.GetPtr<int32_t>();
  const auto* state_slot = meta.state_slot_host.GetPtr<int64_t>();
  if (meta.pcp_owned_rows > 0 && begin > 0 && (positions[begin] & 1) != 0 &&
      token_to_req[begin] == token_to_req[begin - 1]) {
    --begin;
  }
  const size_t end = meta.pcp_owned_begin + meta.pcp_owned_rows;

  size_t q_offset = 0;
  size_t token_offset = 0;
  auto bind = [&](C2PcpRange& range, size_t first, size_t last) {
    range.begin = first;
    range.count = last - first;
    range.query_start_host.assign(1, 0);
    range.token_to_req_host.clear();
    for (size_t row = first; row < last;) {
      const size_t request = token_to_req[row];
      const size_t request_end = std::min(last, static_cast<size_t>(query_start_loc[request + 1]));
      range.token_to_req_host.insert(range.token_to_req_host.end(), request_end - row,
                                     static_cast<int32_t>(range.query_start_host.size() - 1));
      range.query_start_host.push_back(static_cast<int32_t>(request_end - first));
      row = request_end;
    }
    range.query_start_loc = pcp_query_start_loc_tensor_.GetView({range.query_start_host.size()}, q_offset);
    range.token_to_req = pcp_token_to_req_tensor_.GetView({range.count}, token_offset);
    q_offset += range.query_start_host.size();
    token_offset += range.count;
    KLLM_CHECK(q_offset <= pcp_query_start_loc_tensor_.GetElementNumber() &&
               token_offset <= pcp_token_to_req_tensor_.GetElementNumber());
    Upload(range.query_start_host, range.query_start_loc, stream);
    Upload(range.token_to_req_host, range.token_to_req, stream);
  };
  bind(meta.pcp_prefill, begin, end);
  bind(meta.pcp_decode, full_prefill, meta.token_num);

  // Keep the latest write of every touched ring cell on all ranks, including ranks with no queries.
  meta.pcp_state_copies_host.clear();
  for (size_t i = 1; i < meta.query_start_loc_host.GetElementNumber(); ++i) {
    const size_t first = query_start_loc[i - 1];
    const size_t last = query_start_loc[i];
    if (first >= full_prefill) break;
    KLLM_CHECK(last <= full_prefill);
    for (size_t row = last - std::min(last - first, static_cast<size_t>(ring_size_)); row < last; ++row) {
      meta.pcp_state_copies_host.push_back(row);
      meta.pcp_state_copies_host.push_back(state_slot[row]);
    }
  }
  KLLM_CHECK(meta.pcp_state_copies_host.size() <= pcp_state_copies_tensor_.GetElementNumber());
  meta.pcp_state_copies = pcp_state_copies_tensor_.GetView({meta.pcp_state_copies_host.size() / 2, 2});
  Upload(meta.pcp_state_copies_host, meta.pcp_state_copies, stream);
}

}  // namespace ksana_llm
