/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/dsv41_mqa_meta.h"

#include <algorithm>
#include <limits>
#include <numeric>

#include "configure/environment.h"
#include "device/device_utils.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {

constexpr int kWindowSize = 128;

template <typename T>
void Upload(const std::vector<T>& host, Tensor& tensor, Stream& stream) {
  if (!host.empty()) {
    MemcpyAsync(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE, stream);
  }
}

}  // namespace

void Dsv41MqaMeta::Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
                        int layer_start_on_node, BaseModelCacheLayout& cache_layout) {
  KLLM_CHECK(model_config.dsv41_attn && model_config.dsv4_attn);
  KLLM_CHECK(static_cast<size_t>(layer_start_on_node) + layer_num_on_node <=
             model_config.dsv4_attn->compress_ratios.size());
  KLLM_CHECK(model_config.dsv4_attn->sliding_window == kWindowSize);
  KLLM_CHECK_WITH_INFO(!runtime_config.enable_non_contiguous_swa_mode,
                       "Dsv41MqaMeta requires contiguous SWA block offsets");
  max_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = runtime_config.max_batch_size;
  block_token_num_ = runtime_config.attn_backend_config.block_token_num;
  KLLM_CHECK(max_token_num_ > 0 && max_batch_size_ > 0 && block_token_num_ > 0);
  window_capacity_ = RoundUp(kWindowSize + runtime_config.mtp_step_num, size_t{64});

  positions_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT64, {max_token_num_});
  slot_mapping_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT64, {max_token_num_});
  raw_out_loc_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_});
  window_indices_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_ * window_capacity_});
  // DSpark has one query per decode token; the unified batch needs one extra boundary.
  query_start_loc_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_batch_size_ * GetDecodeTokenNumThreshold() + 1});
  kv_len_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_});

  const size_t row_bytes = model_config.size_per_head * sizeof(uint16_t);
  const auto swa_layout = cache_layout.GetBlockCacheLayout("SWA-cache");
  KLLM_CHECK(swa_layout->GetBlockCacheSize() % row_bytes == 0);
  swa_rows_per_block_ = swa_layout->GetBlockCacheSize() / row_bytes;
  swa_block_bytes_ = swa_layout->GetBlockCacheSize();
  compressed_rows_per_block_ = runtime_config.attn_backend_config.block_size / row_bytes;
  KLLM_CHECK(swa_rows_per_block_ >= block_token_num_);
  layers_.resize(layer_num_on_node);
  swa_layer_offsets_.resize(layer_num_on_node);
  for (int layer = 0; layer < layer_num_on_node; ++layer) {
    const auto offsets = swa_layout->GetKvCacheLayerOffsets(layer, "swa");
    KLLM_CHECK(offsets.k_offset == offsets.v_offset);
    swa_layer_offsets_[layer] = offsets.k_offset;
    layers_[layer].compress_ratio = model_config.dsv4_attn->compress_ratios[layer_start_on_node + layer];
    if (const auto compress_ratio = layers_[layer].compress_ratio; compress_ratio > 0) {
      KLLM_CHECK_WITH_INFO(
          block_token_num_ % compress_ratio == 0 && compressed_rows_per_block_ > 0,
          fmt::format("Dsv41MqaMeta: layer {} requires block_token_num ({}) divisible by compress_ratio ({}) "
                      "and positive compressed rows per block ({})",
                      layer_start_on_node + layer, block_token_num_, compress_ratio, compressed_rows_per_block_));
    }
  }
  ResetCursor();
}

void Dsv41MqaMeta::ResetCursor() {
  for (Tensor* tensor : {&positions_tensor_, &slot_mapping_tensor_, &raw_out_loc_tensor_, &window_indices_tensor_,
                         &query_start_loc_tensor_, &kv_len_tensor_}) {
    tensor->shape = {0};
  }
}

void Dsv41MqaMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id, bool noncausal,
                             Dsv41MqaBatchMeta& meta) {
  meta.requests.clear();
  meta.noncausal = noncausal;
  meta.prepared = false;
  meta.token_num = 0;
  size_t max_extend = 0;
  for (const auto& request : requests) {
    if (request.attn_dp_group_id != attn_dp_group_id) continue;
    meta.requests.push_back(&request);
    meta.token_num += request.GetInputIdsLength();
    max_extend = std::max(max_extend, request.GetInputIdsLength());
  }
  if (noncausal) {
    meta.window_width = RoundUp(kWindowSize + max_extend, size_t{64});
  } else {
    meta.window_width = kWindowSize;
  }
  auto view = [](Tensor& backing, const std::vector<size_t>& shape) {
    Tensor result = backing.GetView(shape, backing.shape[0]);
    backing.shape[0] += result.GetElementNumber();
    return result;
  };
  const size_t query_count = noncausal ? meta.token_num : meta.requests.size();
  meta.positions_tensor = view(positions_tensor_, {meta.token_num});
  meta.slot_mapping_tensor = view(slot_mapping_tensor_, {meta.token_num});
  meta.raw_out_loc_tensor = view(raw_out_loc_tensor_, {meta.token_num});
  meta.window_indices_tensor = view(window_indices_tensor_, {meta.token_num, size_t(meta.window_width)});
  meta.query_start_loc_tensor = view(query_start_loc_tensor_, {query_count + 1});
  meta.kv_len_tensor = view(kv_len_tensor_, {query_count});
  meta.layers = &layers_;
}

int64_t Dsv41MqaMeta::PoolRow(const ForwardRequest& request, int position) const {
  const auto& blocks = request.swa_kv_cache_blocks;
  const auto& offsets = request.swa_kv_cache_block_idx_offsets;
  KLLM_CHECK(position >= 0 && blocks.size() == offsets.size() && !offsets.empty());
  const int block = position / block_token_num_ - static_cast<int>(offsets.front());
  KLLM_CHECK_WITH_INFO(block >= 0 && size_t(block) < blocks.size(), "Dsv41MqaMeta: missing SWA cache block");
  return int64_t(blocks[block]) * swa_rows_per_block_ + position % block_token_num_;
}

void Dsv41MqaMeta::Prepare(Dsv41MqaBatchMeta& meta, const Tensor& compressed_cache_ptr_tensor, Stream& stream) {
  if (meta.prepared) {
    return;
  }
  meta.positions_host.clear();
  meta.slot_mapping_host.clear();
  meta.raw_out_loc_host.clear();
  meta.window_indices_host.clear();
  meta.query_start_loc_host.assign(1, 0);
  meta.kv_len_host.clear();
  meta.max_seq_q = 1;
  meta.max_seq_kv = 0;
  if (meta.requests.empty()) {
    meta.prepared = true;
    return;
  }

  const auto& first_request = *meta.requests.front();
  KLLM_CHECK(first_request.swa_block_base_addr && first_request.swa_pool_block_num > 0);
  const int64_t swa_rows = first_request.swa_pool_block_num * swa_rows_per_block_;
  KLLM_CHECK(swa_rows <= std::numeric_limits<int32_t>::max());
  // Cache addresses are stable across steps; all layer geometry is resolved here.
  for (size_t layer = 0; layer < layers_.size(); ++layer) {
    auto& layer_meta = layers_[layer];
    layer_meta.swa_cache = static_cast<uint8_t*>(first_request.swa_block_base_addr) + swa_layer_offsets_[layer];
    layer_meta.swa_rows = swa_rows;
    layer_meta.swa_blocks = first_request.swa_pool_block_num;
    layer_meta.swa_block_bytes = swa_block_bytes_;
    if (layer_meta.compress_ratio > 0) {
      layer_meta.compressed_cache = compressed_cache_ptr_tensor.GetPtr<void*>()[1 + layer * 2];
      layer_meta.compressed_rows = compressed_cache_ptr_tensor.GetPtr<int64_t>()[0] * compressed_rows_per_block_;
      KLLM_CHECK(layer_meta.compressed_rows > 0 && layer_meta.compressed_rows <= std::numeric_limits<int32_t>::max());
    }
  }

  meta.window_indices_host.resize(meta.token_num * meta.window_width);
  size_t window_offset = 0;
  std::vector<int32_t> window_rows;
  for (const auto* request : meta.requests) {
    KLLM_CHECK(request->swa_block_base_addr == first_request.swa_block_base_addr &&
               request->swa_pool_block_num == first_request.swa_pool_block_num);
    const int extend = request->GetInputIdsLength();
    const int prefix = static_cast<int>(request->forwarding_tokens->size()) - extend;
    KLLM_CHECK(prefix >= 0 && extend > 0);
    const auto& offsets = request->swa_kv_cache_block_idx_offsets;
    for (size_t b = 1; b < offsets.size(); ++b) KLLM_CHECK(offsets[b] == offsets[b - 1] + 1);
    // Adjacent queries share most of their window. Resolve each visible logical
    // position once, including discontinuities between physical SWA blocks, then
    // copy each query's slice instead of calling PoolRow for every window column.
    const int window_begin = std::max(0, prefix - kWindowSize + !meta.noncausal);
    window_rows.resize(prefix + extend - window_begin);
    for (int pos = window_begin; pos < prefix + extend; ++pos) {
      window_rows[pos - window_begin] = static_cast<int32_t>(PoolRow(*request, pos));
    }
    if (!meta.noncausal) {
      meta.query_start_loc_host.push_back(meta.query_start_loc_host.back() + extend);
      meta.kv_len_host.push_back(prefix + extend);
      meta.max_seq_q = std::max<int64_t>(meta.max_seq_q, extend);
    }
    for (int pos = prefix; pos < prefix + extend; ++pos) {
      meta.positions_host.push_back(pos);
      const int64_t write_slot = PoolRow(*request, pos);
      meta.slot_mapping_host.push_back(write_slot);
      meta.raw_out_loc_host.push_back(write_slot / swa_rows_per_block_ * block_token_num_ + pos % block_token_num_);
      const int visible_end = meta.noncausal ? prefix + extend : pos + 1;
      const int first = std::max(0, meta.noncausal ? prefix - kWindowSize : pos - kWindowSize + 1);
      if (meta.noncausal) meta.kv_len_host.push_back(visible_end - first);
      const int visible_count = visible_end - first;
      auto* window = meta.window_indices_host.data() + window_offset;
      std::copy_n(window_rows.data() + first - window_begin, visible_count, window);
      // Padding remains query-specific even when noncausal queries share the
      // same visible slice. kv_len excludes these valid write-slot rows.
      std::fill(window + visible_count, window + meta.window_width, static_cast<int32_t>(write_slot));
      window_offset += meta.window_width;
    }
  }
  if (meta.noncausal) {
    meta.query_start_loc_host.resize(meta.token_num + 1);
    std::iota(meta.query_start_loc_host.begin(), meta.query_start_loc_host.end(), 0);
  }
  meta.max_seq_kv = *std::max_element(meta.kv_len_host.begin(), meta.kv_len_host.end());
  Upload(meta.positions_host, meta.positions_tensor, stream);
  Upload(meta.slot_mapping_host, meta.slot_mapping_tensor, stream);
  Upload(meta.raw_out_loc_host, meta.raw_out_loc_tensor, stream);
  Upload(meta.window_indices_host, meta.window_indices_tensor, stream);
  Upload(meta.query_start_loc_host, meta.query_start_loc_tensor, stream);
  Upload(meta.kv_len_host, meta.kv_len_tensor, stream);
  meta.prepared = true;
}

}  // namespace ksana_llm
