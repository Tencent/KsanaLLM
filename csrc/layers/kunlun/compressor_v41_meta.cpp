/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#include "layers/kunlun/compressor_v41_meta.h"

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
  for (Tensor* tensor :
       {&positions_tensor_, &positions_minus1_tensor_, &state_slot_tensor_, &c1_out_loc_tensor_, &c2_out_loc_tensor_}) {
    *tensor = Tensor(LOCATION_DEVICE, TYPE_INT64, {max_token_num_});
  }
  query_start_loc_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_ + max_batch_size_ + 1});
  token_to_req_tensor_ = Tensor(LOCATION_DEVICE, TYPE_INT32, {max_token_num_});

  ring_size_ = ComputeC2RingSize();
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
  for (Tensor* tensor : {&positions_tensor_, &positions_minus1_tensor_, &state_slot_tensor_, &c1_out_loc_tensor_,
                         &c2_out_loc_tensor_, &query_start_loc_tensor_, &token_to_req_tensor_}) {
    tensor->shape = {0};
  }
}

void CompressorMeta::Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id,
                               CompressorBatchMeta& meta) {
  meta.prepared = false;
  meta.requests.clear();
  meta.token_num = 0;
  // The Kunlun C2 op handles multi-token and single-token requests together.
  for (const auto& request : requests) {
    if (request.attn_dp_group_id != attn_dp_group_id) continue;
    meta.requests.push_back(&request);
    meta.token_num += request.GetInputIdsLength();
  }
  // Reserve disjoint slices using cumulative element cursors, as in MQA and indexer metadata.
  auto view = [](Tensor& backing, size_t count) {
    Tensor result = backing.GetView({count}, backing.shape[0]);
    backing.shape[0] += count;
    return result;
  };
  meta.positions_tensor = view(positions_tensor_, meta.token_num);
  meta.positions_minus1_tensor = view(positions_minus1_tensor_, meta.token_num);
  meta.state_slot_tensor = view(state_slot_tensor_, meta.token_num);
  meta.c1_out_loc_tensor = view(c1_out_loc_tensor_, meta.token_num);
  meta.c2_out_loc_tensor = view(c2_out_loc_tensor_, meta.token_num);
  meta.query_start_loc_tensor = view(query_start_loc_tensor_, meta.requests.size() + 1);
  meta.token_to_req_tensor = view(token_to_req_tensor_, meta.token_num);
  meta.layer_state_ptr_tensor = layer_state_ptr_tensor_.GetView(layer_state_ptr_tensor_.shape);
  meta.ring_size = ring_size_;
  meta.state_blocks = state_blocks_;
}

void CompressorMeta::Prepare(CompressorBatchMeta& meta, CompressorSlotResource* slot_resource, Stream& stream) {
  if (meta.prepared) {
    return;
  }
  meta.positions_host.clear();
  meta.positions_minus1_host.clear();
  meta.state_slot_host.clear();
  meta.c1_out_loc_host.clear();
  meta.c2_out_loc_host.clear();
  meta.query_start_loc_host.assign(1, 0);
  meta.token_to_req_host.clear();
  KLLM_CHECK_WITH_INFO(c2_layer_num_ == 0 || meta.requests.empty() || slot_resource,
                       "CompressorMeta: compressor_slot resource is not wired");
  for (size_t req_index = 0; req_index < meta.requests.size(); ++req_index) {
    const auto& request = *meta.requests[req_index];
    const int seq_len = static_cast<int>(request.forwarding_tokens->size());
    const int prefix_len = seq_len - static_cast<int>(request.GetInputIdsLength());
    const int64_t flat_slot =
        c2_layer_num_ == 0 ? 0 : static_cast<int64_t>(slot_resource->Get(request.req_id)) * c2_layer_num_;
    KLLM_CHECK(c2_layer_num_ == 0 || (flat_slot >= 0 && flat_slot < state_blocks_));
    for (int pos = prefix_len; pos < seq_len; ++pos) {
      meta.positions_host.push_back(pos);
      meta.positions_minus1_host.push_back(pos - 1);
      meta.state_slot_host.push_back(flat_slot * ring_size_ + pos % ring_size_);
      meta.c1_out_loc_host.push_back(StoreLoc(request, pos, 1, block_token_num_));
      meta.c2_out_loc_host.push_back(StoreLoc(request, pos, 2, block_token_num_));
      meta.token_to_req_host.push_back(static_cast<int32_t>(req_index));
    }
    meta.query_start_loc_host.push_back(static_cast<int32_t>(meta.positions_host.size()));
  }
  Upload(meta.positions_host, meta.positions_tensor, stream);
  Upload(meta.positions_minus1_host, meta.positions_minus1_tensor, stream);
  Upload(meta.state_slot_host, meta.state_slot_tensor, stream);
  Upload(meta.c1_out_loc_host, meta.c1_out_loc_tensor, stream);
  Upload(meta.c2_out_loc_host, meta.c2_out_loc_tensor, stream);
  Upload(meta.query_start_loc_host, meta.query_start_loc_tensor, stream);
  Upload(meta.token_to_req_host, meta.token_to_req_tensor, stream);
  meta.prepared = true;
}

}  // namespace ksana_llm
