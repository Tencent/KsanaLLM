/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cstdint>
#include <vector>

#include "cache_manager/cache_layout/base_cache_layout.h"
#include "layers/batch_meta_upload.h"
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {
class CompressorSlotResource;

struct C2PcpRange {
  size_t begin = 0;
  size_t count = 0;
  Tensor query_start_loc;
  Tensor token_to_req;
  std::vector<int32_t> query_start_host;
  std::vector<int32_t> token_to_req_host;
};

// Views and persistent H2D staging for one compressor invocation.
struct CompressorBatchMeta {
  enum class Type { kPrefill, kDecode };

  static constexpr Type type = Type::kDecode;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  std::vector<const ForwardRequest*> requests;

  size_t token_num = 0;

  uint32_t ring_size = 2;

  int64_t state_blocks = 0;

  Tensor positions_tensor;
  Tensor positions_minus1_tensor;
  Tensor state_slot_tensor;
  Tensor c1_out_loc_tensor;
  Tensor c2_out_loc_tensor;
  Tensor query_start_loc_tensor;
  Tensor token_to_req_tensor;
  Tensor layer_state_ptr_tensor;

  Tensor positions_host;
  Tensor positions_minus1_host;
  Tensor state_slot_host;
  Tensor c1_out_loc_host;
  Tensor c2_out_loc_host;
  Tensor query_start_loc_host;
  Tensor token_to_req_host;

  C2PcpRange pcp_prefill;
  C2PcpRange pcp_decode;
  size_t pcp_padded_rows = 0;
  size_t pcp_owned_begin = 0;
  size_t pcp_owned_rows = 0;
  Tensor pcp_state_copies;
  std::vector<int64_t> pcp_state_copies_host;

  void Reset() { *this = CompressorBatchMeta(); }
};

// Owns token metadata and the C2 ring across forward steps. Batch tensors are views;
// this object and its meta must outlive the asynchronous copies and layer calls.
class CompressorMeta {
 public:
  CompressorBatchMeta batch;
  CompressorSlotResource* slot_resource = nullptr;

  // The main ModelInput publishes this ring as the pd_v2 c4 state pool.
  Tensor state_ring_buffer_tensor;
  int c2_layer_num = 0;

  void Init(const RuntimeConfig& runtime_config, const BaseModelConfig& model_config, int layer_num_on_node,
            int layer_start_on_node, BaseModelCacheLayout& cache_layout);

  void ResetCursor();

  // Starts a new batch, resetting owned metadata and upload cursors.
  void Partition(const std::vector<ForwardRequest>& requests, uint32_t attn_dp_group_id);

  // Enqueues preparation once per Partition; repeated calls are no-ops.
  void Prepare(CompressorSlotResource* slot_resource, Stream& stream);
  void PreparePcp(size_t full_prefill, size_t cp_size, size_t cp_rank, Stream& stream);

 private:
  BatchMetaUpload upload_;

  Tensor positions_tensor_;
  Tensor positions_minus1_tensor_;
  Tensor state_slot_tensor_;
  Tensor c1_out_loc_tensor_;
  Tensor c2_out_loc_tensor_;
  Tensor query_start_loc_tensor_;
  Tensor token_to_req_tensor_;
  Tensor layer_state_ptr_tensor_;
  Tensor pcp_query_start_loc_tensor_;
  Tensor pcp_token_to_req_tensor_;
  Tensor pcp_state_copies_tensor_;

  size_t max_token_num_ = 0;
  size_t max_batch_size_ = 0;

  int block_token_num_ = 0;

  uint32_t ring_size_ = 2;

  int64_t state_blocks_ = 0;
};

}  // namespace ksana_llm
