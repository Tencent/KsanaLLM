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

// Token metadata for a whole compressor batch or one execution view.
struct CompressorBatchMeta {
  enum class Type { kPrefill, kDecode };

  Type type = Type::kDecode;
  // Preparation was enqueued for this batch; Prepare skips repeated calls.
  // This does not indicate device completion.
  bool prepared = false;

  std::vector<const ForwardRequest*> requests;

  size_t token_num = 0;
  size_t token_offset = 0;

  uint32_t ring_size = 2;

  Tensor positions_tensor;
  Tensor indices_tensor;
  Tensor c1_out_loc_tensor;
  Tensor c2_out_loc_tensor;
  Tensor layer_state_ptr_tensor;

  Tensor positions_host;
  Tensor indices_host;
  Tensor c1_out_loc_host;
  Tensor c2_out_loc_host;

  void Reset() { *this = CompressorBatchMeta(); }
};

// Owns token metadata and the C2 ring across forward steps. Batch tensors are views;
// this object and its meta must outlive the asynchronous copies and layer calls.
class CompressorMeta {
 public:
  // Prepare the whole batch once; C1 uses batch and C2 uses its prefill/decode views.
  // C2 prefill includes multi-token decode; C2 decode contains single-token requests.
  CompressorBatchMeta batch;
  CompressorBatchMeta prefill;
  CompressorBatchMeta decode;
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

 private:
  void BindBatchViews(CompressorBatchMeta& meta, size_t token_offset);

  BatchMetaUpload upload_;

  Tensor positions_tensor_;
  Tensor indices_tensor_;
  Tensor c1_out_loc_tensor_;
  Tensor c2_out_loc_tensor_;
  Tensor layer_state_ptr_tensor_;

  bool global_prefill_ = false;

  size_t max_token_num_ = 0;

  int block_token_num_ = 0;

  uint32_t ring_size_ = 2;
};

}  // namespace ksana_llm
