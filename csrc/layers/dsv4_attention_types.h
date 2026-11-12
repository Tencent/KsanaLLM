/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/tensor.h"

namespace ksana_llm {

struct Dsv41MqaBatchMeta;

// Typed input for FlashDsv4AttentionLayer and PagedDsv4AttentionLayer.
struct Dsv4AttentionInputs {
  // Every pointer is defaulted: callers fill in the subset their phase uses, and a field left
  // unset must read as "absent" rather than as whatever was on the stack.
  const Tensor* rotary_embedding_pos = nullptr;
  const Tensor* q = nullptr;
  const Tensor* kv = nullptr;
  const Tensor* layer_swa_kv_cache = nullptr;
  const Tensor* tile_scheduler_metadata = nullptr;
  const Tensor* num_splits = nullptr;
  const Tensor* attn_sink = nullptr;
  const Tensor* raw_out_loc = nullptr;
  const Tensor* swa_indices = nullptr;
  // Optional: non-null when compress_ratio > 0
  const Tensor* layer_extra_kv_cache = nullptr;
  const Tensor* extra_indices = nullptr;
  // Optional: non-null for c128 (compress_ratio == 128)
  const Tensor* extra_topk_length = nullptr;

#ifdef ENABLE_KUNLUN
  const Dsv41MqaBatchMeta* mqa_meta = nullptr;
#endif
};

}  // namespace ksana_llm
