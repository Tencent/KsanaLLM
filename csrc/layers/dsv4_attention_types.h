/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/dsv4_attention_workspace.h"
#include <cstdint>
#include <vector>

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
  // Immutable SM120 views prepared by this forward's attention-meta builder.
  const Tensor* prepared_swa_indices = nullptr;
  const Tensor* prepared_swa_lengths = nullptr;
  // Optional: non-null when compress_ratio > 0
  const Tensor* layer_extra_kv_cache = nullptr;
  const Tensor* extra_indices = nullptr;
  // Optional: non-null for c128 (compress_ratio == 128)
  const Tensor* extra_topk_length = nullptr;

  // PCP (Prefill Context Parallelism) / two-phase attend, Kunlun only: host request boundaries of
  // the CP group's FULL gathered new-token set (one entry more than its token count). The Kunlun
  // attend path is host-geometry driven (its meta kernel is a no-op on XPU, so the device
  // swa_block_indices the CUDA attend reads is never filled); ForwardAttendOnly's local zigzag rows
  // reference window positions of tokens ACROSS the whole gathered set, so it resolves new-token
  // window rows through host_raw_out_loc indexed by these per-request starts. Null on CUDA and on
  // every single-phase call.
  const std::vector<int32_t>* host_full_q_lods = nullptr;

#ifdef ENABLE_KUNLUN
  const Dsv41MqaBatchMeta* mqa_meta = nullptr;
#endif
};

// Called before any device pointer is accessed or any kernel is enqueued.
inline Status ValidateDsv4Sm120AttentionCapacity(const Dsv4AttentionInputs& inputs,
                                                const Dsv4AttentionCapacity& capacity) {
  if (inputs.q == nullptr || inputs.q->shape.empty() || inputs.swa_indices == nullptr ||
      inputs.swa_indices->shape.size() != 2 ||
      (inputs.layer_extra_kv_cache != nullptr &&
       (inputs.extra_indices == nullptr || inputs.extra_indices->shape.size() != 2))) {
    return Status(RET_INVALID_ARGUMENT, "SM120 sparse MLA requires query rows and two-dimensional index rows");
  }
  const size_t tokens = inputs.q->shape[0];
  const size_t topk = inputs.swa_indices->shape[1];
  const size_t extra_topk = inputs.layer_extra_kv_cache != nullptr ? inputs.extra_indices->shape[1] : 0;
  if (inputs.layer_extra_kv_cache != nullptr && (capacity.extra_topk == 0 || extra_topk == 0)) {
    return Status(RET_INVALID_ARGUMENT, "SM120 extra cache requires reserved capacity and nonzero index width");
  }
  if (!capacity.Contains(tokens, topk, extra_topk)) {
    return Status(RET_EXCEED_CAPACITY,
                  fmt::format("SM120 sparse MLA shape ({}, {}, {}) exceeds initialized capacity ({}, {}, {})",
                              tokens, topk, extra_topk, capacity.tokens, capacity.swa_topk, capacity.extra_topk));
  }
  if (tokens == 0 || topk == 0 || inputs.swa_indices->shape[0] != tokens ||
      (inputs.layer_extra_kv_cache != nullptr && inputs.extra_indices->shape[0] != tokens) ||
      (inputs.prepared_swa_indices != nullptr &&
       (inputs.prepared_swa_lengths == nullptr ||
        inputs.prepared_swa_indices->shape != inputs.swa_indices->shape ||
        inputs.prepared_swa_lengths->GetElementNumber() != tokens))) {
    return Status(
        RET_INVALID_ARGUMENT,
        fmt::format("SM120 sparse MLA index and length rows must match the query group: "
                    "query={}, swa={}, extra={}, prepared={}, lengths={}",
                    tokens, inputs.swa_indices->shape[0],
                    inputs.extra_indices != nullptr && !inputs.extra_indices->shape.empty()
                        ? inputs.extra_indices->shape[0]
                        : 0,
                    inputs.prepared_swa_indices != nullptr && !inputs.prepared_swa_indices->shape.empty()
                        ? inputs.prepared_swa_indices->shape[0]
                        : 0,
                    inputs.prepared_swa_lengths != nullptr ? inputs.prepared_swa_lengths->GetElementNumber() : 0));
  }
  return Status();
}

}  // namespace ksana_llm
