/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "configure/schedule_config_parser.h"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {

inline bool CanShareV41TailWorkspace(const RuntimeConfig& runtime, const PipelineConfig& pipeline) {
#if defined(ENABLE_CUDA) && !defined(HAS_SM120) && !defined(HAS_SM120A)
  // Other stream topologies retain private scratch until their consumers have been audited.
  return runtime.enable_decoder_swa_bounded_replay && pipeline.world_size == 1 && runtime.max_pp_batch_num == 1 &&
         runtime.parallel_basic_config.attn_cp_size == 1 &&
         runtime.parallel_basic_config.attn_data_parallel_size == 1 &&
         runtime.parallel_basic_config.expert_world_size == 1 &&
         runtime.moe_all_to_all_mode == MoeAllToAllMode::DISABLED && !runtime.enable_cuda_graph &&
         !runtime.enable_shared_expert_moe_dispatch_overlap &&
         !runtime.enable_shared_expert_moe_overlap;
#else
  (void)runtime;
  (void)pipeline;
  return false;
#endif
}

inline size_t V41TailWorkspaceBytes(size_t count, size_t stride) {
  KLLM_CHECK_WITH_INFO(stride == 0 || count <= std::numeric_limits<size_t>::max() / stride,
                       "Tail row workspace byte size overflow");
  return count * stride;
}

struct V41TailWorkspaceUsage {
  size_t row_bytes;
  size_t compact_bytes;
};

// The owner may grow during initialization. Borrow it only at primary-stream layer boundaries.
class V41TailWorkspace {
 public:
  void Init(size_t token_capacity, size_t max_row_bytes, std::shared_ptr<Tensor> owner) {
    KLLM_CHECK_WITH_INFO(owner_ == nullptr && token_capacity > 0 && max_row_bytes > 0,
                         "Tail row workspace requires one nonempty initialization");
    const size_t capacity = V41TailWorkspaceBytes(token_capacity, max_row_bytes);
    CheckOwner(owner, capacity);
    token_capacity_ = token_capacity;
    max_row_bytes_ = max_row_bytes;
    capacity_bytes_ = capacity;
    owner_ = std::move(owner);
  }

  const Tensor& GetTensor() const {
    CheckOwner(owner_, capacity_bytes_);
    return *owner_;
  }

  V41TailWorkspaceUsage ValidateGather(const Tensor& rows, size_t full_tokens, size_t compact_tokens) const {
    KLLM_CHECK_WITH_INFO(rows.shape.size() == 2 && rows.shape[0] == full_tokens,
                         "Tail gather requires the full packed row layout");
    const auto usage = ValidateUsage(rows, full_tokens, compact_tokens);
    CheckDisjoint(GetTensor().GetPtr<void>(), usage.compact_bytes, rows.GetPtr<void>(false),
                  V41TailWorkspaceBytes(full_tokens, usage.row_bytes));
    return usage;
  }

  void ValidateRestore(const Tensor& rows, const Tensor& full_view, size_t full_tokens, size_t compact_tokens) const {
    KLLM_CHECK_WITH_INFO(rows.shape.size() == 2 && full_view.shape.size() == 2 &&
                             rows.shape[0] == compact_tokens && full_view.shape[0] == full_tokens &&
                             rows.shape[1] == full_view.shape[1] && rows.dtype == full_view.dtype &&
                             full_view.location == MemoryLocation::LOCATION_DEVICE,
                         "Tail restore requires matching compact and full row layouts");
    const auto usage = ValidateUsage(rows, full_tokens, compact_tokens);
    const void* scratch = GetTensor().GetPtr<void>();
    CheckDisjoint(scratch, usage.compact_bytes, rows.GetPtr<void>(false), usage.compact_bytes);
    // Restore clears every full output row before scattering the compact rows back.
    CheckDisjoint(scratch, usage.compact_bytes, full_view.GetPtr<void>(false),
                  V41TailWorkspaceBytes(full_tokens, usage.row_bytes));
  }

  static void CheckDisjoint(const void* lhs, size_t lhs_bytes, const void* rhs, size_t rhs_bytes) {
    KLLM_CHECK_WITH_INFO((lhs != nullptr || lhs_bytes == 0) && (rhs != nullptr || rhs_bytes == 0),
                         "Tail row buffer has a null backing");
    const uintptr_t lhs_base = reinterpret_cast<uintptr_t>(lhs);
    const uintptr_t rhs_base = reinterpret_cast<uintptr_t>(rhs);
    const uintptr_t address_max = std::numeric_limits<uintptr_t>::max();
    KLLM_CHECK_WITH_INFO((lhs_bytes == 0 || lhs_bytes - 1 <= address_max - lhs_base) &&
                             (rhs_bytes == 0 || rhs_bytes - 1 <= address_max - rhs_base),
                         "Tail row buffer address range overflow");
    if (lhs_bytes == 0 || rhs_bytes == 0) return;
    const bool disjoint =
        lhs_base <= rhs_base ? rhs_base - lhs_base >= lhs_bytes : lhs_base - rhs_base >= rhs_bytes;
    KLLM_CHECK_WITH_INFO(disjoint, "Tail row workspace overlaps a source or full output buffer");
  }

 private:
  static void CheckOwner(const std::shared_ptr<Tensor>& owner, size_t capacity) {
    KLLM_CHECK_WITH_INFO(owner != nullptr && capacity > 0 && owner->location == MemoryLocation::LOCATION_DEVICE &&
                             owner->shape.size() == 1 && (owner->dtype == TYPE_INT8 || owner->dtype == TYPE_UINT8) &&
                             owner->shape[0] >= capacity && owner->GetPtr<void>(false) != nullptr,
                         "Tail row workspace requires its original byte capacity and a device backing");
  }

  V41TailWorkspaceUsage ValidateUsage(const Tensor& rows, size_t full_tokens, size_t compact_tokens) const {
    KLLM_CHECK_WITH_INFO(rows.location == MemoryLocation::LOCATION_DEVICE && full_tokens <= token_capacity_ &&
                             compact_tokens <= full_tokens && rows.shape[1] > 0,
                         "Tail row counts exceed the initialized capacity");
    const size_t type_bytes = GetTypeSize(rows.dtype);
    KLLM_CHECK_WITH_INFO(type_bytes > 0, "Tail row type must have a nonzero byte size");
    const size_t row_bytes = V41TailWorkspaceBytes(rows.shape[1], type_bytes);
    const size_t bytes = V41TailWorkspaceBytes(compact_tokens, row_bytes);
    KLLM_CHECK_WITH_INFO(row_bytes <= max_row_bytes_ && bytes <= capacity_bytes_,
                         "Tail row workspace logical capacity exceeded");
    KLLM_CHECK_WITH_INFO(bytes <= GetTensor().GetTotalBytes(), "Tail row workspace physical capacity exceeded");
    return {row_bytes, bytes};
  }

  std::shared_ptr<Tensor> owner_;
  size_t token_capacity_ = 0;
  size_t max_row_bytes_ = 0;
  size_t capacity_bytes_ = 0;
};

}  // namespace ksana_llm
