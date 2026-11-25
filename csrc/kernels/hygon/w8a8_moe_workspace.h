/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>

#include "device/device_types.h"
#include "utils/memory_utils.h"

namespace ksana_llm {

struct W8A8MoeWorkspaceBuffer {
  DataType dtype = TYPE_INVALID;
  std::array<size_t, 2> shape{};
  size_t dimensions = 0;
  size_t offset = 0;
  size_t bytes = 0;
};

// Qwen's routed and fused-shared paths use the same layout for sizing and
// binding tensor views. Optional routed-only buffers are absent when unfused.
struct W8A8MoeWorkspaceLayout {
  static constexpr size_t kAlignment = 256;

  W8A8MoeWorkspaceBuffer input_quantized;
  W8A8MoeWorkspaceBuffer input_scales;
  W8A8MoeWorkspaceBuffer router_logits;
  W8A8MoeWorkspaceBuffer routing_weights;
  W8A8MoeWorkspaceBuffer routing_ids;
  W8A8MoeWorkspaceBuffer token_expert_ids;
  W8A8MoeWorkspaceBuffer routed_weights;
  W8A8MoeWorkspaceBuffer routed_ids;
  W8A8MoeWorkspaceBuffer sorted_token_ids;
  W8A8MoeWorkspaceBuffer sorted_weights;
  W8A8MoeWorkspaceBuffer sorted_experts;
  W8A8MoeWorkspaceBuffer expert_offsets;
  W8A8MoeWorkspaceBuffer valid_count;
  W8A8MoeWorkspaceBuffer gate_up_output;
  W8A8MoeWorkspaceBuffer activation;
  W8A8MoeWorkspaceBuffer activation_quantized;
  W8A8MoeWorkspaceBuffer activation_scales;
  W8A8MoeWorkspaceBuffer down_output;
  size_t total_bytes = 0;

  W8A8MoeWorkspaceLayout(size_t tokens, size_t intermediate, size_t block_size, bool fuse_shared) {
    if (block_size == 0) throw std::invalid_argument("W8A8 MoE sorting block size must be positive");
    const size_t topk = fuse_shared ? 9 : 8;
    const size_t experts = fuse_shared ? 257 : 256;
    const size_t routed = tokens * topk;
    const size_t capacity = routed + experts * block_size - topk;
    auto reserve = [this](DataType dtype, std::initializer_list<size_t> shape) {
      W8A8MoeWorkspaceBuffer buffer;
      buffer.dtype = dtype;
      buffer.dimensions = shape.size();
      std::copy(shape.begin(), shape.end(), buffer.shape.begin());
      buffer.bytes = GetTypeSize(dtype);
      for (size_t extent : shape) buffer.bytes *= extent;
      buffer.offset = RoundUp(total_bytes, kAlignment);
      total_bytes = buffer.offset + buffer.bytes;
      return buffer;
    };
    input_quantized = reserve(TYPE_INT8, {tokens, 2048});
    input_scales = reserve(TYPE_FP32, {tokens, 1});
    router_logits = reserve(TYPE_FP32, {tokens, 256});
    routing_weights = reserve(TYPE_FP32, {tokens, topk});
    routing_ids = reserve(TYPE_INT32, {tokens, topk});
    token_expert_ids = reserve(TYPE_INT32, {tokens, 8});
    if (fuse_shared) {
      routed_weights = reserve(TYPE_FP32, {tokens, 8});
      routed_ids = reserve(TYPE_INT32, {tokens, 8});
    }
    sorted_token_ids = reserve(TYPE_INT32, {capacity});
    sorted_weights = reserve(TYPE_FP32, {capacity});
    sorted_experts = reserve(TYPE_INT32, {DivRoundUp(capacity, block_size)});
    expert_offsets = reserve(TYPE_INT32, {experts * 2});
    valid_count = reserve(TYPE_INT32, {1});
    gate_up_output = reserve(TYPE_BF16, {routed, intermediate * 2});
    activation = reserve(TYPE_BF16, {routed, intermediate});
    activation_quantized = reserve(TYPE_INT8, {routed, intermediate});
    activation_scales = reserve(TYPE_FP32, {routed, 1});
    down_output = reserve(TYPE_BF16, {routed, 2048});
    total_bytes = RoundUp(total_bytes, kAlignment);
  }
};

}  // namespace ksana_llm
