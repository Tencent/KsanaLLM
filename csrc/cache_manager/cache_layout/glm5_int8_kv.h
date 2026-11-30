/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>

#include "utils/utils.h"

namespace ksana_llm {

// GLM-5.3 Sparse MLA only. Rope dim must be 0; the stored row is int8 latent plus one fp32 scale per 128 dims.
// The only switch is setting.quantization_config.kv_cache.dtype: the config parser resolves int8 into this flag
// before any layer or attention meta is built, so the hot paths below just read a bool.
inline bool& Glm5Int8KvState() {
  static bool enabled = false;
  return enabled;
}

// Called once by the config parser, before any cache layout or layer is built. The cache layout snapshots the
// value while it sizes itself; the layers keep reading this switch, so re-resolving it afterwards would leave an
// already sized layout inconsistent with them - hence the warning.
inline void Glm5Int8KvResolve(bool enabled) {
  if (Glm5Int8KvState() != enabled) {
    KLLM_LOG_WARNING << "GLM5 int8 KV switch changed after it was first resolved; existing cache layouts keep "
                        "the geometry they were built with";
  }
  Glm5Int8KvState() = enabled;
}

inline bool Glm5Int8KvEnabled() { return Glm5Int8KvState(); }

constexpr int kGlm5Int8QuantBlock = 128;

inline bool Glm5Int8MixedApplies(size_t kv_lora_rank, size_t qk_rope_head_dim) {
  return qk_rope_head_dim == 0 && kv_lora_rank > 0 && kv_lora_rank % static_cast<size_t>(kGlm5Int8QuantBlock) == 0;
}

inline constexpr size_t Glm5Int8MixedTokenBytes(size_t kv_lora_rank) {
  return kv_lora_rank + (kv_lora_rank / static_cast<size_t>(kGlm5Int8QuantBlock)) * sizeof(float);
}

// Single source of truth shared between SparseMlaIndexer (producer) and RunInt8MixedPrefill /
// SparseMlaAttentionLayer (consumers) for pre-folding wide INT8 slot buffers.
inline bool Glm5Int8ShouldPreFoldSlots(bool int8_kv_enabled, uint32_t index_kpool, size_t row_cols,
                                       size_t index_topk) {
  return int8_kv_enabled && index_kpool > 1 && row_cols > index_topk + static_cast<size_t>(index_kpool) - 1 &&
         (row_cols & 1) == 0;
}

inline bool Glm5Int8CanSkipFold(bool indices_folded, int index_cols) {
  return indices_folded && (index_cols & 1) == 0;
}

// The three helpers below describe the slab layout the mixed cache does NOT use; they exist so
// cache_layout_test can pin the flat-pool geometry against it. Production code must use Glm5Int8Slot and
// Glm5Int8NumSlots only.
//
// Rows of `token_bytes` spanned by one physical slab block. The slab still holds
// every layer. The live INT8 attention pool does not use this stride.
inline int32_t Glm5Int8BlockRows(size_t full_block_bytes, size_t token_bytes) {
  return static_cast<int32_t>(full_block_bytes / token_bytes);
}

// Slot inside one layer of the flat attention pool. Block 0 is the dummy page.
inline int32_t Glm5Int8Slot(int32_t block_id, int token_in_block, int32_t block_tokens) {
  return block_id * block_tokens + token_in_block;
}

inline int64_t Glm5Int8NumSlots(int64_t num_physical_blocks, int64_t block_tokens) {
  return num_physical_blocks * block_tokens;
}

// Slab row of the same layer in the next physical block. Kept so the unused
// slab layout stays testable; the mixed-cache kernel addresses Glm5Int8Slot.
inline int32_t Glm5Int8PhysicalRow(int32_t block_id, int token_in_block, int32_t block_rows) {
  return block_id * block_rows + token_in_block;
}

// One physical block of the flat INT8 attention pool, copied through every layer.
// `copy(dst, src, bytes)` is the device memcpy. A false return leaves the pool untouched.
template <typename CopyFn>
bool CopyGlm5Int8SidecarBlock(uint8_t* pool, size_t pool_bytes, int64_t num_blocks, size_t block_tokens, int src,
                              int dst, CopyFn&& copy) {
  // Row width of one int8 sidecar token: latent bytes + one fp32 scale per 128-wide quant group, i.e.
  // Glm5Int8MixedTokenBytes(512) == 512 + 4 * 4B == 528. Pinned so a layout change is a compile error
  // instead of a silently wrong row copy.
  constexpr size_t kTokenBytes = Glm5Int8MixedTokenBytes(512);
  static_assert(kTokenBytes == 528, "int8 sidecar row width changed: update the pool layout expectations");
  const int hi = src > dst ? src : dst;
  if (pool == nullptr || num_blocks <= 0 || block_tokens == 0 || src < 0 || dst < 0 || src == dst ||
      static_cast<int64_t>(hi) >= num_blocks) {
    return false;
  }
  const size_t block_bytes = block_tokens * kTokenBytes;
  const size_t layer_bytes = static_cast<size_t>(num_blocks) * block_bytes;
  if (layer_bytes == 0 || pool_bytes % layer_bytes != 0) {
    return false;
  }
  const size_t layers = pool_bytes / layer_bytes;
  for (size_t layer = 0; layer < layers; ++layer) {
    uint8_t* layer_base = pool + layer * layer_bytes;
    copy(layer_base + static_cast<size_t>(dst) * block_bytes, layer_base + static_cast<size_t>(src) * block_bytes,
         block_bytes);
  }
  return true;
}

}  // namespace ksana_llm
