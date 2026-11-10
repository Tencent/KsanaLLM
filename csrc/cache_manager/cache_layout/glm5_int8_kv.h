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

inline size_t Glm5Int8MixedTokenBytes(size_t kv_lora_rank) {
  return kv_lora_rank + (kv_lora_rank / static_cast<size_t>(kGlm5Int8QuantBlock)) * sizeof(float);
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

}  // namespace ksana_llm
