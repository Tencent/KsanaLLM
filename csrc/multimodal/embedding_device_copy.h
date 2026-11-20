/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#pragma once

#include "multimodal/embedding_store.h"
#include "utils/tensor.h"

namespace ksana_llm {

inline void CopyEmbeddingToDevice(void* dst, const Tensor& embedding, size_t offset, size_t bytes, Stream stream) {
  if (bytes == 0) return;
  const auto* src = embedding.GetPtr<uint8_t>() + offset;
#ifdef ENABLE_CUDA
  const auto& region = embedding.GetEmbeddingReference();
  if (region && region->cuda_chunk_bytes) {
    const size_t chunk_bytes = region->cuda_chunk_bytes->load(std::memory_order_relaxed);
    if (chunk_bytes != 0) {
      size_t remaining = chunk_bytes - (region->offset + offset) % chunk_bytes;
      auto* target = static_cast<uint8_t*>(dst);
      while (bytes > remaining) {
        MemcpyAsync(target, src, remaining, MEMCPY_HOST_TO_DEVICE, stream);
        target += remaining;
        src += remaining;
        bytes -= remaining;
        remaining = chunk_bytes;
      }
      dst = target;
    }
  }
#endif
  MemcpyAsync(dst, src, bytes, MEMCPY_HOST_TO_DEVICE, stream);
}

}  // namespace ksana_llm
