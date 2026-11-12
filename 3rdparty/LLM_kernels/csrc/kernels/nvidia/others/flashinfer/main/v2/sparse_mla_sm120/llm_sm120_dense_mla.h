// Copyright 2026 Tencent Inc. All rights reserved.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llm_kernels::nvidia {

// Framework dense512 ABI. Persistent Q/KV rows are exactly 512 E4M3
// bytes (448 NoPE + 64 post-RoPE), scale-one KV, no footer. This is
// independent of FlashInfer's packed DSV4 and DSV4_1 storage descriptors.
enum class DenseMlaQMode { kScaleOne, kPerTokenHead };
struct DenseMlaQ {
  const uint8_t* data = nullptr;
  size_t token_stride = 0;
  size_t head_stride = 512;
  DenseMlaQMode mode = DenseMlaQMode::kScaleOne;
  const float* scales = nullptr;
  size_t scale_token_stride = 0;  // float elements, not bytes
  size_t scale_head_stride = 1;
};
struct DenseMlaCache {
  const uint8_t* data = nullptr;
  const int32_t* indices = nullptr;  // [tokens, width]
  const int32_t* lengths = nullptr;  // optional [tokens], indices still masked
  int width = 0;
  int num_blocks = 0;
  int page_size = 0;
  size_t block_stride = 0;  // bytes; independent for primary/extra pools
};

// Tile=32, contiguous 64-candidate decode splits; prefill is one split.
// Split partials are BF16, exclude sink, and divide by C*l (C=256).
// Split LSE is log2, independent of C. Empty splits write zero/-infinity.
int Sm120DenseMlaSplitSpan(int tokens, int candidate_width);
int Sm120DenseMlaNumSplits(int tokens, int candidate_width);
size_t Sm120DenseMlaWorkspaceBytes(int tokens, int heads, int candidate_width);
size_t Sm120DenseMlaMaxWorkspaceBytes(int max_tokens, int heads, int candidate_width);
bool IsSm120DenseMlaSupported();
void InvokeSm120DenseMla(DenseMlaQ q, DenseMlaCache primary, DenseMlaCache extra, int tokens, int heads,
                         float attention_scale, const float* sink, void* workspace, size_t workspace_bytes,
                         void* output, float* output_lse_log2, cudaStream_t stream);

}  // namespace llm_kernels::nvidia
