/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ksana_llm {

inline constexpr size_t kTopkBlockSize = 64;  // FlashMLA kernel performs block-style index reads.

// Shared SWA row capacity for metadata, CP scratch and attention workspaces.
inline constexpr size_t Dsv4SwaIndicesWidth(size_t sliding_window, size_t dspark_block_size) {
  return (sliding_window + dspark_block_size + kTopkBlockSize - 1) / kTopkBlockSize * kTopkBlockSize;
}

#if defined(HAS_SM90) || defined(HAS_SM90A)
// Sparse MLA reserves LSE plus split-KV LSE/output accumulators. For T=B*Q,
// its SM90 heuristic gives parts=max(SMs/Q/(heads/64), 1), so
// (B+parts)*Q <= T+max(SMs,T). Include the batch term even for q_seq_len=1.
inline size_t Dsv4Sm90SparseWorkspaceBytes(size_t tokens, size_t heads, size_t dim, size_t sms) {
  const size_t rows = tokens + std::max(tokens, sms);
  const auto align = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
  return align(tokens * heads * sizeof(float)) + align(rows * heads * sizeof(float)) +
         rows * heads * dim * sizeof(float);
}
#endif

#if defined(HAS_SM120) || defined(HAS_SM120A)
// Shape contract shared by the metadata producer and the SM120 adapter. All
// scratch lives in LayerWorkspaceManager, whose lifetime covers queued kernels.
struct Dsv4AttentionCapacity {
  static constexpr size_t kDecodeTokenLimit = 64;
  static constexpr size_t kWorkspaceAlignment = 256;

  size_t tokens = 0;
  size_t swa_topk = 0;
  size_t extra_topk = 0;

  static size_t Align(size_t value, size_t alignment) { return (value + alignment - 1) / alignment * alignment; }

  static Dsv4AttentionCapacity Create(size_t max_tokens, size_t max_seq_len, size_t sliding_window,
                                      size_t dspark_block_size, size_t index_topk, uint32_t compress_ratio) {
    constexpr size_t kMaxKernelSize = std::numeric_limits<int>::max();
    if (max_tokens == 0 || max_tokens > kMaxKernelSize || max_seq_len > kMaxKernelSize || sliding_window == 0 ||
        dspark_block_size > kMaxKernelSize || sliding_window > kMaxKernelSize - dspark_block_size ||
        index_topk > kMaxKernelSize ||
        (compress_ratio != 0 && compress_ratio != 1 && compress_ratio != 2 && compress_ratio != 4 &&
         compress_ratio != 128)) {
      throw std::invalid_argument("DSV4 attention capacity exceeds the kernel shape contract");
    }
    // C128 enumerates every compressed position. Its metadata builder clamps
    // empty sequences to one candidate before rounding the row to 64 entries.
    const size_t extra_width = compress_ratio == 128
                                   ? Align(std::max(size_t{1}, max_seq_len / compress_ratio), kTopkBlockSize)
                                   : (compress_ratio > 0 ? index_topk : 0);
    const size_t swa_width = Dsv4SwaIndicesWidth(sliding_window, dspark_block_size);
    if (swa_width > kMaxKernelSize || extra_width > kMaxKernelSize ||
        (compress_ratio > 0 && (extra_width == 0 || extra_width % kTopkBlockSize != 0))) {
      throw std::invalid_argument("DSV4 attention candidate widths must be positive and 64-aligned");
    }
    return {max_tokens, swa_width, extra_width};
  }

  size_t DecodeTokens() const { return std::min(tokens, kDecodeTokenLimit); }

  bool Contains(size_t token_num, size_t topk, size_t extra_width) const {
    return token_num <= tokens && topk <= swa_topk && extra_width <= extra_topk;
  }

  size_t SwaLengthsOffset() const { return tokens * swa_topk * sizeof(int32_t); }
  size_t ExtraLengthsOffset() const { return SwaLengthsOffset() + tokens * sizeof(int32_t); }
  size_t ScratchBytes() const { return ExtraLengthsOffset() + (extra_topk > 0 ? tokens * sizeof(int32_t) : 0); }
};
#endif

}  // namespace ksana_llm
