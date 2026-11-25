/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace ksana_llm {

inline size_t GraphSequenceLengthBucket(size_t length) {
  if (length <= 128) return 128;
  if (length <= 256) return 256;
  if (length <= 512) return 512;
  const size_t limit = std::numeric_limits<size_t>::max();
  return length > limit - 511 ? limit : ((length + 511) / 512) * 512;
}

inline size_t GraphPrefillTokenBucket(size_t token_num) {
  if (token_num <= 1) return token_num;
  if (token_num <= 2) return 2;
  if (token_num <= 4) return 4;

  // Canonical prefill token table: 1/2/4, then stride 8 below 256 and 16 above.
  const size_t quantum = token_num < 256 ? 8 : 16;
  const size_t remainder = token_num % quantum;
  if (remainder == 0) return token_num;
  const size_t padding = quantum - remainder;
  return token_num > std::numeric_limits<size_t>::max() - padding ? std::numeric_limits<size_t>::max()
                                                                  : token_num + padding;
}

// Cache-free dense-varlen programs use the vLLM capture-size table. Keep a
// hard safety ceiling while allowing the configured prefill limit to exceed
// the historical 512-token default.
inline constexpr size_t GraphDensePrefillMaxCaptureTokens() { return 8192; }

// Default max_cudagraph_capture_size is twice max_num_seqs, capped by the
// dense-prefill safety ceiling.
// Saturate before multiplying so configuration values cannot overflow.
inline size_t GraphDensePrefillDefaultMaxCaptureTokens(size_t max_batch_size) {
  const size_t doubled_batch =
      max_batch_size > std::numeric_limits<size_t>::max() / 2 ? std::numeric_limits<size_t>::max() : max_batch_size * 2;
  return std::min(doubled_batch, GraphDensePrefillMaxCaptureTokens());
}

inline bool GraphDensePrefillCaptureSupported(size_t token_num,
                                              size_t max_capture_tokens = GraphDensePrefillMaxCaptureTokens()) {
  // The cache-free scoring path needs at least one next-token target. A
  // one-token prompt remains a safe eager fallback.
  return token_num >= 2 &&
         GraphPrefillTokenBucket(token_num) <= std::min(max_capture_tokens, GraphDensePrefillMaxCaptureTokens());
}

// Generate the deterministic startup table for cache-free piecewise prefill. Size 1 from vLLM's table is omitted
// because GATHER_TOKEN_ID needs a next token; a one-token request remains a safe eager fallback.
inline std::vector<size_t> GraphPiecewiseDensePrefillCaptureSizes(size_t max_tokens) {
  max_tokens = std::min(max_tokens, GraphDensePrefillMaxCaptureTokens());
  std::vector<size_t> sizes;
  for (size_t size : {size_t{2}, size_t{4}}) {
    if (size <= max_tokens) sizes.push_back(size);
  }
  for (size_t size = 8; size < 256 && size <= max_tokens; size += 8) {
    sizes.push_back(size);
  }
  for (size_t size = 256; size <= max_tokens; size += 16) {
    sizes.push_back(size);
    if (size > std::numeric_limits<size_t>::max() - 16) break;
  }
  return sizes;
}

struct PiecewiseDensePrefillCaptureBatch {
  size_t token_bucket = 0;
  size_t actual_tokens = 0;
  size_t batch_size = 0;
  size_t sequence_length = 0;

  bool Valid() const {
    return token_bucket > 0 && actual_tokens > 0 && batch_size > 0 && sequence_length > 0 &&
           batch_size <= std::numeric_limits<size_t>::max() / sequence_length &&
           batch_size * sequence_length == actual_tokens && actual_tokens <= token_bucket &&
           GraphPrefillTokenBucket(actual_tokens) == token_bucket;
  }
};

// Build a uniform synthetic batch for piecewise+dense_varlen startup capture.
// A Request output group can represent at most 255 equal-length sequences, so
// not every bucket above 4096 is exactly factorable for a small max sequence
// length. Search downward inside the same canonical bucket and let the normal
// graph padding path fill the remaining rows. Prefer the largest representable
// actual token count, then the smallest batch for that count.
inline PiecewiseDensePrefillCaptureBatch MakePiecewiseDensePrefillCaptureBatch(size_t token_bucket,
                                                                               size_t max_sequence_length,
                                                                               size_t max_batch_size) {
  PiecewiseDensePrefillCaptureBatch batch;
  if (token_bucket < 2 || max_sequence_length < 2 || max_batch_size == 0 ||
      GraphPrefillTokenBucket(token_bucket) != token_bucket) {
    return batch;
  }

  for (size_t actual_tokens = token_bucket;
       actual_tokens >= 2 && GraphPrefillTokenBucket(actual_tokens) == token_bucket; --actual_tokens) {
    const size_t minimum_batch_size = 1 + (actual_tokens - 1) / max_sequence_length;
    const size_t maximum_batch_size = std::min(max_batch_size, actual_tokens / 2);
    for (size_t batch_size = minimum_batch_size; batch_size <= maximum_batch_size; ++batch_size) {
      if (actual_tokens % batch_size != 0) continue;
      const size_t sequence_length = actual_tokens / batch_size;
      if (sequence_length < 2 || sequence_length > max_sequence_length) continue;
      batch.token_bucket = token_bucket;
      batch.actual_tokens = actual_tokens;
      batch.batch_size = batch_size;
      batch.sequence_length = sequence_length;
      return batch;
    }
    if (actual_tokens == 2) break;
  }
  return batch;
}

}  // namespace ksana_llm
