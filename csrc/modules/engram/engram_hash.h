/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "modules/engram/engram_meta.h"
#include "utils/status.h"

namespace ksana_llm {

// One request's slice of the current step, in compressed-id space.
struct EngramHashRequest {
  // Compressed ids of seq[0, history_size), i.e. the tokens already hashed by earlier steps.
  // Only the trailing max_ngram_size - 1 entries are ever read. Null when history_size == 0.
  const int32_t* history = nullptr;
  size_t history_size = 0;

  // Compressed ids of seq[history_size, history_size + token_num), the positions to hash now.
  const int32_t* tokens = nullptr;
  size_t token_num = 0;

  // Optional per-token tags, parallel to `tokens`.  When non-null, token_tags[i] == kDeadToken
  // signals that n-grams may not span position i: look-back that reaches a dead token is
  // truncated (the position and all longer n-gram windows are filled with pad tokens).
  // Size must equal token_num when non-null.  Null means no dead tokens in this request.
  const int32_t* token_tags = nullptr;
};

// Maps each position to the hash ids of the n-grams ending there.
//
// A position is hashed as max_ngram_size - 1 n-grams (2-gram .. max_ngram_size-gram). Each is
// split over n_heads heads: every head shares the same rolling XOR value but reduces it modulo
// its own prime, so the heads land in disjoint bucket ranges of the embedding table.
class EngramHashMap {
 public:
  // `meta` must outlive this object.
  explicit EngramHashMap(const EngramMeta& meta);

  int32_t Compress(int32_t token_id) const;
  void Compress(const int32_t* token_ids, size_t count, int32_t* out) const;

  int max_ngram_size() const { return max_ngram_size_; }
  size_t num_layers() const { return num_layers_; }
  size_t n_heads() const { return n_heads_; }
  size_t n_hash_cols() const { return n_hash_cols_; }

  // Hash ids for every token of every request, packed as [total_tokens][num_layers][n_hash_cols].
  Status ComputeHashIds(const std::vector<EngramHashRequest>& requests, std::vector<int64_t>& out) const;

  // Compressed id used to fill n-gram slots that have no usable history.
  int32_t compressed_pad_id() const { return compressed_pad_id_; }

  // Marks a position that must not take part in any n-gram (image spans in the VL model).
  // Look-back stops here, so an n-gram never spans one.
  static constexpr int32_t kDeadToken = -1;

 private:
  const EngramMeta& meta_;

  int max_ngram_size_ = 0;
  size_t num_layers_ = 0;
  size_t n_heads_ = 0;
  size_t n_hash_cols_ = 0;
  int32_t compressed_pad_id_ = 0;
};

}  // namespace ksana_llm
