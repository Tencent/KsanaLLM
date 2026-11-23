/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "fmt/format.h"
#include "utils/logger.h"

namespace ksana_llm {

struct IndexerGatherSlice {
  int32_t source_start;
  size_t rows;
  size_t destination_rows;
};

// A Forward-local window. The source cache must stay immutable and plan scratch must not overwrite K.
class IndexerGatherPrefix {
 public:
  explicit IndexerGatherPrefix(size_t capacity) : capacity_(capacity) {}

  IndexerGatherSlice Prepare(int64_t begin, int64_t end, bool reuse) {
    KLLM_CHECK_WITH_INFO(begin >= 0 && end >= begin && end <= std::numeric_limits<int32_t>::max() &&
                             static_cast<uint64_t>(end - begin) <= capacity_,
                         fmt::format("Indexer KV gather range exceeds capacity: begin={}, end={}, capacity={}",
                                     begin, end, capacity_));
    const int64_t copy_begin = reuse && valid_ && begin == begin_ && end >= end_ ? end_ : begin;
    valid_ = end > begin;
    begin_ = begin;
    end_ = end;
    return {static_cast<int32_t>(copy_begin), static_cast<size_t>(end - copy_begin),
            static_cast<size_t>(copy_begin - begin)};
  }

 private:
  const size_t capacity_;
  bool valid_ = false;
  int64_t begin_ = 0;
  int64_t end_ = 0;
};

inline size_t IndexerConsumedQMetadataOffset(size_t begin, size_t rows, size_t total_rows, size_t row_bytes,
                                            size_t metadata_ints_per_row) {
  KLLM_CHECK_WITH_INFO(rows > 0 && begin <= total_rows && rows <= total_rows - begin && row_bytes > 0 &&
                           row_bytes % 16 == 0 &&
                           total_rows <= std::numeric_limits<size_t>::max() / row_bytes &&
                           metadata_ints_per_row > 0 &&
                           rows < std::numeric_limits<size_t>::max() / sizeof(int32_t) / metadata_ints_per_row,
                       "Invalid consumed Indexer Q slice for metadata");
  const size_t metadata_bytes = (rows + 1) * metadata_ints_per_row * sizeof(int32_t);
  KLLM_CHECK_WITH_INFO(metadata_bytes <= rows * row_bytes, "Indexer metadata does not fit the consumed FP8 Q slice");
  return begin * row_bytes;
}

}  // namespace ksana_llm
