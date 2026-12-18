/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "device/device_utils.h"
#include "utils/status.h"

namespace ksana_llm {

// Reduce each logits row to the probability of its target token. FP16 may
// contain padded rows; FP32 rows are compact (vocab_stride == vocab_size).
// BF16 callers use the existing CastLayer before this operation.
// All pointers refer to device storage. The caller provides row_count complete
// logits rows (each vocab_stride elements), row_count target IDs in [0,
// vocab_size), and row_count floats of output capacity. Expansion requires
// output_count map entries and floats of output capacity; every map entry must
// index an existing unique_scores element. Output storage must not overlap inputs.
// Zero-element operations may use null pointers.
// The caller validates device-resident IDs/maps and retains all storage until
// stream completion. Cross-stream consumers must wait for that completion.
// Operations are asynchronous: Status covers argument/launch checks, not device
// completion or asynchronous errors. Failure does not undo previously queued work.
Status PromptScoreProbabilities(const void* logits, DataType dtype, const int32_t* target_ids, int32_t row_count,
                                int32_t vocab_size, int32_t vocab_stride, float* output, Stream& stream);

Status PromptScoreExpand(const float* unique_scores, const int32_t* output_to_unique, int32_t output_count,
                         float* output, Stream& stream);

// A backend may provide this complete pair to reduce and expand prompt scores
// without materializing all logits for CPU sampling. The returned table is
// immutable and borrowed for the process lifetime. A null table retains the
// ordinary logits path; direct unsupported operations still return an error.
struct PromptScoreKernels {
  decltype(&PromptScoreProbabilities) probabilities;
  decltype(&PromptScoreExpand) expand;
};

const PromptScoreKernels* GetPromptScoreKernels();

}  // namespace ksana_llm
