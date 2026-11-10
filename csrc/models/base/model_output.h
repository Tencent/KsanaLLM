/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <vector>
#include "runtime/forward_request.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Copy model output to samplers.
class ModelOutput {
 public:
  ModelOutput(const size_t max_logits_num, const size_t vocab_size, const int rank,
              const std::shared_ptr<Context> context, const size_t max_hidden_buffer_size, const DataType hidden_dtype,
              const size_t max_prompt_scores_num = 0);
  ~ModelOutput();

 public:
  // Whether the compute is ready for output.
  Event compute_ready_event;

  // Store logist result, shape: [max_logits_num, vocab_size], dtype: float
  Tensor logits_tensor;

  const size_t logits_capacity_rows;
  const size_t logits_capacity_vocab;
  Tensor prompt_target_ids_host_tensor;
  Tensor prompt_unique_row_indices_host_tensor;
  Tensor prompt_output_to_unique_host_tensor;
  Tensor prompt_target_ids_tensor;
  Tensor prompt_scores_tensor;
  Tensor prompt_unique_row_indices_tensor;
  Tensor prompt_output_to_unique_tensor;
  Tensor prompt_unique_scores_tensor;
  Event prompt_score_inputs_copy_event{};
  bool prompt_score_inputs_copy_pending{false};

 private:
  bool prompt_score_inputs_copy_event_created_{false};
  int rank_;
  std::shared_ptr<Context> context_;
};

}  // namespace ksana_llm
