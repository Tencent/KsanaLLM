/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/base/model_output.h"

namespace ksana_llm {

ModelOutput::ModelOutput(size_t max_batch_size, size_t vocab_size, int rank, std::shared_ptr<Context> context,
                         bool return_hidden_states, size_t max_hidden_buffer_size, const DataType hidden_dtype)
    : rank_(rank),
      context_(context),
      max_batch_size_(max_batch_size),
      vocab_size_(vocab_size),
      return_hidden_states_(return_hidden_states) {
  STATUS_CHECK_FAILURE(CreateTensor(logits_tensor, {max_batch_size_, vocab_size_}, TYPE_FP32, rank_, MEMORY_DEVICE));

  if (return_hidden_states_) {
    STATUS_CHECK_FAILURE(
        CreateTensor(hidden_states_tensor, {max_hidden_buffer_size}, hidden_dtype, rank_, MEMORY_DEVICE));
  }

  EventCreateWithFlags(&compute_ready_event, EVENT_DISABLE_TIMING);
}

ModelOutput::~ModelOutput() {
  STATUS_CHECK_FAILURE(DestroyTensor(logits_tensor, rank_));
  if (return_hidden_states_) {
    STATUS_CHECK_FAILURE(DestroyTensor(hidden_states_tensor, rank_));
  }
  EventDestroy(compute_ready_event);
}

}  // namespace ksana_llm
