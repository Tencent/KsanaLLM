/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/model_output.h"

#include "kernels/prompt_score.h"

namespace ksana_llm {

ModelOutput::ModelOutput(const size_t max_logits_num, const size_t vocab_size, const int rank,
                         const std::shared_ptr<Context> context, const size_t max_hidden_buffer_size,
                         const DataType hidden_dtype, const size_t max_prompt_scores_num)
    : logits_capacity_rows(max_logits_num), logits_capacity_vocab(vocab_size), rank_(rank), context_(context) {
  logits_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_logits_num, vocab_size});
  if (GetPromptScoreKernels() != nullptr && max_prompt_scores_num > 0) {
    prompt_target_ids_host_tensor =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_prompt_scores_num}, "prompt_target_ids_host");
    prompt_unique_row_indices_host_tensor =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT64, {max_prompt_scores_num}, "prompt_unique_rows_host");
    prompt_output_to_unique_host_tensor =
        Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT32, {max_prompt_scores_num}, "prompt_output_map_host");
    prompt_target_ids_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_prompt_scores_num});
    prompt_scores_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_prompt_scores_num});
    prompt_unique_row_indices_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_prompt_scores_num});
    prompt_output_to_unique_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_prompt_scores_num});
    prompt_unique_scores_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_prompt_scores_num});
    EventCreateWithFlags(&prompt_score_inputs_copy_event, EVENT_DISABLE_TIMING);
    prompt_score_inputs_copy_event_created_ = true;
  }

  EventCreateWithFlags(&compute_ready_event, EVENT_DISABLE_TIMING);
}

ModelOutput::~ModelOutput() {
  if (prompt_score_inputs_copy_event_created_) {
    if (prompt_score_inputs_copy_pending && !EventQuery(prompt_score_inputs_copy_event)) {
      EventSynchronize(prompt_score_inputs_copy_event);
    }
    EventDestroy(prompt_score_inputs_copy_event);
  }
  EventDestroy(compute_ready_event);
}

}  // namespace ksana_llm
