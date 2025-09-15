/* Copyright 2025 Tencent Inc.
==============================================================================*/

#include "utils/scheduleoutput_process.h"

namespace ksana_llm {

void DeepCopySamplingRequest(SamplingRequest& original) {
  if (original.request_target) {
    original.request_target = std::make_shared<std::map<std::string, TargetDescribe>>(*original.request_target);
  }
  if (original.logprobs) {
    original.logprobs = std::make_shared<std::vector<std::vector<std::pair<int, float>>>>(*original.logprobs);
  }
  if (original.input_tokens) {
    original.input_tokens = std::make_shared<std::vector<int>>(*original.input_tokens);
  }
}

void DeepCopyForwardRequest(ForwardRequest& original) {
  if (original.request_target) {
    original.request_target = std::make_shared<std::map<std::string, TargetDescribe>>(*original.request_target);
  }
  if (original.forwarding_tokens) {
    original.forwarding_tokens = std::make_shared<std::vector<int>>(*original.forwarding_tokens);
  }
}

void MergeScheduleOutputGroup(std::shared_ptr<ScheduleOutputGroup>& schedule_output_group,
                              ScheduleOutput& merged_schedule_output) {
  size_t outputs_size = schedule_output_group->outputs.size();

  if (outputs_size == 0) {
    return;
  }

  if (outputs_size == 1) {
    merged_schedule_output = *(schedule_output_group->outputs.at(0));
    merged_schedule_output.multi_batch_id = schedule_output_group->schedule_id;
  } else {
    merged_schedule_output.multi_batch_id = schedule_output_group->schedule_id;

    merged_schedule_output.finish_req_ids.resize(outputs_size);
    merged_schedule_output.merged_swapout_req_ids.resize(outputs_size);
    merged_schedule_output.merged_swapin_req_ids.resize(outputs_size);
    merged_schedule_output.swapout_req_block_ids.resize(outputs_size);
    merged_schedule_output.swapin_req_block_ids.resize(outputs_size);

    size_t running_reqs_reserve_size = 0;
    size_t executor_running_reqs_reserve_size = 0;
    for (size_t attn_dp_idx = 0; attn_dp_idx < outputs_size; ++attn_dp_idx) {
      ScheduleOutput* schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
      if (schedule_output == nullptr) {
        continue;
      }

      if (!schedule_output->finish_req_ids.empty()) {
        merged_schedule_output.finish_req_ids[attn_dp_idx] = schedule_output->finish_req_ids[0];
      }
      if (!schedule_output->merged_swapout_req_ids.empty()) {
        merged_schedule_output.merged_swapout_req_ids[attn_dp_idx] = schedule_output->merged_swapout_req_ids[0];
      }
      if (!schedule_output->merged_swapin_req_ids.empty()) {
        merged_schedule_output.merged_swapin_req_ids[attn_dp_idx] = schedule_output->merged_swapin_req_ids[0];
      }
      if (!schedule_output->swapout_req_block_ids.empty()) {
        merged_schedule_output.swapout_req_block_ids[attn_dp_idx] = schedule_output->swapout_req_block_ids[0];
      }
      if (!schedule_output->swapin_req_block_ids.empty()) {
        merged_schedule_output.swapin_req_block_ids[attn_dp_idx] = schedule_output->swapin_req_block_ids[0];
      }

      running_reqs_reserve_size += schedule_output->running_reqs.size();
      executor_running_reqs_reserve_size += schedule_output->executor_running_reqs.size();
    }

    merged_schedule_output.running_reqs.reserve(running_reqs_reserve_size);
    merged_schedule_output.executor_running_reqs.reserve(executor_running_reqs_reserve_size);

    for (size_t attn_dp_idx = 0; attn_dp_idx < outputs_size; ++attn_dp_idx) {
      ScheduleOutput* schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
      if (schedule_output == nullptr) {
        continue;
      }

      for (auto& req : schedule_output->running_reqs) {
        req->attn_dp_group_id = attn_dp_idx;
      }
      for (auto& req : schedule_output->executor_running_reqs) {
        req->attn_dp_group_id = attn_dp_idx;
      }

      merged_schedule_output.running_reqs.insert(merged_schedule_output.running_reqs.end(),
                                                 schedule_output->running_reqs.begin(),
                                                 schedule_output->running_reqs.end());
      merged_schedule_output.executor_running_reqs.insert(merged_schedule_output.executor_running_reqs.end(),
                                                          schedule_output->executor_running_reqs.begin(),
                                                          schedule_output->executor_running_reqs.end());
    }
  }
}

}  // namespace ksana_llm
