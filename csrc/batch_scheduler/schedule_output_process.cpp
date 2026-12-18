/* Copyright 2025 Tencent Inc.
==============================================================================*/

#include "batch_scheduler/schedule_output_process.h"

#include <vector>

namespace ksana_llm {

namespace {

// SyncStopRequest indexes by req->attn_dp_group_id. A DP1 id written at [0]
// (group_id still 0) must still be copied onto the dispatched SO.
std::vector<int64_t> FlattenReqIds(const std::vector<std::vector<int64_t>>& nested) {
  std::vector<int64_t> out;
  for (const auto& v : nested) {
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

}  // namespace

void MergeScheduleOutputGroupRunningRequests(std::shared_ptr<ScheduleOutputGroup>& schedule_output_group,
                                             ScheduleOutput& merged_schedule_output) {
  const size_t outputs_size = schedule_output_group->outputs.size();
  if (outputs_size == 0) {
    return;
  }

  merged_schedule_output.schedule_id = schedule_output_group->schedule_id;

  size_t running_reqs_reserve_size = 0;
  size_t worker_running_reqs_reserve_size = 0;
  for (size_t attn_dp_idx = 0; attn_dp_idx < outputs_size; ++attn_dp_idx) {
    ScheduleOutput* schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
    if (schedule_output == nullptr) {
      continue;
    }

    running_reqs_reserve_size += schedule_output->running_reqs.size();
  }

  merged_schedule_output.running_reqs.reserve(running_reqs_reserve_size);

  for (size_t attn_dp_idx = 0; attn_dp_idx < outputs_size; ++attn_dp_idx) {
    ScheduleOutput* schedule_output = schedule_output_group->outputs.at(attn_dp_idx);
    if (schedule_output == nullptr) {
      continue;
    }

    for (auto& req : schedule_output->running_reqs) {
      req->attn_dp_group_id = attn_dp_idx;
    }

    merged_schedule_output.running_reqs.insert(merged_schedule_output.running_reqs.end(),
                                               schedule_output->running_reqs.begin(),
                                               schedule_output->running_reqs.end());
  }
}

void MergeScheduleInfoForWorkers(const std::vector<ScheduleOutput*>& outputs, ScheduleOutput& merged_schedule_output) {
  const size_t outputs_size = outputs.size();
  if (outputs_size == 0) {
    return;
  }

  merged_schedule_output.finish_req_ids.resize(outputs_size);
  merged_schedule_output.recompute_req_ids.resize(outputs_size);

  for (size_t attn_dp_idx = 0; attn_dp_idx < outputs_size; ++attn_dp_idx) {
    ScheduleOutput* schedule_output = outputs.at(attn_dp_idx);
    if (schedule_output == nullptr) {
      continue;
    }

    merged_schedule_output.finish_req_ids[attn_dp_idx] = FlattenReqIds(schedule_output->finish_req_ids);
    merged_schedule_output.recompute_req_ids[attn_dp_idx] = FlattenReqIds(schedule_output->recompute_req_ids);
    schedule_output->ResetDataForWorkers();
  }
}

}  // namespace ksana_llm
