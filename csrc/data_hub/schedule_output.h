/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "distributed/raw_packet.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_request.h"
#include "utils/blocking_queue.h"
#include "utils/device_types.h"
#include "utils/status.h"

namespace ksana_llm {

// The scheduler output of every step.
struct ScheduleOutput {
  // Make it empty again, but keep runing reqs, called only on master node.
  void Reset() {
    finish_req_ids.clear();
    merged_swapout_req_ids.clear();
    merged_swapin_req_ids.clear();
    swapout_req_block_ids.clear();
    swapin_req_block_ids.clear();
  }

  // Make it empty again, called only on worker node.
  void Clear() {
    Reset();
    running_reqs.clear();
    executor_running_reqs.clear();
  }

  // The unique id for one schedule step.
  size_t multi_batch_id = DEFAULT_MULTI_BATCH_ID;

  // Whether current stage is sampling.
  bool is_sampling = false;

  // Whether distributed buffer is ready.
  bool is_buffer_ready = false;

  size_t hidden_token_num = 0;

  // NOTE(karlluo): finished req ids, outer vector is for attention data parallelism.
  std::vector<std::vector<int64_t>> finish_req_ids;

  // NOTE(karlluo): merged requests ids, outer vector is for attention data parallelism.
  std::vector<std::vector<int64_t>> merged_swapout_req_ids;
  std::vector<std::vector<int64_t>> merged_swapin_req_ids;

  // NOTE(karlluo): swapped requests ids, outer vector is for attention data parallelism.
  std::vector<std::unordered_map<int64_t, std::vector<int>>> swapout_req_block_ids;
  std::vector<std::unordered_map<int64_t, std::vector<int>>> swapin_req_block_ids;

  // running, for master node.
  std::vector<std::shared_ptr<InferRequest>> running_reqs;

  // running, for executor process.
  std::vector<std::shared_ptr<ExecutorInferRequest>> executor_running_reqs;
};

struct ScheduleOutputGroup {
 public:
  size_t schedule_id = DEFAULT_SCHEDULE_ID;
  std::vector<ScheduleOutput*> outputs;

 public:
  explicit ScheduleOutputGroup(size_t dp_num = 1) : schedule_id(DEFAULT_SCHEDULE_ID) {
    outputs.resize(dp_num, nullptr);
  }

  size_t RunningSize() const {
    size_t size = 0;
    for (auto& output : outputs) {
      if (output == nullptr) {
        continue;
      }
      size += output->running_reqs.size();
    }
    return size;
  }
};

class ScheduleOutputParser {
 public:
  // We just assume the data memory is large enough, and do not check it.
  static Status SerializeScheduleOutput(const ScheduleOutput* schedule_output, void* ptr, size_t* bytes);
  static Status DeserializeScheduleOutput(const void* ptr, ScheduleOutput* schedule_output);

  // Get the serialized byte of a ScheduleOutput object.
  static size_t GetSerializedSize(const ScheduleOutput* schedule_output);
};

// An object pool for schedule output.
class ScheduleOutputPool {
 public:
  // Get a schedule output object.
  ScheduleOutput* GetScheduleOutput();

  // Free the schedule output to object pool.
  Status FreeScheduleOutput(ScheduleOutput* schedule_output);

  // Put to and get from received buffer.
  Status PutToRecvQueue(ScheduleOutput* schedule_output);
  ScheduleOutput* GetFromRecvQueue();

  // Put to and get from send buffer.
  Status PutToSendQueue(ScheduleOutput* schedule_output);
  Packet* GetFromSendQueue();

  // All blocked queue will be returned immediately.
  Status Stop();

 private:
  // all free buffer objects.
  BlockingQueue<ScheduleOutput*> schedule_output_free_buffers_;

  // Send buffer.
  BlockingQueue<Packet*> schedule_output_send_buffers_;

  // Recv buffer.
  BlockingQueue<ScheduleOutput*> schedule_output_recv_buffers_;
};

}  // namespace ksana_llm
