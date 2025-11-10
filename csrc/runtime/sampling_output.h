/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "runtime/sampling_request.h"
#include "runtime/schedule_output.h"

namespace ksana_llm {

class SamplingOutput {
 public:
  // The default batch_id, should remote later.
  int multi_batch_id = 0;

  // The schedule output.
  std::shared_ptr<ScheduleOutput> schedule_output;

  // The sampling request.
  std::vector<SamplingRequest> sampling_reqs;

  // The sampling result.
  std::unordered_map<int64_t, std::vector<int>> sampling_result;
};

class SamplingOutputParser {
 public:
  // We just assume the data memory is large enough, and do not check it.
  static Status SerializeSamplingOutput(const SamplingOutput* sampling_output, void* ptr, size_t* bytes);
  static Status DeserializeSamplingOutput(const void* ptr, SamplingOutput* sampling_output);

  // Get the serialized byte of a SamplingOutput object.
  static size_t GetSerializedSize(const SamplingOutput* sampling_output);
};

// An object pool for schedule output.
class SamplingOutputPool {
 public:
  // Get a schedule output object.
  SamplingOutput* GetSamplingOutput();

  // Free the schedule output to object pool.
  Status FreeSamplingOutput(SamplingOutput* sampling_output);

  // Put to and get from received buffer.
  Status PutToRecvQueue(SamplingOutput* sampling_output);
  SamplingOutput* GetFromRecvQueue();

  // Put to and get from send buffer.
  Status PutToSendQueue(SamplingOutput* sampling_output);
  Packet* GetFromSendQueue();

  // All blocked queue will be returned immediately.
  Status Stop();

 private:
  // all free buffer objects.
  BlockingQueue<SamplingOutput*> sampling_output_free_buffers_;

  // Send buffer.
  BlockingQueue<Packet*> sampling_output_send_buffers_;

  // Recv buffer.
  BlockingQueue<SamplingOutput*> sampling_output_recv_buffers_;
};

}  // namespace ksana_llm
