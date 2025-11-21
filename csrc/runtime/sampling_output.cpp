/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/sampling_output.h"

#include "distributed/packet_util.h"
#include "ipc/core/ipc_func_serialization.h"

namespace ksana_llm {

Status SamplingOutputParser::SerializeSamplingOutput(const SamplingOutput* sampling_output, void* ptr, size_t* bytes) {
  SerializeInit(*bytes);

  if (sampling_output->sampling_reqs.size() > 0) {
    std::unordered_map<int64_t, std::vector<int>> result;
    for (const auto& sampling_req : sampling_output->sampling_reqs) {
      int64_t req_id = sampling_req.req_id;
      std::vector<int> sampling_result_tokens = *sampling_req.sampling_result_tokens;
      result[req_id] = sampling_result_tokens;
    }

    SerializeKeyToVector<int64_t, int>(result, ptr, *bytes);
  } else if (sampling_output->sampling_result.size() > 0) {
    SerializeKeyToVector<int64_t, int>(sampling_output->sampling_result, ptr, *bytes);
  }

  return Status();
}

Status SamplingOutputParser::DeserializeSamplingOutput(const void* ptr, SamplingOutput* sampling_output) {
  size_t offset = 0;
  sampling_output->sampling_result.clear();
  DeserializeKeyToVector<int64_t, int>(sampling_output->sampling_result, ptr, offset);
  return Status();
}

size_t SamplingOutputParser::GetSerializedSize(const SamplingOutput* sampling_output) {
  // Use a large enough memory temporarily, change to really size layer.
  return 64 * 1024 * 1024;
}

SamplingOutput* SamplingOutputPool::GetFreeSamplingOutput() {
  if (free_queue_.Empty()) {
    SamplingOutput* sampling_output = new SamplingOutput();
    return sampling_output;
  }

  return free_queue_.Get();
}

Status SamplingOutputPool::FreeSamplingOutput(SamplingOutput* sampling_output) {
  free_queue_.Put(sampling_output);

  return Status();
}

void SamplingOutputPool::PutRecvSamplingOutput(SamplingOutput* sampling_output) { recv_queue_.Put(sampling_output); }

SamplingOutput* SamplingOutputPool::GetRecvSamplingOutput() { return recv_queue_.Get(); }

void SamplingOutputPool::PutSendSamplingOutput(SamplingOutput* sampling_output) {
  size_t sampling_output_size = SamplingOutputParser::GetSerializedSize(sampling_output);

  Packet* packet = GetRawPacket(sampling_output_size);
  if (packet == nullptr) {
    throw std::runtime_error("SamplingOutputPool::PutToSendQueue allocate memory error.");
  }

  size_t serialized_bytes;
  packet->type = PacketType::CONTROL_REQ_SAMPLING_OUTPUT;
  SamplingOutputParser::SerializeSamplingOutput(sampling_output, packet->body, &serialized_bytes);
  packet->size = serialized_bytes;

  serialized_send_queue_.Put(packet);
}

Packet* SamplingOutputPool::GetSendSerializedPacket() { return serialized_send_queue_.Get(); }

Status SamplingOutputPool::Stop() {
  free_queue_.Stop();
  serialized_send_queue_.Stop();
  recv_queue_.Stop();

  return Status();
}

}  // namespace ksana_llm
