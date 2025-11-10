/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/sampling_output.h"

#include "distributed/packet_util.h"
#include "ipc/ipc_func_serialization.h"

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

SamplingOutput* SamplingOutputPool::GetSamplingOutput() {
  if (sampling_output_free_buffers_.Empty()) {
    SamplingOutput* sampling_output = new SamplingOutput();
    return sampling_output;
  }

  return sampling_output_free_buffers_.Get();
}

Status SamplingOutputPool::FreeSamplingOutput(SamplingOutput* sampling_output) {
  sampling_output_free_buffers_.Put(sampling_output);

  return Status();
}

Status SamplingOutputPool::PutToRecvQueue(SamplingOutput* sampling_output) {
  sampling_output_recv_buffers_.Put(sampling_output);
  return Status();
}

SamplingOutput* SamplingOutputPool::GetFromRecvQueue() { return sampling_output_recv_buffers_.Get(); }

Status SamplingOutputPool::PutToSendQueue(SamplingOutput* sampling_output) {
  size_t sampling_output_size = SamplingOutputParser::GetSerializedSize(sampling_output);

  Packet* packet = GetRawPacket(sampling_output_size);
  if (packet == nullptr) {
    throw std::runtime_error("SamplingOutputPool::PutToSendQueue allocate memory error.");
  }

  size_t serialized_bytes;
  packet->type = PacketType::CONTROL_REQ_SAMPLING_OUTPUT;
  SamplingOutputParser::SerializeSamplingOutput(sampling_output, packet->body, &serialized_bytes);
  packet->size = serialized_bytes;

  sampling_output_send_buffers_.Put(packet);
  return Status();
}

Packet* SamplingOutputPool::GetFromSendQueue() { return sampling_output_send_buffers_.Get(); }

Status SamplingOutputPool::Stop() {
  sampling_output_free_buffers_.Stop();
  sampling_output_send_buffers_.Stop();
  sampling_output_recv_buffers_.Stop();

  return Status();
}

}  // namespace ksana_llm
