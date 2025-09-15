/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/broadcast_reset_pipeline_config.h"
#include "ipc/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

Status BroadcastResetPipelineConfigRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeString(pipeline_config.master_host, ptr, *bytes);
  SerializePod<uint16_t>(pipeline_config.master_port, ptr, *bytes);

  SerializePod<size_t>(pipeline_config.world_size, ptr, *bytes);
  SerializePod<size_t>(pipeline_config.node_rank, ptr, *bytes);

  SerializePod<int16_t>(pipeline_config.lower_layer_idx, ptr, *bytes);
  SerializePod<int16_t>(pipeline_config.upper_layer_idx, ptr, *bytes);

  SerializePod<int16_t>(pipeline_config.lower_nextn_layer_idx, ptr, *bytes);
  SerializePod<uint16_t>(pipeline_config.upper_nextn_layer_idx, ptr, *bytes);

  SerializePod<size_t>(pipeline_config.device_block_num, ptr, *bytes);
  SerializePod<size_t>(pipeline_config.host_block_num, ptr, *bytes);

  SerializeString(pipeline_config.data_host, ptr, *bytes);
  SerializePod<uint16_t>(pipeline_config.data_port, ptr, *bytes);

  SerializeString(pipeline_config.downstream_host, ptr, *bytes);
  SerializePod<uint16_t>(pipeline_config.downstream_port, ptr, *bytes);

  SerializeArray<char>(pipeline_config.nccl_unique_id, 128, ptr, *bytes);
  SerializeEnum<DistributedCommunicationType>(pipeline_config.pipeline_para_comm_type, ptr, *bytes);

  return Status();
}

Status BroadcastResetPipelineConfigRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  pipeline_config.master_host = DeserializeString(ptr, offset);
  pipeline_config.master_port = DeserializePod<uint16_t>(ptr, offset);

  pipeline_config.world_size = DeserializePod<size_t>(ptr, offset);
  pipeline_config.node_rank = DeserializePod<size_t>(ptr, offset);

  pipeline_config.lower_layer_idx = DeserializePod<int16_t>(ptr, offset);
  pipeline_config.upper_layer_idx = DeserializePod<int16_t>(ptr, offset);

  pipeline_config.lower_nextn_layer_idx = DeserializePod<int16_t>(ptr, offset);
  pipeline_config.upper_nextn_layer_idx = DeserializePod<uint16_t>(ptr, offset);

  pipeline_config.device_block_num = DeserializePod<size_t>(ptr, offset);
  pipeline_config.host_block_num = DeserializePod<size_t>(ptr, offset);

  pipeline_config.data_host = DeserializeString(ptr, offset);
  pipeline_config.data_port = DeserializePod<uint16_t>(ptr, offset);

  pipeline_config.downstream_host = DeserializeString(ptr, offset);
  pipeline_config.downstream_port = DeserializePod<uint16_t>(ptr, offset);

  DeserializeArray<char>(pipeline_config.nccl_unique_id, ptr, offset);
  pipeline_config.pipeline_para_comm_type = DeserializeEnum<DistributedCommunicationType>(ptr, offset);

  return Status();
}

void BroadcastResetPipelineConfigCallable::SetEnvironment(std::shared_ptr<Environment> env) { env_ = env; }

Status BroadcastResetPipelineConfigCallable::Call(const IpcRequest* request, IpcResponse* response,
                                                  IpcContext* context) {
  const BroadcastResetPipelineConfigRequest* real_req =
      reinterpret_cast<const BroadcastResetPipelineConfigRequest*>(request);
  KLLM_LOG_INFO << "BroadcastResetPipelineConfigCallable lower_layer_idx:" << real_req->pipeline_config.lower_layer_idx
                << ", upper_layer_idx:" << real_req->pipeline_config.upper_layer_idx
                << ", lower_nextn_layer_idx:" << real_req->pipeline_config.lower_nextn_layer_idx
                << ", upper_nextn_layer_idx:" << real_req->pipeline_config.upper_nextn_layer_idx;
  env_->SetPipelineConfig(real_req->pipeline_config);

  // Get block size, must invoked before load model.
  STATUS_CHECK_RETURN(env_->InitializeBlockManagerConfig());

  return Status();
}

Status BroadcastResetPipelineConfigCallback::Call(const IpcResponse* response, IpcContext* context) {
  Notify();
  return Status();
}

}  // namespace ksana_llm
