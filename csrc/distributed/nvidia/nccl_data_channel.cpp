/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "distributed/nvidia/nccl_data_channel.h"

#include <nccl.h>
#include <cstring>
#include <ios>

#include "data_hub/data_hub.h"
#include "utils/context.h"
#include "utils/singleton.h"

#include "profiler/profile_event.h"

namespace ksana_llm {

NcclDataChannel::NcclDataChannel(HiddenUnitBufferPool* hidden_unit_buffer_pool, std::shared_ptr<Context> context) {
  context_ = context;
  hidden_unit_buffer_pool_ = hidden_unit_buffer_pool;

  // keep send and recv in order to have better performance.
  if (context_->global->IsChief()) {
    KLLM_LOG_INFO << "init for master";
    last_recv_done_waiter_ = std::unique_ptr<Waiter>(new Waiter(0));
  } else {
    KLLM_LOG_INFO << "init for worker";
    last_recv_done_waiter_ = std::unique_ptr<Waiter>(new Waiter(1));
  }

  recv_thread_ = std::unique_ptr<std::thread>(new std::thread(&NcclDataChannel::ProcessRecvLoop, this));
  send_thread_ = std::unique_ptr<std::thread>(new std::thread(&NcclDataChannel::ProcessSendLoop, this));
  KLLM_LOG_COMMUNICATION << "NcclDataChannel() succeed \n";
}

NcclDataChannel::~NcclDataChannel() {
  terminated_ = true;
  hidden_unit_buffer_pool_->Stop();
  last_recv_done_waiter_->Stop();
  for (auto& multi_events : recved_events_) {
    for (auto& event : multi_events) {
      EventDestroy(event);
    }
  }

  if (send_thread_) {
    send_thread_->join();
  }

  if (recv_thread_) {
    recv_thread_->join();
  }
}

Status NcclDataChannel::InitializeNcclCluster(ncclUniqueId nccl_unique_id) {
  nccl_unique_id_ = nccl_unique_id;
  device_id_ = context_->device->GetDeviceId();

  int pp_size = context_->global->GetWorldSize();
  int node_rank = context_->global->GetNodeRank();
  int tp_size = context_->global->GetTensorParallelSize();
  KLLM_LOG_INFO << "Initialize nccl communicators, pp_size:" << pp_size << ", node_rank:" << node_rank
                << ", tp_size:" << tp_size << "device_id:" << device_id_;

  int cur_dev_rank = node_rank * tp_size + device_id_;
  KLLM_LOG_INFO << "Initialize nccl communicator, dev_id:" << device_id_ << ", cur rank:" << cur_dev_rank;
  NCCL_CHECK(ncclCommInitRank(&communicator_, pp_size * tp_size, nccl_unique_id_, cur_dev_rank));

  // Build upstream and downstream node ranks.
  int upstream_node_rank = node_rank - 1;
  if (upstream_node_rank < 0) {
    upstream_node_rank = pp_size - 1;
  }

  int downstream_node_rank = node_rank + 1;
  if (downstream_node_rank > pp_size - 1) {
    downstream_node_rank = 0;
  }

  // Build upstream and downstream device ranks.
  // NOTE: device ranks contain all devices of current node, used for for nccl scatter mode.
  for (int dev_id = 0; dev_id < tp_size; ++dev_id) {
    upstream_dev_ranks_.push_back(upstream_node_rank * tp_size + dev_id);
    downstream_dev_ranks_.push_back(downstream_node_rank * tp_size + dev_id);
  }
  KLLM_LOG_INFO << "Initialize nccl upstream node:" << upstream_node_rank
                << ", upstream ranks:" << Vector2Str(upstream_dev_ranks_);
  KLLM_LOG_INFO << "Initialize nccl downstream node:" << downstream_node_rank
                << ", downstream ranks:" << Vector2Str(downstream_dev_ranks_);

  return Status();
}

Status NcclDataChannel::DestroyNcclCluster() {
  NCCL_CHECK(ncclCommDestroy(communicator_));
  return Status();
}

void NcclDataChannel::NotifySendCommandLaunched(HiddenUnitDeviceBuffer* hidden_unit) { hidden_unit->waiter->Notify(); }

void NcclDataChannel::NotifyRecvCommandLaunched(HiddenUnitDeviceBuffer* hidden_unit) { hidden_unit->waiter->Notify(); }

void NcclDataChannel::WaitLastRecvDone() {
  last_recv_done_waiter_->Wait();
  last_recv_done_waiter_->Reset(1);
}

Status NcclDataChannel::ProcessSendLoop() {
  while (!terminated_) {
    PROFILE_EVENT_SCOPE(nccl_wait_to_send, "nccl_wait_to_send");
    HiddenUnitDeviceBuffer* hidden_unit = hidden_unit_buffer_pool_->GetFromPendingSendQueue();
    if (!hidden_unit) {
      KLLM_LOG_WARNING << "ProcessSendLoop empty hidden_unit from device send queue, break..";
      break;
    }
    Status status = ProcessDeviceBuffer(hidden_unit, true);
    if (!status.OK()) {
      KLLM_LOG_ERROR << "ProcessSendLoop send data failed, info:" << status.GetMessage();
    }
    NotifySendCommandLaunched(hidden_unit);
    KLLM_LOG_COMMUNICATION << "notitfy send commands launched, multi_batch_id:" << hidden_unit->multi_batch_id << ", "
                           << hidden_unit;
  }

  return Status();
}

void NcclDataChannel::WaitUtilRecvFinished(HiddenUnitDeviceBuffer* hidden_unit) {
  PROFILE_EVENT_SCOPE(WaitUtilRecvFinished, "WaitUtilRecvFinished");
  if (!context_->global->IsChief()) {
    // worker use compute stream donot need wait
    return;
  }

  // TODO(TJ): cloud use events to get better sync performance
  StreamSynchronize(context_->device->GetCommNodesStream());
}

Status NcclDataChannel::ProcessRecvLoop() {
  while (!terminated_) {
    if (hidden_unit_buffer_pool_->Stopped()) {
      KLLM_LOG_WARNING << "ProcessRecvLoop hidden unit buffer pool stopped, break..";
      break;
    }
    PROFILE_EVENT_SCOPE(nccl_wait_to_recv, "nccl_wait_to_recv");
    HiddenUnitDeviceBuffer* hidden_unit = hidden_unit_buffer_pool_->GetFromPendingRecvQueue();
    if (!hidden_unit) {
      KLLM_LOG_WARNING << "ProcessRecvLoop empty hidden unit from host send queue, break..";
      break;
    }
    Status status = ProcessDeviceBuffer(hidden_unit, false);
    if (!status.OK()) {
      KLLM_LOG_ERROR << "ProcessRecvLoop send data failed, info:" << status.GetMessage();
    }
    NotifyRecvCommandLaunched(hidden_unit);
    KLLM_LOG_COMMUNICATION << "notify recv commands launched, multi_batch_id:" << hidden_unit->multi_batch_id << ", "
                           << hidden_unit;

    WaitUtilRecvFinished(hidden_unit);
    KLLM_LOG_COMMUNICATION << "notify recv done, multi_batch_id:" << hidden_unit->multi_batch_id << ", " << hidden_unit;
    // return the recved buffer to be used
    hidden_unit_buffer_pool_->PutToDeviceRecvedQueue(hidden_unit);
  }

  return Status();
}

Status NcclDataChannel::GetNcclDataType(DataType dtype, ncclDataType_t& nccl_dtype) {
  switch (dtype) {
    case DataType::TYPE_BYTES:
    case DataType::TYPE_BOOL: {
      nccl_dtype = ncclDataType_t::ncclChar;
      return Status();
    }
    case DataType::TYPE_INT8: {
      nccl_dtype = ncclDataType_t::ncclInt8;
      return Status();
    }
    case DataType::TYPE_UINT8: {
      nccl_dtype = ncclDataType_t::ncclUint8;
      return Status();
    }
    case DataType::TYPE_UINT32: {
      nccl_dtype = ncclDataType_t::ncclUint32;
      return Status();
    }
    case DataType::TYPE_UINT64: {
      nccl_dtype = ncclDataType_t::ncclUint64;
      return Status();
    }
    case DataType::TYPE_INT32: {
      nccl_dtype = ncclDataType_t::ncclInt32;
      return Status();
    }
    case DataType::TYPE_INT64: {
      nccl_dtype = ncclDataType_t::ncclInt64;
      return Status();
    }
    case DataType::TYPE_BF16: {
      nccl_dtype = ncclDataType_t::ncclBfloat16;
      return Status();
    }
    case DataType::TYPE_FP16: {
      nccl_dtype = ncclDataType_t::ncclFloat16;
      return Status();
    }
    case DataType::TYPE_FP32: {
      nccl_dtype = ncclDataType_t::ncclFloat32;
      return Status();
    }
    case DataType::TYPE_FP64: {
      nccl_dtype = ncclDataType_t::ncclFloat64;
      return Status();
    }
    default: {
      return Status(RET_INVALID_ARGUMENT, FormatStr("Not supported dtype %d", dtype));
    }
  }
  return Status();
}

size_t NcclDataChannel::GetRecordEventsBatchId(size_t multi_batch_id) {
  return context_->global->IsChief() ? 0 : multi_batch_id;
}

Status NcclDataChannel::ProcessDeviceBuffer(HiddenUnitDeviceBuffer* hidden_unit, bool is_send) {
  DataType data_type;
  std::vector<size_t> shape;
  const size_t multi_batch_id = hidden_unit->multi_batch_id;
  GetHiddenUnitMeta(multi_batch_id, shape, data_type);

  ncclDataType_t nccl_dtype;
  GetNcclDataType(data_type, nccl_dtype);

  int64_t count = 1;
  for (auto i : shape) {
    count *= i;
  }

  std::string send_or_recv_str = (is_send ? "send" : "recv");
  KLLM_LOG_COMMUNICATION << "start to " << send_or_recv_str << " multi_batch_id= " << multi_batch_id
                         << ", shape:" << Vector2Str(shape);

  PROFILE_EVENT_SCOPE(ProcessDeviceBuffe_, fmt::format("nccl_{}_multi_batch_id_{}", send_or_recv_str, multi_batch_id));

  auto comm_stream = context_->global->IsChief() ? context_->device->GetCommNodesStream()
                                                 : context_->device->GetPrimaryComputeStream();

  Tensor& tensor = hidden_unit->tensor;
  tensor.shape = shape;
  tensor.dtype = data_type;

  // Recv
  if (!is_send) {
    int upstream_dev_rank = hidden_unit->comm_type == DistributedCommunicationType::SCATTER
                                ? upstream_dev_ranks_[0]
                                : upstream_dev_ranks_[device_id_];

    NCCL_CHECK(ncclRecv(tensor.GetPtr<void>(), count, nccl_dtype, upstream_dev_rank, communicator_, comm_stream.Get()));
    last_recv_done_waiter_->Notify();
    return Status();
  }

  // Send
  WaitLastRecvDone();

  // node0-dev0 -> [node1-dev0, node1-dev1, ...]
  if (hidden_unit->comm_type == DistributedCommunicationType::SCATTER) {
    if (device_id_ != 0) {
      return Status();
    }

    ncclGroupStart();
    for (int dev_id = 0; dev_id < context_->global->GetTensorParallelSize(); ++dev_id) {
      NCCL_CHECK(ncclSend(tensor.GetPtr<void>(), count, nccl_dtype, downstream_dev_ranks_[dev_id], communicator_,
                          comm_stream.Get()));
    }
    ncclGroupEnd();
    return Status();
  }

  NCCL_CHECK(ncclSend(tensor.GetPtr<void>(), count, nccl_dtype, downstream_dev_ranks_[device_id_], communicator_,
                      comm_stream.Get()));
  return Status();
}

}  // namespace ksana_llm
