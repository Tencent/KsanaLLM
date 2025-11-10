/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/ipc_func_proxy.h"

#include <cstring>

#include "ipc/ipc_func_types.h"

#include "device/device_utils.h"

namespace ksana_llm {

IpcFuncProxy::IpcFuncProxy(size_t executor_num, bool is_engine, int executor_id) {
  executor_num_ = executor_num;
  ipc_channel_manager_ = std::make_shared<IpcProcessChannelManager>(executor_num_, is_engine);

  if (is_engine) {
    SetProcessRole(IpcRole::IPC_ROLE_ENGINE, executor_num_, executor_id);
  } else {
    SetProcessRole(IpcRole::IPC_ROLE_EXECUTOR, executor_num_, executor_id);
  }

  Initialize();
}

void IpcFuncProxy::UnlinkIpcResource() { ipc_channel_manager_->UnlinkIpcResource(); }

void IpcFuncProxy::SetProcessRole(IpcRole ipc_role, size_t executor_num, int executor_id) {
  ipc_role_ = ipc_role;
  ipc_executor_num_ = executor_num;
  ipc_executor_id_ = executor_id;

  ipc_direct_ =
      (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) ? IpcDirect::IPC_ENGINE_TO_EXECUTOR : IpcDirect::IPC_EXECUTOR_TO_ENGINE;

  size_t channel_size = (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) ? executor_num_ : 1;

  ipc_channel_send_threads_.resize(channel_size);
  ipc_channel_recv_threads_.resize(channel_size);

  ipc_send_queues_.resize(channel_size);
}

void IpcFuncProxy::Initialize() {
  ipc_channel_manager_->Initialize();

  // Create exec queue and thread.
  ipc_exec_queue_ = std::make_shared<BlockingQueue<IpcPacket>>();
  ipc_exec_thread_ = std::unique_ptr<std::thread>(new std::thread(&IpcFuncProxy::ExecuteIpcPackets, this));

  auto create_io_thread_fn = [this](int executor_id) -> void {
    std::shared_ptr<IpcProcessChannel>& engine2executor_channel =
        ipc_channel_manager_->GetEngine2ExecutorChannel(executor_id);

    std::shared_ptr<IpcProcessChannel>& executor2engine_channel =
        ipc_channel_manager_->GetExecutor2EngineChannel(executor_id);

    std::shared_ptr<BlockingQueue<IpcPacket>> ipc_send_queue = std::make_shared<BlockingQueue<IpcPacket>>();

    size_t channel_idx = (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) ? executor_id : 0;
    ipc_send_queues_[channel_idx] = ipc_send_queue;

    if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
      ipc_channel_send_threads_[channel_idx] = std::unique_ptr<std::thread>(
          new std::thread(&IpcFuncProxy::SendToIpcChannel, this, engine2executor_channel, ipc_send_queue));

      ipc_channel_recv_threads_[channel_idx] = std::unique_ptr<std::thread>(
          new std::thread(&IpcFuncProxy::RecvFromIpcChannel, this, executor2engine_channel, ipc_exec_queue_));
    } else {
      ipc_channel_send_threads_[channel_idx] = std::unique_ptr<std::thread>(
          new std::thread(&IpcFuncProxy::SendToIpcChannel, this, executor2engine_channel, ipc_send_queue));

      ipc_channel_recv_threads_[channel_idx] = std::unique_ptr<std::thread>(
          new std::thread(&IpcFuncProxy::RecvFromIpcChannel, this, engine2executor_channel, ipc_exec_queue_));
    }
  };

  // Create io queue and thread.
  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    for (size_t executor_id = 0; executor_id < ipc_executor_num_; ++executor_id) {
      create_io_thread_fn(executor_id);
    }
  } else {
    create_io_thread_fn(ipc_executor_id_);
  }
}

void IpcFuncProxy::Destroy() {
  stopped_ = true;

  // Stop exec queue.
  ipc_exec_queue_->Stop();

  // Stop io queue.
  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    for (size_t executor_id = 0; executor_id < ipc_executor_num_; ++executor_id) {
      ipc_send_queues_[executor_id]->Stop();
    }
  } else {
    ipc_send_queues_[0]->Stop();
  }

  // Join async threads.
  ipc_exec_thread_->join();

  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    for (size_t executor_id = 0; executor_id < ipc_executor_num_; ++executor_id) {
      // Stop ipc channel.
      ipc_channel_manager_->GetEngine2ExecutorChannel(executor_id)->Stop();
      ipc_channel_manager_->GetExecutor2EngineChannel(executor_id)->Stop();

      ipc_channel_send_threads_[executor_id]->join();
      ipc_channel_recv_threads_[executor_id]->join();
    }
  } else {
    // Stop ipc channel.
    ipc_channel_manager_->GetEngine2ExecutorChannel(0)->Stop();
    ipc_channel_manager_->GetExecutor2EngineChannel(0)->Stop();

    ipc_channel_send_threads_[0]->join();
    ipc_channel_recv_threads_[0]->join();
  }
}

Status IpcFuncProxy::Invoke(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  context->call_direct = ipc_direct_;
  context->exec_seq = id_generator_.Gen();
  if (context->from_rank >= ipc_executor_num_ || context->to_rank >= ipc_executor_num_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("IpcFuncProxy error, wrong executor {} or {}.", context->from_rank, context->to_rank));
  }

  if (context->to_rank < 0 && !context->is_async) {
    return Status(RET_INVALID_ARGUMENT, "IpcFuncProxy error, sync mode support only one callee.");
  }

  IpcPacket ipc_packet;
  IpcContext* ipc_context_ptr = reinterpret_cast<IpcContext*>(ipc_packet.data);
  void* ipc_data_ptr = reinterpret_cast<uint8_t*>(ipc_packet.data) + sizeof(IpcContext);

  memcpy(ipc_context_ptr, context, sizeof(IpcContext));
  request->Serialize(ipc_data_ptr, &ipc_packet.size);
  ipc_packet.size += sizeof(IpcContext);
  ipc_context_ptr->is_response = false;

  SendIpcPacket(ipc_packet, ipc_context_ptr);

  // If in sync mode, wait until the response received.
  if (!context->is_async) {
    if (!response) {
      return Status(RET_INVALID_ARGUMENT, "IpcFuncProxy error, response can not be null in sync mode.");
    }

    ipc_notifiers_[context->exec_seq] = std::make_shared<IpcNotifier>(response);
    WaitingUntilIpcFuncFinished(ipc_notifiers_[context->exec_seq]);

    // Clear notifier when finished.
    ipc_notifiers_.erase(context->exec_seq);
  }

  return Status();
}

Status IpcFuncProxy::WaitingUntilIpcFuncFinished(std::shared_ptr<IpcNotifier>& ipc_notifier) {
  std::unique_lock<std::mutex> lock(ipc_notifier->mutex);
  ipc_notifier->cv.wait(lock, [this, &ipc_notifier] { return ipc_notifier->finished; });

  return Status();
}

Status IpcFuncProxy::NotifyWaitingIpcFunc(std::shared_ptr<IpcNotifier>& ipc_notifier) {
  std::unique_lock<std::mutex> lock(ipc_notifier->mutex);
  ipc_notifier->finished = true;
  ipc_notifier->cv.notify_all();

  return Status();
}

Status IpcFuncProxy::SendIpcPacket(const IpcPacket& ipc_packet, IpcContext* ipc_context) {
  int packet_from_rank = ipc_context->from_rank;
  int packet_to_rank = ipc_context->to_rank;
  IpcDirect packet_direct = ipc_context->call_direct;

  // Broadcast mode.
  if (packet_direct == IpcDirect::IPC_ENGINE_TO_EXECUTOR && packet_to_rank < 0) {
    for (size_t eid = 0; eid < executor_num_; ++eid) {
      ipc_send_queues_[eid]->Put(ipc_packet);
    }
    return Status();
  }

  // Other mode.
  ipc_send_queues_[packet_to_rank]->Put(ipc_packet);
  return Status();
}

Status IpcFuncProxy::SendToIpcChannel(std::shared_ptr<IpcProcessChannel> ipc_channel,
                                      std::shared_ptr<BlockingQueue<IpcPacket>> ipc_send_queue) {
  size_t* data_size_ptr = reinterpret_cast<size_t*>(ipc_channel->GetDataPtr());
  void* data_ptr = reinterpret_cast<uint8_t*>(data_size_ptr) + sizeof(size_t);
  while (!stopped_) {
    IpcPacket packet = ipc_send_queue->Get();
    if (!packet.size) {
      KLLM_LOG_WARNING << "SendToIpcChannel error, got empty packet, break..";
      break;
    }

    if (!ipc_channel->WaitWritableAndLock()) {
      KLLM_LOG_WARNING << "SendToIpcChannel error, channel stopped, break..";
      break;
    }

    *data_size_ptr = packet.size;
    memcpy(data_ptr, packet.data, packet.size);

    if (!ipc_channel->WriteAndUnlock()) {
      KLLM_LOG_WARNING << "SendToIpcChannel error, channel stopped, break..";
      break;
    }
  }
  return Status();
}

Status IpcFuncProxy::RecvFromIpcChannel(std::shared_ptr<IpcProcessChannel> ipc_channel,
                                        std::shared_ptr<BlockingQueue<IpcPacket>> exec_queue) {
  size_t* data_size_ptr = reinterpret_cast<size_t*>(ipc_channel->GetDataPtr());
  void* data_ptr = reinterpret_cast<uint8_t*>(data_size_ptr) + sizeof(size_t);
  while (!stopped_) {
    if (!ipc_channel->WaitReadableAndLock()) {
      KLLM_LOG_WARNING << "RecvFromIpcChannel error, channel stopped, break..";
      break;
    }

    IpcPacket packet;
    packet.size = *data_size_ptr;
    memcpy(packet.data, data_ptr, packet.size);
    exec_queue->Put(packet);

    if (!ipc_channel->ReadAndUnlock()) {
      KLLM_LOG_WARNING << "RecvFromIpcChannel error, channel stopped, break..";
      break;
    }
  }
  return Status();
}

Status IpcFuncProxy::ExecuteIpcPackets() {
  if (ipc_role_ == IpcRole::IPC_ROLE_EXECUTOR) {
    SetDevice(ipc_executor_id_);
  }

  while (!stopped_) {
    IpcPacket packet = ipc_exec_queue_->Get();
    if (!packet.size) {
      KLLM_LOG_WARNING << "ExecuteIpcPackets error, got empty packet, break..";
      break;
    }

    IpcContext* ipc_context = reinterpret_cast<IpcContext*>(&packet.data);
    void* body_ptr = reinterpret_cast<uint8_t*>(ipc_context) + sizeof(IpcContext);

    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(ipc_context->func_id);

    // Deserialize and execution.
    if (!ipc_context->is_response) {
      // This will change ipc_func_info.request state, so it is not thread-safe.
      ipc_func_info.request->Deserialize(body_ptr);
      ipc_func_info.callable->Call(ipc_func_info.request.get(), ipc_func_info.response.get(), ipc_context);

      // Send response only if not in oneway invocation.
      if (!ipc_context->is_oneway) {
        IpcPacket rsp_packet;
        IpcContext* rsp_context_ptr = reinterpret_cast<IpcContext*>(rsp_packet.data);
        void* rsp_data_ptr = reinterpret_cast<uint8_t*>(rsp_packet.data) + sizeof(IpcContext);

        memcpy(rsp_context_ptr, ipc_context, sizeof(IpcContext));
        ipc_func_info.response->Serialize(rsp_data_ptr, &rsp_packet.size);
        rsp_packet.size += sizeof(IpcContext);
        rsp_context_ptr->is_response = true;

        // Reset dirent/from_rank/to_rank
        rsp_context_ptr->call_direct = (ipc_context->call_direct == IpcDirect::IPC_ENGINE_TO_EXECUTOR)
                                           ? IpcDirect::IPC_EXECUTOR_TO_ENGINE
                                           : IpcDirect::IPC_ENGINE_TO_EXECUTOR;
        rsp_context_ptr->from_rank = (ipc_context->to_rank >= 0) ? ipc_context->to_rank : ipc_executor_id_;
        rsp_context_ptr->to_rank = ipc_context->from_rank;

        SendIpcPacket(rsp_packet, rsp_context_ptr);
      }
    } else {
      // async mode, callback.
      if (ipc_context->is_async) {
        ipc_func_info.response->Deserialize(body_ptr);
        ipc_func_info.callback->Call(ipc_func_info.response.get(), ipc_context);
      } else {
        // sync mode, weakup waiting caller.
        std::shared_ptr<IpcNotifier>& ipc_notifier = GetIpcNotifier(ipc_context->exec_seq);
        ipc_notifier->response->Deserialize(body_ptr);
        NotifyWaitingIpcFunc(ipc_notifier);
      }
    }
  }
  return Status();
}

IpcFuncInfo& IpcFuncProxy::GetIpcFuncInfo(int func_id) {
  if (ipc_func_infos_.find(func_id) == ipc_func_infos_.end()) {
    KLLM_THROW(fmt::format("GetIpcFuncInfo failed, the func id {} is not existed.", func_id));
  }
  return ipc_func_infos_[func_id];
}

std::shared_ptr<IpcNotifier>& IpcFuncProxy::GetIpcNotifier(size_t exec_seq) {
  if (ipc_notifiers_.find(exec_seq) == ipc_notifiers_.end()) {
    KLLM_THROW(fmt::format("GetIpcNotifier failed, the exec seq {} is not existed.", exec_seq));
  }
  return ipc_notifiers_[exec_seq];
}

}  // namespace ksana_llm
