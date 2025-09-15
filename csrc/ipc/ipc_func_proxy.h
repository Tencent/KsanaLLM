/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstring>
#include <memory>
#include <thread>

#include "ipc/ipc_func_types.h"
#include "ipc/ipc_process_channel_manager.h"
#include "utils/blocking_queue.h"
#include "utils/id_generator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

class IpcFuncProxy {
 public:
  IpcFuncProxy(size_t executor_num, bool is_engine, int executor_id);

  // Unlink shared memory after all executors attached.
  void UnlinkIpcResource();

  // Invoke the ipc function.
  Status Invoke(const IpcRequest* request, IpcResponse* response, IpcContext* context);

  // Set role of ipc, engine or executor, the index is executor id, not used for engine.
  void SetProcessRole(IpcRole ipc_role, size_t executor_num, int executor_id = -1);

  // Set function info of a ipc function.
  template <typename CallableType, typename RequestType, typename ResponseType, typename CallbackType>
  void SetFuncInfo(int func_id) {
    if (ipc_func_infos_.find(func_id) != ipc_func_infos_.end()) {
      KLLM_THROW(fmt::format("SetFuncInfo failed, the func id {} is already existed.", func_id));
    }

    IpcFuncInfo ipc_func_info;
    ipc_func_info.callable = std::make_shared<CallableType>();
    ipc_func_info.request = std::make_shared<RequestType>();
    ipc_func_info.response = std::make_shared<ResponseType>();
    ipc_func_info.callback = std::make_shared<CallbackType>();
    ipc_func_infos_[func_id] = ipc_func_info;
  }

  // Initialize or destroy the function proxy.
  void Initialize();
  void Destroy();

  template <typename CallableType>
  std::shared_ptr<CallableType> GetIpcFuncCallable(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id);
    return std::dynamic_pointer_cast<CallableType>(ipc_func_info.callable);
  }

  template <typename RequestType>
  std::shared_ptr<RequestType> GetIpcFuncRequest(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id);
    return std::dynamic_pointer_cast<RequestType>(ipc_func_info.request);
  }

  template <typename ResponseType>
  std::shared_ptr<ResponseType> GetIpcFuncResponse(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id);
    return std::dynamic_pointer_cast<ResponseType>(ipc_func_info.response);
  }

  template <typename CallbackType>
  std::shared_ptr<CallbackType> GetIpcFuncCallback(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id);
    return std::dynamic_pointer_cast<CallbackType>(ipc_func_info.callback);
  }

 private:
  // send to or recv from ipc channel, as a loop.
  Status SendToIpcChannel(std::shared_ptr<IpcProcessChannel> ipc_channel,
                          std::shared_ptr<BlockingQueue<IpcPacket>> io_queue);
  Status RecvFromIpcChannel(std::shared_ptr<IpcProcessChannel> ipc_channel,
                            std::shared_ptr<BlockingQueue<IpcPacket>> exec_queue);

  // Execute all packets, including received and callback.
  Status ExecuteIpcPackets();

  // Send ipc packet to right io queues.
  Status SendIpcPacket(const IpcPacket& ipc_packet, IpcContext* ipc_context);

  // Get ipc function info.
  IpcFuncInfo& GetIpcFuncInfo(int func_id);

  // Get notifier through execute sequence.
  std::shared_ptr<IpcNotifier>& GetIpcNotifier(size_t exec_seq);

  // Waiting and notify ipc function.
  Status WaitingUntilIpcFuncFinished(std::shared_ptr<IpcNotifier>& ipc_notifier);
  Status NotifyWaitingIpcFunc(std::shared_ptr<IpcNotifier>& ipc_notifier);

 private:
  size_t executor_num_ = 0;

  // engine or executor.
  IpcRole ipc_role_ = IpcRole::IPC_ROLE_ENGINE;
  IpcDirect ipc_direct_ = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
  int ipc_executor_num_ = 0;
  int ipc_executor_id_ = -1;

  // Used to generate unique id.
  IdGenerator id_generator_;

  // Whether the ipc function should be stopped.
  bool stopped_ = false;

  // The parser objects of all ipc functions.
  std::unordered_map<int, IpcFuncInfo> ipc_func_infos_;

  // The channel manager.
  std::shared_ptr<IpcProcessChannelManager> ipc_channel_manager_ = nullptr;

  // For engine, the index is executo id, for executor, only index 0 is valid.
  std::vector<std::unique_ptr<std::thread>> ipc_channel_send_threads_;
  std::vector<std::unique_ptr<std::thread>> ipc_channel_recv_threads_;

  // The execute thread, for engine process, shared by all executors.
  std::unique_ptr<std::thread> ipc_exec_thread_;

  // The io packet queue, for every channel.
  std::vector<std::shared_ptr<BlockingQueue<IpcPacket>>> ipc_send_queues_;

  // For engine process, it is all received packets from different executors.
  std::shared_ptr<BlockingQueue<IpcPacket>> ipc_exec_queue_;

  // exec seq id to notifier.
  std::unordered_map<size_t, std::shared_ptr<IpcNotifier>> ipc_notifiers_;
};

}  // namespace ksana_llm
