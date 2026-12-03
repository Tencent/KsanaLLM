/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "ipc/core/ipc_func_types.h"
#include "ipc/core/ipc_process_channel_manager.h"
#include "utils/blocking_queue.h"
#include "utils/id_generator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

class IpcFuncProxy {
 public:
  // long_task_thread_num: heavy IPC（如 GlobalCacheQuery）出队并行度，默认 4。
  // ipc_write_timeout_ms: 写通道等待超时（ms，setting.ipc.write_timeout_ms），<= 0 表示无限等待。
  IpcFuncProxy(size_t executor_num, bool is_engine, int executor_id, bool initialize_device = true,
               size_t long_task_thread_num = 4, bool initialize_ipc = true,
               int64_t ipc_write_timeout_ms = kDefaultIpcWriteTimeoutMs);
  ~IpcFuncProxy();

  // Unlink shared memory after all executors attached.
  void UnlinkIpcResource();

  // Invoke the ipc function.
  Status Invoke(const IpcRequest* request, IpcResponse* response, IpcContext* context);

  // Set role of ipc, engine or executor, the index is executor id, not used for engine.
  void SetProcessRole(IpcRole ipc_role, size_t executor_num, int executor_id = -1);

  // Set function info of a ipc function.
  // 收包线程在 Initialize() 里就已启动，可能早于注册完成（executor 晚 attach 时环里已有包），
  // 因此注册必须与 GetIpcFuncInfo 的查表互斥，并在注册后唤醒等注册的收包线程。
  template <typename CallableType, typename RequestType, typename ResponseType, typename CallbackType>
  void SetFuncInfo(int func_id) {
    {
      std::lock_guard<std::mutex> lock(func_infos_mutex_);
      if (ipc_shared_func_infos_.find(func_id) != ipc_shared_func_infos_.end()) {
        KLLM_THROW(fmt::format("SetFuncInfo failed, the func id {} is already existed.", func_id));
      }

      std::vector<IpcFuncInfo> ipc_func_info_list(ipc_executor_num_);
      for (int executor_id = -1; executor_id < ipc_executor_num_; ++executor_id) {
        IpcFuncInfo ipc_func_info;
        ipc_func_info.callable = std::make_shared<CallableType>();
        ipc_func_info.request = std::make_shared<RequestType>();
        ipc_func_info.response = std::make_shared<ResponseType>();
        ipc_func_info.callback = std::make_shared<CallbackType>();
        ipc_func_info.mutex = std::make_shared<std::mutex>();
        ipc_func_info.create_request = []() { return std::shared_ptr<IpcRequest>(std::make_shared<RequestType>()); };
        ipc_func_info.create_response = []() { return std::shared_ptr<IpcResponse>(std::make_shared<ResponseType>()); };

        if (executor_id == -1) {
          ipc_shared_func_infos_[func_id] = ipc_func_info;
        } else {
          ipc_func_info_list[executor_id] = ipc_func_info;
        }
      }

      // 整表就绪后再挂进 map，避免读侧看到 key 已存在但 vector 还是空的中间态。
      ipc_func_infos_[func_id] = std::move(ipc_func_info_list);
    }
    func_infos_cv_.notify_all();
  }

  // Initialize or destroy the function proxy.
  void Initialize();
  void Destroy();

  template <typename CallableType>
  std::shared_ptr<CallableType> GetIpcFuncCallable(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id, ipc_executor_id_);
    return std::dynamic_pointer_cast<CallableType>(ipc_func_info.callable);
  }

  template <typename CallableType>
  std::shared_ptr<CallableType> GetIpcFuncCallable(int func_id, int executor_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id, executor_id);
    return std::dynamic_pointer_cast<CallableType>(ipc_func_info.callable);
  }

  template <typename CallbackType>
  std::shared_ptr<CallbackType> GetIpcFuncCallback(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id, ipc_executor_id_);
    return std::dynamic_pointer_cast<CallbackType>(ipc_func_info.callback);
  }

  template <typename CallbackType>
  std::shared_ptr<CallbackType> GetIpcFuncCallback(int func_id, int executor_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id, executor_id);
    return std::dynamic_pointer_cast<CallbackType>(ipc_func_info.callback);
  }

  template <typename CallableType>
  std::shared_ptr<CallableType> GetSharedIpcFuncCallable(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id, -1);
    return std::dynamic_pointer_cast<CallableType>(ipc_func_info.callable);
  }

  template <typename CallbackType>
  std::shared_ptr<CallbackType> GetSharedIpcFuncCallback(int func_id) {
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(func_id, -1);
    return std::dynamic_pointer_cast<CallbackType>(ipc_func_info.callback);
  }

 private:
  // 失败返回 false（如 channel 已 Stop）；sync 调用方须据此唤醒 notifier。
  bool SendIpcRequest(const IpcRequest* request, IpcContext* context);
  void FailPendingInvocations();
  // response 为 nullptr 时发错误包（仅 context，is_error=true），用于 callee 执行抛异常时唤醒调用方。
  void SendIpcResponse(const IpcResponse* response, IpcContext* context);

  // 收包线程捕获到异常后调用：对需要回包的请求（非 response、非 oneway）回错误包，
  // 否则对端 sync Invoke 会在 WaitingUntilIpcFuncFinished 永久挂起。
  void ReplyErrorResponse(IpcContext* context_ptr);

  // Execute all packets, including received and callback, executor_id with -1 for broadcast.
  Status ExecuteIpcPackets(int executor_id, std::shared_ptr<IpcProcessChannel> ipc_channel);

  // Get ipc function info, executor_id with -1 for broadcast.
  IpcFuncInfo& GetIpcFuncInfo(int func_id, int executor_id);

  // Get notifier through execute sequence.
  std::shared_ptr<IpcNotifier> GetIpcNotifier(size_t exec_seq);

  // Waiting and notify ipc function.
  Status WaitingUntilIpcFuncFinished(std::shared_ptr<IpcNotifier>& ipc_notifier);
  Status NotifyWaitingIpcFunc(std::shared_ptr<IpcNotifier>& ipc_notifier);

  // Append packet to task queeu.
  void AppendLongTaskQueue(int executor_id, void* serialized_packet, size_t bytes);

  // Fetch task from queue, and execute it.
  Status ExecuteIpcLongTasks();

  // Fast mode, access shared memory and static func_info directly.
  void ExecuteIpcPacketsImpl(int executor_id, int current_rank, IpcContext* context_ptr, void* data_ptr);

 private:
  // An ipc task engity, executor id identify which channel if from.
  struct IpcTask {
    int executor_id = -1;
    void* packet = nullptr;
  };

 private:
  size_t executor_num_ = 0;

  // engine or executor.
  IpcRole ipc_role_ = IpcRole::IPC_ROLE_ENGINE;

  // -1 for engine.
  int ipc_executor_id_ = -1;
  int ipc_executor_num_ = 0;

  // Used to generate unique id.
  IdGenerator id_generator_;

  // Whether the ipc function should be stopped.
  std::atomic<bool> stopped_{false};
  std::mutex destroy_mutex_;

  // Whether Destroy() has been called (for idempotent shutdown).
  bool destroyed_ = false;

  bool initialized_ = false;

  // For test only, whether initialize device context.
  bool initialize_device_ = true;

  // The parser objects of all ipc functions.
  std::unordered_map<int, std::vector<IpcFuncInfo>> ipc_func_infos_;
  std::unordered_map<int, IpcFuncInfo> ipc_shared_func_infos_;

  // 保护上面两张表：SetFuncInfo 与收包线程的查表并发。
  std::mutex func_infos_mutex_;
  std::condition_variable func_infos_cv_;

  // The channel manager.
  std::shared_ptr<IpcProcessChannelManager> ipc_channel_manager_ = nullptr;

  // The execute thread
  std::vector<std::unique_ptr<std::thread>> ipc_exec_threads_;

  // The threads used to execute heavy long task only.
  std::vector<std::unique_ptr<std::thread>> ipc_long_task_exec_threads_;

  // heavy IPC 出队并行度（构造时传入，已与 fetch_thread_num 对齐）。
  size_t long_task_thread_num_ = 4;

  // The serialized packet that need to executed.
  BlockingQueue<IpcTask> ipc_long_task_queue_;

  // The broadcast execute thread, only for executor.
  std::unique_ptr<std::thread> ipc_broadcast_exec_thread_ = nullptr;

  // exec seq id to notifier.
  std::unordered_map<size_t, std::shared_ptr<IpcNotifier>> ipc_notifiers_;

  // Protect the notifiers.
  std::mutex mutex_;
};

}  // namespace ksana_llm
