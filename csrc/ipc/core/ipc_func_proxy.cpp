/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/core/ipc_func_proxy.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <sstream>

#include "device/device_utils.h"
#include "distributed/packet_type.h"
#include "ipc/core/ipc_func_types.h"
#include "ipc/core/ipc_process_watchdog.h"
#include "profiler/profile_event.h"
#include "utils/logger.h"

namespace ksana_llm {

// 收包线程等待 func 注册完成的上限，超时才判定 func id 真的不存在。
constexpr int64_t kFuncInfoWaitMs = 10000;

// Engine 侧写通道超时后，只有确认"目标 worker 进程真的失联"才退出服务。
// 仅凭"写超时 + 监控开启"就退出会把"worker 健康但单次处理超过超时阈值"误杀，因此这里要求：
// 1) 失败原因必须是真超时（EINVAL 等编程错误不退出）；
// 2) 目标 rank 的受控子进程确实已死/僵尸/消失（广播时任一受控 worker 失联）。
static void ExitIfEngineWorkerUnreachable(const std::shared_ptr<IpcProcessChannel>& ipc_channel,
                                          const std::atomic<bool>& stopped, IpcRole ipc_role,
                                          const IpcContext* context) {
  if (stopped.load() || ipc_channel->IsStopped() || ipc_role != IpcRole::IPC_ROLE_ENGINE ||
      !IsChildrenMonitoringActive() || !ipc_channel->LastWriteFailureIsTimeout()) {
    return;
  }

  char state = '?';
  if (!IsMonitoredWorkerLost(context->to_rank, &state)) {
    KLLM_LOG_ERROR << "ipc write timed out but target worker is still alive, keep serving. to_rank="
                   << context->to_rank << ", from_rank=" << context->from_rank
                   << ", func_id=" << context->func_id;
    return;
  }

  KLLM_LOG_ERROR << "worker unreachable (state=" << state << "), to_rank=" << context->to_rank
                 << ", from_rank=" << context->from_rank << ", func_id=" << context->func_id
                 << ", exiting service." << std::endl;
  _exit(EXIT_FAILURE);
}

IpcFuncProxy::IpcFuncProxy(size_t executor_num, bool is_engine, int executor_id, bool initialize_device,
                           size_t long_task_thread_num, bool initialize_ipc, int64_t ipc_write_timeout_ms) {
  executor_num_ = executor_num;
  initialize_device_ = initialize_device;
  long_task_thread_num_ = std::max<size_t>(1, long_task_thread_num);
  ipc_channel_manager_ =
      std::make_shared<IpcProcessChannelManager>(executor_num_, executor_id, is_engine, ipc_write_timeout_ms);

  if (is_engine) {
    SetProcessRole(IpcRole::IPC_ROLE_ENGINE, executor_num_, executor_id);
  } else {
    SetProcessRole(IpcRole::IPC_ROLE_EXECUTOR, executor_num_, executor_id);
  }

  if (initialize_ipc) {
    Initialize();
  }
}

IpcFuncProxy::~IpcFuncProxy() { Destroy(); }

void IpcFuncProxy::UnlinkIpcResource() { ipc_channel_manager_->UnlinkIpcResource(); }

void IpcFuncProxy::SetProcessRole(IpcRole ipc_role, size_t executor_num, int executor_id) {
  ipc_role_ = ipc_role;
  ipc_executor_num_ = executor_num;
  ipc_executor_id_ = executor_id;

  size_t channel_size = (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) ? executor_num_ : 1;
}

void IpcFuncProxy::Initialize() {
  if (initialized_) {
    return;
  }
  ipc_channel_manager_->Initialize();
  initialized_ = true;

  ipc_exec_threads_.resize(ipc_executor_num_);
  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    for (size_t executor_id = 0; executor_id < ipc_executor_num_; ++executor_id) {
      ipc_exec_threads_[executor_id] =
          std::unique_ptr<std::thread>(new std::thread(&IpcFuncProxy::ExecuteIpcPackets, this, executor_id,
                                                       ipc_channel_manager_->GetExecutor2EngineChannel(executor_id)));
    }
  } else {
    ipc_exec_threads_[ipc_executor_id_] = std::unique_ptr<std::thread>(
        new std::thread(&IpcFuncProxy::ExecuteIpcPackets, this, ipc_executor_id_,
                        ipc_channel_manager_->GetEngine2ExecutorChannel(ipc_executor_id_)));
    ipc_broadcast_exec_thread_ = std::unique_ptr<std::thread>(
        new std::thread(&IpcFuncProxy::ExecuteIpcPackets, this, -1, ipc_channel_manager_->GetBroadcastChannel()));
  }

  ipc_long_task_exec_threads_.resize(long_task_thread_num_);
  for (size_t i = 0; i < long_task_thread_num_; ++i) {
    ipc_long_task_exec_threads_[i] =
        std::unique_ptr<std::thread>(new std::thread(&IpcFuncProxy::ExecuteIpcLongTasks, this));
  }
  KLLM_LOG_INFO << "long_task_thread_num=" << long_task_thread_num_
                << ", role=" << (ipc_role_ == IpcRole::IPC_ROLE_ENGINE ? "engine" : "executor")
                << ", executor_id=" << ipc_executor_id_;
}

void IpcFuncProxy::Destroy() {
  std::lock_guard<std::mutex> destroy_lock(destroy_mutex_);
  if (destroyed_) {
    return;
  }
  destroyed_ = true;
  stopped_ = true;
  FailPendingInvocations();
  func_infos_cv_.notify_all();
  ipc_long_task_queue_.Stop();
  if (!initialized_) {
    for (auto task = ipc_long_task_queue_.PopFront(); task.packet; task = ipc_long_task_queue_.PopFront()) {
      free(task.packet);
    }
    return;
  }

  // broadcast.
  ipc_channel_manager_->GetBroadcastChannel()->Stop();

  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    for (size_t executor_id = 0; executor_id < ipc_executor_num_; ++executor_id) {
      ipc_channel_manager_->GetEngine2ExecutorChannel(executor_id)->Stop();
      ipc_channel_manager_->GetExecutor2EngineChannel(executor_id)->Stop();

      if (ipc_exec_threads_[executor_id]->joinable()) {
        ipc_exec_threads_[executor_id]->join();
      }
    }
  } else {
    // 必须先 Stop 再 join：收包线程堵在 WaitReadableAndLock，未 Stop 时 join 会永久等待。
    ipc_channel_manager_->GetEngine2ExecutorChannel(ipc_executor_id_)->Stop();
    ipc_channel_manager_->GetExecutor2EngineChannel(ipc_executor_id_)->Stop();

    if (ipc_broadcast_exec_thread_->joinable()) {
      ipc_broadcast_exec_thread_->join();
    }

    if (ipc_exec_threads_[ipc_executor_id_]->joinable()) {
      ipc_exec_threads_[ipc_executor_id_]->join();
    }
  }

  for (size_t i = 0; i < long_task_thread_num_; ++i) {
    if (ipc_long_task_exec_threads_[i] && ipc_long_task_exec_threads_[i]->joinable()) {
      ipc_long_task_exec_threads_[i]->join();
    }
  }
  for (auto task = ipc_long_task_queue_.PopFront(); task.packet; task = ipc_long_task_queue_.PopFront()) {
    free(task.packet);
  }
}

Status IpcFuncProxy::Invoke(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  if (stopped_) return Status(RET_REQUEST_TERMINATED, "IPC proxy is stopped.");
  context->exec_seq = id_generator_.Gen();
  if (context->from_rank >= ipc_executor_num_ || context->to_rank >= ipc_executor_num_) {
    return Status(RET_INVALID_ARGUMENT,
                  fmt::format("IpcFuncProxy error, wrong executor {} or {}.", context->from_rank, context->to_rank));
  }

  if (context->to_rank < 0 && !context->is_async) {
    return Status(RET_INVALID_ARGUMENT, "IpcFuncProxy error, sync mode support only one callee.");
  }

  // Sync-mode notifier MUST be registered before SendIpcRequest. Under heavy
  // load the executor round-trip can complete before this thread would reach
  // a post-send registration block, leaving GetIpcNotifier with an empty map.
  std::shared_ptr<IpcNotifier> ipc_notifier;
  if (!context->is_async) {
    if (!response) {
      return Status(RET_INVALID_ARGUMENT, "IpcFuncProxy error, response can not be null in sync mode.");
    }
    ipc_notifier = std::make_shared<IpcNotifier>(response);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopped_) return Status(RET_REQUEST_TERMINATED, "IPC proxy is stopped.");
      ipc_notifiers_[context->exec_seq] = ipc_notifier;
    }
  }

  if (!SendIpcRequest(request, context)) {
    if (ipc_notifier) {
      NotifyWaitingIpcFunc(ipc_notifier);
      std::lock_guard<std::mutex> lock(mutex_);
      ipc_notifiers_.erase(context->exec_seq);
    }
    return Status(RET_RUNTIME_FAILED, "SendIpcRequest failed, channel stopped");
  }

  // If in sync mode, wait until the response received.
  if (!context->is_async) {
    Status wait_status = WaitingUntilIpcFuncFinished(ipc_notifier);

    // Clear notifier when finished.
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ipc_notifiers_.erase(context->exec_seq);
    }
    return wait_status;
  }

  return Status();
}

void IpcFuncProxy::FailPendingInvocations() {
  std::vector<std::shared_ptr<IpcNotifier>> notifiers;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& [seq, notifier] : ipc_notifiers_) notifiers.push_back(notifier);
  }
  for (const auto& notifier : notifiers) {
    std::lock_guard<std::mutex> lock(notifier->mutex);
    if (!notifier->finished) {
      notifier->failed = true;
      notifier->finished = true;
      notifier->cv.notify_all();
    }
  }
}

Status IpcFuncProxy::WaitingUntilIpcFuncFinished(std::shared_ptr<IpcNotifier>& ipc_notifier) {
  PROFILE_EVENT_SCOPE(ipc_sync_wait, "Ipc.WaitingUntilIpcFuncFinished");
  std::unique_lock<std::mutex> lock(ipc_notifier->mutex);
  // 仅等 finished；发送失败须 NotifyWaitingIpcFunc，对端不得在回包前 Destroy。
  ipc_notifier->cv.wait(lock, [&ipc_notifier] { return ipc_notifier->finished; });

  if (ipc_notifier->failed) {
    return Status(RET_RUNTIME_FAILED, "IpcFuncProxy error, the callee failed to execute the function.");
  }
  return Status();
}

Status IpcFuncProxy::NotifyWaitingIpcFunc(std::shared_ptr<IpcNotifier>& ipc_notifier) {
  std::unique_lock<std::mutex> lock(ipc_notifier->mutex);
  ipc_notifier->finished = true;
  ipc_notifier->cv.notify_all();

  return Status();
}

bool IpcFuncProxy::SendIpcRequest(const IpcRequest* request, IpcContext* context) {
  PROFILE_EVENT_SCOPE(ipc_send_request_total, "Ipc.SendIpcRequest.Total");
  std::shared_ptr<IpcProcessChannel> ipc_channel = nullptr;
  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    if (context->to_rank < 0) {
      ipc_channel = ipc_channel_manager_->GetBroadcastChannel();
    } else {
      ipc_channel = ipc_channel_manager_->GetEngine2ExecutorChannel(context->to_rank);
    }
  } else {
    ipc_channel = ipc_channel_manager_->GetExecutor2EngineChannel(context->from_rank);
  }

  {
    PROFILE_EVENT_SCOPE(ipc_send_request_wait, "Ipc.SendIpcRequest.WaitWritable");
    if (!ipc_channel->WaitWritableAndLock()) {
      ExitIfEngineWorkerUnreachable(ipc_channel, stopped_, ipc_role_, context);
      KLLM_LOG_WARNING << "SendIpcRequest error, writable wait failed (timeout="
                       << ipc_channel->LastWriteFailureIsTimeout() << "), to_rank=" << context->to_rank
                       << ", func_id=" << context->func_id << ", break..";
      return false;
    }
  }

  size_t* size_ptr = reinterpret_cast<size_t*>(ipc_channel->GetWritePtr());
  IpcContext* context_ptr = reinterpret_cast<IpcContext*>(size_ptr + 1);
  void* data_ptr = reinterpret_cast<void*>(context_ptr + 1);

  memcpy(context_ptr, context, sizeof(IpcContext));
  {
    PROFILE_EVENT_SCOPE(ipc_send_request_serialize, "Ipc.SendIpcRequest.Serialize");
    request->Serialize(data_ptr, size_ptr);
  }
  *size_ptr += sizeof(IpcContext);
  context_ptr->is_response = false;
  context_ptr->is_error = false;

  {
    PROFILE_EVENT_SCOPE(ipc_send_request_notify, "Ipc.SendIpcRequest.WriteAndUnlock");
    if (!ipc_channel->WriteAndUnlock()) {
      KLLM_LOG_WARNING << "SendIpcRequest error, channel stopped, break..";
      return false;
    }
  }
  return true;
}

void IpcFuncProxy::SendIpcResponse(const IpcResponse* response, IpcContext* context) {
  PROFILE_EVENT_SCOPE(ipc_send_response_total, "Ipc.SendIpcResponse.Total");
  std::shared_ptr<IpcProcessChannel> ipc_channel = nullptr;

  int to_rank = (context->to_rank >= 0) ? context->to_rank : ipc_executor_id_;
  if (ipc_role_ == IpcRole::IPC_ROLE_ENGINE) {
    ipc_channel = ipc_channel_manager_->GetEngine2ExecutorChannel(context->from_rank);
  } else {
    ipc_channel = ipc_channel_manager_->GetExecutor2EngineChannel(to_rank);
  }

  {
    PROFILE_EVENT_SCOPE(ipc_send_response_wait, "Ipc.SendIpcResponse.WaitWritable");
    if (!ipc_channel->WaitWritableAndLock()) {
      ExitIfEngineWorkerUnreachable(ipc_channel, stopped_, ipc_role_, context);
      if (ipc_role_ == IpcRole::IPC_ROLE_EXECUTOR && !stopped_ && !ipc_channel->IsStopped() &&
          ipc_channel->LastWriteFailureIsTimeout()) {
        // 响应发不出去（engine 侧长时间不消费），engine 的 sync Invoke 会永久挂起；
        // 这里直接退出，由 engine 的 SIGCHLD 路径统一收敛为服务退出，避免静默丢弃响应。
        KLLM_LOG_ERROR << "failed to deliver ipc response after timeout, exec_seq=" << context->exec_seq
                       << ", func_id=" << context->func_id << ", to_rank=" << to_rank << ", exiting." << std::endl;
        _exit(EXIT_FAILURE);
      }
      KLLM_LOG_WARNING << "SendIpcResponse error, writable wait failed (timeout="
                       << ipc_channel->LastWriteFailureIsTimeout() << "), exec_seq=" << context->exec_seq
                       << ", func_id=" << context->func_id << ", break..";
      return;
    }
  }

  size_t* size_ptr = reinterpret_cast<size_t*>(ipc_channel->GetWritePtr());
  IpcContext* context_ptr = reinterpret_cast<IpcContext*>(size_ptr + 1);
  void* data_ptr = reinterpret_cast<void*>(context_ptr + 1);

  memcpy(context_ptr, context, sizeof(IpcContext));
  if (response != nullptr) {
    PROFILE_EVENT_SCOPE(ipc_send_response_serialize, "Ipc.SendIpcResponse.Serialize");
    response->Serialize(data_ptr, size_ptr);
  } else {
    *size_ptr = 0;
  }
  *size_ptr += sizeof(IpcContext);
  context_ptr->is_response = true;
  context_ptr->is_error = (response == nullptr);

  // Reset to_rank to real, so the broadcast caller knows who reply it.
  context_ptr->to_rank = to_rank;

  {
    PROFILE_EVENT_SCOPE(ipc_send_response_notify, "Ipc.SendIpcResponse.WriteAndUnlock");
    if (!ipc_channel->WriteAndUnlock()) {
      KLLM_LOG_WARNING << "SendIpcResponse error, channel stopped, break..";
      return;
    }
  }
}

void IpcFuncProxy::ExecuteIpcPacketsImpl(int executor_id, int current_rank, IpcContext* context_ptr, void* data_ptr) {
  PROFILE_EVENT_SCOPE(ipc_execute_packet, "Ipc.ExecuteIpcPacketsImpl");
  // Deserialize and execution.
  if (!context_ptr->is_response) {
    int func_info_id = context_ptr->share_callable ? -1 : executor_id;
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(context_ptr->func_id, func_info_id);

    // share_callable：多线程/多路共用同一 request，必须加锁。
    // heavy 且非 share：每次执行私有 request/response，不加锁，允许多 long-task 线程并行 Call。
    // 其它（非 heavy、单 reader）：沿用共享 request，无需锁。
    const bool use_private_packet = context_ptr->is_heavy && !context_ptr->share_callable &&
                                    ipc_func_info.create_request && ipc_func_info.create_response;
    const bool need_lock = context_ptr->share_callable || (context_ptr->is_heavy && !use_private_packet);

    std::shared_ptr<IpcRequest> private_request;
    std::shared_ptr<IpcResponse> private_response;
    IpcRequest* request_ptr = ipc_func_info.request.get();
    IpcResponse* response_ptr = ipc_func_info.response.get();

    // 用 unique_lock 而非手工 lock/unlock：Call 抛异常时也能释放，否则该 func 永久锁死。
    std::unique_lock<std::mutex> func_lock(*ipc_func_info.mutex, std::defer_lock);
    if (need_lock) {
      func_lock.lock();
    } else if (use_private_packet) {
      private_request = ipc_func_info.create_request();
      private_response = ipc_func_info.create_response();
      request_ptr = private_request.get();
      response_ptr = private_response.get();
    }

    {
      PROFILE_EVENT_SCOPE(ipc_request_deserialize, "Ipc.ExecuteIpcPackets.RequestDeserialize");
      request_ptr->Deserialize(data_ptr);
    }
    request_ptr->role = ipc_role_;
    request_ptr->rank = current_rank;

    {
      PROFILE_EVENT_SCOPE(ipc_request_call, "Ipc.ExecuteIpcPackets.RequestCall");
      ipc_func_info.callable->Call(request_ptr, response_ptr, context_ptr);
    }

    if (!context_ptr->is_oneway) {
      SendIpcResponse(response_ptr, context_ptr);
    }
  } else if (context_ptr->is_error) {
    // No response body; the callee already logged the exception.
    if (context_ptr->is_async) {
      KLLM_LOG_ERROR << "IPC callee failed for async func_id " << context_ptr->func_id << ", exec_seq "
                     << context_ptr->exec_seq << ", callee rank " << context_ptr->to_rank << "; callback skipped.";
    } else {
      std::shared_ptr<IpcNotifier> ipc_notifier = GetIpcNotifier(context_ptr->exec_seq);
      {
        std::lock_guard<std::mutex> lock(ipc_notifier->mutex);
        ipc_notifier->failed = true;
      }
      NotifyWaitingIpcFunc(ipc_notifier);
    }
  } else {
    int func_info_id = context_ptr->share_callback ? -1 : executor_id;
    IpcFuncInfo& ipc_func_info = GetIpcFuncInfo(context_ptr->func_id, func_info_id);

    if (context_ptr->is_async) {
      bool need_lock = context_ptr->share_callback || context_ptr->is_heavy;

      std::unique_lock<std::mutex> func_lock(*ipc_func_info.mutex, std::defer_lock);
      if (need_lock) {
        func_lock.lock();
      }

      {
        PROFILE_EVENT_SCOPE(ipc_response_deserialize, "Ipc.ExecuteIpcPackets.ResponseDeserialize");
        ipc_func_info.response->Deserialize(data_ptr);
      }
      ipc_func_info.response->role = ipc_role_;
      ipc_func_info.response->rank = current_rank;
      {
        PROFILE_EVENT_SCOPE(ipc_response_callback, "Ipc.ExecuteIpcPackets.ResponseCallback");
        ipc_func_info.callback->Call(ipc_func_info.response.get(), context_ptr);
      }

    } else {
      std::shared_ptr<IpcNotifier> ipc_notifier = GetIpcNotifier(context_ptr->exec_seq);
      std::unique_lock<std::mutex> notifier_lock(ipc_notifier->mutex);
      if (ipc_notifier->finished) return;
      try {
        PROFILE_EVENT_SCOPE(ipc_response_deserialize_sync, "Ipc.ExecuteIpcPackets.ResponseDeserializeSync");
        ipc_notifier->response->Deserialize(data_ptr);
      } catch (...) {
        // The waiter is already registered: wake it with a failure before propagating.
        ipc_notifier->failed = true;
        ipc_notifier->finished = true;
        ipc_notifier->cv.notify_all();
        throw;
      }
      ipc_notifier->response->role = ipc_role_;
      ipc_notifier->response->rank = current_rank;
      ipc_notifier->finished = true;
      ipc_notifier->cv.notify_all();
    }
  }
}

void IpcFuncProxy::AppendLongTaskQueue(int executor_id, void* serialized_packet, size_t bytes) {
  IpcTask ipc_task;
  ipc_task.executor_id = executor_id;
  ipc_task.packet = malloc(bytes);
  if (!ipc_task.packet) {
    KLLM_THROW(fmt::format("AppendLongTaskQueue error, malloc {} bytes error.", bytes));
  }

  memcpy(ipc_task.packet, serialized_packet, bytes);
  if (!ipc_long_task_queue_.Put(ipc_task)) free(ipc_task.packet);
}

Status IpcFuncProxy::ExecuteIpcLongTasks() {
  int current_rank = 0;
  if (ipc_role_ == IpcRole::IPC_ROLE_EXECUTOR) {
    if (initialize_device_) {
      SetDevice(ipc_executor_id_);
    }
    current_rank = ipc_executor_id_;
  }

  while (!stopped_) {
    IpcTask ipc_task;
    {
      PROFILE_EVENT_SCOPE(ipc_long_wait, "Ipc.ExecuteIpcLongTasks.QueueGet");
      ipc_task = ipc_long_task_queue_.Get();
    }
    void* packet = ipc_task.packet;
    if (!packet) {
      KLLM_LOG_INFO << "ExecuteIpcLongTasks stopped.";
      break;
    }

    PROFILE_EVENT_SCOPE(ipc_long_iter, "Ipc.ExecuteIpcLongTasks.iter");
    IpcContext* context_ptr = reinterpret_cast<IpcContext*>(packet);
    void* data_ptr = reinterpret_cast<void*>(context_ptr + 1);

    int executor_id = ipc_task.executor_id;
    // 收包线程里抛异常无人捕获会 terminate 整个进程；这里降级为记录错误、给对端回错误包
    // （否则对端 sync Invoke 永久挂起），并继续处理后续包。
    try {
      ExecuteIpcPacketsImpl(executor_id, current_rank, context_ptr, data_ptr);
    } catch (const std::exception& e) {
      KLLM_LOG_ERROR << "ExecuteIpcLongTasks error, func_id " << context_ptr->func_id << ", exec_seq "
                     << context_ptr->exec_seq << ", exception: " << e.what();
      ReplyErrorResponse(context_ptr);
    }
    free(packet);
  }
  return Status();
}

Status IpcFuncProxy::ExecuteIpcPackets(int executor_id, std::shared_ptr<IpcProcessChannel> ipc_channel) {
  int current_rank = 0;
  if (ipc_role_ == IpcRole::IPC_ROLE_EXECUTOR) {
    if (initialize_device_) {
      SetDevice(ipc_executor_id_);
    }
    current_rank = ipc_executor_id_;
  }

  while (!stopped_) {
    {
      PROFILE_EVENT_SCOPE(ipc_recv_wait, "Ipc.ExecuteIpcPackets.WaitReadable");
      if (!ipc_channel->WaitReadableAndLock()) {
        KLLM_LOG_WARNING << "ExecuteIpcPackets error, executor " << executor_id << " channel stopped, break..";
        break;
      }
    }

    PROFILE_EVENT_SCOPE(ipc_recv_iter, "Ipc.ExecuteIpcPackets.iter");
    // The memory is shared by multiple executors, DO NOT modify anything here.
    size_t* size_ptr = reinterpret_cast<size_t*>(ipc_channel->GetReadPtr());
    IpcContext* context_ptr = reinterpret_cast<IpcContext*>(size_ptr + 1);
    void* data_ptr = reinterpret_cast<void*>(context_ptr + 1);

    // 同 ExecuteIpcLongTasks：异常不得逃出收包线程，否则 terminate 进程。
    try {
      if (!context_ptr->is_heavy) {
        ExecuteIpcPacketsImpl(executor_id, current_rank, context_ptr, data_ptr);
      } else {
        // The value of size_ptr is not including the sizeof(size_t) bytes itself.
        AppendLongTaskQueue(executor_id, context_ptr, *size_ptr);
      }
    } catch (const std::exception& e) {
      KLLM_LOG_ERROR << "ExecuteIpcPackets error, executor " << executor_id << ", func_id " << context_ptr->func_id
                     << ", exec_seq " << context_ptr->exec_seq << ", exception: " << e.what();
      ReplyErrorResponse(context_ptr);
    }

    if (!ipc_channel->ReadAndUnlock()) {
      KLLM_LOG_WARNING << "ExecuteIpcPackets error, channel stopped, break..";
      break;
    }
  }
  FailPendingInvocations();
  return Status();
}

void IpcFuncProxy::ReplyErrorResponse(IpcContext* context_ptr) {
  if (context_ptr->is_response || context_ptr->is_oneway) {
    return;
  }
  SendIpcResponse(nullptr, context_ptr);
}

IpcFuncInfo& IpcFuncProxy::GetIpcFuncInfo(int func_id, int executor_id) {
  std::unique_lock<std::mutex> lock(func_infos_mutex_);
  if (ipc_func_infos_.find(func_id) == ipc_func_infos_.end()) {
    // Initialize() 已启动收包线程，注册（SetFuncInfo）可能还没跑完：executor 比 engine 晚
    // attach 共享内存时，环里已有 engine 发的包，收包线程会先于注册取到它。这里等注册完成，
    // 直接抛异常会终止收包线程（未捕获 -> terminate），对端 sync Invoke 将永久挂住。
    KLLM_LOG_WARNING << "GetIpcFuncInfo, the func id " << func_id << " is not registered yet, waiting "
                     << kFuncInfoWaitMs << "ms.";
    const bool registered = func_infos_cv_.wait_for(lock, std::chrono::milliseconds(kFuncInfoWaitMs), [this, func_id] {
      return stopped_ || ipc_func_infos_.find(func_id) != ipc_func_infos_.end();
    });
    if (!registered || stopped_) {
      KLLM_THROW(fmt::format("GetIpcFuncInfo error, the func id {} is not existed.", func_id));
    }
  }

  if (executor_id < 0) {
    return ipc_shared_func_infos_[func_id];
  }
  return ipc_func_infos_[func_id][executor_id];
}

std::shared_ptr<IpcNotifier> IpcFuncProxy::GetIpcNotifier(size_t exec_seq) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (ipc_notifiers_.find(exec_seq) == ipc_notifiers_.end()) {
    std::ostringstream oss;
    for (const auto& kv : ipc_notifiers_) {
      oss << kv.first << ",";
    }
    KLLM_LOG_ERROR << "[ipc-trace] GetIpcNotifier missing seq=" << exec_seq << ", role=" << ipc_role_
                   << ", map_size=" << ipc_notifiers_.size() << ", live_keys=[" << oss.str() << "]";
    KLLM_THROW(fmt::format("GetIpcNotifier error, the exec seq {} is not existed.", exec_seq));
  }
  return ipc_notifiers_[exec_seq];
}

}  // namespace ksana_llm
