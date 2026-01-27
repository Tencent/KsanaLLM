/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "ipc/core/ipc_func_types.h"
#include "utils/blocking_queue.h"

namespace ksana_llm {

// Waiter for batch swap completion.
struct BatchSwapWaiter {
  std::mutex mutex;
  std::condition_variable cv;
  bool completed = false;
  Status status;

  void Wait() {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [this] { return completed; });
  }

  void Signal(const Status& s) {
    std::lock_guard<std::mutex> lock(mutex);
    status = s;
    completed = true;
    cv.notify_all();
  }
};

// Request sent from engine to executor to trigger batch swap operation.
class BatchSwapRequest : public IpcRequest {
 public:
  virtual ~BatchSwapRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // Unique operation id for tracking completion.
  int64_t op_id;

  // Device index for the swap operation.
  int index;

  // Whether this is a swap-in operation (true) or swap-out operation (false).
  bool is_swapin;

  // Block ids for the swap operation.
  // For swap-out: host_block_ids are destination, device_block_ids are source.
  // For swap-in: device_block_ids are destination, host_block_ids are source.
  std::vector<int> device_block_ids;
  std::vector<int> host_block_ids;
};

// Empty response for BatchSwapRequest (actual completion is sent via BatchSwapCompletionRequest).
class BatchSwapResponse : public IpcResponse {
 public:
  virtual ~BatchSwapResponse() {}
};

// Callable that executes the batch swap operation on executor side.
class BatchSwapCallable : public IpcCallable {
 public:
  BatchSwapCallable();
  virtual ~BatchSwapCallable();
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  void SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManagerInterface> block_allocator_manager,
                                int dp_group_id);
  void SetBlockAllocatorGroup(std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group);

  // Set the IPC function proxy for sending completion notification back to engine.
  void SetIpcFuncProxy(std::shared_ptr<class IpcFuncProxy> ipc_func_proxy);
  void SetExecutorId(int executor_id);

 private:
  // Worker thread function that processes swap requests.
  void WorkerThreadFunc();

  std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group_ = nullptr;
  std::shared_ptr<class IpcFuncProxy> ipc_func_proxy_;
  int executor_id_ = -1;
  int dp_group_id_ = -1;
  std::shared_ptr<BlockAllocatorManagerInterface> block_allocator_manager_;

  // Worker thread for executing swap operations.
  // TODO(yancyliu): remove this after ipc proxy support multiple processing threads.
  std::thread worker_thread_;
  BlockingQueue<std::shared_ptr<BatchSwapRequest>> request_queue_;
};

// Empty callback for BatchSwapRequest.
class BatchSwapCallback : public IpcCallback {
 public:
  virtual ~BatchSwapCallback() {}
};


// TODO(yancyliu): remove this after ipc proxy support multiple processing threads.
// Request sent from executor to engine after batch swap operation completes.
class BatchSwapCompletionRequest : public IpcRequest {
 public:
  virtual ~BatchSwapCompletionRequest() {}
  virtual Status Serialize(void* ptr, size_t* bytes) const override;
  virtual Status Deserialize(const void* ptr) override;

  // Operation id echoed back.
  int64_t op_id;

  // Status of the swap operation.
  Status swap_status;
};

// Empty response for BatchSwapCompletionRequest.
class BatchSwapCompletionResponse : public IpcResponse {
 public:
  virtual ~BatchSwapCompletionResponse() {}
};

// Callable that receives batch swap completion notification on engine side.
class BatchSwapCompletionCallable : public IpcCallable {
 public:
  virtual ~BatchSwapCompletionCallable() {}
  virtual Status Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) override;

  // Register a waiter for the given op_id. Must be called before BatchSwap is invoked.
  void RegisterWaiter(int64_t op_id, std::shared_ptr<BatchSwapWaiter> waiter);

  // Unregister a waiter for the given op_id.
  void UnregisterWaiter(int64_t op_id);

 private:
  std::mutex waiters_mutex_;
  std::unordered_map<int64_t, std::shared_ptr<BatchSwapWaiter>> waiters_;
};

// Empty callback for BatchSwapCompletionRequest.
class BatchSwapCompletionCallback : public IpcCallback {
 public:
  virtual ~BatchSwapCompletionCallback() {}
};

}  // namespace ksana_llm
