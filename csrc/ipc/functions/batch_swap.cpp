/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/batch_swap.h"

#include "ipc/core/ipc_func_proxy.h"
#include "ipc/core/ipc_func_serialization.h"
#include "ipc/core/ipc_func_utils.h"
#include "ipc/ipc_func_wrapper.h"

namespace ksana_llm {

// BatchSwapRequest serialization/deserialization
Status BatchSwapRequest::Serialize(void* ptr, size_t* bytes) const {
  size_t offset = 0;
  SerializePod<int64_t>(op_id, ptr, offset);
  SerializePod<int>(index, ptr, offset);
  SerializePod<bool>(is_swapin, ptr, offset);
  SerializeVector<int>(device_block_ids, ptr, offset);
  SerializeVector<int>(host_block_ids, ptr, offset);
  *bytes = offset;
  return Status();
}

Status BatchSwapRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  op_id = DeserializePod<int64_t>(ptr, offset);
  index = DeserializePod<int>(ptr, offset);
  is_swapin = DeserializePod<bool>(ptr, offset);
  DeserializeVector<int>(device_block_ids, ptr, offset);
  DeserializeVector<int>(host_block_ids, ptr, offset);
  return Status();
}

// BatchSwapCallable implementation
BatchSwapCallable::BatchSwapCallable() { worker_thread_ = std::thread(&BatchSwapCallable::WorkerThreadFunc, this); }

BatchSwapCallable::~BatchSwapCallable() {
  request_queue_.Stop();
  if (worker_thread_.joinable()) {
    worker_thread_.join();
  }
}

Status BatchSwapCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const BatchSwapRequest* real_req = reinterpret_cast<const BatchSwapRequest*>(request);

  // Copy the request and queue it for the worker thread to process.
  std::shared_ptr<BatchSwapRequest> req_copy = std::make_shared<BatchSwapRequest>();
  req_copy->op_id = real_req->op_id;
  req_copy->index = real_req->index;
  req_copy->is_swapin = real_req->is_swapin;
  req_copy->device_block_ids = real_req->device_block_ids;
  req_copy->host_block_ids = real_req->host_block_ids;

  request_queue_.Put(std::move(req_copy));

  // Return immediately, the worker thread will handle the actual swap operation.
  return Status();
}

void BatchSwapCallable::WorkerThreadFunc() {
  while (true) {
    std::shared_ptr<BatchSwapRequest> real_req = request_queue_.Get();
    if (!real_req) {
      // Queue is closed, exit the thread.
      break;
    }

    if (block_allocator_group_ == nullptr) {
      block_allocator_group_ = block_allocator_manager_->GetBlockAllocatorGroup(dp_group_id_);
    }
    KLLM_LOG_SCHEDULER << "BatchSwapCallable get group: op_id=" << real_req->op_id << ", index=" << real_req->index
                       << ", is_swapin=" << real_req->is_swapin
                       << ", device_blocks=" << real_req->device_block_ids.size()
                       << ", host_blocks=" << real_req->host_block_ids.size();
    Status swap_status;
    if (block_allocator_group_) {
      if (real_req->is_swapin) {
        // Swap in: device_block_ids are destination, host_block_ids are source
        swap_status =
            block_allocator_group_->BatchSwapIn(real_req->index, real_req->device_block_ids, real_req->host_block_ids);
      } else {
        // Swap out: host_block_ids are destination, device_block_ids are source
        swap_status =
            block_allocator_group_->BatchSwapOut(real_req->index, real_req->host_block_ids, real_req->device_block_ids);
      }
    } else {
      swap_status = Status(RET_RUNTIME_FAILED, "BatchSwapCallable: block_allocator_group_ is not set.");
    }

    KLLM_LOG_SCHEDULER << "BatchSwapCallable: op_id=" << real_req->op_id << ", index=" << real_req->index
                       << ", is_swapin=" << real_req->is_swapin
                       << ", device_blocks=" << real_req->device_block_ids.size()
                       << ", host_blocks=" << real_req->host_block_ids.size()
                       << ", status=" << swap_status.GetMessage();

    // Send completion notification back to engine
    if (ipc_func_proxy_) {
      std::shared_ptr<IpcContext> completion_context = CreateExecutor2EngineContext(
          IPC_FUNC_BATCH_SWAP_COMPLETION, executor_id_, /*is_async=*/true, /*is_oneway=*/true,
          /*share_callable=*/true, /*share_callback=*/false);
      std::shared_ptr<BatchSwapCompletionRequest> completion_req = std::make_shared<BatchSwapCompletionRequest>();
      completion_req->op_id = real_req->op_id;
      completion_req->swap_status = swap_status;
      ipc_func_proxy_->Invoke(completion_req.get(), nullptr, completion_context.get());
    }
  }
}

void BatchSwapCallable::SetBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManagerInterface> block_allocator_manager, int dp_group_id) {
  block_allocator_manager_ = block_allocator_manager;
  dp_group_id_ = dp_group_id;
}

void BatchSwapCallable::SetIpcFuncProxy(std::shared_ptr<IpcFuncProxy> ipc_func_proxy) {
  ipc_func_proxy_ = ipc_func_proxy;
}

void BatchSwapCallable::SetExecutorId(int executor_id) { executor_id_ = executor_id; }

// BatchSwapCompletionRequest serialization/deserialization
Status BatchSwapCompletionRequest::Serialize(void* ptr, size_t* bytes) const {
  size_t offset = 0;
  SerializePod<int64_t>(op_id, ptr, offset);
  SerializeStatus(swap_status, ptr, offset);
  *bytes = offset;
  return Status();
}

Status BatchSwapCompletionRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  op_id = DeserializePod<int64_t>(ptr, offset);
  swap_status = DeserializeStatus(ptr, offset);
  return Status();
}

// BatchSwapCompletionCallable implementation
Status BatchSwapCompletionCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const BatchSwapCompletionRequest* real_req = reinterpret_cast<const BatchSwapCompletionRequest*>(request);

  KLLM_LOG_DEBUG << "BatchSwapCompletionCallable: op_id=" << real_req->op_id
                 << ", status=" << real_req->swap_status.GetMessage();

  // Find and signal the waiter for this op_id
  std::shared_ptr<BatchSwapWaiter> waiter;
  {
    std::lock_guard<std::mutex> lock(waiters_mutex_);
    auto it = waiters_.find(real_req->op_id);
    if (it != waiters_.end()) {
      waiter = it->second;
    }
  }

  if (waiter) {
    waiter->Signal(real_req->swap_status);
  } else {
    KLLM_LOG_WARNING << "BatchSwapCompletionCallable: No waiter found for op_id=" << real_req->op_id;
  }

  return Status();
}

void BatchSwapCompletionCallable::RegisterWaiter(int64_t op_id, std::shared_ptr<BatchSwapWaiter> waiter) {
  std::lock_guard<std::mutex> lock(waiters_mutex_);
  waiters_[op_id] = waiter;
}

void BatchSwapCompletionCallable::UnregisterWaiter(int64_t op_id) {
  std::lock_guard<std::mutex> lock(waiters_mutex_);
  waiters_.erase(op_id);
}

}  // namespace ksana_llm
