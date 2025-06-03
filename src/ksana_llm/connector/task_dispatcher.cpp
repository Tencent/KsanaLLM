/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/connector/task_dispatcher.h"
#include <chrono>
#include <iostream>
#include "ksana_llm/connector/communicator/communicator_manager.h"
#include "ksana_llm/utils/device_types.h"

// 只在具体实现中包含细节头文件
#include "ksana_llm/connector/communicator/zmq/zmq_communicator.h"
#ifdef ENABLE_CUDA
#  include "ksana_llm/connector/communicator/nvida/nccl_communicator.h"
#endif

namespace ksana_llm {
TaskDispatcher::TaskDispatcher(const ConnectorConfig& config, std::shared_ptr<TaskManager> task_manager,
                               std::shared_ptr<CommunicatorManager> comm_manager)
    : config_(config), task_manager_(task_manager), comm_manager_(comm_manager) {}

TaskDispatcher::~TaskDispatcher() {
  if (running_.load()) {
    Shutdown();
  }
}

void TaskDispatcher::Shutdown() {
  // Check if already shutdown to ensure idempotency
  if (!running_.load()) {
    return;
  }
  // 先设置 running_ = false，通知线程退出
  running_ = false;

  // 通知等待的线程（如条件变量），避免死等
  if (task_manager_ && task_manager_->send_waiter_) {
    task_manager_->send_waiter_->Stop();
  }

  // 等待所有线程结束 - 修复：检查线程是否joinable而不是角色
  if (decode_process_thread_.joinable()) {
    decode_process_thread_.join();
  }
  if (prefill_recv_thread_.joinable()) {
    prefill_recv_thread_.join();
  }

  // 停止线程池
  if (send_thread_pool_) {
    send_thread_pool_->Stop();
  }

  // 关闭通信管理器
  if (comm_manager_) comm_manager_->Shutdown();

#ifdef ENABLE_CUDA
  // Clean up device buffer pools
  if (!device_pools_.empty()) {
    device_pools_.clear();  // smart pointers will automatically handle cleanup
  }

#endif
}

Status TaskDispatcher::Initialize() {
  // Check required dependencies first
  if (!comm_manager_ || !task_manager_) {
    return Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "TaskDispatcher initialize failed");
  }
  running_ = true;
  task_manager_->send_waiter_ = std::make_shared<Waiter>(1);

  // 首先初始化 CommunicatorManager（如果还未初始化）
  if (!comm_manager_->IsInitialized()) {
    auto status = comm_manager_->Initialize();
    if (!status.OK()) {
      KLLM_LOG_ERROR << "CommunicatorManager initialization failed: " << status.GetMessage();
      return Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "CommunicatorManager initialization failed");
    }
  }

  // 初始化线程池，线程数量优先使用配置中的send_thread_num
  int thread_count = config_.send_thread_num;
  KLLM_LOG_INFO << "Initializing task processing thread pool with " << thread_count << " threads";
  send_thread_pool_ = std::make_unique<ThreadPool>(thread_count);
  send_thread_pool_->Start();

  // ZMQ是必须的通信组件
  auto status = comm_manager_->CreateZmqCommunicator();
  if (!status.OK()) {
    return Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "ZMQ communicator is not initialized");
  }

  zmq_communicator_ = comm_manager_->GetZmqCommunicator();
  if (!zmq_communicator_) {
    return Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "Failed to get ZMQ communicator");
  }

  // 只在NCCL模式下才初始化NCCL
#ifdef ENABLE_CUDA
  if (config_.communication_type == CommunicationType::NCCL) {
    status = comm_manager_->CreateNcclCommunicator();
    if (!status.OK()) {
      return Status(RetCode::RET_INTERNAL_UNKNOWN_ERROR, "NCCL communicator is not initialized");
    }
    nccl_communicator_ = comm_manager_->GetNcclCommunicator();
  }
  // CUDA is available, initialize buffer pools and streams for each device
  for (int dev = 0; dev < config_.device_count; ++dev) {
    device_pools_[dev] =
        std::make_unique<BufferPool>(dev, config_.send_thread_num * 2, config_.transfer_batch * sizeof(TaskKey));
    std::cout << "[DEBUG] device_pools_ after dev=" << dev << ", size=" << device_pools_.size() << std::endl;
    cudaSetDevice(dev);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    device_streams_[dev] = stream;
  }
#endif

  // 根据角色启动相应的线程和注册回调
  if (config_.group_role == GroupRole::PREFILL || config_.group_role == GroupRole::BOTH) {
    RegisterPrefillRecv();
    // Start prefill processing thread
    prefill_recv_thread_ = std::thread(&TaskDispatcher::ProcessPrefillReceivedTasks, this);
  }

  if (config_.group_role == GroupRole::DECODE || config_.group_role == GroupRole::BOTH) {
    RegisterDecodeRecv();
    decode_process_thread_ = std::thread(&TaskDispatcher::SendToPrefill, this);
  }

  return Status();
}

// ① Decode 首先发起任务给Prefill端，Prefill端收到任务后会发送张量数据
void TaskDispatcher::SendToPrefill() {
  while (running_) {
    // 等待任务可用
    if (task_manager_->processing_buffer_.Empty()) {
      task_manager_->send_waiter_->Wait();
      task_manager_->send_waiter_->Reset(1);
      continue;
    }

    // 批量获取任务以提高处理效率
    std::vector<TaskKey> batch = BatchTasks(config_.transfer_batch);
    KLLM_LOG_DEBUG << "Fetched batch of size: " << batch.size();
    if (batch.empty()) continue;

    // 按group_key和device_idx分组批量发送
    auto group_batches = task_manager_->GroupByGroupKeyAndDevice(batch);

    // Check if thread pool is initialized
    if (!send_thread_pool_) {
      KLLM_LOG_ERROR << "Thread pool is not initialized. Cannot process task batches.";
      continue;
    }
    // 为每个group批次提交独立的任务到线程池
    for (const auto& [key, group_vec] : group_batches) {
      // 捕获值而不是引用，避免竞态条件
      auto future = send_thread_pool_->Submit([this, key, group_vec] {
        const std::string& group_key = key.first;
        int device_idx = key.second;
        // 检查连接是否准备好，如果不成功会自动重新排队
        if (!CheckConnection(group_key, device_idx)) {
          RetryFailedTasks(group_key, device_idx, group_vec);
          return;  // 连接未准备好，任务已重新排队
        }
        std::vector<uint8_t> buf = TaskKey::BatchSerialize(group_vec);

        // 发送任务，使用重试机制
        Status status = zmq_communicator_->Send(group_key, device_idx, 0, buf.data(), buf.size(), DataType::TYPE_BYTES);

        if (!status.OK()) {
          RetryFailedTasks(group_key, device_idx, group_vec);
          return;  // 发送失败，任务已重新排队
        }
      });
    }
  }
}

// 输入需要发送 Tensor的 task_key 列表，先向Decode端发送task_keys 再发送调用SendTensor发送Tensor
void TaskDispatcher::HandlePrefillGroupBatch(
    const std::pair<std::pair<std::string, int>, std::vector<TaskKey>>& group_batch) {
  const std::string& group_key = group_batch.first.first;
  int device_idx = group_batch.first.second;
  const std::vector<TaskKey>& group_vec = group_batch.second;

  if (!CheckConnection(group_key, device_idx)) {
    RetryFailedTasks(group_key, device_idx, group_vec);
    return;
  }

  // 收集和准备张量数据
  std::vector<void*> tensors_;
  std::vector<size_t> tensor_sizes;
  std::vector<DataType> data_types;

  // 遍历所有任务，收集有效的张量
  for (const auto& tk : group_vec) {
    KLLM_LOG_DEBUG << "Step_3: Prefill preparing send task_keys and tensors: " << tk.ToString();
    auto it = task_manager_->task_map_.find(tk);
    if (tk.token == 0 && it != task_manager_->task_map_.end() && it->second) {
      auto& task = it->second;  // 根据通信类型添加张量信息
      AddTensorForTask(task, tk, tensors_, tensor_sizes, data_types);
    } else {
      KLLM_LOG_ERROR << "Invalid or missing task for token=" << tk.token;
    }
  }

  if (tensors_.empty() || tensor_sizes.empty() || data_types.empty()) {
    KLLM_LOG_ERROR << "No valid tensors found for group_key=" << group_key;
    return;
  }
  std::string connection_id = MakeConnectionId(group_key, device_idx);
  size_t N = group_vec.size();
  size_t count = N * sizeof(TaskKey) / sizeof(int32_t);
  size_t bytes = N * sizeof(TaskKey);
  std::string signal = connection_id + "|" + std::to_string(count);
  Status status = zmq_communicator_->Send(group_key, device_idx, 0, signal.data(), signal.size(), DataType::TYPE_BYTES);
  if (!status.OK()) {
    RetryFailedTasks(group_key, device_idx, group_vec);
    return;
  }
  KLLM_LOG_DEBUG << "Step_4: Prefill  send a signal to Decode" << (group_vec.empty() ? "" : group_vec[0].ToString());
#ifdef ENABLE_CUDA
  cudaSetDevice(device_idx);

  // Check if device_pools_ is properly initialized for this device
  auto it = device_pools_.find(device_idx);
  if (it == device_pools_.end() || !it->second) {
    KLLM_LOG_ERROR << "BufferPool for device " << device_idx << " is not initialized";
    throw std::runtime_error("BufferPool not initialized for device " + std::to_string(device_idx));
  }

  auto buffer_pool = it->second.get();
  BufferBlock* blk = buffer_pool->get_block();

  // 选择当前 device 的 stream
  cudaStream_t cur_stream = device_streams_[device_idx];
  cudaEvent_t copy_done;
  CUDA_CHECK(cudaEventCreate(&copy_done));
  CUDA_CHECK(cudaMemcpyAsync(blk->device_ptr, group_vec.data(), bytes, cudaMemcpyHostToDevice, cur_stream));
  CUDA_CHECK(cudaEventRecord(copy_done, cur_stream));
  CUDA_CHECK(cudaStreamWaitEvent(cur_stream, copy_done, 0));

  Status send_status = nccl_communicator_->Send(group_key, device_idx, 0, blk->device_ptr, count, DataType::TYPE_INT32);
  CUDA_CHECK(cudaEventDestroy(copy_done));
  buffer_pool->put_block(blk);
  if (!send_status.OK()) {
    RetryFailedTasks(group_key, device_idx, group_vec);
    return;  // 发送失败，任务已重新排队
  }
  KLLM_LOG_DEBUG << "Step_5: Prefill  send task_keys to Decode" << (group_vec.empty() ? "" : group_vec[0].ToString());

  // 转换为发送格式
  std::vector<const void*> const_tensors;
  for (auto ptr : tensors_) const_tensors.push_back(ptr);
  status = nccl_communicator_->SendGroup(group_key, device_idx, 0, const_tensors, tensor_sizes, data_types[0]);
  KLLM_LOG_DEBUG << "Step_8: Prefill  send task_keys to Decode" << (group_vec.empty() ? "" : group_vec[0].ToString());
  if (!status.OK()) {
    for (const auto& tk : group_vec) {
      KLLM_LOG_ERROR << "Group is " << group_key << "Failed to send tensors for task_key: " << tk.ToString()
                     << " Error msg: " << status.GetMessage();
    }
    return;  // 发送失败，任务已重新排队
  }
#endif
}

// Prefill 端接收回调函数， 接收到TaskKey后直接写入 processing_buffer_，等待处理线程处理
void TaskDispatcher::RegisterPrefillRecv() {
  if (!zmq_communicator_) {
    KLLM_LOG_ERROR << "ZMQ communicator is null in RegisterPrefillRecv";
    return;
  }
  zmq_communicator_->SetReceiveCallback([this](const char* data, size_t size, uint64_t job_id, void* /*user_data*/) {
    std::vector<TaskKey> received = TaskKey::DeserializeTaskKeys(data, size);
    if (received.empty()) {
      return;
    }

    // Put received tasks into processing buffer for separate thread to handle
    for (const auto& task_key : received) {
      task_manager_->processing_buffer_.Put(task_key);
      KLLM_LOG_DEBUG << "Step_2 Prefill put received task into processing buffer: " << task_key.ToString();
    }

    // Notify the processing thread that new tasks are available
    if (task_manager_->send_waiter_) {
      task_manager_->send_waiter_->Notify();
    }
  });
}

// Prefill 中监听 processing_buffer_ 出队
void TaskDispatcher::ProcessPrefillReceivedTasks() {
  KLLM_LOG_INFO << "ProcessPrefillReceivedTasks thread started";

  while (running_) {
    // 等待任务可用，避免空轮询
    if (task_manager_->processing_buffer_.Empty()) {
      task_manager_->send_waiter_->Wait();
      task_manager_->send_waiter_->Reset(1);
      continue;
    }

    // 批量获取任务以提高处理效率
    std::vector<TaskKey> batch = BatchTasks(config_.transfer_batch);
    KLLM_LOG_DEBUG << "Fetched batch of size: " << batch.size();
    if (batch.empty()) continue;

    // 处理分组后的批次
    PrefillProcessGroupBatches(batch);
  }
}

// Decode 端注册接收回调函数，接和解析Prefill 发送的信令，和数据
void TaskDispatcher::RegisterDecodeRecv() {
  if (!zmq_communicator_) {
    KLLM_LOG_ERROR << "ZMQ communicator is null in RegisterDecodeRecv";
    return;
  }
  zmq_communicator_->SetReceiveCallback([this](const char* data, size_t size, uint64_t job_id, void* /*user_data*/) {
    if (size == 0 || data == nullptr) {
      KLLM_LOG_ERROR << "Received empty data in RegisterDecodeRecv";
      return;
    }
    std::string signal(data, size);
    // 解码信令，格式为 connection_id|count
    auto sep = signal.rfind('|');
    if (sep == std::string::npos) {
      KLLM_LOG_ERROR << "Invalid signal format in RegisterDecodeRecv: " << signal;
      return;
    }
    std::string connection_id = signal.substr(0, sep);
    size_t count = std::stoul(signal.substr(sep + 1));
    auto [group_key, device_idx] = TaskDispatcher::ParseConnectionId(connection_id);

    KLLM_LOG_DEBUG << "step_6: Decode received signal for group_key=" << group_key << ", device_idx=" << device_idx
                   << ", count=" << count;

    switch (config_.communication_type) {
      case CommunicationType::NCCL:
#ifdef ENABLE_CUDA
        if (!CheckConnection(group_key, device_idx)) {
          if (!nccl_communicator_) {
            KLLM_LOG_ERROR << "NCCL communicator is null in RegisterDecodeRecv";
            return;
          }
          // 分配host buffer用于接收TaskKeys
          std::vector<TaskKey> task_keys(count);
          RecvTaskKeysWithNccl(group_key, device_idx, task_keys.data(), count);
          if (task_keys.empty()) {
            return;
          }
          RecvTaskDataWithNccl(group_key, device_idx, task_keys);
        }
#endif
        break;
      case CommunicationType::ZMQ:
        throw std::runtime_error("Unsupported communication type for Decode role: ZMQ");
      default:
        throw std::runtime_error("Unsupported communication type for Decode role");
    }
  });
}

void TaskDispatcher::RetryFailedTasks(const std::string& group_key, int device_idx,
                                      const std::vector<TaskKey>& failed_tasks) {
  if (failed_tasks.empty()) {
    return;
  }

  // Generate connection key for tracking retry counts
  std::string connection_key = group_key + "_" + std::to_string(device_idx);

  // Check retry count and determine if we should retry
  bool should_retry = true;
  int current_retry_count = 0;
  {
    std::lock_guard<std::mutex> lock(retry_counts_mutex_);
    // Increment retry count or initialize to 1
    if (task_retry_counts_.find(connection_key) == task_retry_counts_.end()) {
      task_retry_counts_[connection_key] = 1;
      current_retry_count = 1;
    } else {
      task_retry_counts_[connection_key]++;
      current_retry_count = task_retry_counts_[connection_key];
    }

    // Check if maximum retry count exceeded
    if (current_retry_count > MAX_TASK_RETRIES) {
      KLLM_LOG_WARNING << "Max retries exceeded for connection " << connection_key << ". Tasks will be dropped after "
                       << MAX_TASK_RETRIES << " attempts.";
      should_retry = false;
    }
  }

  if (!should_retry) {
    KLLM_LOG_ERROR << "Dropping " << failed_tasks.size() << " tasks for group " << group_key << " device " << device_idx
                   << " after maximum retry attempts.";

    return;
  }

  // Re-queue failed tasks immediately without detached threads
  // This avoids the use-after-free issues that detached threads can cause
  for (const auto& task_key : failed_tasks) {
    task_manager_->processing_buffer_.Put(task_key);
  }

  // Notify processing thread that new tasks are available
  if (task_manager_->send_waiter_ && running_.load()) {
    task_manager_->send_waiter_->Notify();
  }
}

std::string TaskDispatcher::MakeConnectionId(const std::string& group_key, int device_idx) const {
  return group_key + "_" + std::to_string(device_idx);
}

std::pair<std::string, int> TaskDispatcher::ParseConnectionId(const std::string& connection_id) {
  auto pos = connection_id.rfind('_');
  if (pos == std::string::npos) {
    throw std::invalid_argument("Invalid connection_id format: " + connection_id);
  }
  std::string group_key = connection_id.substr(0, pos);
  int device_idx = std::stoi(connection_id.substr(pos + 1));
  return {group_key, device_idx};
}

bool TaskDispatcher::IsFirstAttempt(const std::string& conn_key) {
  std::lock_guard<std::mutex> lock(retry_counts_mutex_);
  return task_retry_counts_.find(conn_key) == task_retry_counts_.end();
}

bool TaskDispatcher::CheckConnection(const std::string& group_key, int device_idx) {
  if (!zmq_communicator_) {
    KLLM_LOG_ERROR << "ZMQ communicator is null in CheckConnection";
    return false;
  }

#ifdef ENABLE_CUDA
  if (!nccl_communicator_) {
    KLLM_LOG_ERROR << "NCCL communicator is null in CheckConnection";
    return false;
  }
#endif

  std::string connection_id = MakeConnectionId(group_key, device_idx);
  bool is_first_attempt = IsFirstAttempt(connection_id);

  // 对于首次连接尝试，可以等待更长时间
  if (is_first_attempt) {
    KLLM_LOG_INFO << "First connection attempt for " << connection_id << ", waiting for connection to establish...";

    // 尝试等待连接建立，使用配置的超时时间，每5秒检查一次
    const int wait_interval_sec = 5;
    // 将毫秒转换为秒，最小等待30秒，最大3600秒（1小时）
    const int max_wait_sec = config_.connector_waiting_sec;
    int waited_sec = 0;
#ifdef ENABLE_CUDA
    while (waited_sec < max_wait_sec && !nccl_communicator_->IsConnectionReady(group_key, device_idx)) {
      KLLM_LOG_INFO << "Waiting for connection to " << connection_id << ", " << waited_sec
                    << " seconds elapsed, will wait up to " << max_wait_sec << " seconds";
      std::this_thread::sleep_for(std::chrono::seconds(wait_interval_sec));
      waited_sec += wait_interval_sec;
    }

#endif
    while (waited_sec < max_wait_sec && !zmq_communicator_->IsConnectionReady(group_key, device_idx)) {
      KLLM_LOG_INFO << "Waiting for connection to " << connection_id << ", " << waited_sec
                    << " seconds elapsed, will wait up to " << max_wait_sec << " seconds";
      std::this_thread::sleep_for(std::chrono::seconds(wait_interval_sec));
      waited_sec += wait_interval_sec;
    }
  }
#ifdef ENABLE_CUDA
  return nccl_communicator_->IsConnectionReady(group_key, device_idx) &&
         zmq_communicator_->IsConnectionReady(group_key, device_idx);
#endif
  return zmq_communicator_->IsConnectionReady(group_key, device_idx);
}

// 把零散的各个 task中的Tensor 合并为一个Batch 列表整组发送。
void TaskDispatcher::AddTensorForTask(const std::shared_ptr<TransferTask>& task, const TaskKey& tk,
                                      std::vector<void*>& tensors, std::vector<size_t>& tensor_sizes,
                                      std::vector<DataType>& data_types, bool use_dst_ptr) {
  if (use_dst_ptr) {
    // 接收操作，始终使用 dst_ptr
    tensors.push_back(task->dst_ptr);
  } else {
    tensors.push_back(task->tensor.src_ptr);
  }

  tensor_sizes.push_back(task->tensor.GetElementNumber() * GetTypeSize(task->tensor.dtype));
  data_types.push_back(task->tensor.dtype);
}

// batch 出队
std::vector<TaskKey> TaskDispatcher::BatchTasks(int batch_size) {
  std::vector<TaskKey> batch;
  batch.reserve(batch_size);

  // 批量取任务，最多取batch_size个
  for (int i = 0; i < batch_size; ++i) {
    if (task_manager_->processing_buffer_.Empty()) {
      break;
    }
    KLLM_LOG_DEBUG << "Taking task from processing buffer, current size: " << i;
    batch.push_back(task_manager_->processing_buffer_.Get());
  }

  return batch;
}

// ③ Prefill端接收到Decode端发送的任务后，查找Task并且按group_key和device_idx分组批量发送
void TaskDispatcher::PrefillProcessGroupBatches(const std::vector<TaskKey>& batch) {
  // 按group_key和device_idx分组批量发送
  auto group_batches = task_manager_->GroupByGroupKeyAndDevice(batch);

  if (group_batches.empty()) {
    return;
  }

  // Check if thread pool is initialized
  if (!send_thread_pool_) {
    throw std::runtime_error("Thread pool is not initialized. Cannot process task batches.");
  }

  // 使用线程池并行处理不同的group_batch，避免单个group_key的连接问题阻塞其他group_key
  std::vector<std::future<void>> futures;
  futures.reserve(group_batches.size());

  // 为每个group批次提交独立的任务到线程池
  for (const auto& group_batch : group_batches) {
    // 捕获值而不是引用，避免竞态条件
    auto future = send_thread_pool_->Submit([this, group_batch]() { HandlePrefillGroupBatch(group_batch); });

    futures.push_back(std::move(future));
  }

  for (auto& future : futures) {
    future.wait();
  }
  for (auto key : batch) {
    // 标记任务为已完成
    task_manager_->CompleteTask(key);
  }
}

#ifdef ENABLE_CUDA
void TaskDispatcher::RecvTaskKeysWithNccl(const std::string& group_key, int device_idx, TaskKey* host_ptr, size_t N) {
  cudaSetDevice(device_idx);
  size_t bytes = N * sizeof(TaskKey);
  // Check if device_pools_ is properly initialized for this device
  auto it = device_pools_.find(device_idx);
  if (it == device_pools_.end() || !it->second) {
    throw std::runtime_error("BufferPool not initialized for device " + std::to_string(device_idx));
  }

  auto buffer_pool = it->second.get();
  BufferBlock* blk = buffer_pool->get_block();
  if (blk->capacity < bytes) throw std::runtime_error("Buffer too small");

  // 1. NCCL 接收到 device buffer
  size_t count = N * sizeof(TaskKey) / sizeof(int32_t);  // 与发送端保持一致
  Status recv_status = nccl_communicator_->Recv(group_key, device_idx, 0, blk->device_ptr, count, DataType::TYPE_INT32);
  if (!recv_status.OK()) {
    buffer_pool->put_block(blk);
    throw std::runtime_error("NCCL Recv failed");
  }

  // 2. 从 device buffer 拷贝回 host
  cudaEvent_t copy_done;
  cudaStream_t cur_stream = device_streams_[device_idx];
  CUDA_CHECK(cudaEventCreate(&copy_done));
  CUDA_CHECK(cudaMemcpyAsync(host_ptr, blk->device_ptr, bytes, cudaMemcpyDeviceToHost, cur_stream));
  CUDA_CHECK(cudaEventRecord(copy_done, cur_stream));
  CUDA_CHECK(cudaEventSynchronize(copy_done));
  CUDA_CHECK(cudaEventDestroy(copy_done));
  buffer_pool->put_block(blk);
}

void TaskDispatcher::RecvTaskDataWithNccl(const std::string& group_key, int device_idx,
                                          const std::vector<TaskKey>& task_keys) {
  std::vector<void*> recv_ptrs;
  std::vector<size_t> recv_sizes;
  std::vector<DataType> data_types;
  for (const auto& tk : task_keys) {
    KLLM_LOG_DEBUG << "Step_7: Decode preparing to receive tensor for task_key: " << tk.ToString();
    auto task = task_manager_->GetTask(tk);
    if (!task) {
      continue;
    }
    if (tk.token == 0) {
      AddTensorForTask(task, tk, recv_ptrs, recv_sizes, data_types, true);
    } else {
      std::memcpy(task->dst_ptr, &tk.token, sizeof(int32_t));
    }
  }
  if (!recv_ptrs.empty()) {
    nccl_communicator_->RecvGroup(group_key, device_idx, 0, recv_ptrs, recv_sizes, data_types[0]);
  }
  for (const auto& tk : task_keys) {
    task_manager_->CompleteTask(tk);
    KLLM_LOG_DEBUG << "Step_10: Decode completed task_key: " << tk.ToString();
  }
}
#endif
}  // namespace ksana_llm
