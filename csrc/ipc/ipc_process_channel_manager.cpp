/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/ipc_process_channel_manager.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ipc/ipc_func_types.h"
#include "utils/logger.h"

namespace ksana_llm {

IpcProcessChannelManager::IpcProcessChannelManager(size_t executor_num, bool create_ipc_resource) {
  executor_num_ = executor_num;
  create_ipc_resource_ = create_ipc_resource;

  // get shared memory name from environment if existed.
  const char* ksana_ipc_name = std::getenv("KSANA_IPC_NAME");
  if (ksana_ipc_name) {
    shared_memory_name_ = "/";
    shared_memory_name_ += ksana_ipc_name;
  } else {
    shared_memory_name_ = SHARED_MEMORY_NAME;
  }
}

IpcProcessChannelManager::~IpcProcessChannelManager() {
  munmap(shm_ptr_, bytes_);
  UnlinkIpcResource();
  close(shm_fd_);
}

void IpcProcessChannelManager::UnlinkIpcResource() {
  // skip error, succ only once if invoked multiple times.
  if (create_ipc_resource_) {
    shm_unlink(shared_memory_name_.c_str());
  }
}

void IpcProcessChannelManager::Initialize() {
  InitializeIpcMemory();
  InitializeIpcPtrs();
  InitializeIpcChannels();
}

size_t IpcProcessChannelManager::GetIpcBufferSize() const {
  // x2 for send and recv buffers.
  return executor_num_ * 2 * (CHANNEL_META_SIZE + CHANNEL_DATA_SIZE);
}

void IpcProcessChannelManager::InitializeIpcMemory() {
  bytes_ = GetIpcBufferSize();
  if (create_ipc_resource_) {
    // Remove old shared memory if existed.
    int fd = shm_open(shared_memory_name_.c_str(), O_RDONLY, 0);
    if (fd >= 0) {
      shm_unlink(shared_memory_name_.c_str());
      close(fd);
    }

    shm_fd_ = shm_open(shared_memory_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
    if (shm_fd_ == -1) {
      KLLM_THROW("Create shared memory failed, shmopen error.");
    }

    if (ftruncate(shm_fd_, bytes_) == -1) {
      KLLM_THROW("Create shared memory failed, ftruncate error.");
    }
  } else {
    shm_fd_ = shm_open(shared_memory_name_.c_str(), O_RDWR, 0666);
    if (shm_fd_ == -1) {
      KLLM_THROW("Attach shared memory failed, shmopen error.");
    }
  }

  shm_ptr_ = mmap(NULL, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
  if (shm_ptr_ == MAP_FAILED) {
    KLLM_THROW("Create shared memory failed, mmap error.");
  }

  KLLM_LOG_INFO << "Get shared memory " << shared_memory_name_ << "(" << bytes_ << " bytes) with addr: " << shm_ptr_
                << ", pid: " << getpid();
}

void IpcProcessChannelManager::InitializeIpcPtrs() {
  engine2executor_meta_ptrs_.reserve(executor_num_);
  executor2engine_meta_ptrs_.reserve(executor_num_);
  engine2executor_data_ptrs_.reserve(executor_num_);
  executor2engine_data_ptrs_.reserve(executor_num_);

  // The shared memory layout:
  // +-----------------------------------------------+-----------------------------------------------+
  // |             channel meta                      |                 channel data                  |
  // +-----------------------+-----------------------+-----------------------+-----------------------+
  // |   engine_to_executor  |  executor_to_engine   |   engine_to_executor  |  executor_to_engine   |
  // +-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+
  // |  0  |  1  | ... |  N  |  0  |  1  | ... |  N  |  0  |  1  | ... |  N  |  0  |  1  | ... |  N  |
  // +-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+-----+
  uint8_t* engine2executor_meta_base_ptr = reinterpret_cast<uint8_t*>(shm_ptr_);
  uint8_t* executor2engine_meta_base_ptr = engine2executor_meta_base_ptr + (executor_num_ * CHANNEL_META_SIZE);
  uint8_t* engine2executor_data_base_ptr = executor2engine_meta_base_ptr + (executor_num_ * CHANNEL_META_SIZE);
  uint8_t* executor2engine_data_base_ptr = engine2executor_data_base_ptr + (executor_num_ * CHANNEL_DATA_SIZE);

  for (size_t executor_idx = 0; executor_idx < executor_num_; ++executor_idx) {
    engine2executor_meta_ptrs_.push_back(engine2executor_meta_base_ptr + (executor_idx * CHANNEL_META_SIZE));
    executor2engine_meta_ptrs_.push_back(executor2engine_meta_base_ptr + (executor_idx * CHANNEL_META_SIZE));
    engine2executor_data_ptrs_.push_back(engine2executor_data_base_ptr + (executor_idx * CHANNEL_DATA_SIZE));
    executor2engine_data_ptrs_.push_back(executor2engine_data_base_ptr + (executor_idx * CHANNEL_DATA_SIZE));
  }
}

void IpcProcessChannelManager::InitializeIpcChannels() {
  engine2executor_channels_.reserve(executor_num_);
  executor2engine_channels_.reserve(executor_num_);
  for (size_t executor_idx = 0; executor_idx < executor_num_; ++executor_idx) {
    engine2executor_channels_.push_back(std::make_shared<IpcProcessChannel>(
        engine2executor_meta_ptrs_[executor_idx], engine2executor_data_ptrs_[executor_idx], create_ipc_resource_));
    executor2engine_channels_.push_back(std::make_shared<IpcProcessChannel>(
        executor2engine_meta_ptrs_[executor_idx], executor2engine_data_ptrs_[executor_idx], create_ipc_resource_));
  }
}

std::shared_ptr<IpcProcessChannel>& IpcProcessChannelManager::GetEngine2ExecutorChannel(int device_id) {
  return engine2executor_channels_[device_id];
}

std::shared_ptr<IpcProcessChannel>& IpcProcessChannelManager::GetExecutor2EngineChannel(int device_id) {
  return executor2engine_channels_[device_id];
}

}  // namespace ksana_llm
