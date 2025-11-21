/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <pthread.h>
#include <condition_variable>
#include <mutex>

#include <atomic>

#include "ipc/core/ipc_func_types.h"
#include "utils/logger.h"

namespace ksana_llm {

// A process channel, used to do some synchronize between processes.
class IpcProcessChannel {
 public:
  struct SharedData {
    pthread_mutex_t mutex;
    pthread_rwlock_t rwlock;

    pthread_cond_t read_cond;
    pthread_cond_t write_cond;

    // The item number in channel now.
    int used_slot_num = 1;

    // Whether the channel should stopped.
    std::atomic<bool> stopped;

    // Process number waiting for read/write.
    int read_waiting_num = 0;
    int write_waiting_num = 0;

    // Set N-th bit to 1 if executor N is readed, support at most 64 executors.
    uint64_t broadcast_flag = 0;

    // The offset of write and read, maybe updated by any executor in broadcast mode.
    // So must maintained in shared memory.
    size_t read_offset = 0;
    size_t write_offset = 0;
  };

 public:
  IpcProcessChannel(uint8_t* meta_ptr, uint8_t* data_ptr, size_t executor_num, int executor_id, bool is_broadcast,
                    bool is_engine);

  ~IpcProcessChannel() {}

  // Wait until the channel is writable, return false if channel stopped.
  bool WaitWritableAndLock();

  // Wait until the channle is readable, return false if channel stopped.
  bool WaitReadableAndLock();

  // Write to channel. the readable will return true, return false if channel stopped
  bool WriteAndUnlock();

  // Read from channel, the writable will return true, return false if channel stopped
  bool ReadAndUnlock();

  // Get memory address of a channel.
  void* GetWritePtr();
  void* GetReadPtr();

  // Stop the process channel.
  void Stop();

 private:
  // Lock & unlock with error check.
  void Lock();
  void Unlock();

 private:
  // The meta and data memory pointers.
  SharedData* meta_ptr_ = nullptr;
  uint8_t* data_ptr_ = nullptr;

  int executor_id_;
  size_t executor_num_;

  bool is_broadcast_ = false;
  uint64_t broadcast_executor_flag_ = 0;
  uint64_t broadcast_checkall_flag_ = 0;

  // we should create or just attach ipc resource.
  bool is_engine_ = false;
};

}  // namespace ksana_llm
