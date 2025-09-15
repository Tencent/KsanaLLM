/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <pthread.h>
#include <condition_variable>
#include <mutex>

#include <atomic>

#include "utils/logger.h"

namespace ksana_llm {

// A process channel, used to do some synchronize between processes.
class IpcProcessChannel {
 public:
  struct SharedData {
    pthread_mutex_t mutex;

    pthread_cond_t read_cond;
    pthread_cond_t write_cond;

    // The ite number of channel.
    int item_num = 1;

    // Whether the channel should stopped.
    std::atomic<bool> stopped;

    // Process number waiting for read/write.
    int read_waiting_num = 0;
    int write_waiting_num = 0;
  };

 public:
  IpcProcessChannel(void* meta_ptr, void* data_ptr, bool create_ipc_resource);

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
  void* GetDataPtr();

  // Stop the process channel.
  void Stop();

 private:
  // Lock & unlock with error check.
  void Lock();
  void Unlock();

 private:
  // The meta and data memory pointers.
  SharedData* meta_ptr_ = nullptr;
  void* data_ptr_ = nullptr;

  // we should create or just attach ipc resource.
  bool create_ipc_resource_ = false;
};

}  // namespace ksana_llm
