/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <pthread.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <mutex>
#include <vector>

#include "ipc/core/ipc_func_types.h"

namespace ksana_llm {

// 写通道等待可写槽位的默认超时（ms）；<= 0 表示无限等待（保持旧行为）。
// 默认取 30 分钟：远大于长 prefill / LoadModel 等单步耗时，避免把"worker 健康但慢"误判成失联。
constexpr int64_t kDefaultIpcWriteTimeoutMs = 30 * 60 * 1000;

// A process channel, used to do some synchronize between processes.
class alignas(64) IpcProcessChannel {
 public:
  struct SharedData {
    pthread_mutex_t mutex;
    pthread_rwlock_t rwlock;

    pthread_cond_t read_cond;
    pthread_cond_t write_cond;

    // The item number in channel now.
    int used_slot_num = 0;

    // Whether the channel should stopped.
    volatile bool stopped = false;

    int write_offset = 0;
    int read_offset[MAX_EXECUTOR_NUM];
    int slot_read_write_flags[CHANNEL_SLOT_NUM][MAX_EXECUTOR_NUM];
  };

 public:
  IpcProcessChannel(uint8_t* meta_ptr, uint8_t* data_ptr, size_t executor_num, int executor_id, bool is_broadcast,
                    bool is_engine, int64_t write_timeout_ms = kDefaultIpcWriteTimeoutMs);
  ~IpcProcessChannel();

  // Wait until the channel is writable, return false if channel stopped or timed out.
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

  // Return true if Stop() has been called on the shared channel.
  // stopped 位于共享内存，用原子读写避免 volatile 撕裂/无内存序的问题。
  bool IsStopped() const;

  // 最近一次 WaitWritableAndLock 返回 false 的原因是否为"等待超时"（区别于参数错误/被 Stop）。
  bool LastWriteFailureIsTimeout() const { return write_fail_reason_ == WriteFailReason::kTimeout; }

 private:
  // Lock & unlock with error check.
  void Lock();
  void Unlock();

  bool CheckSlotReadFinish(int slot_id);

  // 广播通道超时时列出未读完当前槽位的 rank（调用方需持有共享 mutex）。
  std::string FormatUnreadRanksLocked() const;
  bool CheckSlotReadable(int slot_id);
  void SetSlotWriteFinish(int slot_id);
  void SetSlotReadFinish(int slot_id);

 private:
  // The meta and data memory pointers.
  SharedData* meta_ptr_ = nullptr;
  uint8_t* data_ptr_ = nullptr;

  int executor_id_;
  size_t executor_num_;

  bool is_broadcast_ = false;
  std::vector<int> read_finished_flags_;
  std::vector<int> write_finished_flags_;

  // we should create or just attach ipc resource.
  bool is_engine_ = false;

  // 写通道等待可写槽位的超时（ms，来自 setting.ipc.write_timeout_ms），<= 0 表示无限等待。
  int64_t write_timeout_ms_ = kDefaultIpcWriteTimeoutMs;

  // 写失败原因：退出判定只应对"真超时"生效，不能把 EINVAL 等编程错误当成 worker 失联。
  enum class WriteFailReason { kNone, kTimeout, kError, kStopped };
  WriteFailReason write_fail_reason_ = WriteFailReason::kNone;

  // 本进程内写端串行化：WaitWritable 在 Unlock(mutex) 与 wrlock 之间存在 TOCTOU，
  // 多线程并发写会把 used_slot_num 推过 CHANNEL_SLOT_NUM，覆盖未读 slot。
  // 同向 channel 通常只有一个写进程，进程内 mutex 即可关闭该窗口。
  std::mutex local_write_mutex_;
};

}  // namespace ksana_llm
