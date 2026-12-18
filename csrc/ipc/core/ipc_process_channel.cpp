/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/core/ipc_process_channel.h"

#include <errno.h>
#include <pthread.h>
#include <time.h>

#include <cstdint>
#include <mutex>

#include "utils/logger.h"

namespace ksana_llm {

// 计算相对 CLOCK_MONOTONIC 当前时刻偏移 timeout_ms 的绝对截止时间。
static struct timespec MakeMonotonicDeadline(int64_t timeout_ms) {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  const int64_t sec_add = timeout_ms / 1000;
  const int64_t nsec_add = (timeout_ms % 1000) * 1000000LL;
  ts.tv_sec += sec_add;
  ts.tv_nsec += nsec_add;
  if (ts.tv_nsec >= 1000000000LL) {
    ts.tv_sec += ts.tv_nsec / 1000000000LL;
    ts.tv_nsec %= 1000000000LL;
  }
  return ts;
}

// 判断 CLOCK_MONOTONIC 当前时间是否已超过截止时间。
static bool IsMonotonicDeadlineExpired(const struct timespec& deadline) {
  struct timespec now {};
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (now.tv_sec > deadline.tv_sec) || (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec);
}

IpcProcessChannel::IpcProcessChannel(uint8_t* meta_ptr, uint8_t* data_ptr, size_t executor_num, int executor_id,
                                     bool is_broadcast, bool is_engine, int64_t write_timeout_ms) {
  meta_ptr_ = reinterpret_cast<SharedData*>(meta_ptr);
  data_ptr_ = data_ptr;

  is_engine_ = is_engine;
  executor_id_ = executor_id;
  executor_num_ = executor_num;
  is_broadcast_ = is_broadcast;
  write_timeout_ms_ = write_timeout_ms;
  read_finished_flags_.resize(executor_num_, 2);
  write_finished_flags_.resize(executor_num_, 1);

  if (executor_num_ >= 64) {
    throw std::runtime_error(fmt::format("Support at most 64 executors, got {}.", executor_num_));
  }

  if (!is_engine_ && (executor_id_ < 0 || executor_id_ >= executor_num_)) {
    throw std::runtime_error(fmt::format("Invalid executor_id: {}", executor_id_));
  }

  if (is_engine_) {
    // Inplace construction.
    new (meta_ptr_) SharedData();
    memset(meta_ptr_->read_offset, 0, MAX_EXECUTOR_NUM * sizeof(int));
    memset(meta_ptr_->slot_read_write_flags, 0, CHANNEL_SLOT_NUM * MAX_EXECUTOR_NUM * sizeof(int));

    // ipc mutex.
    pthread_mutexattr_t mutex_attr;
    pthread_mutexattr_init(&mutex_attr);
    pthread_mutexattr_setpshared(&mutex_attr, PTHREAD_PROCESS_SHARED);
    if (pthread_mutex_init(&meta_ptr_->mutex, &mutex_attr) != 0) {
      KLLM_THROW("Create process channel failed, pthread_mutex_init error.");
    }

    // ipc rwlock
    pthread_rwlockattr_t rwlock_attr;
    pthread_rwlockattr_init(&rwlock_attr);
    pthread_rwlockattr_setpshared(&rwlock_attr, PTHREAD_PROCESS_SHARED);
    if (pthread_rwlock_init(&meta_ptr_->rwlock, &rwlock_attr) != 0) {
      KLLM_THROW("Create process channel failed, pthread_rwlock_init error.");
    }

    // ipc condition variable.
    pthread_condattr_t cond_attr;
    pthread_condattr_init(&cond_attr);
    pthread_condattr_setpshared(&cond_attr, PTHREAD_PROCESS_SHARED);
    if (pthread_condattr_setclock(&cond_attr, CLOCK_MONOTONIC) != 0) {
      KLLM_THROW("Create process channel failed, pthread_condattr_setclock error.");
    }
    if (pthread_cond_init(&meta_ptr_->read_cond, &cond_attr) != 0 ||
        pthread_cond_init(&meta_ptr_->write_cond, &cond_attr) != 0) {
      KLLM_THROW("Create process channel failed, pthread_cond_init error.");
    }

    pthread_mutexattr_destroy(&mutex_attr);
    pthread_rwlockattr_destroy(&rwlock_attr);
    pthread_condattr_destroy(&cond_attr);
  }
}

// Shared synchronization objects belong to the shared-memory segment.
// A local channel's destruction does not imply that all peers have detached.
IpcProcessChannel::~IpcProcessChannel() = default;

// stopped 位于共享内存；用原子内建函数读写，避免 volatile 不提供内存序导致的误判。
static bool LoadSharedStopped(const volatile bool* stopped) {
  return __atomic_load_n(const_cast<const bool*>(stopped), __ATOMIC_RELAXED);
}

static void StoreSharedStopped(volatile bool* stopped, bool value) {
  __atomic_store_n(const_cast<bool*>(stopped), value, __ATOMIC_RELAXED);
}

bool IpcProcessChannel::IsStopped() const { return meta_ptr_ != nullptr && LoadSharedStopped(&meta_ptr_->stopped); }

bool IpcProcessChannel::CheckSlotReadFinish(int slot_id) {
  return !memcmp(meta_ptr_->slot_read_write_flags[slot_id], read_finished_flags_.data(), executor_num_ * sizeof(int));
}

bool IpcProcessChannel::CheckSlotReadable(int slot_id) {
  return meta_ptr_->slot_read_write_flags[slot_id][executor_id_] == 1;
}

void IpcProcessChannel::SetSlotWriteFinish(int slot_id) {
  memcpy(meta_ptr_->slot_read_write_flags[slot_id], write_finished_flags_.data(), executor_num_ * sizeof(int));
}

void IpcProcessChannel::SetSlotReadFinish(int slot_id) { meta_ptr_->slot_read_write_flags[slot_id][executor_id_] = 2; }

// 持有 local_write_mutex_ 并等待共享槽位可写；超时或通道停止时必须成对释放共享 mutex 与 local_write_mutex_。
bool IpcProcessChannel::WaitWritableAndLock() {
  const int64_t timeout_ms = write_timeout_ms_;
  write_fail_reason_ = WriteFailReason::kNone;

  // 先拿进程内写锁，再计算截止时间：排队等锁的时间不应计入"槽位无进展"的超时预算。
  std::unique_lock<std::mutex> write_lock(local_write_mutex_);

  struct timespec abs_deadline {};
  if (timeout_ms > 0) {
    abs_deadline = MakeMonotonicDeadline(timeout_ms);
  }

  // Loop because predicate must be re-validated after we own the rwlock:
  // multiple writers can pass the `used_slot_num < CHANNEL_SLOT_NUM` check
  // while holding the mutex, all release the mutex, then serialize on the
  // rwlock. Without a re-check the trailing writers will write into already-
  // occupied slots and over-fill the ring (observed: seq 155648 lost,
  // seq 155392 read twice on Engine2Executor[2] under concurrent BatchSwap).
  while (true) {
    Lock();
    // If in broadcast mode, wait util all executor finish reading.
    while (meta_ptr_->used_slot_num >= CHANNEL_SLOT_NUM && !LoadSharedStopped(&meta_ptr_->stopped)) {
      if (timeout_ms > 0) {
        const int rc = pthread_cond_timedwait(&meta_ptr_->write_cond, &meta_ptr_->mutex, &abs_deadline);
        if (rc == ETIMEDOUT) {
          write_fail_reason_ = WriteFailReason::kTimeout;
          break;
        }
        if (rc != 0 && rc != EINTR) {
          // 参数/编程错误（EINVAL/EPERM 等）不得与"写超时"混为一谈，否则会被误判为 worker 失联。
          write_fail_reason_ = WriteFailReason::kError;
          KLLM_LOG_ERROR << "pthread_cond_timedwait failed, rc=" << rc << ", executor_id=" << executor_id_;
          break;
        }
      } else {
        pthread_cond_wait(&meta_ptr_->write_cond, &meta_ptr_->mutex);
      }
    }
    if (LoadSharedStopped(&meta_ptr_->stopped)) {
      write_fail_reason_ = WriteFailReason::kStopped;
      Unlock();
      return false;
    }
    if (meta_ptr_->used_slot_num >= CHANNEL_SLOT_NUM) {
      if (write_fail_reason_ == WriteFailReason::kTimeout) {
        KLLM_LOG_ERROR << "timed out after " << timeout_ms << " ms waiting for writable slot, executor_id="
                       << executor_id_ << ", is_broadcast=" << is_broadcast_
                       << ", used_slot_num=" << meta_ptr_->used_slot_num << ", write_offset=" << meta_ptr_->write_offset
                       << FormatUnreadRanksLocked();
      } else if (write_fail_reason_ == WriteFailReason::kError) {
        KLLM_LOG_ERROR << "abort waiting for writable slot due to cond wait error, executor_id=" << executor_id_
                       << ", is_broadcast=" << is_broadcast_
                       << ", used_slot_num=" << meta_ptr_->used_slot_num;
      }
      Unlock();
      return false;
    }
    Unlock();

    if (pthread_rwlock_wrlock(&meta_ptr_->rwlock) != 0) {
      KLLM_THROW("WaitWritableAndLock error, pthread_rwlock_wrlock failed.");
    }

    // Re-check predicate under mutex while holding wrlock to close the
    // TOCTOU window. Lock order mutex→rwlock is consistent with
    // WriteAndUnlock / ReadAndUnlock (rwlock-held → take mutex).
    Lock();
    if (meta_ptr_->used_slot_num < CHANNEL_SLOT_NUM && !LoadSharedStopped(&meta_ptr_->stopped)) {
      Unlock();
      // Note: rwlock + local_write_mutex_ 仍由 WriteAndUnlock 释放。
      write_lock.release();
      return true;
    }
    bool was_stopped = LoadSharedStopped(&meta_ptr_->stopped);
    Unlock();
    pthread_rwlock_unlock(&meta_ptr_->rwlock);
    if (was_stopped) {
      write_fail_reason_ = WriteFailReason::kStopped;
      return false;
    }
    if (timeout_ms > 0 && IsMonotonicDeadlineExpired(abs_deadline)) {
      write_fail_reason_ = WriteFailReason::kTimeout;
      KLLM_LOG_ERROR << "timed out on rwlock re-check, timeout_ms=" << timeout_ms
                     << ", executor_id=" << executor_id_ << ", is_broadcast=" << is_broadcast_;
      return false;
    }
    // Predicate no longer holds; loop to wait on write_cond again.
  }
}

// 广播通道超时时，列出还没读完当前槽位的 rank，便于定位是哪个 executor 卡住。
std::string IpcProcessChannel::FormatUnreadRanksLocked() const {
  if (!is_broadcast_) {
    return "";
  }
  const int slot_id = (meta_ptr_->write_offset + CHANNEL_SLOT_NUM) % CHANNEL_SLOT_NUM;
  std::string ranks;
  for (size_t rank = 0; rank < executor_num_; ++rank) {
    if (meta_ptr_->slot_read_write_flags[slot_id][rank] == 1) {
      if (!ranks.empty()) {
        ranks += ",";
      }
      ranks += std::to_string(rank);
    }
  }
  return ", unread_ranks=[" + ranks + "]";
}

bool IpcProcessChannel::WaitReadableAndLock() {
  Lock();

  while (
      (meta_ptr_->used_slot_num <= 0 || (is_broadcast_ && !CheckSlotReadable(meta_ptr_->read_offset[executor_id_]))) &&
      !LoadSharedStopped(&meta_ptr_->stopped)) {
    pthread_cond_wait(&meta_ptr_->read_cond, &meta_ptr_->mutex);
  }

  if (LoadSharedStopped(&meta_ptr_->stopped)) {
    Unlock();
    return false;
  }

  Unlock();
  pthread_rwlock_rdlock(&meta_ptr_->rwlock);

  // Note: the lock is not released.
  return true;
}

bool IpcProcessChannel::WriteAndUnlock() {
  Lock();

  // The caller must hold the lock
  if (LoadSharedStopped(&meta_ptr_->stopped)) {
    Unlock();
    pthread_rwlock_unlock(&meta_ptr_->rwlock);
    local_write_mutex_.unlock();
    return false;
  }

  SetSlotWriteFinish(meta_ptr_->write_offset);
  meta_ptr_->used_slot_num++;

  // advance write offset.
  if (++meta_ptr_->write_offset == CHANNEL_SLOT_NUM) {
    meta_ptr_->write_offset = 0;
  }

  // Notify reader.
  if (is_broadcast_) {
    pthread_cond_broadcast(&meta_ptr_->read_cond);
  } else {
    pthread_cond_signal(&meta_ptr_->read_cond);
  }

  Unlock();
  pthread_rwlock_unlock(&meta_ptr_->rwlock);
  local_write_mutex_.unlock();
  return true;
}

bool IpcProcessChannel::ReadAndUnlock() {
  Lock();

  // The caller must hold the lock
  if (LoadSharedStopped(&meta_ptr_->stopped)) {
    Unlock();
    pthread_rwlock_unlock(&meta_ptr_->rwlock);
    return false;
  }

  // advance read offset.
  int current_read_slot = meta_ptr_->read_offset[executor_id_];
  if (++meta_ptr_->read_offset[executor_id_] == CHANNEL_SLOT_NUM) {
    meta_ptr_->read_offset[executor_id_] = 0;
  }

  if (is_broadcast_) {
    SetSlotReadFinish(current_read_slot);
    if (!CheckSlotReadFinish(current_read_slot)) {
      Unlock();
      pthread_rwlock_unlock(&meta_ptr_->rwlock);
      return true;
    }
  }

  meta_ptr_->used_slot_num--;

  // Notify writer.
  pthread_cond_signal(&meta_ptr_->write_cond);

  Unlock();
  pthread_rwlock_unlock(&meta_ptr_->rwlock);
  return true;
}

void* IpcProcessChannel::GetWritePtr() { return data_ptr_ + (meta_ptr_->write_offset * CHANNEL_DATA_SIZE); }

void* IpcProcessChannel::GetReadPtr() { return data_ptr_ + (meta_ptr_->read_offset[executor_id_] * CHANNEL_DATA_SIZE); }

void IpcProcessChannel::Stop() {
  // Wake up all blocking waiting.
  Lock();
  StoreSharedStopped(&meta_ptr_->stopped, true);
  // Notify readers and writers waiting on the shared condition variables.
  pthread_cond_broadcast(&meta_ptr_->read_cond);
  pthread_cond_broadcast(&meta_ptr_->write_cond);
  Unlock();
}

void IpcProcessChannel::Lock() {
  if (pthread_mutex_lock(&meta_ptr_->mutex) != 0) {
    KLLM_THROW("Process channel Lock failed, pthread_mutex_lock error.");
  }
}

void IpcProcessChannel::Unlock() {
  if (pthread_mutex_unlock(&meta_ptr_->mutex) != 0) {
    KLLM_THROW("Process channel Unlock failed, pthread_mutex_unlock error.");
  }
}

}  // namespace ksana_llm
