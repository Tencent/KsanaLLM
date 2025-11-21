/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/core/ipc_process_channel.h"

#include <pthread.h>

namespace ksana_llm {

IpcProcessChannel::IpcProcessChannel(uint8_t* meta_ptr, uint8_t* data_ptr, size_t executor_num, int executor_id,
                                     bool is_broadcast, bool is_engine) {
  meta_ptr_ = reinterpret_cast<SharedData*>(meta_ptr);
  data_ptr_ = data_ptr;

  executor_id_ = executor_id;
  executor_num_ = executor_num;
  is_broadcast_ = is_broadcast;

  if (executor_num_ >= 64) {
    throw std::runtime_error(fmt::format("Support at most 64 executors, got {}.", executor_num_));
  }

  is_engine_ = is_engine;
  if (is_broadcast_) {
    broadcast_checkall_flag_ = pow(2, executor_num_) - 1;
    if (!is_engine_) {
      broadcast_executor_flag_ = pow(2, executor_id_);
    }
  }

  if (is_engine_) {
    // Inplace construction.
    new (meta_ptr_) SharedData();
    meta_ptr_->used_slot_num = 0;
    meta_ptr_->stopped.store(false, std::memory_order_relaxed);
    meta_ptr_->read_waiting_num = 0;
    meta_ptr_->write_waiting_num = 0;
    meta_ptr_->broadcast_flag = 0;
    meta_ptr_->read_offset = 0;
    meta_ptr_->write_offset = 0;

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
    if (pthread_cond_init(&meta_ptr_->read_cond, &cond_attr) != 0 ||
        pthread_cond_init(&meta_ptr_->write_cond, &cond_attr) != 0) {
      KLLM_THROW("Create process channel failed, pthread_cond_init error.");
    }

    pthread_mutexattr_destroy(&mutex_attr);
    pthread_condattr_destroy(&cond_attr);
  }
}

bool IpcProcessChannel::WaitWritableAndLock() {
  Lock();

  meta_ptr_->write_waiting_num++;
  while (meta_ptr_->used_slot_num >= CHANNEL_SLOT_NUM && !meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    pthread_cond_wait(&meta_ptr_->write_cond, &meta_ptr_->mutex);
  }

  if (meta_ptr_->stopped.load(std::memory_order_acquire)) {
    Unlock();
    return false;
  }

  Unlock();
  pthread_rwlock_wrlock(&meta_ptr_->rwlock);

  // Note: the lock is not released.
  return true;
}

bool IpcProcessChannel::WaitReadableAndLock() {
  Lock();

  meta_ptr_->read_waiting_num++;
  while ((meta_ptr_->used_slot_num <= 0 ||
          (is_broadcast_ && (meta_ptr_->broadcast_flag & broadcast_executor_flag_) != 0)) &&
         !meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    pthread_cond_wait(&meta_ptr_->read_cond, &meta_ptr_->mutex);
  }

  if (meta_ptr_->stopped.load(std::memory_order_acquire)) {
    meta_ptr_->read_waiting_num--;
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
  if (meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    meta_ptr_->write_waiting_num--;
    Unlock();
    pthread_rwlock_unlock(&meta_ptr_->rwlock);
    return false;
  }

  meta_ptr_->used_slot_num++;

  // advance write offset.
  if (++meta_ptr_->write_offset == CHANNEL_SLOT_NUM) {
    meta_ptr_->write_offset = 0;
  }

  // Notify reader.
  if (meta_ptr_->read_waiting_num > 0) {
    if (is_broadcast_) {
      pthread_cond_broadcast(&meta_ptr_->read_cond);
    } else {
      pthread_cond_signal(&meta_ptr_->read_cond);
    }
  }

  meta_ptr_->write_waiting_num--;
  Unlock();
  pthread_rwlock_unlock(&meta_ptr_->rwlock);
  return true;
}

bool IpcProcessChannel::ReadAndUnlock() {
  Lock();

  // The caller must hold the lock
  if (meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    meta_ptr_->read_waiting_num--;
    Unlock();
    pthread_rwlock_unlock(&meta_ptr_->rwlock);
    return false;
  }

  if (is_broadcast_) {
    meta_ptr_->broadcast_flag |= broadcast_executor_flag_;
    if (meta_ptr_->broadcast_flag != broadcast_checkall_flag_) {
      meta_ptr_->read_waiting_num--;
      Unlock();
      pthread_rwlock_unlock(&meta_ptr_->rwlock);
      return true;
    }
  }

  meta_ptr_->used_slot_num--;

  // Reset broadcast flag if needed.
  if (is_broadcast_) {
    meta_ptr_->broadcast_flag = 0;
  }

  // advance read offset.
  if (++meta_ptr_->read_offset == CHANNEL_SLOT_NUM) {
    meta_ptr_->read_offset = 0;
  }

  // Notify writer.
  if (meta_ptr_->write_waiting_num > 0) {
    pthread_cond_signal(&meta_ptr_->write_cond);
  }

  meta_ptr_->read_waiting_num--;
  Unlock();
  pthread_rwlock_unlock(&meta_ptr_->rwlock);
  return true;
}

void* IpcProcessChannel::GetWritePtr() { return data_ptr_ + (meta_ptr_->write_offset * CHANNEL_DATA_SIZE); }

void* IpcProcessChannel::GetReadPtr() { return data_ptr_ + (meta_ptr_->read_offset * CHANNEL_DATA_SIZE); }

void IpcProcessChannel::Stop() {
  // Wake up all blocking waiting.
  Lock();
  meta_ptr_->stopped = true;
  if (is_broadcast_) {
    pthread_cond_broadcast(&meta_ptr_->read_cond);
  } else {
    pthread_cond_signal(&meta_ptr_->read_cond);
  }
  pthread_cond_signal(&meta_ptr_->write_cond);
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
