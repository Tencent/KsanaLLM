/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/ipc_process_channel.h"

namespace ksana_llm {

IpcProcessChannel::IpcProcessChannel(void* meta_ptr, void* data_ptr, bool create_ipc_resource) {
  meta_ptr_ = reinterpret_cast<SharedData*>(meta_ptr);
  data_ptr_ = data_ptr;
  create_ipc_resource_ = create_ipc_resource;

  if (create_ipc_resource_) {
    // Inplace construction.
    new (meta_ptr_) SharedData();
    meta_ptr_->item_num = 0;
    meta_ptr_->stopped.store(false, std::memory_order_relaxed);
    meta_ptr_->read_waiting_num = 0;
    meta_ptr_->write_waiting_num = 0;

    // ipc mutex.
    pthread_mutexattr_t mutex_attr;
    pthread_mutexattr_init(&mutex_attr);
    pthread_mutexattr_setpshared(&mutex_attr, PTHREAD_PROCESS_SHARED);

    if (pthread_mutex_init(&meta_ptr_->mutex, &mutex_attr) != 0) {
      KLLM_THROW("Create process channel failed, pthread_mutex_init error.");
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
  while (meta_ptr_->item_num > 0 && !meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    pthread_cond_wait(&meta_ptr_->write_cond, &meta_ptr_->mutex);
  }

  if (meta_ptr_->stopped.load(std::memory_order_acquire)) {
    Unlock();
    return false;
  }

  // Note: the lock is not released.
  return true;
}

bool IpcProcessChannel::WaitReadableAndLock() {
  Lock();

  meta_ptr_->read_waiting_num++;
  while (meta_ptr_->item_num <= 0 && !meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    pthread_cond_wait(&meta_ptr_->read_cond, &meta_ptr_->mutex);
  }

  if (meta_ptr_->stopped.load(std::memory_order_acquire)) {
    meta_ptr_->read_waiting_num--;
    Unlock();
    return false;
  }

  // Note: the lock is not released.
  return true;
}

bool IpcProcessChannel::WriteAndUnlock() {
  // The caller must hold the lock
  if (meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    meta_ptr_->write_waiting_num--;
    Unlock();
    return false;
  }

  meta_ptr_->item_num++;

  // Notify reader.
  if (meta_ptr_->read_waiting_num > 0) {
    pthread_cond_signal(&meta_ptr_->read_cond);
  }

  meta_ptr_->write_waiting_num--;
  Unlock();
  return true;
}

bool IpcProcessChannel::ReadAndUnlock() {
  // The caller must hold the lock
  if (meta_ptr_->stopped.load(std::memory_order_relaxed)) {
    meta_ptr_->read_waiting_num--;
    Unlock();
    return false;
  }

  meta_ptr_->item_num--;

  // Notify writer.
  if (meta_ptr_->write_waiting_num > 0) {
    pthread_cond_signal(&meta_ptr_->write_cond);
  }

  meta_ptr_->read_waiting_num--;
  Unlock();
  return true;
}

void* IpcProcessChannel::GetDataPtr() { return data_ptr_; }

void IpcProcessChannel::Stop() {
  // Wake up all blocking waiting.
  Lock();
  meta_ptr_->stopped = true;
  pthread_cond_signal(&meta_ptr_->read_cond);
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
