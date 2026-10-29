/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "device/device_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

struct StagingBuffer {
  void* ptr = nullptr;
  size_t capacity = 0;
};

/**
 * @brief 自包含的 CUDA pinned memory buffer pool，用于 RDMA/TCP staging。
 *
 * 关键接口是 GetN(n, timeout_ms)：**一次性取 n 个，全有或全无**。
 * 逐个 TryGet 的问题是两个线程可能各拿到一半，然后都卡在等剩下的，互相等死；
 * GetN 在锁内等到 free 数量 >= n 才整批交付，等不到就超时返回空，
 * 调用方据此快速失败，不需要为了"防饿死"申请一个巨大的池子。
 */
class StagingBufferPool {
 public:
  StagingBufferPool(size_t block_count, size_t block_size)
      : block_size_(block_size), total_bytes_(block_count * block_size) {
    // 走设备抽象 HostAlloc 分配 pinned host memory，而非直接 cudaHostAlloc：
    // 后者在昆仑的 torch_xmlir context 上返回 cudaErrorNotSupported(801)。
    // HostAllocT<NVIDIA> 即 cudaHostAlloc(cudaHostAllocDefault)，NVIDIA 行为不变；
    // 昆仑走原生 xpu_host_alloc。详见 docs/kunlun/cuda_compat_memset.md。
    try {
      HostAlloc(&base_ptr_, total_bytes_);
    } catch (const std::exception& e) {
      KLLM_LOG_ERROR << "HostAlloc failed, block_count=" << block_count << " block_size=" << block_size
                     << " total_bytes=" << total_bytes_ << " err=" << e.what();
      throw std::runtime_error("StagingBufferPool: HostAlloc failed");
    }
    if (base_ptr_ == nullptr) {
      KLLM_LOG_ERROR << "HostAlloc returned null, block_count=" << block_count << " block_size=" << block_size
                     << " total_bytes=" << total_bytes_;
      throw std::runtime_error("StagingBufferPool: HostAlloc failed");
    }
    memset(base_ptr_, 0, total_bytes_);

    blocks_.resize(block_count);
    for (size_t i = 0; i < block_count; ++i) {
      blocks_[i].ptr = static_cast<char*>(base_ptr_) + i * block_size;
      blocks_[i].capacity = block_size;
      free_.push_back(&blocks_[i]);
    }
  }

  ~StagingBufferPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      closed_ = true;
    }
    cv_.notify_all();
    if (base_ptr_) {
      HostFree(base_ptr_);
    }
  }

  StagingBufferPool(const StagingBufferPool&) = delete;
  StagingBufferPool& operator=(const StagingBufferPool&) = delete;

  /**
   * @brief 一次性取 n 个 buffer：**全有或全无**。
   * @return n 个 buffer；超时/池子关闭/池子本身不足 n 个时返回空 vector（不持有任何 buffer）。
   * @note n 会被 clamp 到 BlockCount()，调用方可以放心传"本次想拉的块数"。
   */
  std::vector<StagingBuffer*> GetN(size_t n, int timeout_ms) {
    if (n == 0) {
      return {};
    }
    n = std::min(n, blocks_.size());
    const int64_t t0 = NowUs();
    std::unique_lock<std::mutex> lock(mu_);
    const bool ok = cv_.wait_for(lock, std::chrono::milliseconds(std::max(timeout_ms, 0)),
                                 [this, n] { return closed_ || free_.size() >= n; });
    if (!ok || closed_ || free_.size() < n) {
      batch_timeouts_.fetch_add(1, std::memory_order_relaxed);
      return {};
    }
    std::vector<StagingBuffer*> out(free_.begin(), free_.begin() + static_cast<ptrdiff_t>(n));
    free_.erase(free_.begin(), free_.begin() + static_cast<ptrdiff_t>(n));
    batch_gets_.fetch_add(1, std::memory_order_relaxed);
    batch_blocks_.fetch_add(n, std::memory_order_relaxed);
    // 先放锁再做统计，避免把原子操作塞进临界区、拖慢其它等待者。
    lock.unlock();
    const int64_t wait = NowUs() - t0;
    if (wait > 0) {
      RecordWait(wait);
    }
    return out;
  }

  /**
   * @brief 阻塞等待直到有可用 buffer 或 pool 被关闭。
   */
  StagingBuffer* Get() {
    gets_.fetch_add(1, std::memory_order_relaxed);
    const int64_t t0 = NowUs();
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] { return closed_ || !free_.empty(); });
    if (closed_ || free_.empty()) {
      return nullptr;
    }
    StagingBuffer* buf = free_.front();
    free_.pop_front();
    const int64_t wait = NowUs() - t0;
    if (wait > 0) {
      RecordWait(wait);
    }
    return buf;
  }

  /**
   * @brief 带超时的阻塞获取。超时返回 nullptr。
   */
  StagingBuffer* GetFor(int timeout_ms) {
    gets_.fetch_add(1, std::memory_order_relaxed);
    const int64_t t0 = NowUs();
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait_for(lock, std::chrono::milliseconds(std::max(timeout_ms, 0)),
                 [this] { return closed_ || !free_.empty(); });
    if (closed_ || free_.empty()) {
      return nullptr;
    }
    StagingBuffer* buf = free_.front();
    free_.pop_front();
    const int64_t wait = NowUs() - t0;
    if (wait > 0) {
      RecordWait(wait);
    }
    return buf;
  }

  /**
   * @brief 非阻塞获取：立即返回可用 buffer 或 nullptr。
   */
  StagingBuffer* TryGet() {
    try_gets_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(mu_);
    if (closed_ || free_.empty()) {
      try_get_fails_.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    StagingBuffer* buf = free_.front();
    free_.pop_front();
    return buf;
  }

  void Put(StagingBuffer* buf) {
    if (!buf) {
      return;
    }
    puts_.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(mu_);
      free_.push_back(buf);
    }
    cv_.notify_all();
  }

  void PutN(const std::vector<StagingBuffer*>& bufs) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto* b : bufs) {
        if (b != nullptr) {
          free_.push_back(b);
          puts_.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
    cv_.notify_all();
  }

  void* BasePtr() const { return base_ptr_; }
  size_t TotalBytes() const { return total_bytes_; }
  size_t BlockCount() const { return blocks_.size(); }
  size_t BlockSize() const { return block_size_; }

  size_t FreeCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return free_.size();
  }

  uint64_t Gets() const { return gets_.load(std::memory_order_relaxed); }
  uint64_t GetsWithWait() const { return waits_.load(std::memory_order_relaxed); }
  uint64_t WaitUsTotal() const { return wait_us_total_.load(std::memory_order_relaxed); }
  uint64_t MaxWaitUs() const { return max_wait_us_.load(std::memory_order_relaxed); }
  uint64_t TryGets() const { return try_gets_.load(std::memory_order_relaxed); }
  uint64_t TryGetFails() const { return try_get_fails_.load(std::memory_order_relaxed); }
  uint64_t Puts() const { return puts_.load(std::memory_order_relaxed); }
  uint64_t BatchGets() const { return batch_gets_.load(std::memory_order_relaxed); }
  uint64_t BatchBlocks() const { return batch_blocks_.load(std::memory_order_relaxed); }
  uint64_t BatchTimeouts() const { return batch_timeouts_.load(std::memory_order_relaxed); }

 private:
  static int64_t NowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  void RecordWait(int64_t wait_us) {
    waits_.fetch_add(1, std::memory_order_relaxed);
    wait_us_total_.fetch_add(static_cast<uint64_t>(wait_us), std::memory_order_relaxed);
    uint64_t cur = max_wait_us_.load(std::memory_order_relaxed);
    while (static_cast<uint64_t>(wait_us) > cur &&
           !max_wait_us_.compare_exchange_weak(cur, static_cast<uint64_t>(wait_us), std::memory_order_relaxed)) {
    }
  }

  size_t block_size_;
  size_t total_bytes_;
  void* base_ptr_ = nullptr;
  std::vector<StagingBuffer> blocks_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<StagingBuffer*> free_;
  bool closed_ = false;

  std::atomic<uint64_t> gets_{0};
  std::atomic<uint64_t> waits_{0};
  std::atomic<uint64_t> wait_us_total_{0};
  std::atomic<uint64_t> max_wait_us_{0};
  std::atomic<uint64_t> try_gets_{0};
  std::atomic<uint64_t> try_get_fails_{0};
  std::atomic<uint64_t> puts_{0};
  std::atomic<uint64_t> batch_gets_{0};
  std::atomic<uint64_t> batch_blocks_{0};
  std::atomic<uint64_t> batch_timeouts_{0};
};

}  // namespace ksana_llm
