/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <math.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "utils/logger.h"

namespace ksana_llm {

// 线程池，通过可配置的 wait_for 超时重检与锁内唤醒规避 glibc 条件变量丢唤醒缺陷。
class ThreadPool {
 public:
  using Task = std::function<void()>;

  // 默认每次 wait_for 超时 200ms；<= 0 时退化为无限等待 cv_.wait。
  // 运行期可通过环境变量 KLLM_THREADPOOL_WAIT_TIMEOUT_MS 覆盖默认值。
  explicit ThreadPool(size_t size, int64_t wait_timeout_ms = 200)
      : idle_(0), stopped_(false), size_(size), wait_timeout_ms_(ResolveWaitTimeoutMs(wait_timeout_ms)) {}

  ~ThreadPool() {}

  // 返回当前空闲工作线程数。
  int Idle() { return idle_; }

  // 返回生效的条件变量等待超时（毫秒），<= 0 表示无限等待。
  int64_t WaitTimeoutMs() const { return wait_timeout_ms_; }

  // 在锁内标记停止并唤醒全部工作线程，随后等待所有线程退出。
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(this->mutex_);
      stopped_.store(true);
      cv_.notify_all();
    }
    for (std::thread& thread : pool_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

  // 启动工作线程；wait_timeout_ms_ > 0 时定时超时重检任务队列，防止丢唤醒永久挂起。
  void Start() {
    idle_ = size_ < 1 ? 1 : size_;
    stopped_.store(false);
    for (size_ = 0; size_ < idle_; ++size_) {
      pool_.emplace_back([this] {
        while (!this->stopped_) {
          std::function<void()> task;
          {
            std::unique_lock<std::mutex> lock{this->mutex_};
            auto pred = [this] { return this->stopped_.load() || !this->tasks_.empty(); };
            if (this->wait_timeout_ms_ > 0) {
              if (!this->cv_.wait_for(lock, std::chrono::milliseconds(this->wait_timeout_ms_), pred)) {
                continue;
              }
            } else {
              this->cv_.wait(lock, pred);
            }
            if (this->stopped_ && this->tasks_.empty()) {
              return;
            }
            task = std::move(this->tasks_.front());
            this->tasks_.pop();
          }
          idle_--;
          task();
          idle_++;
        }
      });
    }
  }

  // 提交异步任务并在锁内唤醒一个工作线程，缩小条件变量组切换竞态窗口。
  template <class Fun, class... Args>
  auto Submit(Fun&& f, Args&&... args) -> std::future<decltype(f(args...))> {
    if (stopped_.load()) {
      KLLM_THROW("Submit on stopped threadpool.");
    }

    using RetType = decltype(f(args...));
    auto task =
        std::make_shared<std::packaged_task<RetType()>>(std::bind(std::forward<Fun>(f), std::forward<Args>(args)...));
    std::future<RetType> future = task->get_future();
    {
      std::lock_guard<std::mutex> lock{mutex_};
      tasks_.emplace([task]() { (*task)(); });
      cv_.notify_one();
    }
    return future;
  }

  size_t Size() { return size_; }

  // 排队中（尚未被工作线程取走）的任务数。仅用于统计/观测，热路径不要调用。
  size_t QueueSize() {
    std::lock_guard<std::mutex> lock(mutex_);
    return tasks_.size();
  }

 private:
  // 解析运行期环境变量覆盖的等待超时；非法值打印告警并回退默认值。
  static int64_t ResolveWaitTimeoutMs(int64_t default_timeout_ms) {
    const char* env_val = std::getenv("KLLM_THREADPOOL_WAIT_TIMEOUT_MS");
    if (env_val == nullptr || env_val[0] == '\0') {
      return default_timeout_ms;
    }
    char* end_ptr = nullptr;
    errno = 0;
    const int64_t parsed = static_cast<int64_t>(std::strtoll(env_val, &end_ptr, 10));
    if (errno == ERANGE || end_ptr == env_val || *end_ptr != '\0') {
      KLLM_LOG_WARNING << "Invalid KLLM_THREADPOOL_WAIT_TIMEOUT_MS='" << env_val
                       << "', using default=" << default_timeout_ms << "ms";
      return default_timeout_ms;
    }
    return parsed;
  }

  std::condition_variable cv_;
  std::mutex mutex_;

  std::atomic<size_t> idle_;
  std::atomic<bool> stopped_;

  std::vector<std::thread> pool_;
  std::queue<Task> tasks_;

  size_t size_;
  int64_t wait_timeout_ms_;
};

}  // namespace ksana_llm
