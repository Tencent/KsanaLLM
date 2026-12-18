/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "runtime/threadpool.h"

#include <time.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "test.h"

namespace ksana_llm {

// 作用域内临时设置环境变量并在析构时恢复原值，避免单测间互相污染。
class ScopedEnvVar {
 public:
  // 构造时保存旧值并写入新值（nullptr 表示取消设置）。
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* existing = std::getenv(name);
    if (existing != nullptr) {
      had_old_ = true;
      old_value_ = existing;
    }
    if (value != nullptr) {
      setenv(name_.c_str(), value, 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  // 析构时恢复构造前的环境变量状态。
  ~ScopedEnvVar() {
    if (had_old_) {
      setenv(name_.c_str(), old_value_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

TEST(ThreadPool, ThreadPoolTest) {
  ThreadPool threadpool(10);
  threadpool.Start();

  // calc 0 + 1 + 2 + 3 + 4, expect 10
  time_t begin = time(NULL);
  std::vector<std::future<int>> results;
  for (int i = 0; i < 5; ++i) {
    results.push_back(threadpool.Submit([=]() -> int {
      std::this_thread::sleep_for(std::chrono::seconds(i));
      return i;
    }));
  }
  time_t end = time(NULL);

  int sum = 0;
  for (auto&& t : results) {
    int ret = t.get();
    sum += ret;
  }

  EXPECT_LT(end - begin, 5);
  EXPECT_EQ(sum, 10);

  threadpool.Stop();
}

TEST(ThreadPool, WaitForTimeoutEmptyQueueDoesNotCrashAndExecutesLaterTasks) {
  ScopedEnvVar clear_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", nullptr);
  ThreadPool pool(4, 10);
  EXPECT_EQ(pool.WaitTimeoutMs(), 10);
  pool.Start();

  // 等待若干个 wait_for 超时周期，验证空队列超时不会误唤醒或崩溃。
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(pool.Idle(), 4);
  EXPECT_EQ(pool.QueueSize(), 0u);

  std::vector<std::future<int>> futures;
  for (int i = 0; i < 16; ++i) {
    futures.push_back(pool.Submit([i]() { return i * 2; }));
  }
  int total = 0;
  for (auto& fut : futures) {
    total += fut.get();
  }
  EXPECT_EQ(total, 240);

  pool.Stop();
}

TEST(ThreadPool, NonPositiveTimeoutUsesInfiniteWaitAndStopsCleanly) {
  ScopedEnvVar clear_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", nullptr);
  ThreadPool zero_pool(2, 0);
  EXPECT_EQ(zero_pool.WaitTimeoutMs(), 0);
  zero_pool.Start();
  auto f1 = zero_pool.Submit([]() { return 42; });
  EXPECT_EQ(f1.get(), 42);
  zero_pool.Stop();

  ThreadPool neg_pool(2, -10);
  EXPECT_EQ(neg_pool.WaitTimeoutMs(), -10);
  neg_pool.Start();
  auto f2 = neg_pool.Submit([]() { return 7; });
  EXPECT_EQ(f2.get(), 7);
  neg_pool.Stop();
}

TEST(ThreadPool, EnvVarOverridesWaitTimeoutAndRejectsInvalidValues) {
  {
    ScopedEnvVar clear_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", nullptr);
    ThreadPool default_pool(2);
    EXPECT_EQ(default_pool.WaitTimeoutMs(), 200);
    ThreadPool custom_pool(2, 20);
    EXPECT_EQ(custom_pool.WaitTimeoutMs(), 20);
  }
  {
    ScopedEnvVar override_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", "35");
    ThreadPool default_pool(2);
    ThreadPool custom_pool(2, 20);
    EXPECT_EQ(default_pool.WaitTimeoutMs(), 35);
    EXPECT_EQ(custom_pool.WaitTimeoutMs(), 35);
  }
  {
    ScopedEnvVar zero_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", "0");
    ThreadPool pool(2, 20);
    EXPECT_EQ(pool.WaitTimeoutMs(), 0);
    pool.Start();
    EXPECT_EQ(pool.Submit([]() { return 99; }).get(), 99);
    pool.Stop();
  }
  {
    ScopedEnvVar bad_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", "invalid_123");
    ThreadPool pool(2, 20);
    EXPECT_EQ(pool.WaitTimeoutMs(), 20);
  }
}

TEST(ThreadPool, HighFrequencyShortBatchesCompleteWithoutDeadlock) {
  ScopedEnvVar clear_env("KLLM_THREADPOOL_WAIT_TIMEOUT_MS", nullptr);
  constexpr size_t kWorkers = 4;
  constexpr int kBatches = 20000;
  ThreadPool pool(kWorkers, 5);
  pool.Start();

  std::atomic<int64_t> counter{0};
  for (int b = 0; b < kBatches; ++b) {
    std::vector<std::future<void>> futs;
    futs.reserve(kWorkers);
    for (size_t w = 0; w < kWorkers; ++w) {
      futs.push_back(pool.Submit([&counter]() { counter.fetch_add(1, std::memory_order_relaxed); }));
    }
    for (auto& fut : futs) {
      fut.get();
    }
  }
  EXPECT_EQ(counter.load(), static_cast<int64_t>(kBatches) * static_cast<int64_t>(kWorkers));
  pool.Stop();
}

}  // namespace ksana_llm
