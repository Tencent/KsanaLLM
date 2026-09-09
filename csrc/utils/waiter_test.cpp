/* Copyright 2021 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "executor/model_runner.h"
#include "test.h"
#include "utils/waiter.h"

namespace ksana_llm {

TEST(WaiterTest, Waiter) {
  std::vector<std::thread> threads;
  int total_threads = 50;
  std::atomic<int> cnt{0};
  Waiter w(total_threads);
  for (int i = 0; i < total_threads; ++i) {
    threads.emplace_back([&w, &cnt]() {
      ++cnt;
      w.Wait();
      EXPECT_EQ(cnt, 0) << "Should never happen, Debug!";
    });
  }
  while (cnt < total_threads) {
  }

  for (int i = 0; i < total_threads; ++i) {
    --cnt;
    w.Notify();
  }

  for (auto& t : threads) {
    t.join();
  }
  EXPECT_EQ(cnt, 0) << "Should never happen, Debug!";
}

TEST(WaiterTest, AtomicCounter) {
  std::vector<std::thread> threads;
  int total_threads = 30;
  std::atomic<int> cnt{0};
  AtomicCounter w(total_threads);
  for (int i = 0; i < total_threads; ++i) {
    threads.emplace_back([&w, &cnt]() {
      if (w.DecAndIsZero()) ++cnt;
    });
  }

  for (auto& t : threads) {
    t.join();
  }
  EXPECT_TRUE(w.IsZero());
  EXPECT_EQ(cnt, 1);
}

TEST(WaiterTest, StopWakesWaiter) {
  Waiter waiter(1);
  std::atomic<bool> wait_result{true};
  std::thread thread([&waiter, &wait_result]() { wait_result.store(waiter.Wait()); });

  waiter.Stop();
  thread.join();

  EXPECT_FALSE(wait_result.load());
}

TEST(ModelRunnerStopTest, WakesTrackedHiddenRecvWaiter) {
  ModelRunner runner(std::make_shared<Context>());
  auto waiter = std::make_shared<Waiter>(1);
  runner.TrackHiddenRecvWaiter(waiter);
  std::atomic<bool> wait_result{true};
  std::thread thread([&waiter, &wait_result]() { wait_result.store(waiter->Wait()); });

  const Status stop_status = runner.Stop();
  thread.join();

  ASSERT_TRUE(stop_status.OK());
  EXPECT_FALSE(wait_result.load());
}

}  // namespace ksana_llm
