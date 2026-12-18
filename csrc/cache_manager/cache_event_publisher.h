/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "cache_manager/cache_event_ring.h"

namespace ksana_llm {

class CacheEventPublisher {
 public:
  enum class Recovery { Serving, Drain, Cleared, Failed };
  using Clock = std::chrono::steady_clock;

  CacheEventPublisher(std::string directory, uint64_t epoch, nlohmann::json hello, size_t ranks, size_t block_tokens,
                      std::function<void(bool)> set_draining,
                      std::chrono::milliseconds recovery_timeout = std::chrono::seconds(60));
  ~CacheEventPublisher();
  CacheEventPublisher(const CacheEventPublisher&) = delete;
  CacheEventPublisher& operator=(const CacheEventPublisher&) = delete;

  // Waits for IPC bind. An Agent may attach at any time after that.
  std::string Start(std::chrono::milliseconds ready_timeout);
  void Stop();
  void SetStarted() noexcept;
  CacheEventRing& Ring() { return *ring_; }

  Recovery State() const { return recovery_.load(std::memory_order_acquire); }
  void FinishClear(bool empty) noexcept;

 private:
  void Run(std::promise<std::string> bound, std::chrono::milliseconds ready_timeout);

  const std::string directory_;
  const uint64_t epoch_;
  const nlohmann::json hello_;
  const std::function<void(bool)> set_draining_;
  const std::chrono::milliseconds recovery_timeout_;
  int wake_fd_;
  std::unique_ptr<CacheEventRing> ring_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> started_{false};
  std::atomic<Recovery> recovery_{Recovery::Serving};
};

}  // namespace ksana_llm
