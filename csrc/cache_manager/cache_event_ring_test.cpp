/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "cache_manager/cache_event_ring.h"

#include <sys/eventfd.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <thread>

#include "gtest/gtest.h"

namespace ksana_llm {
namespace {

TEST(CacheEventRingTest, PreservesSequenceAndRecordsDropsWithoutBlocking) {
  const int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  CacheEventRing ring(2, 2, fd, 2);
  const auto parent = ring.Store(0, 0, {10, 11});
  const auto child = ring.Store(0, parent, {12, 13});
  ring.Remove(0, child);  // full
  ring.Store(1, 0, {14, 15});
  EXPECT_EQ(ring.Dropped(0), 1);
  EXPECT_EQ(ring.Dropped(1), 0);

  eventfd_t wakes = 0;
  ASSERT_EQ(eventfd_read(fd, &wakes), 0);
  EXPECT_EQ(wakes, 1);
  ring.DisarmWake();

  CacheEventRing::Event event{};
  std::vector<int> tokens;
  ASSERT_TRUE(ring.Pop(0, event, tokens));
  EXPECT_EQ(event.id, parent);
  EXPECT_EQ(event.sequence, 1);
  EXPECT_EQ(tokens, (std::vector<int>{10, 11}));
  ASSERT_TRUE(ring.Pop(0, event, tokens));
  EXPECT_EQ(event.parent, parent);
  EXPECT_EQ(event.sequence, 2);
  EXPECT_EQ(tokens, (std::vector<int>{12, 13}));
  EXPECT_FALSE(ring.Pop(0, event, tokens));

  ring.Remove(0, parent);
  ASSERT_EQ(eventfd_read(fd, &wakes), 0);
  ASSERT_TRUE(ring.Pop(0, event, tokens));
  EXPECT_EQ(event.sequence, 4);
  EXPECT_FALSE(event.stored);
  EXPECT_TRUE(tokens.empty());
  ASSERT_TRUE(ring.Pop(1, event, tokens));
  EXPECT_EQ(event.sequence, 1);
  EXPECT_EQ(tokens, (std::vector<int>{14, 15}));
  close(fd);
}

TEST(CacheEventRingTest, WakesForLoadChangesIncludingIdle) {
  const int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  CacheEventRing ring(1, 2, fd);
  eventfd_t wakes = 0;
  const CacheEventRing::Load busy{100, 20, 4, 3};
  const CacheEventRing::Load idle{100, 100, 0, 0};
  ring.SetLoad(0, busy);
  ASSERT_EQ(eventfd_read(fd, &wakes), 0);
  ring.DisarmWake();
  EXPECT_EQ(ring.ReadLoad(0), busy);
  ring.SetLoad(0, busy);
  EXPECT_EQ(eventfd_read(fd, &wakes), -1);
  EXPECT_EQ(errno, EAGAIN);
  ring.SetLoad(0, idle);
  ASSERT_EQ(eventfd_read(fd, &wakes), 0);
  EXPECT_EQ(ring.ReadLoad(0), idle);
  close(fd);
}

TEST(CacheEventRingTest, DistinguishesPartialBlocksFromInvalidTokensAndRanks) {
  const int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  CacheEventRing ring(1, 2, fd, 4);
  EXPECT_EQ(ring.Store(0, 0, {1}), CacheEventRing::kNoEventId);
  EXPECT_EQ(ring.Dropped(0), 0u);
  EXPECT_EQ(ring.InvalidBlocks(0), 0u);
  EXPECT_EQ(ring.Store(0, 0, {1, -1}), CacheEventRing::kNoEventId);
  EXPECT_EQ(ring.Dropped(0), 1u);
  EXPECT_EQ(ring.Store(1, 0, {1, 2}), CacheEventRing::kNoEventId);
  ring.Remove(1, 1);
  ring.SetLoad(1, {1, 1, 1, 1});
  EXPECT_EQ(ring.ReadLoad(1), CacheEventRing::Load{});
  EXPECT_EQ(ring.Dropped(1), 0u);
  EXPECT_EQ(ring.InvalidBlocks(0), 1u);

  CacheEventRing::Event event{};
  std::vector<int> tokens;
  EXPECT_FALSE(ring.Pop(1, event, tokens));
  EXPECT_EQ(ring.Store(0, 0, {1, 2}), 1);
  EXPECT_TRUE(ring.Pop(0, event, tokens));
  EXPECT_EQ(event.sequence, 2u);
  EXPECT_EQ(tokens, (std::vector<int>{1, 2}));
  close(fd);
}

TEST(CacheEventRingTest, PreservesOrderAcrossConcurrentProducerAndConsumer) {
  const int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  ASSERT_GE(fd, 0);
  constexpr int kEvents = 4096;
  CacheEventRing ring(1, 2, fd, kEvents);
  std::atomic<bool> produced{false};
  std::thread producer([&] {
    for (int i = 0; i < kEvents; ++i) ring.Store(0, i, {i, i + 1});
    produced.store(true, std::memory_order_release);
  });
  CacheEventRing::Event event{};
  std::vector<int> tokens;
  int consumed = 0;
  for (; consumed < kEvents; ++consumed) {
    bool popped = ring.Pop(0, event, tokens);
    while (!popped && !produced.load(std::memory_order_acquire)) {
      std::this_thread::yield();
      popped = ring.Pop(0, event, tokens);
    }
    if (!popped && !ring.Pop(0, event, tokens)) break;
    EXPECT_EQ(event.sequence, static_cast<uint64_t>(consumed + 1));
    EXPECT_EQ(event.parent, consumed);
    EXPECT_EQ(tokens, (std::vector<int>{consumed, consumed + 1}));
  }
  producer.join();
  EXPECT_EQ(consumed, kEvents);
  EXPECT_EQ(ring.Dropped(0), 0u);
  close(fd);
}

}  // namespace
}  // namespace ksana_llm
