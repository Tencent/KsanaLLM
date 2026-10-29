/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "global_cache_connector/global_cache_circuit_breaker.h"

namespace ksana_llm {

using Op = GlobalCacheCircuitBreaker::Op;

// 熔断器是进程级单例（get/put 各一个），每个用例前后都重置配置，避免用例之间互相污染。
class GlobalCacheCircuitBreakerTest : public ::testing::Test {
 protected:
  void SetUp() override { Reset(/*enabled=*/true, /*cooldown_ms=*/60000); }

  void TearDown() override { Reset(/*enabled=*/true, /*cooldown_ms=*/60000); }

  void Reset(bool enabled, int64_t cooldown_ms) {
    GlobalCacheCircuitBreaker::Instance(Op::kGet).SetConfigForTest(enabled, cooldown_ms);
    GlobalCacheCircuitBreaker::Instance(Op::kPut).SetConfigForTest(enabled, cooldown_ms);
  }

  // 设置探活租约（生产 Configure 同一入口），用于租约过期/接管用例。
  void SetProbeLease(int64_t probe_lease_ms) {
    GlobalCacheCircuitBreaker::BreakerConfig config;
    config.enabled = true;
    config.backoff_base_ms = 20;
    config.backoff_max_ms = 60000;
    config.fast_fail_ms = 250;
    config.probe_lease_ms = probe_lease_ms;
    GlobalCacheCircuitBreaker::Configure(config);
  }

  static GlobalCacheCircuitBreaker& Get() { return GlobalCacheCircuitBreaker::Instance(Op::kGet); }
  static GlobalCacheCircuitBreaker& Put() { return GlobalCacheCircuitBreaker::Instance(Op::kPut); }
};

TEST_F(GlobalCacheCircuitBreakerTest, ClosedUntilFirstFailure) {
  EXPECT_FALSE(Get().ShouldSkip());
  EXPECT_FALSE(Get().IsOpen());
}

TEST_F(GlobalCacheCircuitBreakerTest, DisabledNeverSkips) {
  Reset(/*enabled=*/false, /*cooldown_ms=*/0);
  Get().ReportFailure("get", "boom");
  EXPECT_FALSE(Get().ShouldSkip());
  EXPECT_EQ(Get().SkipRemainingMs(), 0);
}

// 任何一次失败都直接断开：不累计次数、不需要阈值。
TEST_F(GlobalCacheCircuitBreakerTest, AnySingleFailureOpensImmediately) {
  Get().ReportFailure("get", "boom");
  EXPECT_TRUE(Get().IsOpen());
  EXPECT_TRUE(Get().ShouldSkip());
}

// 退避窗口到期后放行**一个**探活线程：它拿到 false，其余线程仍然跳过。
TEST_F(GlobalCacheCircuitBreakerTest, ProbeIsSingleFlight) {
  Reset(/*enabled=*/true, /*cooldown_ms=*/40);
  Get().ReportFailure("get", "boom", /*elapsed_us=*/-1);
  ASSERT_TRUE(Get().ShouldSkip());

  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_FALSE(Get().ShouldSkip()) << "退避到期应放行探活";
  EXPECT_TRUE(Get().ShouldSkip()) << "已有线程在探活时其它线程必须继续跳过";
  EXPECT_EQ(Get().probe_count(), 1);

  // 探活成功：立刻复位，门控完全放开。
  Get().ReportSuccess();
  EXPECT_FALSE(Get().IsOpen());
  EXPECT_FALSE(Get().ShouldSkip());
  EXPECT_EQ(Get().fail_streak(), 0);
}

// 探活线程失联（持牌后既不 ReportSuccess 也不 ReportFailure）：租约过期后，其它线程必须能接管，
// 熔断不能永久打开。修复前接管路径的 CAS 期望值与 probe_inflight_ 冲突，接管永远拿不到令牌。
TEST_F(GlobalCacheCircuitBreakerTest, ProbeLeaseExpiryLetsAnotherThreadTakeOver) {
  Reset(/*enabled=*/true, /*cooldown_ms=*/60000);
  SetProbeLease(/*probe_lease_ms=*/60);
  Get().ReportFailure("get", "boom", /*elapsed_us=*/-1);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));  // 退避 base=20ms 已到

  // 第一个线程持牌，随后失联（不释放）。
  ASSERT_FALSE(Get().ShouldSkip());
  // 租约未过期：其它线程仍然跳过。
  EXPECT_TRUE(Get().ShouldSkip());

  // 租约过期后，第二个线程必须能接管拿到令牌。
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_FALSE(Get().ShouldSkip()) << "租约过期后必须能接管，否则熔断永久打开";
  EXPECT_EQ(Get().probe_count(), 2);

  // 接管者成功后熔断复位。
  Get().ReportSuccess();
  EXPECT_FALSE(Get().IsOpen());
}

// 「便宜失败」（连接被拒、毫秒级返回）不放大退避：master 一回来就能在 base 内被发现。
TEST_F(GlobalCacheCircuitBreakerTest, CheapFailureKeepsBaseBackoff) {
  Reset(/*enabled=*/true, /*cooldown_ms=*/2000);
  // base = min(200, 2000) = 200ms；用 300ms 作为「便宜失败」阈值内的耗时。
  for (int i = 0; i < 5; ++i) {
    Get().ReportFailure("put-kv", "connection refused", /*elapsed_us=*/500);
    // 窗口内一定跳过。
    EXPECT_TRUE(Get().ShouldSkip()) << "i=" << i;
    std::this_thread::sleep_for(std::chrono::milliseconds(260));
    // 便宜失败不该把窗口放大到 260ms 以上。
    EXPECT_FALSE(Get().ShouldSkip()) << "i=" << i;
    // 拿掉探活令牌，便于下一轮。
    Get().ReportFailure("put-kv", "connection refused", /*elapsed_us=*/500);
  }
}

// 「昂贵失败」（超时）按指数升级：第二次的窗口明显长于第一次。
TEST_F(GlobalCacheCircuitBreakerTest, ExpensiveFailureEscalates) {
  Reset(/*enabled=*/true, /*cooldown_ms=*/2000);
  constexpr int64_t kExpensiveUs = 2'000'000;  // 2s，远超 250ms 的便宜失败阈值

  Get().ReportFailure("get-timeout", "timeout", kExpensiveUs);
  EXPECT_EQ(Get().fail_streak(), 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(260));
  EXPECT_FALSE(Get().ShouldSkip()) << "第一级退避 200ms 应已到期";

  Get().ReportFailure("get-timeout", "timeout", kExpensiveUs);
  EXPECT_EQ(Get().fail_streak(), 2);
  std::this_thread::sleep_for(std::chrono::milliseconds(260));
  EXPECT_TRUE(Get().ShouldSkip()) << "第二级退避 400ms 尚未到期";
  std::this_thread::sleep_for(std::chrono::milliseconds(260));
  EXPECT_FALSE(Get().ShouldSkip()) << "第二级退避 400ms 到期后应放行探活";
}

// 成功立刻复位：失败阶梯清零，下一次失败重新从 base 开始。
TEST_F(GlobalCacheCircuitBreakerTest, SuccessResetsBackoffLadder) {
  Reset(/*enabled=*/true, /*cooldown_ms=*/2000);
  constexpr int64_t kExpensiveUs = 2'000'000;
  for (int i = 0; i < 4; ++i) {
    Get().ReportFailure("get-timeout", "timeout", kExpensiveUs);
  }
  ASSERT_GT(Get().fail_streak(), 1);
  Get().ReportSuccess();
  EXPECT_EQ(Get().fail_streak(), 0);
  EXPECT_FALSE(Get().IsOpen());

  // 复位后第一次失败应回到 base（200ms），而不是接着上次的阶梯。
  Get().ReportFailure("get", "boom", kExpensiveUs);
  std::this_thread::sleep_for(std::chrono::milliseconds(260));
  EXPECT_FALSE(Get().ShouldSkip());
}

// get / put 是两个独立实例：put 失败不会让读路径被跳过。
TEST_F(GlobalCacheCircuitBreakerTest, GetAndPutAreIndependent) {
  Put().ReportFailure("put-kv", "boom");
  EXPECT_TRUE(Put().ShouldSkip());
  EXPECT_FALSE(Get().IsOpen());
  EXPECT_FALSE(Get().ShouldSkip());

  Get().ReportFailure("get", "boom");
  EXPECT_TRUE(Get().ShouldSkip());
  ASSERT_TRUE(Put().IsOpen());
}

// cooldown 不支持 0：传 0 会被抬到最小值，熔断不会永久锁死。
TEST_F(GlobalCacheCircuitBreakerTest, ZeroCooldownIsClampedAndStillRecovers) {
  Reset(/*enabled=*/true, /*cooldown_ms=*/0);
  EXPECT_GT(Get().cooldown_ms(), 0);

  Get().ReportFailure("put-kv", "boom");
  ASSERT_TRUE(Get().ShouldSkip());

  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_FALSE(Get().ShouldSkip());
}

}  // namespace ksana_llm
