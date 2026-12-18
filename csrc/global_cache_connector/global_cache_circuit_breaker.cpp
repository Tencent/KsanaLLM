/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "global_cache_connector/global_cache_circuit_breaker.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <string>

#include "utils/logger.h"

namespace ksana_llm {

// 内置默认值（yaml 未配置时使用）。
static constexpr int64_t kDefaultBackoffBaseMs = 200;
static constexpr int64_t kDefaultBackoffMaxMs = 30000;
static constexpr int64_t kDefaultFastFailMs = 250;
static constexpr int64_t kDefaultProbeLeaseMs = 10000;

// steady clock 微秒：不受系统时间跳变影响，可直接做差值比较。
static int64_t BreakerNowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

static const char* OpName(GlobalCacheCircuitBreaker::Op op) {
  return op == GlobalCacheCircuitBreaker::Op::kPut ? "put" : "get";
}

// 默认配置；yaml 解析后由 Configure() 覆盖。
GlobalCacheCircuitBreaker::GlobalCacheCircuitBreaker(Op op) : op_(op) {
  enabled_.store(true);
  backoff_base_ms_.store(kDefaultBackoffBaseMs);
  backoff_max_ms_.store(kDefaultBackoffMaxMs);
  fast_fail_ms_.store(kDefaultFastFailMs);
  probe_lease_ms_.store(kDefaultProbeLeaseMs);
}

void GlobalCacheCircuitBreaker::Configure(const BreakerConfig& config) {
  const int64_t base = std::max<int64_t>(1, config.backoff_base_ms);
  const int64_t cap = std::max<int64_t>(base, config.backoff_max_ms);
  const int64_t fast_fail = std::max<int64_t>(1, config.fast_fail_ms);
  const int64_t probe_lease = std::max<int64_t>(1, config.probe_lease_ms);
  for (Op op : {Op::kGet, Op::kPut}) {
    GlobalCacheCircuitBreaker& breaker = Instance(op);
    breaker.enabled_.store(config.enabled, std::memory_order_relaxed);
    breaker.backoff_base_ms_.store(base, std::memory_order_relaxed);
    breaker.backoff_max_ms_.store(cap, std::memory_order_relaxed);
    breaker.fast_fail_ms_.store(fast_fail, std::memory_order_relaxed);
    breaker.probe_lease_ms_.store(probe_lease, std::memory_order_relaxed);
    KLLM_LOG_INFO << "global cache circuit breaker (" << OpName(op) << "): enabled=" << config.enabled
                  << ", backoff_base_ms=" << base << ", backoff_max_ms=" << cap
                  << ", fast_fail_ms=" << fast_fail << ", probe_lease_ms=" << probe_lease;
  }
}

GlobalCacheCircuitBreaker& GlobalCacheCircuitBreaker::Instance(Op op) {
  // 懒加载单例：C++11 起函数内 static 的初始化是线程安全的；get/put 各一份状态。
  static GlobalCacheCircuitBreaker get_instance(Op::kGet);
  static GlobalCacheCircuitBreaker put_instance(Op::kPut);
  return op == Op::kPut ? put_instance : get_instance;
}

GlobalCacheCircuitBreaker& GlobalCacheCircuitBreaker::Instance() { return Instance(Op::kGet); }

int64_t GlobalCacheCircuitBreaker::BackoffMs(int64_t fail_streak) const {
  const int64_t base = std::max<int64_t>(1, backoff_base_ms_.load(std::memory_order_relaxed));
  const int64_t cap = std::max<int64_t>(base, backoff_max_ms_.load(std::memory_order_relaxed));
  // base × 2^(n-1)，移位到 cap 就停，避免 n 很大时溢出。
  int64_t delay = base;
  for (int64_t i = 1; i < fail_streak && delay < cap; ++i) {
    delay = std::min(cap, delay * 2);
  }
  return std::min(delay, cap);
}

// 入口门控：熔断关闭直接放行；打开时按退避窗口 + 单飞令牌决定是否放行一个探活线程。
bool GlobalCacheCircuitBreaker::ShouldSkip() {
  if (!enabled_.load(std::memory_order_relaxed)) {
    return false;
  }
  if (!open_.load(std::memory_order_acquire)) {
    return false;
  }

  const int64_t now_us = BreakerNowUs();
  // 退避窗口未到：全部跳过。窗口到期后才允许探活。
  if (now_us < next_probe_at_us_.load(std::memory_order_acquire)) {
    return true;
  }

  // 单飞令牌只用 probe_started_us_ 一个原子量表示：0 = 无人持有，非 0 = 持有时刻。
  // 获取与过期接管走同一条 CAS，不再依赖另一个 flag，避免接管时 flag 卡在 true。
  const int64_t lease_us = std::max<int64_t>(1, probe_lease_ms_.load(std::memory_order_relaxed)) * 1000;
  int64_t cur = probe_started_us_.load(std::memory_order_acquire);
  if (cur != 0 && now_us - cur < lease_us) {
    return true;  // 有人持牌且未过期：跳过
  }
  if (!probe_started_us_.compare_exchange_strong(cur, now_us, std::memory_order_acq_rel)) {
    return true;  // 竞争失败：别的线程刚抢到令牌
  }
  if (cur != 0) {
    KLLM_LOG_WARNING << "global cache circuit probe lease expired (" << (now_us - cur) / 1000 << "ms), taking over";
  }
  const int64_t probe_no = probe_count_.fetch_add(1, std::memory_order_relaxed) + 1;
  KLLM_LOG_DEBUG << "global cache circuit probe granted (" << OpName(op_) << "): probe_count=" << probe_no
                 << ", fail_streak=" << fail_streak_.load(std::memory_order_relaxed);
  return false;
}

// 断开状态下的剩余退避毫秒数；未断开返回 0。
int64_t GlobalCacheCircuitBreaker::SkipRemainingMs() const {
  if (!enabled_.load(std::memory_order_relaxed) || !open_.load(std::memory_order_acquire)) {
    return 0;
  }
  const int64_t remaining_us = next_probe_at_us_.load(std::memory_order_acquire) - BreakerNowUs();
  return remaining_us > 0 ? remaining_us / 1000 : 0;
}

// 成功立刻复位：退避阶梯与窗口一起清空，下一次失败从 base 重新开始。
void GlobalCacheCircuitBreaker::ReportSuccess() {
  // 无论是否启用都要释放探活令牌，否则关闭熔断后令牌会一直占着。
  probe_started_us_.store(0, std::memory_order_release);
  if (!enabled_.load(std::memory_order_relaxed)) {
    return;
  }
  fail_streak_.store(0, std::memory_order_relaxed);
  next_probe_at_us_.store(0, std::memory_order_release);
  if (open_.exchange(false, std::memory_order_acq_rel)) {
    KLLM_LOG_INFO << "global cache circuit closed after a successful " << OpName(op_) << " call";
  }
}

void GlobalCacheCircuitBreaker::ReportFailure(const std::string& op, const std::string& detail, int64_t elapsed_us) {
  // 失败也要释放探活令牌，让下一个退避窗口能再放行一个线程。
  probe_started_us_.store(0, std::memory_order_release);
  if (!enabled_.load(std::memory_order_relaxed)) {
    return;
  }

  const bool was_open = open_.exchange(true, std::memory_order_acq_rel);
  const int64_t streak = fail_streak_.fetch_add(1, std::memory_order_relaxed) + 1;

  // 便宜失败（连接被拒 / 立即报错）说明存储端是「可达但拒绝」，重试几乎不花时间，
  // 退避不放大到指数上限，保证 master 一回来就能在 base 内被发现。
  const int64_t fast_fail_us = std::max<int64_t>(1, fast_fail_ms_.load(std::memory_order_relaxed)) * 1000;
  const bool cheap_failure = elapsed_us >= 0 && elapsed_us <= fast_fail_us;
  const int64_t backoff_ms =
      cheap_failure ? std::max<int64_t>(1, backoff_base_ms_.load(std::memory_order_relaxed)) : BackoffMs(streak);
  const int64_t now_us = BreakerNowUs();
  next_probe_at_us_.store(now_us + backoff_ms * 1000, std::memory_order_release);

  if (!was_open) {
    const int64_t trip_count = trip_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    KLLM_LOG_WARNING << "global cache circuit opened (" << OpName(op_) << "): skip remote calls, backoff="
                     << backoff_ms << "ms (trip_count=" << trip_count << ", op=" << op << ", elapsed_us=" << elapsed_us
                     << ", detail=" << detail << ")";
    return;
  }
  KLLM_LOG_DEBUG << "global cache circuit stays open (" << OpName(op_) << "): backoff=" << backoff_ms
                 << "ms (fail_streak=" << streak << ", cheap_failure=" << cheap_failure << ", op=" << op
                 << ", elapsed_us=" << elapsed_us << ", detail=" << detail << ")";
}

// 测试专用：覆盖配置并清空状态，避免用例之间互相影响。
// 退避上限至少 1ms；base 取 min(200ms, 上限)，让用例仍然跑在毫秒级。
void GlobalCacheCircuitBreaker::SetConfigForTest(bool enabled, int64_t cooldown_ms) {
  const int64_t max_ms = std::max<int64_t>(1, cooldown_ms);
  enabled_.store(enabled, std::memory_order_relaxed);
  backoff_max_ms_.store(max_ms, std::memory_order_relaxed);
  backoff_base_ms_.store(std::min<int64_t>(kDefaultBackoffBaseMs, max_ms), std::memory_order_relaxed);
  open_.store(false, std::memory_order_relaxed);
  fail_streak_.store(0, std::memory_order_relaxed);
  next_probe_at_us_.store(0, std::memory_order_relaxed);
  probe_started_us_.store(0, std::memory_order_relaxed);
  trip_count_.store(0, std::memory_order_relaxed);
  probe_count_.store(0, std::memory_order_relaxed);
}

}  // namespace ksana_llm
