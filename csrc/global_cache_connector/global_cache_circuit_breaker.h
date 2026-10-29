/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace ksana_llm {

/**
 * @brief 全局 cache（远端 KV 存储）的熔断开关。
 *
 * 背景：远端连接不稳定时，全局 cache 调用会失败、或者要等到超时才返回，异步任务在
 * long-task 队列里越排越多，最终拖慢输出路径。这里在**调用入口**上收口：
 *   - 任何一次调用失败或超时都上报 ReportFailure；
 *   - 上报即**直接断开**：不需要连续失败次数阈值；
 *   - 断开后不再向远端发调用，请求直接按本地命中处理 / put 直接跳过；
 *   - 断开期间**单飞探活**：退避窗口到期后，只放行一个线程去做真实调用，
 *     其余线程继续直接跳过。探活成功即立刻复位（ReportSuccess）。
 *
 * 退避（指数，不再是固定 30s）：
 *   base × 2^(fail_streak-1)，base 默认 200ms，上限默认 30000ms。
 *   - 「便宜失败」（本次调用耗时 <= fast_fail_ms，典型是连接被拒 / 立即报错）不按指数
 *     放大，退避固定为 base。这类失败几乎不花时间，放大退避只会让恢复变慢：
 *     master 回来后最长要等一个退避周期才能被发现。
 *   - 「昂贵失败」（超时 / 卡住）才按指数升级到上限，避免每次探活都白等一个超时。
 *   这样 kill -9 这类快速失败的故障，恢复延迟 <= base（200ms）。
 *
 * 实例按操作类型拆分：get 与 put 各自一份状态（Instance(Op::kGet) / Instance(Op::kPut)）。
 * 两者互不影响：put 失败不会让读路径被跳过，反之亦然。
 *
 * 配置来自 yaml 的 `setting.global_cache_connector.breaker_*`，由
 * ScheduleConfigParser 解析后通过 Configure() 下发；未配置时用下列默认值：
 *   breaker_enabled            默认 true；false 表示彻底关闭熔断逻辑
 *   breaker_backoff_base_ms    默认 200；第一次失败后的退避时长
 *   breaker_backoff_max_ms     默认 30000；指数退避上限
 *   breaker_fast_fail_ms       默认 250；低于该耗时算「便宜失败」
 *   breaker_probe_lease_ms     默认 10000；探活线程失联后允许他人接管
 */
class GlobalCacheCircuitBreaker {
 public:
  /**
   * @brief 熔断保护的调用方向。get 与 put 各一个独立实例。
   */
  enum class Op {
    kGet = 0,
    kPut = 1,
  };

  /**
   * @brief 熔断配置（来自 yaml setting.global_cache_connector.breaker_*）。
   */
  struct BreakerConfig {
    bool enabled = true;
    int64_t backoff_base_ms = 200;
    int64_t backoff_max_ms = 30000;
    int64_t fast_fail_ms = 250;
    int64_t probe_lease_ms = 10000;
  };

  /**
   * @brief 按操作类型取进程内唯一实例。
   */
  static GlobalCacheCircuitBreaker& Instance(Op op);

  /**
   * @brief 下发配置（同时作用于 get/put 两个实例）；进程启动解析完 yaml 后调用一次。
   */
  static void Configure(const BreakerConfig& config);

  /**
   * @brief 兼容旧接口：等价于 Instance(Op::kGet)。
   */
  static GlobalCacheCircuitBreaker& Instance();

  /**
   * @brief 入口门控（有副作用）。
   *
   * 返回 true 表示本次应当跳过：熔断关闭时恒为 false；熔断打开且尚未到退避窗口、
   * 或已有别的线程在探活时返回 true。
   * 熔断打开且退避窗口已到，本线程抢到单飞探活令牌时返回 false——调用方**必须**
   * 真正走一次远端调用，并用 ReportSuccess / ReportFailure 结束本次探活。
   */
  bool ShouldSkip();

  /**
   * @brief 距离下一次允许探活还有多少毫秒；未断开或已到期返回 0。
   */
  int64_t SkipRemainingMs() const;

  /**
   * @brief 上报一次成功：立刻复位熔断（fail_streak 归零、退避窗口清空）。
   */
  void ReportSuccess();

  /**
   * @brief 上报一次失败（含超时）：打开或保持熔断，并按失败类型推进退避窗口。
   * @param op         操作名，用于日志，如 "get" / "get-timeout" / "put-kv"
   * @param detail     错误详情，用于日志
   * @param elapsed_us 本次调用耗时（微秒）；-1 表示未知，按「昂贵失败」处理
   */
  void ReportFailure(const std::string& op, const std::string& detail, int64_t elapsed_us = -1);

  /**
   * @brief For tests: 覆盖配置并清空熔断状态。生产代码不要调用。
   * cooldown_ms 语义为退避上限；base 取 min(200, cooldown_ms)，保证用例里仍在毫秒级。
   */
  void SetConfigForTest(bool enabled, int64_t cooldown_ms);

  bool enabled() const { return enabled_.load(std::memory_order_relaxed); }
  /** @brief 退避上限（兼容旧名字 cooldown_ms）。 */
  int64_t cooldown_ms() const { return backoff_max_ms_.load(std::memory_order_relaxed); }
  int64_t backoff_base_ms() const { return backoff_base_ms_.load(std::memory_order_relaxed); }
  int64_t backoff_max_ms() const { return backoff_max_ms_.load(std::memory_order_relaxed); }
  int64_t fast_fail_ms() const { return fast_fail_ms_.load(std::memory_order_relaxed); }
  bool IsOpen() const { return open_.load(std::memory_order_relaxed); }
  int64_t trip_count() const { return trip_count_.load(std::memory_order_relaxed); }
  int64_t fail_streak() const { return fail_streak_.load(std::memory_order_relaxed); }
  int64_t probe_count() const { return probe_count_.load(std::memory_order_relaxed); }

 private:
  explicit GlobalCacheCircuitBreaker(Op op);

  /**
   * @brief 第 n 次连续失败对应的退避毫秒数：base × 2^(n-1)，clamp 到上限。
   */
  int64_t BackoffMs(int64_t fail_streak) const;

  /// 本次实例保护的操作方向，仅用于日志。
  Op op_;

  std::atomic<bool> enabled_{true};
  // 退避参数：base 是第一次失败的退避，max 是指数退避的上限。
  std::atomic<int64_t> backoff_base_ms_{200};
  std::atomic<int64_t> backoff_max_ms_{30000};
  // 本次调用耗时不超过该值即视为「便宜失败」，退避不放大。
  std::atomic<int64_t> fast_fail_ms_{250};
  // 探活线程持有令牌的最长时间；超时后允许别的线程接管，避免线程异常时永久锁死。
  std::atomic<int64_t> probe_lease_ms_{10000};

  // 是否已断开；只有 ReportFailure 会置 true，ReportSuccess 置 false。
  std::atomic<bool> open_{false};
  // 连续失败次数（成功清零），决定退避阶梯。
  std::atomic<int64_t> fail_streak_{0};
  // 下一次允许探活的时刻（steady clock, us）。
  std::atomic<int64_t> next_probe_at_us_{0};
  // 单飞探活令牌：true 表示已有一个线程在做真实调用。
  // 令牌持有者开始时刻（us），用于租约超时接管。
  std::atomic<int64_t> probe_started_us_{0};

  // 观测计数。
  std::atomic<int64_t> trip_count_{0};
  std::atomic<int64_t> probe_count_{0};
};

}  // namespace ksana_llm
