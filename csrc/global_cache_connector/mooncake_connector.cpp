/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "global_cache_connector/mooncake_connector.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "device/device_utils.h"
#include "global_cache_connector/global_cache_value_header.h"
#include "global_cache_connector/global_cache_key_utils.h"
#include "profiler/timer.h"
#include "utils/logger.h"

// MAP_HUGE_2MB is in <linux/mman.h> but not always in <sys/mman.h>.
#ifndef MAP_HUGE_SHIFT
#  define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#  define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif

namespace ksana_llm {

namespace {

inline int64_t GcNowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline int64_t GcEnvInt(const char* name, int64_t def) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') {
    return def;
  }
  return std::strtoll(v, nullptr, 10);
}

inline double GcEnvDouble(const char* name, double def) {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') {
    return def;
  }
  return std::strtod(v, nullptr);
}

// 把 yaml 里的超时配置写进 Mooncake 自己读取的环境变量，让 master RPC 在 Mooncake
// 内部按超时失败返回。数据面（BatchGet/BatchPut 的传输）用 ScopedTransferTimeout 按
// 「本次操作剩余预算」逐次下发，不走环境变量。
// 显式 setting 的环境变量优先，方便现场不改 yaml 临时覆盖。
inline void GcApplyMooncakeTimeoutEnv(const GlobalCacheConnectorConfig& config) {
  auto set_default = [](const char* name, int value) {
    if (value <= 0) {
      return;
    }
    const char* existing = std::getenv(name);
    if (existing != nullptr && existing[0] != '\0') {
      KLLM_LOG_INFO << "keep existing Mooncake timeout " << name << "=" << existing;
      return;
    }
    setenv(name, std::to_string(value).c_str(), 1);
    KLLM_LOG_INFO << "set Mooncake timeout " << name << "=" << value;
  };
  // 单次 RPC 不能超过一次 get/put 操作的总预算，否则一个卡住的 metadata 调用就会
  // 吃光整个操作预算；未知（<=0）的项不参与 clamp。
  int rpc_timeout_ms = config.rpc_timeout_ms;
  for (const int op_budget_ms : {config.timeout_ms, config.put_timeout_ms}) {
    if (op_budget_ms > 0 && (rpc_timeout_ms <= 0 || op_budget_ms < rpc_timeout_ms)) {
      rpc_timeout_ms = op_budget_ms;
    }
  }
  set_default("MC_RPC_TIMEOUT_MS", rpc_timeout_ms);
  set_default("MC_RPC_CONNECT_TIMEOUT_MS", config.rpc_connect_timeout_ms);
  // 连接重试预算（Mooncake 补丁 0003）：默认的 4 次重试、每次 sleep 1~1.2s，会让
  // master 挂掉后一次 metadata RPC 固定花掉约 4.4s，任何操作级预算都管不住。
  // 这里默认收敛成「只连一次、不等待」，快速失败交给熔断退避 + 单飞探活处理；
  // 连接成功后下一次请求立即可用，所以恢复不受影响。
  // 注意 0 是合法值，不能用上面的 set_default（它把 <=0 当未设置）。
  auto set_non_negative = [](const char* name, int value) {
    if (value < 0) {
      return;
    }
    const char* existing = std::getenv(name);
    if (existing != nullptr && existing[0] != '\0') {
      KLLM_LOG_INFO << "keep existing Mooncake timeout " << name << "=" << existing;
      return;
    }
    setenv(name, std::to_string(value).c_str(), 1);
    KLLM_LOG_INFO << "set Mooncake timeout " << name << "=" << value;
  };
  set_non_negative("MC_RPC_CONNECT_RETRY_COUNT", config.rpc_connect_retry_count);
  set_non_negative("MC_RPC_RECONNECT_WAIT_MS", config.rpc_reconnect_wait_ms);
}

// 本次操作距离 deadline 还剩多少毫秒；已过期返回 0。
inline int64_t GcRemainingMs(std::chrono::steady_clock::time_point deadline) {
  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline) {
    return 0;
  }
  return std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
}

// 把「本次操作剩余预算」下发给 Mooncake 传输层（补丁 0005 允许按线程覆盖硬编码的
// 60s 完成等待）。作用域结束恢复原值，保证同线程上其它调用不受影响。
class ScopedTransferTimeout {
 public:
  explicit ScopedTransferTimeout(int64_t timeout_ms) : prev_(mooncake::GetTransferTimeoutMs()) {
    mooncake::SetTransferTimeoutMs(timeout_ms);
  }
  ~ScopedTransferTimeout() { mooncake::SetTransferTimeoutMs(prev_); }

  ScopedTransferTimeout(const ScopedTransferTimeout&) = delete;
  ScopedTransferTimeout& operator=(const ScopedTransferTimeout&) = delete;

 private:
  int64_t prev_;
};

// 把「本次操作剩余预算」下发给 Mooncake 的 metadata RPC（补丁 0003：master_client
// 里的线程本地 RPC 超时）。和 ScopedTransferTimeout 是同一套机制，区别是覆盖面：
//   - ScopedTransferTimeout 管数据面（BatchGet/BatchPut 的传输完成等待）；
//   - ScopedRpcTimeout 管 BatchIsExist / PutStart / PutEnd 等 master RPC。
// 两者都必须在**每次**阻塞调用前重新下发，因为剩余预算在操作过程中会变少。
// 预算耗尽时给 1ms，让 RPC 立刻以 RPC_TIMEOUT 返回，不会退回连接池的默认超时。
class ScopedRpcTimeout {
 public:
  ScopedRpcTimeout(int64_t remaining_ms, int64_t cap_ms) : prev_(mooncake::GetRpcTimeoutMs()) {
    int64_t timeout_ms = remaining_ms;
    if (cap_ms > 0 && (timeout_ms <= 0 || timeout_ms > cap_ms)) {
      timeout_ms = cap_ms;
    }
    mooncake::SetRpcTimeoutMs(std::max<int64_t>(timeout_ms, 1));
  }
  ~ScopedRpcTimeout() { mooncake::SetRpcTimeoutMs(prev_); }

  ScopedRpcTimeout(const ScopedRpcTimeout&) = delete;
  ScopedRpcTimeout& operator=(const ScopedRpcTimeout&) = delete;

 private:
  int64_t prev_;
};

// 把微秒格式化成人类可读，日志里统一用这个，方便直接看"哪一段是 300ms"。
inline std::string GcFmtUs(int64_t us) {
  char buf[32];
  if (us >= 1000000) {
    snprintf(buf, sizeof(buf), "%.2fs", static_cast<double>(us) / 1e6);
  } else if (us >= 1000) {
    snprintf(buf, sizeof(buf), "%.1fms", static_cast<double>(us) / 1e3);
  } else {
    snprintf(buf, sizeof(buf), "%" PRId64 "us", static_cast<int64_t>(us));
  }
  return std::string(buf);
}

// 全局 cache key 取证开关：yaml 的 debug_key_log=true 时，put / query 两侧各打一行
// 完整 key 及其维度分量，用于核对「写进 store 的 key」与「查 store 的 key」是否是同一串。

// 整段 token 序列的指纹：两侧一致，才说明喂进 key 的 token 序列本身相同。
inline std::string GcTokenSig(const std::vector<int>& tokens) {
  if (tokens.empty()) {
    return "-";
  }
  return HashTokenPrefix(tokens.data(), tokens.size());
}

inline void GcUpdateMax(std::atomic<uint64_t>& slot, uint64_t value) {
  uint64_t cur = slot.load(std::memory_order_relaxed);
  while (value > cur && !slot.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
  }
}

// 名字表不再写死长度：数组长度由初始化列表推导，再用 static_assert 和枚举数量对齐。
// 以后加阶段忘了加名字，会在这里编译期报错，而不是运行期越界。
const char* const kGcStageNames[] = {"hash", "exist",   "align", "pool",    "get", "put",
                                     "d2h",  "d2hsync", "h2d",   "h2dsync", "other"};
static_assert(sizeof(kGcStageNames) / sizeof(kGcStageNames[0]) == GC_STAGE_COUNT,
              "kGcStageNames 必须与 GcStage 枚举一一对应");

}  // namespace

#ifndef NDEBUG
static int64_t ComputeInt8Checksum(const void* data, size_t byte_size) {
  int64_t sum = 0;
  const int8_t* ptr = reinterpret_cast<const int8_t*>(data);
  for (size_t i = 0; i < byte_size; ++i) {
    sum += ptr[i];
  }
  return sum;
}
#endif

MooncakeConnector::~MooncakeConnector() {
  if (initialized_) {
    Shutdown();
  }
}

// ======================== Staging Buffer Pool ========================

void MooncakeConnector::InitStagingPool(int block_size, size_t block_byte_size) {
  std::call_once(staging_pool_init_flag_, [&] {
    // 按整段 prompt 申请，而不是单个调度 step：一次全局 cache 查询可能覆盖整个 prompt
    // （最长 max_token_len），只按 max_step_tokens 申请会让长 prompt 拿不到 staging buffer，
    // 命中长度被截短。
    // 单个请求最坏要一次拉满整段 prompt，所以 per_prompt 是所有并发线程同时需要的下限。
    // 旧实现只按 1 个 prompt 申请：多线程并发时池子瞬间被一个线程占满，其他线程
    // 要么截断命中（Query）要么自旋/串行（Put）——这是"一念里慢、独立压测不慢"的主因之一。
    // 主 KV staging pool：**按配置的 MB 直接申请**，不再用「单请求块数 × 线程数 × 冗余」去乘。
    // 单次调用要拉的块数超过池子时会自动分多批（GetN 一次拿池子装得下的量），
    // 所以池子大小只决定"一次能拉多少"，不影响正确性。
    // 每块 block_byte_size 字节，池子大小 = KLLM_GC_STAGING_POOL_MB（默认 2048 MiB）。
    const int64_t pool_mb = GcEnvInt("KLLM_GC_STAGING_POOL_MB", GcEnvInt("KLLM_GC_STAGING_POOL_MAX_MB", 2048));
    const size_t pool_bytes = static_cast<size_t>(std::max<int64_t>(pool_mb, 1)) * 1024 * 1024;
    // 每个 staging item = [value 头部 64B][KV block 数据][value 尾部 64B]：BatchPut/BatchGet
    // 按 value_bytes 整块收发；64B 对齐的 payload 与 64B 头尾天然对齐，另走 GcStagingStrideBytes 兜底奇数测试块。
    const size_t value_bytes = GcValueBytes(block_byte_size);
    const size_t item_bytes = GcStagingStrideBytes(value_bytes);
    size_t pool_count = std::max<size_t>(pool_bytes / std::max<size_t>(item_bytes, 1), size_t(4));
    KLLM_LOG_INFO << "staging pool sizing: KLLM_GC_STAGING_POOL_MB=" << pool_mb << " MiB, block_size="
                  << block_byte_size << " => blocks=" << pool_count << ", value_bytes=" << value_bytes
                  << ", stride=" << item_bytes << ", total=" << ((pool_count * item_bytes) >> 20)
                  << " MiB, 单批上限=" << pool_count << " blocks";

    // 分配失败不要直接 throw（会把整个 serving 进程带走）：减半重试，直到能分配为止。
    // 池子变小只会让单次调用多分几批，不会影响正确性。
    {
      size_t attempt_blocks = pool_count;
      while (staging_pool_ == nullptr) {
        try {
          staging_pool_ = std::make_unique<StagingBufferPool>(attempt_blocks, item_bytes);
        } catch (const std::exception& e) {
          KLLM_LOG_ERROR << "StagingBufferPool alloc failed, device=" << device_id_ << " blocks=" << attempt_blocks
                         << " total_bytes=" << (attempt_blocks * item_bytes) << " what=" << e.what();
          // cudaHostAlloc 失败会留下 sticky error，不清掉后面的 CUDA 调用都会报错。
          cudaGetLastError();
          staging_pool_.reset();
          if (attempt_blocks <= 4) {
            KLLM_LOG_ERROR << "StagingBufferPool: 连 4 个 block 都分配不出来，global cache 关闭（Put/Get 直接跳过）";
            return;
          }
          attempt_blocks = std::max<size_t>(4, attempt_blocks / 2);
          KLLM_LOG_WARNING << "StagingBufferPool: retry with " << attempt_blocks << " blocks";
        }
      }
      pool_count = attempt_blocks;
    }

    // Register the entire contiguous buffer as a single RDMA memory region.
    auto reg_result =
        client_->RegisterLocalMemory(staging_pool_->BasePtr(), staging_pool_->TotalBytes(), "cpu:0", false, true);
    if (!reg_result.has_value()) {
      KLLM_LOG_ERROR << "InitStagingPool: RegisterLocalMemory failed, error=" << reg_result.error();
      staging_pool_.reset();
      return;
    }

    KLLM_LOG_INFO << "InitStagingPool: " << staging_pool_->BlockCount() << " blocks"
                  << ", total=" << staging_pool_->TotalBytes() << " bytes"
                  << ", block_size=" << block_byte_size << ", item_bytes=" << item_bytes
                  << ", max_step_tokens=" << max_step_tokens_;
  });
}

void MooncakeConnector::InitCopyStreamPools(int max_concurrent_threads) {
  KLLM_CHECK_WITH_INFO(max_concurrent_threads >= 1,
                       fmt::format("max_concurrent_threads={} must be >= 1", max_concurrent_threads));

  const size_t pool_size = static_cast<size_t>(max_concurrent_threads);
  SetDevice(device_id_);
  query_h2d_streams_.clear();
  put_d2h_streams_.clear();
  query_h2d_streams_.reserve(pool_size);
  put_d2h_streams_.reserve(pool_size);
  query_h2d_next_slot_.store(0);
  put_d2h_next_slot_.store(0);
  for (size_t i = 0; i < pool_size; ++i) {
    // 默认优先级（与 compute 同级），不再用 kLow，避免传输长期被挤掉。
    query_h2d_streams_.push_back(std::make_unique<Stream>());
    put_d2h_streams_.push_back(std::make_unique<Stream>());
  }
  KLLM_LOG_INFO << "copy stream pools ready, pool_size=" << pool_size << ", device_id=" << device_id_;
}

Stream& MooncakeConnector::GetQueryH2DStream() {
  KLLM_CHECK_WITH_INFO(!query_h2d_streams_.empty(), "query_h2d_streams_ is empty");
  thread_local size_t tls_slot = static_cast<size_t>(-1);
  thread_local const MooncakeConnector* tls_owner = nullptr;
  if (tls_owner != this || tls_slot == static_cast<size_t>(-1)) {
    size_t slot = query_h2d_next_slot_.fetch_add(1);
    if (slot >= query_h2d_streams_.size()) {
      // 线程数超过流池大小：原来这里 KLLM_CHECK 抛异常，会把整次 Query 的 H2D 打断
      // （外层 catch 后命中直接丢失）。流只用于排序 + 同步，多线程共用一个流是安全的，
      // 这里回落到 0 号流并计数，不再让"线程数配少了"变成功能故障。
      stream_slot_fallbacks_.fetch_add(1, std::memory_order_relaxed);
      slot = 0;
    }
    tls_slot = slot;
    tls_owner = this;
  }
  return *query_h2d_streams_[tls_slot];
}

Stream& MooncakeConnector::GetPutD2HStream() {
  KLLM_CHECK_WITH_INFO(!put_d2h_streams_.empty(), "put_d2h_streams_ is empty");
  thread_local size_t tls_slot = static_cast<size_t>(-1);
  thread_local const MooncakeConnector* tls_owner = nullptr;
  if (tls_owner != this || tls_slot == static_cast<size_t>(-1)) {
    size_t slot = put_d2h_next_slot_.fetch_add(1);
    if (slot >= put_d2h_streams_.size()) {
      stream_slot_fallbacks_.fetch_add(1, std::memory_order_relaxed);
      slot = 0;
    }
    tls_slot = slot;
    tls_owner = this;
  }
  return *put_d2h_streams_[tls_slot];
}

void MooncakeConnector::DestroyCopyStreamPools() {
  auto cleanup = [](std::vector<std::unique_ptr<Stream>>& streams, const char* name) {
    for (size_t i = 0; i < streams.size(); ++i) {
      if (!streams[i]) {
        continue;
      }
      try {
        StreamSynchronize(*streams[i]);
        streams[i]->Destroy();
      } catch (const std::exception& e) {
        KLLM_LOG_WARNING << name << "[" << i << "] cleanup failed: " << e.what();
      }
      streams[i].reset();
    }
    streams.clear();
  };
  cleanup(query_h2d_streams_, "query_h2d_stream");
  cleanup(put_d2h_streams_, "put_d2h_stream");
  query_h2d_next_slot_.store(0);
  put_d2h_next_slot_.store(0);
}

bool MooncakeConnector::AllowPutByHotkeyFrequency(const std::string& key) {
  if (put_hotkey_window_us_ <= 0) {
    return true;
  }
  const int64_t now_us = ProfileTimer::GetCurrentTimeInUs();
  std::lock_guard<std::mutex> lock(put_hotkey_mu_);
  // 表过大时清掉窗口外过期项，避免无限增长。
  constexpr size_t kMaxHotkeyEntries = 500000;
  if (put_hotkey_last_us_.size() > kMaxHotkeyEntries) {
    for (auto it = put_hotkey_last_us_.begin(); it != put_hotkey_last_us_.end();) {
      if (now_us - it->second > put_hotkey_window_us_) {
        it = put_hotkey_last_us_.erase(it);
      } else {
        ++it;
      }
    }
  }
  auto it = put_hotkey_last_us_.find(key);
  if (it == put_hotkey_last_us_.end()) {
    // 第一次出现：记时并跳过 Put。
    put_hotkey_last_us_.emplace(key, now_us);
    return false;
  }
  if (now_us - it->second > put_hotkey_window_us_) {
    // 超过窗口：重新当作第一次。
    it->second = now_us;
    return false;
  }
  // 窗口内再次出现：允许 Put，并刷新时间戳。
  it->second = now_us;
  return true;
}

void MooncakeConnector::InitSwaStagingPool(int block_size, size_t swa_block_byte_size) {
  std::call_once(swa_staging_pool_init_flag_, [&] {
    // SWA 与主 KV 的并发模型一样（线程数 × 预留倍数），但"每请求 block 数"不同：
    // SWA 只传选中的少量 block（默认上限 4），用 max_step_tokens 估会放大两个数量级，
    // 白白吃掉 pinned memory。用 KLLM_GC_SWA_BLOCKS_PER_REQ 作为 per-request 上界。
    // SWA staging pool：与主 KV **完全独立配置**，按 KLLM_GC_SWA_POOL_MB（默认 512 MiB）申请。
    // SWA 每个请求只需要少数几个 block（尾部窗口），512 MiB 已经能覆盖几十个并发请求。
    const int64_t swa_pool_mb = GcEnvInt("KLLM_GC_SWA_POOL_MB", 512);
    const size_t swa_pool_bytes = static_cast<size_t>(std::max<int64_t>(swa_pool_mb, 1)) * 1024 * 1024;
    // 同主 KV：远端按 swa_value_bytes（64B 头 + payload + 64B 尾）收发，本地槽位步长按 64B 对齐。
    const size_t swa_value_bytes = GcValueBytes(swa_block_byte_size);
    const size_t swa_item_bytes = GcStagingStrideBytes(swa_value_bytes);
    size_t pool_count = std::max<size_t>(swa_pool_bytes / std::max<size_t>(swa_item_bytes, 1), size_t(4));
    KLLM_LOG_INFO << "swa staging pool sizing: KLLM_GC_SWA_POOL_MB=" << swa_pool_mb
                  << " MiB, block_size=" << swa_block_byte_size << " => blocks=" << pool_count
                  << ", value_bytes=" << swa_value_bytes << ", stride=" << swa_item_bytes
                  << ", total=" << ((pool_count * swa_item_bytes) >> 20) << " MiB";

    {
      size_t attempt_blocks = pool_count;
      while (swa_staging_pool_ == nullptr) {
        try {
          swa_staging_pool_ = std::make_unique<StagingBufferPool>(attempt_blocks, swa_item_bytes);
        } catch (const std::exception& e) {
          KLLM_LOG_ERROR << "SwaStagingBufferPool alloc failed, blocks=" << attempt_blocks
                         << " total_bytes=" << (attempt_blocks * swa_item_bytes) << " what=" << e.what();
          cudaGetLastError();
          swa_staging_pool_.reset();
          if (attempt_blocks <= 4) {
            return;
          }
          attempt_blocks = std::max<size_t>(4, attempt_blocks / 2);
        }
      }
      pool_count = attempt_blocks;
    }

    auto reg_result = client_->RegisterLocalMemory(swa_staging_pool_->BasePtr(), swa_staging_pool_->TotalBytes(),
                                                   "cpu:0", false, true);
    if (!reg_result.has_value()) {
      KLLM_LOG_ERROR << "InitSwaStagingPool: RegisterLocalMemory failed, error=" << reg_result.error();
      swa_staging_pool_.reset();
      return;
    }

    KLLM_LOG_INFO << "InitSwaStagingPool: " << swa_staging_pool_->BlockCount() << " blocks"
                  << ", total=" << swa_staging_pool_->TotalBytes() << " bytes"
                  << ", block_size=" << swa_block_byte_size << ", item_bytes=" << swa_item_bytes
                  << ", max_step_tokens=" << max_step_tokens_;
  });
}

// ======================== 超时预算模型 ========================

MooncakeConnector::GcBudget MooncakeConnector::ComputeBudget(int64_t keys, int64_t bytes, bool is_put,
                                                             int64_t cap_ms) const {
  GcBudget b;
  b.keys = std::max<int64_t>(keys, 0);
  b.bytes = std::max<int64_t>(bytes, 0);
  b.cap_ms = cap_ms;

  // 三段式：固定开销 + key 数 × 单 key RPC 开销 + 字节数 / 实测有效带宽。
  // 每一项都乘安全系数，避免正好卡在实测中位数上。
  b.fixed_us = static_cast<int64_t>(static_cast<double>(budget_fixed_overhead_ms_) * 1000.0 * budget_safety_);
  b.rpc_us = static_cast<int64_t>(
      static_cast<double>(b.keys * static_cast<int64_t>(budget_per_key_us_)) * budget_safety_);
  // 标定出来的带宽是**整机聚合**带宽（单流压测）。线上 N 张卡会并发做同一次 put/get，
  // 共享同一条 TCP/RDMA 通道，因此每次操作能分到的带宽是 aggregate/N。
  // 实测（8 卡并发 put 5.4MB SWA block）：单卡有效带宽 ≈0.35MB/ms，而单流实测 2.95MB/ms，
  // 正好是 1/8 —— 不除以 device_count 会把预算算小 8 倍，导致传输被 deadline 截断。
  const double aggregate_bw = is_put ? budget_put_bw_mb_per_ms_ : budget_get_bw_mb_per_ms_;
  const double bw_mb_per_ms = aggregate_bw / static_cast<double>(std::max(device_count_, 1));
  // bytes / (MB/ms) = ms；再换算成 us 与上面两项统一单位。
  const double transfer_ms =
      bw_mb_per_ms > 0.0 ? (static_cast<double>(b.bytes) / (1024.0 * 1024.0)) / bw_mb_per_ms : 0.0;
  b.transfer_us = static_cast<int64_t>(transfer_ms * 1000.0 * budget_safety_);

  const int64_t raw_us = b.fixed_us + b.rpc_us + b.transfer_us;
  b.raw_ms = (raw_us + 999) / 1000;  // 向上取整：宁可多给 1ms，也不要因为取整把预算算少

  int64_t budget_ms = b.raw_ms;
  if (budget_ms < budget_min_ms_) {
    budget_ms = budget_min_ms_;
    b.floored = true;
  }
  if (b.cap_ms > 0 && budget_ms > b.cap_ms) {
    budget_ms = b.cap_ms;
    b.capped = true;
  }
  b.budget_ms = budget_ms;
  return b;
}

void MooncakeConnector::LogBudgetLine(const char* op, const GcBudget& budget, int64_t elapsed_us, int64_t actual_bytes,
                                      int64_t keys_done, int64_t keys_total, bool timed_out) {
  // 预算对账行：算出来的预算 / 实际耗时 / 实际字节 / key 数必须同时可见，
  // 否则「预算是否合理」无法从日志验证。slow 超阈值时升到 WARNING 便于 grep。
  const int64_t elapsed_ms = elapsed_us / 1000;
  const char* level = (timed_out || elapsed_ms > budget.budget_ms) ? "GC-BUDGET-SLOW" : "GC-BUDGET";
  std::ostringstream oss;
  oss << "[" << level << "] op=" << op << " dev=" << device_id_ << " budget_ms=" << budget.budget_ms
      << " raw_ms=" << budget.raw_ms << " cap_ms=" << budget.cap_ms << " elapsed_ms=" << elapsed_ms
      << " bytes=" << actual_bytes << " keys=" << keys_done << "/" << keys_total
      << " model{fixed=" << budget.fixed_us << "us rpc=" << budget.rpc_us << "us xfer=" << budget.transfer_us
      << "us}" << " timed_out=" << (timed_out ? 1 : 0) << " capped=" << (budget.capped ? 1 : 0)
      << " floored=" << (budget.floored ? 1 : 0);
  if (timed_out || elapsed_ms > budget.budget_ms) {
    KLLM_LOG_WARNING << oss.str();
  } else {
    KLLM_LOG_INFO << oss.str();
  }
}

// ======================== Initialize ========================

Status MooncakeConnector::Initialize(const GlobalCacheConnectorConfig& config) {
  // 必须在 Client::Create / TransferEngine 初始化之前生效。
  GcApplyMooncakeTimeoutEnv(config);
  KLLM_LOG_INFO << "Initialize start"
                << ", endpoint=" << config.service_endpoint << ", protocol=" << config.protocol
                << ", master_server_addr=" << config.master_server_addr << ", device_id=" << config.device_id
                << ", device_count=" << config.device_count;

  if (initialized_) {
    KLLM_LOG_WARNING << "Initialize already initialized, skipped";
    return Status(RetCode::RET_INVALID_ARGUMENT, "MooncakeConnector already initialized.");
  }

  // 1. Resolve local IP
  std::string resolved_ip;
  std::string resolved_ip_source = "auto_detect";
  {
    const char* bind_addr_env = std::getenv("MC_TCP_BIND_ADDRESS");
    if (bind_addr_env != nullptr && bind_addr_env[0] != '\0') {
      resolved_ip = bind_addr_env;
      resolved_ip_source = "env:MC_TCP_BIND_ADDRESS";
      KLLM_LOG_INFO << "using MC_TCP_BIND_ADDRESS=" << resolved_ip;
    } else {
      std::string master_host = config.master_server_addr;
      std::string master_port = "50051";
      auto colon_pos = master_host.find(':');
      if (colon_pos != std::string::npos) {
        master_port = master_host.substr(colon_pos + 1);
        master_host = master_host.substr(0, colon_pos);
      }

      struct addrinfo hints{}, *master_res = nullptr;
      hints.ai_family = AF_INET;
      hints.ai_socktype = SOCK_DGRAM;
      int gai_ret = getaddrinfo(master_host.c_str(), master_port.c_str(), &hints, &master_res);
      if (gai_ret == 0 && master_res) {
        int udp_sock = socket(AF_INET, SOCK_DGRAM, 0);
        if (udp_sock >= 0) {
          if (connect(udp_sock, master_res->ai_addr, master_res->ai_addrlen) == 0) {
            struct sockaddr_in local_addr{};
            socklen_t local_len = sizeof(local_addr);
            if (getsockname(udp_sock, reinterpret_cast<struct sockaddr*>(&local_addr), &local_len) == 0) {
              char ip_buf[INET_ADDRSTRLEN];
              inet_ntop(AF_INET, &local_addr.sin_addr, ip_buf, sizeof(ip_buf));
              resolved_ip = ip_buf;
            }
          }
          close(udp_sock);
        }
        freeaddrinfo(master_res);
      }

      if (resolved_ip.empty()) {
        KLLM_LOG_WARNING << "Initialize failed to detect local IP"
                         << " via master_server_addr=" << config.master_server_addr << ", falling back to 127.0.0.1";
        resolved_ip = "127.0.0.1";
        resolved_ip_source = "fallback:127.0.0.1";
      }
    }
  }
  local_ip_v4_ = ParseIpv4NetworkOrder(resolved_ip);
  if (local_ip_v4_ == 0) {
    KLLM_LOG_WARNING << "failed to parse local IPv4 for value header meta, ip=0.0.0.0, resolved_ip="
                     << resolved_ip << ", source=" << resolved_ip_source;
  }
  executor_id_ = ParseGcExecutorId(std::getenv("KSANA_EXECUTOR_ID"));

  // 2–3. 选 ephemeral 端口并 Client::Create。
  // bind→close→Create 之间存在 TOCTOU：多卡并发初始化时端口可能被抢走，需换端口重试。
  std::optional<std::string> device_names;
  if (!config.rdma_devices.empty()) {
    device_names = config.rdma_devices;
  }

  constexpr int kClientCreateMaxAttempts = 8;
  bool client_created = false;
  for (int attempt = 1; attempt <= kClientCreateMaxAttempts; ++attempt) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) {
      KLLM_LOG_ERROR << "socket() failed: " << strerror(errno);
      return Status(RetCode::RET_RUNTIME_FAILED, "Failed to create socket for ephemeral port");
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = 0;
    if (bind(sock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
      close(sock);
      KLLM_LOG_ERROR << "bind() failed: " << strerror(errno);
      return Status(RetCode::RET_RUNTIME_FAILED, "Failed to bind ephemeral port");
    }
    socklen_t addrlen = sizeof(addr);
    if (getsockname(sock, reinterpret_cast<struct sockaddr*>(&addr), &addrlen) != 0) {
      close(sock);
      KLLM_LOG_ERROR << "getsockname() failed: " << strerror(errno);
      return Status(RetCode::RET_RUNTIME_FAILED, "Failed to get ephemeral port");
    }
    const int port = ntohs(addr.sin_port);
    close(sock);

    local_hostname_ = resolved_ip + ":" + std::to_string(port);
    auto client_opt = mooncake::Client::Create(local_hostname_, config.service_endpoint, config.protocol, device_names,
                                               config.master_server_addr);
    if (client_opt.has_value()) {
      client_ = client_opt.value();
      client_created = true;
      if (attempt > 1) {
        KLLM_LOG_WARNING << "Client::Create succeeded after retry, attempt=" << attempt
                         << ", local_hostname=" << local_hostname_ << ", device_id=" << config.device_id;
      }
      break;
    }
    KLLM_LOG_WARNING << "Client::Create failed, attempt=" << attempt << "/" << kClientCreateMaxAttempts
                     << ", local_hostname=" << local_hostname_ << ", device_id=" << config.device_id
                     << " (ephemeral port may have been taken between close() and Create())";
    if (attempt < kClientCreateMaxAttempts) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20 * attempt));
    }
  }
  if (!client_created) {
    KLLM_LOG_ERROR << "Client::Create failed after " << kClientCreateMaxAttempts
                   << " attempts, last_local_hostname=" << local_hostname_ << ", device_id=" << config.device_id;
    return Status(RetCode::RET_RUNTIME_FAILED, "mooncake::Client::Create failed");
  }

  // 3.5 分段探针与 staging pool 规模（env 可调，默认值面向线上排查）
  profile_enabled_ = GcEnvInt("KLLM_GC_PROFILE", 1) != 0;
  profile_every_ = static_cast<int>(GcEnvInt("KLLM_GC_PROFILE_EVERY", 0));
  profile_slow_us_ = GcEnvInt("KLLM_GC_SLOW_MS", 200) * 1000;
  profile_stats_interval_us_ = GcEnvInt("KLLM_GC_STATS_SEC", 10) * 1000 * 1000;
  next_profile_log_us_.store(GcNowUs() + profile_stats_interval_us_);
  // staging pool 的线程数：Query 与 Put 各自有 fetch_thread_num 个线程，共用同一个 pool，
  // 所以默认按 2 倍的 fetch_thread_num 计算；KLLM_GC_STAGING_POOL_THREADS 可显式覆盖。
  staging_pool_threads_ = static_cast<int>(GcEnvInt("KLLM_GC_STAGING_POOL_THREADS",
                                                    static_cast<int64_t>(std::max(config.fetch_thread_num, 1) * 2)));
  staging_pool_spare_ = GcEnvDouble("KLLM_GC_STAGING_POOL_SPARE", 2.0);  // 2.0 = 再预留 1 倍 buffer
  // SWA 单请求上限：一个请求只传有限个 SWA block（默认按 4 估），不要用 step/max 长度去估。
  swa_blocks_per_req_ = static_cast<int>(std::max<int64_t>(GcEnvInt("KLLM_GC_SWA_BLOCKS_PER_REQ", 4), 1));
  staging_get_timeout_ms_ = static_cast<int>(std::max<int64_t>(GcEnvInt("KLLM_GC_STAGING_GET_TIMEOUT_MS", 500), 1));
  KLLM_LOG_INFO << "gc profile: enabled=" << profile_enabled_ << ", every=" << profile_every_
                << ", slow_ms=" << (profile_slow_us_ / 1000) << ", stats_sec=" << (profile_stats_interval_us_ / 1000000)
                << ", staging_pool_threads=" << staging_pool_threads_ << ", staging_pool_spare=" << staging_pool_spare_;

  // 4. Store max_step_tokens for lazy pool init
  max_step_tokens_ = config.max_step_tokens;
  max_token_len_ = config.max_token_len;
  // 单次 put/get 操作的硬上限；<=0 表示不限制（只由 Mooncake 的默认超时兜底）。
  put_timeout_ms_ = config.put_timeout_ms;
  get_timeout_ms_ = config.timeout_ms;
  // 单次 metadata RPC 的上限：和写进 MC_RPC_TIMEOUT_MS 的算法保持一致（clamp 到操作上限）。
  rpc_timeout_ms_ = config.rpc_timeout_ms;
  for (const int op_cap_ms : {get_timeout_ms_, put_timeout_ms_}) {
    if (op_cap_ms > 0 && (rpc_timeout_ms_ <= 0 || op_cap_ms < rpc_timeout_ms_)) {
      rpc_timeout_ms_ = op_cap_ms;
    }
  }
  KLLM_LOG_INFO << "gc rpc timeout: per_rpc_cap=" << rpc_timeout_ms_ << "ms (<=0 means no per-call override)";

  // 超时预算模型参数：标定值来自 config（yaml），KLLM_GC_BUDGET_* 可现场覆盖，
  // 便于换机器/换协议时做一次标定而不用改代码。
  budget_fixed_overhead_ms_ =
      static_cast<int>(std::max<int64_t>(GcEnvInt("KLLM_GC_BUDGET_FIXED_MS", config.budget_fixed_overhead_ms), 0));
  budget_per_key_us_ =
      static_cast<int>(std::max<int64_t>(GcEnvInt("KLLM_GC_BUDGET_PER_KEY_US", config.budget_per_key_us), 0));
  budget_get_bw_mb_per_ms_ = GcEnvDouble("KLLM_GC_BUDGET_GET_BW_MB_PER_MS", config.budget_get_bandwidth_mb_per_ms);
  budget_put_bw_mb_per_ms_ = GcEnvDouble("KLLM_GC_BUDGET_PUT_BW_MB_PER_MS", config.budget_put_bandwidth_mb_per_ms);
  if (budget_get_bw_mb_per_ms_ <= 0.0) {
    budget_get_bw_mb_per_ms_ =
        config.budget_get_bandwidth_mb_per_ms > 0.0 ? config.budget_get_bandwidth_mb_per_ms : 1.0;
  }
  if (budget_put_bw_mb_per_ms_ <= 0.0) {
    budget_put_bw_mb_per_ms_ =
        config.budget_put_bandwidth_mb_per_ms > 0.0 ? config.budget_put_bandwidth_mb_per_ms : 1.0;
  }
  budget_safety_ = GcEnvDouble("KLLM_GC_BUDGET_SAFETY", config.budget_safety_factor);
  if (budget_safety_ < 1.0) {
    budget_safety_ = 1.0;
  }
  budget_min_ms_ = static_cast<int>(std::max<int64_t>(GcEnvInt("KLLM_GC_BUDGET_MIN_MS", config.budget_min_ms), 1));
  KLLM_LOG_INFO << "gc timeout budget model: get_cap=" << get_timeout_ms_ << "ms, put_cap=" << put_timeout_ms_
                << "ms, fixed=" << budget_fixed_overhead_ms_ << "ms, per_key=" << budget_per_key_us_
                << "us, get_bw=" << budget_get_bw_mb_per_ms_ << "MB/ms, put_bw=" << budget_put_bw_mb_per_ms_
                << "MB/ms, safety=" << budget_safety_ << ", min=" << budget_min_ms_ << "ms";

  // 保存多卡分片信息，PutGlobalCacheBlocks 中按 device_id/device_count 平分上传任务，
  // 避免多张卡重复上传内容完全一致的 block。
  device_id_ = config.device_id;
  device_count_ = config.device_count > 0 ? config.device_count : 1;
  // key 隔离 PP stage；不改变本 stage 整包 layer_index=0。
  pp_rank_ = config.pp_rank;
  pp_size_ = config.pp_size > 0 ? config.pp_size : 1;
  debug_key_log_ = config.debug_key_log;
  // 上传信息日志默认开（每次 BatchPut 一行）；KLLM_GC_PUT_LOG=0 可整体静音。
  gc_put_log_ = GcEnvInt("KLLM_GC_PUT_LOG", 1) != 0;
  // 入库前语义校验：不做开关，恒开（校验已下沉到原生 Client::BatchPut 的
  // ValueVerifySpec 参数分支，connector 侧不再回读、不再持有 scratch）。

  // 5. 本进程一律作为 pure requester：不向 store 贡献 segment。
  //    KV pool 由 bootstrap 在 master 所在节点拉起的独立 mooncake_client 持有
  //    （见 python/ksana_llm/global_cache_bootstrap.py），serving/executor 只做 Put/Get。
  KLLM_LOG_INFO << "pure requester mode: no local segment; Put/Query use the shared store"
                << ", local_hostname=" << local_hostname_ << ", endpoint=" << config.service_endpoint
                << ", protocol=" << config.protocol;

  return FinishInitialize(config);
}

Status MooncakeConnector::FinishInitialize(const GlobalCacheConnectorConfig& config) {
  initialized_ = true;

  // Put 热 key 窗口：0=关闭；>0 时仅窗口内第二次及以后出现才上传。
  put_hotkey_window_us_ = config.put_hotkey_window_sec > 0 ? config.put_hotkey_window_sec * 1000000 : 0;
  {
    std::lock_guard<std::mutex> lock(put_hotkey_mu_);
    put_hotkey_last_us_.clear();
  }

  // Query H2D / Put D2H 各一组拷贝流，与计算流隔离；仅在成功初始化后创建。
  InitCopyStreamPools(config.fetch_thread_num);

  KLLM_LOG_INFO << "Initialize success"
                << ", local_hostname=" << local_hostname_ << ", local_ip=" << FormatIpv4(local_ip_v4_)
                << ", endpoint=" << config.service_endpoint << ", protocol=" << config.protocol
                << ", max_step_tokens=" << max_step_tokens_
                << ", put_hotkey_window_sec=" << config.put_hotkey_window_sec
                << ", executor_id=" << executor_id_;

  // Eagerly initialize staging pool if block config is available (avoids first-request latency).
  if (config.block_token_num > 0 && config.block_byte_size > 0) {
    InitStagingPool(config.block_token_num, config.block_byte_size);
  }
  if (config.block_token_num > 0 && config.swa_block_byte_size > 0) {
    InitSwaStagingPool(config.block_token_num, config.swa_block_byte_size);
  }

  return Status();
}

// ======================== SWA 命中边界对齐 ========================

int MooncakeConnector::AlignHitBoundaryBySwa(const std::vector<int>& token_ids, int tp_rank, int layer_index,
                                             int block_size, int start_block, int fa_contig_end,
                                             const GlobalCacheSwaContext& swa_ctx, GlobalCacheSwaResult* swa_result,
                                             const std::vector<std::string>& block_hashes,
                                             const std::vector<GcDigest>& block_digests, int hash_start_block,
                                             int64_t remaining_ms) {
  (void)token_ids;
  (void)tp_rank;
  // 操作预算已耗尽：不再发起 SWA 查询/拉取，按无扩展处理（请求继续走本地）。
  if (remaining_ms <= 0) {
    KLLM_LOG_WARNING << "swa align skipped: get op budget exhausted";
    return start_block;
  }
  const auto swa_op_begin = std::chrono::steady_clock::now();
  const int window = static_cast<int>(std::max<size_t>(swa_ctx.swa_window_block_num, 1));
  KLLM_LOG_DEBUG << "swa align enter: start_block=" << start_block << ", fa_contig_end=" << fa_contig_end
                 << ", window=" << window << ", local_swa=" << swa_ctx.local_swa_block_idxs.size()
                 << ", local_ptrs=" << swa_ctx.swa_block_ptrs.size();
  if (fa_contig_end <= start_block) {
    return start_block;
  }

  // 本地 SWA 落点：拉下来的内容只能写进这些位置，因此它也是边界合法性的判据之一。
  std::unordered_map<size_t, void*> local_swa_ptrs;
  const size_t local_swa_num = std::min(swa_ctx.local_swa_block_idxs.size(), swa_ctx.swa_block_ptrs.size());
  for (size_t i = 0; i < local_swa_num; ++i) {
    local_swa_ptrs[swa_ctx.local_swa_block_idxs[i]] = swa_ctx.swa_block_ptrs[i];
  }
  size_t local_min_idx = 0;
  size_t local_max_idx = 0;
  bool local_first = true;
  for (const auto& kv : local_swa_ptrs) {
    if (local_first) {
      local_min_idx = kv.first;
      local_max_idx = kv.first;
      local_first = false;
    } else {
      local_min_idx = std::min(local_min_idx, kv.first);
      local_max_idx = std::max(local_max_idx, kv.first);
    }
  }

  // 只需查 [start_block, fa_contig_end)：边界不会超过主 KV 连续命中上界。
  std::vector<std::string> swa_keys;
  swa_keys.reserve(static_cast<size_t>(fa_contig_end - start_block));
  for (int bi = start_block; bi < fa_contig_end; ++bi) {
    const size_t hash_idx = static_cast<size_t>(bi - hash_start_block);
    if (hash_idx >= block_hashes.size()) {
      KLLM_LOG_ERROR << "prefix hash missing for block=" << bi;
      return start_block;
    }
    // SWA 按本卡 device_id_ 分 key（与主 KV 调用方 tp_rank 可能不同）。
    swa_keys.push_back(MakeSwaBlockKey(block_hashes[hash_idx], device_id_, pp_rank_, layer_index, bi));
  }

  decltype(client_->BatchIsExist(swa_keys)) swa_exist;
  {
    // SWA 对齐的 exist 也吃操作预算：否则存储挂掉时这一步会独自耗掉整个 RPC 默认超时。
    ScopedRpcTimeout rpc_timeout(remaining_ms, rpc_timeout_ms_);
    swa_exist = client_->BatchIsExist(swa_keys);
  }
  if (swa_exist.size() != swa_keys.size()) {
    KLLM_LOG_ERROR << "SWA BatchIsExist size mismatch, got=" << swa_exist.size() << "/" << swa_keys.size();
    return start_block;
  }

  auto exists = [](const auto& results, size_t i) { return results[i].has_value() && results[i].value(); };

  // 从最远往回找第一个满足「末 window 个位置可用」的边界。
  // 位置 < start_block 落在本地命中范围内，其 SWA 由本地保证有效，无需全局内容。
  auto swa_usable = [&](int idx) {
    if (idx < start_block) {
      return true;
    }
    return exists(swa_exist, idx - start_block) && local_swa_ptrs.count(static_cast<size_t>(idx)) > 0;
  };

  size_t swa_exist_cnt = 0;
  for (size_t i = 0; i < swa_exist.size(); ++i) {
    if (exists(swa_exist, i)) {
      ++swa_exist_cnt;
    }
  }

  int boundary = start_block;
  for (int b = fa_contig_end; b > start_block; --b) {
    bool ok = true;
    for (int idx = std::max(b - window, 0); idx < b; ++idx) {
      if (!swa_usable(idx)) {
        ok = false;
        break;
      }
    }
    if (ok) {
      boundary = b;
      break;
    }
  }

  // DEBUG 埋点：SWA 对齐结论的输入/输出，便于定位「查到主 KV 却被整段丢弃」。
  KLLM_LOG_DEBUG << "swa align: boundary=" << boundary << ", start_block=" << start_block
                 << ", fa_contig_end=" << fa_contig_end << ", window=" << window << ", swa_exist="
                 << swa_exist_cnt << "/" << swa_exist.size() << ", local_swa=" << local_swa_ptrs.size()
                 << ", local_idx=[" << local_min_idx << "," << local_max_idx << "]";

  if (boundary <= start_block) {
    return start_block;
  }

  // 把边界窗口内需要全局内容的位置拉下来。
  std::vector<int> need_idxs;
  for (int idx = std::max(boundary - window, start_block); idx < boundary; ++idx) {
    need_idxs.push_back(idx);
  }

  if (!need_idxs.empty()) {
    RecordSwaBlocksPerReq("QuerySwa", need_idxs.size());
    InitSwaStagingPool(block_size, swa_ctx.swa_block_byte_size);
    if (!swa_staging_pool_) {
      KLLM_LOG_WARNING << "swa staging pool unavailable, drop global extension";
      return start_block;
    }

    struct SwaHit {
      std::string key;
      int block_idx;
      StagingBuffer* staging;
    };
    std::vector<SwaHit> hits;
    std::unordered_map<std::string, std::vector<mooncake::Slice>> slices_map;
    // 一次取齐（全有或全无）：SWA 每请求只有几个 block，取不到就整体放弃，
    // 不能只拿一半——边界窗口不完整就无法对齐，拿了也没用。
    {
      const size_t batch = std::min(need_idxs.size(), swa_staging_pool_->BlockCount());
      std::vector<StagingBuffer*> bufs = swa_staging_pool_->GetN(batch, staging_get_timeout_ms_);
      if (bufs.size() != need_idxs.size()) {
        KLLM_LOG_WARNING << "swa staging GetN failed: need=" << need_idxs.size() << " got=" << bufs.size()
                         << " timeout_ms=" << staging_get_timeout_ms_ << ", free=" << swa_staging_pool_->FreeCount()
                         << "/" << swa_staging_pool_->BlockCount();
        swa_staging_pool_->PutN(bufs);
        return start_block;
      }
      const size_t swa_value_bytes = GcValueBytes(swa_ctx.swa_block_byte_size);
      for (size_t k = 0; k < need_idxs.size(); ++k) {
        const std::string& key = swa_keys[need_idxs[k] - start_block];
        slices_map[key] = {{bufs[k]->ptr, swa_value_bytes}};
        hits.push_back({key, need_idxs[k], bufs[k]});
      }
    }

    // 边界窗口 SWA 拉到 staging 后，走独立 query H2D stream 写入本地 SWA（与 FA Query 同模型）。
    bool all_ok = hits.size() == need_idxs.size();
    if (all_ok) {
      std::vector<std::string> hit_keys;
      hit_keys.reserve(hits.size());
      for (const auto& h : hits) {
        hit_keys.push_back(h.key);
      }
      // 前面的 RPC 可能已经吃掉一部分预算；用剩余预算约束这次数据传输，
      // 预算耗尽则直接放弃 SWA 扩展（已申请的 staging 由下方统一归还）。
      const auto swa_elapsed = std::chrono::steady_clock::now() - swa_op_begin;
      const int64_t swa_elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(swa_elapsed).count();
      const int64_t local_remaining_ms = remaining_ms - swa_elapsed_ms;
      decltype(client_->BatchGet(hit_keys, slices_map)) get_results;
      if (local_remaining_ms > 0) {
        ScopedTransferTimeout transfer_timeout(local_remaining_ms);
        ScopedRpcTimeout rpc_timeout(local_remaining_ms, rpc_timeout_ms_);
        get_results = client_->BatchGet(hit_keys, slices_map);
      } else {
        KLLM_LOG_WARNING << "swa align: get op budget exhausted before BatchGet";
      }
      all_ok = local_remaining_ms > 0 && get_results.size() == hits.size();
      std::vector<size_t> pending_h2d;
      pending_h2d.reserve(hits.size());
      for (size_t i = 0; i < hits.size() && all_ok; ++i) {
        if (!get_results[i].has_value()) {
          KLLM_LOG_WARNING << "BatchGet failed for swa block=" << hits[i].block_idx
                           << ", error=" << get_results[i].error();
          all_ok = false;
          break;
        }
        // 与主 KV 同口径：SWA value 也带 64B 头部（完整摘要 + 写入元信息）与 64B 尾部（CRC32C），
        // 校验不过就整体放弃扩展（按 miss 处理）。
        const size_t digest_idx = static_cast<size_t>(hits[i].block_idx - start_block);
        if (digest_idx >= block_digests.size()) {
          KLLM_LOG_WARNING << "missing full digest for swa block=" << hits[i].block_idx;
          all_ok = false;
          break;
        }
        GcValueCheckDetail check_detail{};
        const GcValueCheckResult value_check = CheckGcValue(
            hits[i].staging->ptr, GcValueBytes(swa_ctx.swa_block_byte_size), swa_ctx.swa_block_byte_size,
            block_digests[digest_idx].data(), &check_detail);
        if (value_check != GcValueCheckResult::kOk) {
          KLLM_LOG_WARNING << FormatGcValueBadReadLog("swa", hits[i].key, check_detail, token_ids.size());
          all_ok = false;
          break;
        }
        pending_h2d.push_back(i);
      }
      if (all_ok && !pending_h2d.empty()) {
        if (query_h2d_streams_.empty()) {
          KLLM_LOG_WARNING << "query_h2d_streams empty, drop global extension";
          all_ok = false;
        } else {
          try {
            SetDevice(device_id_);
            Stream& h2d_stream = GetQueryH2DStream();
            for (size_t hi : pending_h2d) {
              void* dst = local_swa_ptrs[static_cast<size_t>(hits[hi].block_idx)];
              // 跳过 value 头部，只把 SWA 数据体写进本地 SWA 落点。
              void* src = static_cast<uint8_t*>(hits[hi].staging->ptr) + kGcValueHeaderBytes;
              if (dst == nullptr || src == nullptr) {
                KLLM_LOG_WARNING << "H2D bad ptr for swa block=" << hits[hi].block_idx;
                all_ok = false;
                break;
              }
              MemcpyAsync(dst, src, swa_ctx.swa_block_byte_size, MEMCPY_HOST_TO_DEVICE, h2d_stream);
            }
            if (all_ok) {
              StreamSynchronize(h2d_stream);
              for (size_t hi : pending_h2d) {
                swa_result->filled_block_idxs.push_back(static_cast<size_t>(hits[hi].block_idx));
              }
            }
          } catch (const std::exception& e) {
            KLLM_LOG_WARNING << "MemcpyAsync H2D failed, error=" << e.what();
            all_ok = false;
          }
        }
      }
    }

    for (auto& h : hits) {
      swa_staging_pool_->Put(h.staging);
    }

    if (!all_ok) {
      swa_result->filled_block_idxs.clear();
      return start_block;
    }
  }

  swa_result->swa_aligned_hit_len = static_cast<size_t>(boundary) * static_cast<size_t>(block_size);
  KLLM_LOG_DEBUG << "start_block=" << start_block << ", fa_contig_end=" << fa_contig_end << ", boundary=" << boundary
                 << ", swa_fetched=" << swa_result->filled_block_idxs.size();
  return boundary;
}

// ======================== QueryAndFetch (BatchGet) ========================

Status MooncakeConnector::QueryAndFetch(const std::vector<int>& token_ids, size_t local_cached_len, int tp_size,
                                        int tp_rank, int layer_index, int block_size, size_t block_byte_size,
                                        const std::vector<void*>& block_ptrs, std::vector<int>& matched_ranges,
                                        bool retry_until_full_hit, int timeout_ms, const GlobalCacheSwaContext* swa_ctx,
                                        GlobalCacheSwaResult* swa_result) {
  matched_ranges.clear();
  if (swa_result != nullptr) {
    *swa_result = GlobalCacheSwaResult{};
  }

  if (!initialized_ || block_size <= 0) {
    return Status();
  }

  if (token_ids.empty() || block_ptrs.empty()) {
    return Status();
  }

  if (swa_ctx != nullptr && swa_result == nullptr) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "QueryAndFetch: swa_ctx given without swa_result.");
  }

  // 单次 get 操作的预算：从进入本函数开始计时，覆盖 Exist / SWA 对齐 / 所有
  // BatchGet 与重试。到点立即停止，返回已经拿到的部分命中（请求继续走本地）。
  // 预算按实际工作量推导（见 ComputeBudget），timeout_ms 只作为硬上限；
  // timeout_ms<=0 视为不限制（调用方解析时已保证正数，这里只做防御）。
  const auto op_begin = std::chrono::steady_clock::now();
  const int64_t cap_ms = timeout_ms > 0 ? static_cast<int64_t>(timeout_ms) : 0;
  // 第一段预算只覆盖 BatchIsExist：key 数已知，字节数为 0。查到命中数后会重算。
  GcBudget budget = ComputeBudget(0, 0, /*is_put=*/false, cap_ms);
  auto deadline = op_begin + std::chrono::hours(24);

  InitStagingPool(block_size, block_byte_size);  // fallback if not eagerly initialized

  // 预算从 staging 池初始化之后开始计：cudaHostAlloc + 内存注册是一次性的启动成本
  // （实测主 KV 池 ~1.7s、SWA 池 ~390ms），不属于任何一次 get/put 的工作量。
  // 若把它算进操作预算，首次调用会被 deadline 立刻判超时（实测会直接把 put 侧熔断打开）。
  const auto budget_begin = std::chrono::steady_clock::now();

  // ---- 分段计时 ----
  int64_t stage_us[GC_STAGE_COUNT] = {0};
  int64_t t_cursor = GcNowUs();
  const int64_t t_op_begin = t_cursor;
  auto mark = [&](int stage) {
    const int64_t now = GcNowUs();
    stage_us[stage] += now - t_cursor;
    t_cursor = now;
  };
  uint64_t profile_pool_blocked = 0;
  uint64_t profile_errors = 0;
  // value 头部校验失败的块数（key 撞了别的前缀 / 旧格式条目 / 头部损坏），这些块按 miss 处理。
  uint64_t value_check_fail_count = 0;

  int total_tokens = static_cast<int>(token_ids.size());
  int total_blocks = static_cast<int>(block_ptrs.size());
  int start_block = static_cast<int>(local_cached_len) / block_size;
  if (total_blocks <= start_block) {
    return Status();
  }

  // 入口只增量扫一次；Exist / Align / Get 共用。
  std::vector<std::string> block_hashes;
  // 同时产出每个 block 的完整 32 字节摘要，用于取回后校验 value 头部（一次增量 SHA-256 两用）。
  std::vector<GcDigest> block_digests;
  HashTokenPrefixesIncremental(token_ids.data(), total_tokens, block_size, start_block, total_blocks, block_hashes,
                               &block_digests);
  mark(GC_STAGE_HASH);

  // SWA：命中上限与满块约束在 Exist 之前收紧扫描上界，避免查到不可用的尾部。
  int exist_end = total_blocks;
  if (swa_ctx != nullptr) {
    const int cap_blocks = static_cast<int>(swa_ctx->max_hit_token_num / static_cast<size_t>(block_size));
    const int full_blocks = total_tokens / block_size;
    exist_end = std::min({total_blocks, cap_blocks, full_blocks});
    if (exist_end <= start_block) {
      return Status();
    }
  }

  // 主 KV Exist 只做一次（重试轮除外）；结果供 SWA 裁剪与首轮 Get 复用。
  std::vector<std::string> fa_keys;
  fa_keys.reserve(static_cast<size_t>(exist_end - start_block));
  for (int bi = start_block; bi < exist_end; ++bi) {
    const size_t hash_idx = static_cast<size_t>(bi - start_block);
    if (hash_idx >= block_hashes.size()) {
      break;
    }
    fa_keys.push_back(MakeBlockKey(block_hashes[hash_idx], tp_rank, pp_rank_, layer_index, bi));
  }
  if (fa_keys.empty()) {
    return Status();
  }

  // 第一段预算：只有 BatchIsExist 这一批 key，没有数据传输。
  budget = ComputeBudget(static_cast<int64_t>(fa_keys.size()), 0, /*is_put=*/false, cap_ms);
  deadline = budget_begin + std::chrono::milliseconds(budget.budget_ms);

  if (GcRemainingMs(deadline) <= 0) {
    KLLM_LOG_WARNING << "QueryAndFetch: get op budget exhausted before BatchIsExist";
    return Status();
  }
  // BatchIsExist 是单次 master RPC：除了 MC_RPC_TIMEOUT_MS 兜底，还要按本次操作
  // 的剩余预算逐次下发（补丁 0003），否则 master 挂掉时这一步会独自吃掉整个默认超时。
  decltype(client_->BatchIsExist(fa_keys)) fa_exist;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(deadline), rpc_timeout_ms_);
    fa_exist = client_->BatchIsExist(fa_keys);
  }
  if (fa_exist.size() != fa_keys.size()) {
    KLLM_LOG_ERROR << "BatchIsExist size mismatch, expected=" << fa_keys.size() << ", got=" << fa_exist.size();
    return Status(RetCode::RET_RUNTIME_FAILED, "BatchIsExist result size mismatch");
  }

  mark(GC_STAGE_EXIST);
  auto fa_key_exists = [&](size_t i) { return fa_exist[i].has_value() && fa_exist[i].value(); };

  // 第二段预算：按**实际命中**重算，覆盖 SWA 对齐 + 所有 BatchGet + 重试。
  //   keys  = BatchIsExist 的 key 数 + BatchGet 的 key 数
  //   bytes = 命中的 block 数 × block_byte_size
  // 冷请求（命中 0）与热请求（整段命中）因此拿到完全不同的预算，而不是同一个固定常数。
  {
    int64_t hit_keys = 0;
    for (size_t i = 0; i < fa_keys.size(); ++i) {
      if (fa_key_exists(i)) {
        ++hit_keys;
      }
    }
    int64_t budget_keys = static_cast<int64_t>(fa_keys.size()) + hit_keys;
    int64_t budget_bytes = hit_keys * static_cast<int64_t>(GcValueBytes(block_byte_size));
    if (swa_ctx != nullptr) {
      // SWA 对齐会再做一次 exist + 一次 get，单请求最多 swa_blocks_per_req_ 个块。
      const int64_t swa_est = std::max<int64_t>(swa_blocks_per_req_, 1);
      budget_keys += swa_est * 2;
      budget_bytes += swa_est * static_cast<int64_t>(GcValueBytes(swa_ctx->swa_block_byte_size));
    }
    budget = ComputeBudget(budget_keys, budget_bytes, /*is_put=*/false, cap_ms);
    deadline = budget_begin + std::chrono::milliseconds(budget.budget_ms);
  }

  // 连续前缀上界（开区间）；非 SWA 路径仍可按非整段连续命中拉后续洞后块。
  int fa_contig_end = start_block;
  for (size_t i = 0; i < fa_keys.size(); ++i) {
    if (!fa_key_exists(i)) {
      break;
    }
    fa_contig_end = start_block + static_cast<int>(i) + 1;
  }

  // 各 block 是否已知存在：首轮 Get 直接用，避免与上面 Exist 重复。
  std::vector<bool> known_exist(static_cast<size_t>(total_blocks), false);
  for (size_t i = 0; i < fa_keys.size(); ++i) {
    known_exist[static_cast<size_t>(start_block) + i] = fa_key_exists(i);
  }

  if (debug_key_log_) {
    size_t exist_cnt = 0;
    for (size_t i = 0; i < fa_keys.size(); ++i) {
      exist_cnt += fa_key_exists(i) ? 1 : 0;
    }
    KLLM_LOG_WARNING << "[GCKEY-GET] dev=" << device_id_ << ", tp=" << tp_rank << ", pp=" << pp_rank_
                     << ", layer=" << layer_index << ", block_size=" << block_size << ", tokens=" << total_tokens
                     << ", local_cached=" << local_cached_len << ", start_block=" << start_block
                     << ", exist_end=" << exist_end << ", nkeys=" << fa_keys.size() << ", exist=" << exist_cnt
                     << ", contig_end=" << fa_contig_end << ", tok_sig=" << GcTokenSig(token_ids)
                     << ", tok0=" << token_ids.front() << ", tokN=" << token_ids.back()
                     << ", k_first=" << fa_keys.front() << ", k_last=" << fa_keys.back();
  }

  if (swa_ctx != nullptr) {
    total_blocks = AlignHitBoundaryBySwa(token_ids, tp_rank, layer_index, block_size, start_block, fa_contig_end,
                                         *swa_ctx, swa_result, block_hashes, block_digests, start_block,
                                         GcRemainingMs(deadline));
    if (total_blocks <= start_block) {
      return Status();
    }
  }

  KLLM_LOG_DEBUG << "start: total_tokens=" << total_tokens << ", total_blocks=" << total_blocks
                 << ", start_block=" << start_block << ", retry=" << retry_until_full_hit
                 << ", timeout_ms=" << timeout_ms;

  std::vector<bool> block_fetched(static_cast<size_t>(total_blocks), false);
  // 非重试模式下记录本轮已失败/校验不通过的块，分批续拉时跳过，避免重复查/告警同一坏块。
  std::vector<bool> block_failed(static_cast<size_t>(total_blocks), false);
  constexpr int kRetryIntervalMs = 10;
  int attempt = 0;
  int remaining = total_blocks - start_block;
  // 首轮复用入口 Exist；仅 retry 时再查未拉块。
  bool reuse_known_exist = true;
  // 池子小于待拉 block 数时，本轮只能取到一部分；用 chunk_rounds 继续把剩余拉完，
  // 避免旧行为"取不到就 break"把命中长度静默截短。
  int chunk_rounds = 0;
  constexpr int kMaxChunkRounds = 256;
  // 是否因为预算到点而提前停止（用于预算对账日志区分「超时截断」与「本来就 miss」）。
  bool budget_exhausted = false;

  struct HitItem {
    std::string key;
    int block_idx;
    StagingBuffer* staging;
  };

  while (remaining > 0) {
    ++attempt;
    if (GcRemainingMs(deadline) <= 0) {
      KLLM_LOG_WARNING << "get op timeout after " << (attempt - 1) << " attempts, remaining=" << remaining
                       << ", budget_ms=" << budget.budget_ms << ", cap_ms=" << cap_ms;
      budget_exhausted = true;
      break;
    }

    std::vector<std::string> pending_keys;
    std::vector<int> pending_block_indices;
    for (int bi = start_block; bi < total_blocks; ++bi) {
      if (block_fetched[static_cast<size_t>(bi)] || block_failed[static_cast<size_t>(bi)]) {
        continue;
      }
      const size_t hash_idx = static_cast<size_t>(bi - start_block);
      if (hash_idx >= block_hashes.size()) {
        continue;
      }
      pending_keys.push_back(MakeBlockKey(block_hashes[hash_idx], tp_rank, pp_rank_, layer_index, bi));
      pending_block_indices.push_back(bi);
    }

    if (pending_keys.empty()) {
      break;
    }

    std::vector<bool> pending_exist(pending_keys.size(), false);
    if (reuse_known_exist) {
      for (size_t i = 0; i < pending_block_indices.size(); ++i) {
        pending_exist[i] = known_exist[static_cast<size_t>(pending_block_indices[i])];
      }
      reuse_known_exist = false;
    } else {
      decltype(client_->BatchIsExist(pending_keys)) exist_results;
      {
        ScopedRpcTimeout rpc_timeout(GcRemainingMs(deadline), rpc_timeout_ms_);
        exist_results = client_->BatchIsExist(pending_keys);
      }
      mark(GC_STAGE_EXIST);
      if (exist_results.size() != pending_keys.size()) {
        KLLM_LOG_ERROR << "BatchIsExist size mismatch, expected=" << pending_keys.size()
                       << ", got=" << exist_results.size();
        return Status(RetCode::RET_RUNTIME_FAILED, "BatchIsExist result size mismatch");
      }
      for (size_t i = 0; i < pending_keys.size(); ++i) {
        pending_exist[i] = exist_results[i].has_value() && exist_results[i].value();
      }
    }

    std::vector<HitItem> hits;
    std::unordered_map<std::string, std::vector<mooncake::Slice> > slices_map;

    // 一次把本批需要的 buffer 全部取出（全有或全无），而不是逐个 TryGet：
    // 逐个取时两个线程可能各拿一半、然后都卡在等剩下那块，互相等死。
    // 池子装不下就只取池子能装下的量，剩下的留到下一轮 chunk（下面会继续拉）。
    size_t need_bufs = 0;
    for (size_t i = 0; i < pending_keys.size(); ++i) {
      if (pending_exist[i]) {
        ++need_bufs;
      }
    }
    if (need_bufs > 0 && staging_pool_ == nullptr) {
      // InitStagingPool 里分配彻底失败时会留空指针；这里必须挡住，否则 → segfault。
      // 语义上等价于"全局 cache 不可用"，返回空命中而不是让调用方崩。
      KLLM_LOG_WARNING << "staging pool unavailable, skip global fetch, device=" << device_id_;
      mark(GC_STAGE_OTHER);
      return Status();
    }
    bool pool_truncated = false;
    if (need_bufs > 0) {
      const size_t batch = std::min(need_bufs, staging_pool_->BlockCount());
      pool_truncated = (need_bufs > batch);
      std::vector<StagingBuffer*> bufs = staging_pool_->GetN(batch, staging_get_timeout_ms_);
      if (bufs.empty()) {
        ++profile_pool_blocked;
        KLLM_LOG_WARNING << "staging pool GetN timeout: need=" << batch
                         << " timeout_ms=" << staging_get_timeout_ms_ << ", free=" << staging_pool_->FreeCount() << "/"
                         << staging_pool_->BlockCount() << ", device=" << device_id_;
        mark(GC_STAGE_POOL);
        return Status(RetCode::RET_RUNTIME_FAILED, "staging pool GetN timeout");
      }
      size_t buf_idx = 0;
      const size_t value_bytes = GcValueBytes(block_byte_size);
      for (size_t i = 0; i < pending_keys.size() && buf_idx < bufs.size(); ++i) {
        if (!pending_exist[i]) {
          continue;
        }
        slices_map[pending_keys[i]] = {{bufs[buf_idx]->ptr, value_bytes}};
        hits.push_back({pending_keys[i], pending_block_indices[i], bufs[buf_idx]});
        ++buf_idx;
      }
    }

    mark(GC_STAGE_POOL);
    int hit_count = 0;
    if (!hits.empty()) {
      std::vector<std::string> hit_keys;
      hit_keys.reserve(hits.size());
      for (const auto& h : hits) {
        hit_keys.push_back(h.key);
      }

      // 用本次 get 操作剩余预算约束这一批数据传输：预算已耗尽时给 1ms，
      // 让 BatchGet 立即以 TRANSFER_FAIL 返回，而不是等到 Mooncake 的默认超时。
      ScopedTransferTimeout transfer_timeout(std::max<int64_t>(GcRemainingMs(deadline), 1));
      decltype(client_->BatchGet(hit_keys, slices_map)) get_results;
      {
        ScopedRpcTimeout rpc_timeout(GcRemainingMs(deadline), rpc_timeout_ms_);
        get_results = client_->BatchGet(hit_keys, slices_map);
      }
      mark(GC_STAGE_GET);
      if (get_results.size() != hits.size()) {
        KLLM_LOG_ERROR << "BatchGet size mismatch, expected=" << hits.size() << ", got=" << get_results.size();
        for (auto& h : hits) {
          staging_pool_->Put(h.staging);
        }
        return Status(RetCode::RET_RUNTIME_FAILED, "BatchGet result size mismatch");
      }

      std::vector<size_t> pending_h2d;
      pending_h2d.reserve(hits.size());
      for (size_t i = 0; i < hits.size(); ++i) {
        if (!get_results[i].has_value()) {
          ++profile_errors;
          if (!retry_until_full_hit) {
            block_failed[static_cast<size_t>(hits[i].block_idx)] = true;
          }
          KLLM_LOG_WARNING << "BatchGet failed for block=" << hits[i].block_idx << ", key=" << hits[i].key
                           << ", error=" << get_results[i].error();
          continue;
        }
        // value = [64B 头部(摘要+写入元信息)][KV 数据][64B 尾部(CRC32C)]。
        // 先校验 magic/version/完整摘要（防截短 key 冲突），再校验 CRC32C（防传输/存储损坏），
        // 任一不匹配均按 miss 处理并打印写入方信息，绝不下发到设备。
        const size_t digest_idx = static_cast<size_t>(hits[i].block_idx - start_block);
        if (digest_idx >= block_digests.size()) {
          ++value_check_fail_count;
          if (!retry_until_full_hit) {
            block_failed[static_cast<size_t>(hits[i].block_idx)] = true;
          }
          KLLM_LOG_ERROR << "missing full digest for block=" << hits[i].block_idx << ", key=" << hits[i].key;
          continue;
        }
        GcValueCheckDetail check_detail{};
        const GcValueCheckResult value_check = CheckGcValue(
            hits[i].staging->ptr, GcValueBytes(block_byte_size), block_byte_size, block_digests[digest_idx].data(),
            &check_detail);
        if (value_check != GcValueCheckResult::kOk) {
          ++value_check_fail_count;
          if (!retry_until_full_hit) {
            block_failed[static_cast<size_t>(hits[i].block_idx)] = true;
          }
          // 打齐写方长度（req_len，在 FormatGcValueBadLog 内）与读方输入长度（in_len），key 自带块号。
          KLLM_LOG_WARNING << FormatGcValueBadReadLog("kv", hits[i].key, check_detail, token_ids.size());
          continue;
        }
#ifndef NDEBUG
        int64_t checksum = ComputeInt8Checksum(
            static_cast<const uint8_t*>(hits[i].staging->ptr) + kGcValueHeaderBytes, block_byte_size);
        KLLM_LOG_DEBUG << "block=" << hits[i].block_idx << " checksum=" << checksum;
#endif
        pending_h2d.push_back(i);
      }

      if (!pending_h2d.empty() && !query_h2d_streams_.empty()) {
        try {
          SetDevice(device_id_);
          Stream& h2d_stream = GetQueryH2DStream();
          for (size_t hi : pending_h2d) {
            const int bidx = hits[hi].block_idx;
            void* dst = (bidx >= 0 && static_cast<size_t>(bidx) < block_ptrs.size()) ? block_ptrs[bidx] : nullptr;
            void* src = hits[hi].staging != nullptr
                            ? static_cast<uint8_t*>(hits[hi].staging->ptr) + kGcValueHeaderBytes
                            : nullptr;
            if (dst == nullptr || src == nullptr) {
              KLLM_LOG_ERROR << "H2D bad ptr, block_idx=" << bidx << " dst=" << dst << " src=" << src
                             << " n_ptrs=" << block_ptrs.size();
              continue;
            }
            // 只下发 KV 数据体，头部留在 staging 里不落显存。
            MemcpyAsync(dst, src, block_byte_size, MEMCPY_HOST_TO_DEVICE, h2d_stream);
          }
          mark(GC_STAGE_H2D);
          StreamSynchronize(h2d_stream);
          mark(GC_STAGE_H2D_SYNC);
          {
            const cudaError_t after = cudaPeekAtLastError();
            if (after != cudaSuccess) {
              std::ostringstream oss;
              const size_t dump_n = std::min<size_t>(pending_h2d.size(), 8);
              for (size_t di = 0; di < dump_n; ++di) {
                const int bidx = hits[pending_h2d[di]].block_idx;
                void* dst = (bidx >= 0 && static_cast<size_t>(bidx) < block_ptrs.size()) ? block_ptrs[bidx] : nullptr;
                if (di > 0) {
                  oss << ';';
                }
                oss << "b" << bidx << "=" << dst;
              }
              KLLM_LOG_ERROR << "H2D sync error, device=" << device_id_ << " err=" << cudaGetErrorString(after)
                             << " pending_h2d=" << pending_h2d.size() << " block_byte_size=" << block_byte_size
                             << " sample_dst=[" << oss.str() << "]";
            }
          }
          for (size_t hi : pending_h2d) {
            const int bidx = hits[hi].block_idx;
            if (bidx < 0 || static_cast<size_t>(bidx) >= block_ptrs.size() || block_ptrs[bidx] == nullptr ||
                hits[hi].staging == nullptr) {
              continue;
            }
            block_fetched[static_cast<size_t>(bidx)] = true;
            ++hit_count;
          }
        } catch (const std::exception& e) {
          KLLM_LOG_WARNING << "Query H2D copy/sync failed: " << e.what();
        }
      }

      for (auto& h : hits) {
        staging_pool_->Put(h.staging);
      }
    }

    remaining -= hit_count;
    KLLM_LOG_DEBUG << "attempt=" << attempt << ", hit=" << hit_count << ", remaining=" << remaining;

    if (remaining <= 0) {
      break;
    }
    if (!retry_until_full_hit) {
      // 仅当本轮因 staging 池容量不足发生分批截断、且有新进展时继续续拉剩余块，
      // 不对同一批已失败或校验不通过的坏块重复发起 BatchIsExist + BatchGet。
      if (pool_truncated && hit_count > 0 && ++chunk_rounds <= kMaxChunkRounds) {
        continue;
      }
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      KLLM_LOG_WARNING << "retry timeout after " << attempt << " attempts, remaining=" << remaining;
      budget_exhausted = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(kRetryIntervalMs));
  }

  int range_start = -1;
  int last_hit = -1;
  for (int bi = start_block; bi < total_blocks; ++bi) {
    if (block_fetched[static_cast<size_t>(bi)]) {
      if (range_start < 0) {
        range_start = bi;
      }
      last_hit = bi;
    } else {
      if (range_start >= 0) {
        matched_ranges.push_back(range_start * block_size);
        matched_ranges.push_back(std::min((last_hit + 1) * block_size, total_tokens) - 1);
        range_start = -1;
      }
    }
  }
  if (range_start >= 0) {
    matched_ranges.push_back(range_start * block_size);
    matched_ranges.push_back(std::min((last_hit + 1) * block_size, total_tokens) - 1);
  }

  // SWA 对齐边界只在主 KV 完整覆盖 [start_block, boundary) 时才成立。
  if (swa_ctx != nullptr && remaining > 0) {
    KLLM_LOG_WARNING << "swa boundary abandoned, remaining=" << remaining << ", start_block=" << start_block
                     << ", total_blocks=" << total_blocks;
    matched_ranges.clear();
    if (swa_result != nullptr) {
      *swa_result = GlobalCacheSwaResult{};
    }
  }

  KLLM_LOG_SCHEDULER << "done, attempts=" << attempt << ", remaining=" << remaining
                     << ", matched_ranges=" << matched_ranges.size()
                     << ", swa_aligned_hit=" << (swa_result != nullptr ? swa_result->swa_aligned_hit_len : 0)
                     << ", value_check_fail=" << value_check_fail_count;

  mark(GC_STAGE_OTHER);
  {
    uint64_t fetched_blocks = 0;
    for (int bi = start_block; bi < total_blocks; ++bi) {
      if (block_fetched[static_cast<size_t>(bi)]) {
        ++fetched_blocks;
      }
    }
    const int64_t elapsed_us = GcNowUs() - t_op_begin;
    RecordOpProfile(query_profile_, "Query", stage_us, elapsed_us,
                    static_cast<uint64_t>(std::max(total_blocks - start_block, 0)), fetched_blocks,
                    fetched_blocks * GcValueBytes(block_byte_size), profile_pool_blocked,
                    static_cast<uint64_t>(attempt), profile_errors);
    // 预算对账：算出来的预算 / 实际耗时 / 实际搬运字节 / key 数（含 remain 未拉完 = 超时截断）。
    // elapsed 用 budget_begin 起算，与预算同口径（不含 staging 池一次性初始化）。
    const int64_t budget_elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - budget_begin).count();
    LogBudgetLine("query", budget, budget_elapsed_us,
                  static_cast<int64_t>(fetched_blocks * GcValueBytes(block_byte_size)),
                  static_cast<int64_t>(fetched_blocks), static_cast<int64_t>(std::max(total_blocks - start_block, 0)),
                  budget_exhausted);
  }

  return Status();
}

// ======================== PutGlobalCacheBlocks (BatchPut) ========================

Status MooncakeConnector::PutGlobalCacheBlocks(const std::vector<int>& token_ids, int tp_size, int tp_rank,
                                               int layer_index, int block_size, size_t block_byte_size,
                                               const std::vector<int>& block_ranges,
                                               const std::vector<void*>& block_ptrs, int* put_ok_out) {
  if (put_ok_out != nullptr) {
    *put_ok_out = 0;
  }
  if (!initialized_ || block_size <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Connector not initialized or invalid block_size.");
  }
  if (block_ranges.size() % 2 != 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "block_ranges size must be a multiple of 2.");
  }
  if (block_byte_size == 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "block_byte_size is 0.");
  }

  // 单次 put 操作的预算：到点停止继续投递，已成功的 block 照常计数，
  // 调用方（GlobalCachePutWorker）按部分成功上报，请求继续正常收尾。
  // 预算按实际工作量推导（key 数 + 待写字节数），put_timeout_ms 只作为硬上限。
  const auto put_op_begin = std::chrono::steady_clock::now();
  const int64_t put_cap_ms = put_timeout_ms_ > 0 ? static_cast<int64_t>(put_timeout_ms_) : 0;
  GcBudget put_budget = ComputeBudget(0, 0, /*is_put=*/true, put_cap_ms);
  auto put_deadline = put_op_begin + std::chrono::hours(24);

  InitStagingPool(block_size, block_byte_size);  // fallback if not eagerly initialized

  // 预算从 staging 池初始化之后开始计：cudaHostAlloc + 内存注册是一次性的启动成本
  // （实测主 KV 池 ~1.7s、SWA 池 ~390ms），不属于任何一次 get/put 的工作量。
  // 若把它算进操作预算，首次调用会被 deadline 立刻判超时（实测会直接把 put 侧熔断打开）。
  const auto put_budget_begin = std::chrono::steady_clock::now();

  // ---- 分段计时 ----
  int64_t stage_us[GC_STAGE_COUNT] = {0};
  int64_t t_cursor = GcNowUs();
  const int64_t t_op_begin = t_cursor;
  auto mark = [&](int stage) {
    const int64_t now = GcNowUs();
    stage_us[stage] += now - t_cursor;
    t_cursor = now;
  };
  uint64_t profile_pool_blocked = 0;
  uint64_t profile_errors = 0;

  int total_tokens = static_cast<int>(token_ids.size());
  KLLM_LOG_DEBUG << "PutGlobalCacheBlocks start: total_tokens=" << total_tokens
                 << ", block_ptrs_size=" << block_ptrs.size() << ", block_ranges_size=" << block_ranges.size()
                 << ", block_size=" << block_size << ", block_byte_size=" << block_byte_size;

  // Phase 1: Enumerate all blocks and their keys
  // 多卡分片优化：由于所有 device 上的 block 内容和 key 都一致，
  // 通过 (global_idx % device_count_ == device_id_) 让每张卡只负责其中一部分 block，
  // 避免多卡重复上传同一份数据，从而摊薄整体上传带宽。
  // 注意：ptr_idx 仍然按原顺序递增，保证与 block_ptrs 中 GPU buffer 的对应关系不变。
  struct BlockInfo {
    int block_idx;
    int ptr_idx;
    std::string key;
    GcDigest digest;  // 该 block 前缀的完整 SHA-256 摘要，写入 value 头部供取回校验
  };
  std::vector<BlockInfo> all_blocks;
  std::vector<std::string> all_keys;
  int ptr_idx = 0;
  int global_idx = 0;
  int sharded_skip_count = 0;
  {
    // 先对将要覆盖的 block 范围一次增量扫完 hash，再组 key（禁止 per-block 全量重算）
    int hash_start = -1;
    int hash_end_excl = 0;
    for (size_t i = 0; i < block_ranges.size(); i += 2) {
      const int start_block = block_ranges[i] / block_size;
      const int end_block = block_ranges[i + 1] / block_size;
      if (hash_start < 0 || start_block < hash_start) {
        hash_start = start_block;
      }
      if (end_block + 1 > hash_end_excl) {
        hash_end_excl = end_block + 1;
      }
    }
    std::vector<std::string> block_hashes;
    std::vector<GcDigest> block_digests;
    if (hash_start >= 0 && hash_end_excl > hash_start) {
      HashTokenPrefixesIncremental(token_ids.data(), total_tokens, block_size, hash_start, hash_end_excl, block_hashes,
                                   &block_digests);
    }

    for (size_t i = 0; i < block_ranges.size(); i += 2) {
      int start_block = block_ranges[i] / block_size;
      int end_block = block_ranges[i + 1] / block_size;
      for (int bi = start_block; bi <= end_block; ++bi) {
        if (ptr_idx >= static_cast<int>(block_ptrs.size())) {
          break;
        }
        // 仅本卡负责的分片才参与后续 IsExist/Put 流程。
        if (device_count_ > 1 && (global_idx % device_count_) != device_id_) {
          ++ptr_idx;
          ++global_idx;
          ++sharded_skip_count;
          continue;
        }
        const size_t hash_idx = static_cast<size_t>(bi - hash_start);
        if (hash_idx >= block_hashes.size() || hash_idx >= block_digests.size()) {
          ++ptr_idx;
          ++global_idx;
          continue;
        }
        std::string key = MakeBlockKey(block_hashes[hash_idx], tp_rank, pp_rank_, layer_index, bi);
        all_blocks.push_back({bi, ptr_idx, key, block_digests[hash_idx]});
        all_keys.push_back(key);
        ++ptr_idx;
        ++global_idx;
      }
    }
  }

  if (all_keys.empty()) {
    KLLM_LOG_DEBUG << "nothing to put for device_id=" << device_id_ << "/device_count=" << device_count_
                   << ", sharded_skip=" << sharded_skip_count;
    return Status();
  }

  mark(GC_STAGE_HASH);
  // 第一段预算：只覆盖 BatchIsExist（key 数已知，字节数为 0）。过滤出真正要写的块后重算。
  put_budget = ComputeBudget(static_cast<int64_t>(all_keys.size()), 0, /*is_put=*/true, put_cap_ms);
  put_deadline = put_budget_begin + std::chrono::milliseconds(put_budget.budget_ms);
  // Phase 2: BatchIsExist to filter out already stored blocks
  decltype(client_->BatchIsExist(all_keys)) exist_results;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(put_deadline), rpc_timeout_ms_);
    exist_results = client_->BatchIsExist(all_keys);
  }
  if (exist_results.size() != all_keys.size()) {
    KLLM_LOG_ERROR << "BatchIsExist size mismatch, expected=" << all_keys.size() << ", got=" << exist_results.size();
    return Status(RetCode::RET_RUNTIME_FAILED, "BatchIsExist result size mismatch");
  }

  // BatchIsExist 全部失败 = 存储不可达。不必再走 staging / D2H / BatchPut：那几步只会
  // 白花时间，最后仍然失败。故障期熔断器的单飞探活走的正是这条路径，必须足够便宜
  // （毫秒级），否则探活本身又会把 put 延迟拖起来。
  {
    size_t rpc_failed = 0;
    for (const auto& r : exist_results) {
      if (!r.has_value()) {
        ++rpc_failed;
      }
    }
    if (rpc_failed == exist_results.size()) {
      LogBudgetLine("put", put_budget, GcNowUs() - t_op_begin, 0, 0, static_cast<int64_t>(all_keys.size()), true);
      KLLM_LOG_WARNING << "PutGlobalCacheBlocks: BatchIsExist all failed (store unavailable), device=" << device_id_;
      return Status(RetCode::RET_RUNTIME_FAILED, "all BatchIsExist failed (store unavailable)");
    }
  }

  mark(GC_STAGE_EXIST);
  std::vector<BlockInfo> need_put;
  for (size_t i = 0; i < all_blocks.size(); ++i) {
    if (exist_results[i].has_value() && exist_results[i].value()) {
      continue;
    }
    // 热 key 频率门控：窗口内首次跳过，第二次及以后才上传。
    if (!AllowPutByHotkeyFrequency(all_blocks[i].key)) {
      continue;
    }
    need_put.push_back(all_blocks[i]);
  }

  if (debug_key_log_) {
    size_t exist_cnt = static_cast<size_t>(all_keys.size() - need_put.size());
    KLLM_LOG_WARNING << "[GCKEY-PUT] dev=" << device_id_ << ", dev_count=" << device_count_ << ", tp=" << tp_rank
                     << ", pp=" << pp_rank_ << ", layer=" << layer_index << ", block_size=" << block_size
                     << ", tokens=" << total_tokens << ", nkeys=" << all_keys.size() << ", exist=" << exist_cnt
                     << ", need_put=" << need_put.size() << ", sharded_skip=" << sharded_skip_count
                     << ", tok_sig=" << GcTokenSig(token_ids) << ", tok0=" << token_ids.front()
                     << ", tokN=" << token_ids.back() << ", k_first=" << all_keys.front()
                     << ", k_last=" << all_keys.back();
  }

  // 第二段预算：按**真正需要上传**的块数重算（已存在的块不产生传输）。
  //   keys  = BatchIsExist 的 key 数 + BatchPut 的 key 数
  //   bytes = need_put × (block_byte_size + 头尾 128B 开销)
  put_budget = ComputeBudget(
      static_cast<int64_t>(all_keys.size()) + static_cast<int64_t>(need_put.size()),
      static_cast<int64_t>(need_put.size()) * static_cast<int64_t>(GcValueBytes(block_byte_size)),
      /*is_put=*/true, put_cap_ms);
  put_deadline = put_budget_begin + std::chrono::milliseconds(put_budget.budget_ms);

  if (need_put.empty()) {
    LogBudgetLine("put", put_budget, GcNowUs() - t_op_begin, 0, 0, static_cast<int64_t>(all_keys.size()), false);
    return Status();
  }

  // Phase 3: Acquire staging buffers and Memcpy D2H (process in batches if pool < need_put)
  size_t offset = 0;
  int put_count = 0;
  // 传输层硬失败（RPC_FAIL 等）：用于判定「存储不可用」。NO_AVAILABLE_HANDLE 是段满，
  // 属容量问题而非存储不可用，不参与该判定（否则会误触熔断、连正常的 put 一起停掉）。
  int hard_fail_count = 0;
  bool timed_out = false;

  while (offset < need_put.size()) {
    if (GcRemainingMs(put_deadline) <= 0) {
      KLLM_LOG_WARNING << "PutGlobalCacheBlocks: put op timeout, put_ok=" << put_count << "/" << need_put.size()
                       << ", timeout_ms=" << put_timeout_ms_ << ", device=" << device_id_;
      timed_out = true;
      break;
    }
    // 当前批次写前语义自检拦下的块数（每批独立计数，避免跨批次累加混淆日志）。
    int digest_guard_skip_count = 0;
    std::vector<mooncake::ObjectKey> batch_keys;
    std::vector<std::vector<mooncake::Slice> > batch_slices;
    std::vector<StagingBuffer*> acquired_blks;
    std::vector<size_t> pending_info_idx;  // need_put 下标，与 acquired_blks 对齐
    // 本批次的「block 号 : 4 位短 hash」标签，仅用于上传日志（一条打印完，不省略）。
    std::vector<std::string> batch_hash_tags;

    // 一次取 N 个（全有或全无），而不是逐个 TryGet —— 避免两个线程各拿一半互相等。
    if (staging_pool_ == nullptr) {
      KLLM_LOG_WARNING << "PutGlobalCacheBlocks: staging pool unavailable, skip put, device=" << device_id_;
      break;
    }
    {
      const size_t want = std::min(need_put.size() - offset, staging_pool_->BlockCount());
      std::vector<StagingBuffer*> bufs = staging_pool_->GetN(want, staging_get_timeout_ms_);
      if (bufs.empty()) {
        ++profile_pool_blocked;
        // 本地 staging 池拥塞（其它线程占满池子）不是远端存储故障，不能当成失败上报：
        // 否则 put 熔断会因为本地竞争被打开，连正常的 put 一起停 30s。
        // 因此这里不设 timed_out、不计入 hard_fail_count，直接结束本次 put 并返回 OK；
        // 实际写入数由 put_ok_out 体现，未写完的 block 由后续请求重新触发 put。
        // 语义变化：本次调用返回 OK 但 put_ok < need_put，调用方须以 put_ok_out 为准。
        KLLM_LOG_WARNING << "PutGlobalCacheBlocks: staging GetN timeout (local pool contention, not a remote "
                            "failure), put_ok=" << put_count << "/" << need_put.size()
                         << ", unwritten=" << (need_put.size() - offset) << ", need=" << want
                         << ", timeout_ms=" << staging_get_timeout_ms_ << ", free=" << staging_pool_->FreeCount() << "/"
                         << staging_pool_->BlockCount() << ", device=" << device_id_;
        break;
      }
      for (size_t k = 0; k < bufs.size(); ++k) {
        acquired_blks.push_back(bufs[k]);
        pending_info_idx.push_back(offset + k);
      }
      offset += bufs.size();
    }
    mark(GC_STAGE_POOL);

    std::vector<StagingBuffer*> ready_blks;
    ready_blks.reserve(acquired_blks.size());
    if (!acquired_blks.empty() && !put_d2h_streams_.empty()) {
      // 独立 put D2H stream：MemcpyAsync + 本流同步。调用方须保证 GPU 上 KV 已写完再进入 Put。
      try {
        SetDevice(device_id_);
        Stream& d2h_stream = GetPutD2HStream();
        for (size_t j = 0; j < acquired_blks.size(); ++j) {
          const auto& info = need_put[pending_info_idx[j]];
          void* dst = acquired_blks[j] != nullptr ? acquired_blks[j]->ptr : nullptr;
          void* src = (static_cast<size_t>(info.ptr_idx) < block_ptrs.size()) ? block_ptrs[info.ptr_idx] : nullptr;
          if (dst == nullptr || src == nullptr) {
            KLLM_LOG_ERROR << "D2H bad ptr, block_idx=" << info.block_idx << " ptr_idx=" << info.ptr_idx
                           << " dst=" << dst << " src=" << src;
            continue;
          }
          // KV 数据体落在头部之后，头尾由下面的 FillGcValue 统一填。
          MemcpyAsync(static_cast<uint8_t*>(dst) + kGcValueHeaderBytes, src, block_byte_size, MEMCPY_DEVICE_TO_HOST,
                      d2h_stream);
        }
        mark(GC_STAGE_D2H);
        StreamSynchronize(d2h_stream);
        mark(GC_STAGE_D2H_SYNC);
        {
          const cudaError_t after = cudaPeekAtLastError();
          if (after != cudaSuccess) {
            KLLM_LOG_ERROR << "D2H sync error, device=" << device_id_ << " err=" << cudaGetErrorString(after);
          }
        }
        const GcValueMeta value_meta{GetGcValueEpochMs(), local_ip_v4_, executor_id_,
                                     static_cast<uint32_t>(token_ids.size())};
        const size_t value_bytes = GcValueBytes(block_byte_size);
        for (size_t j = 0; j < acquired_blks.size(); ++j) {
          const auto& info = need_put[pending_info_idx[j]];
          if (acquired_blks[j] == nullptr || static_cast<size_t>(info.ptr_idx) >= block_ptrs.size() ||
              block_ptrs[info.ptr_idx] == nullptr) {
            continue;
          }
#ifndef NDEBUG
          int64_t checksum = ComputeInt8Checksum(
              static_cast<const uint8_t*>(acquired_blks[j]->ptr) + kGcValueHeaderBytes, block_byte_size);
          KLLM_LOG_DEBUG << "PutGlobalCacheBlocks block=" << info.block_idx << " key=" << info.key
                         << " checksum=" << checksum;
#endif
          // 写前语义自检（本地不变式防线）：
          //   key 里的 hash 必须等于 hex(digest)[:hex_len]。
          // 这条不变量只依赖本块自身的 32 字节摘要与 key 字符串，防止本地构 key / 摘要配对错位；
          // 远端写坏及跨请求混淆由下方原生 Client::BatchPut（PutEnd 前回读校验）兜底拦截。
          if (!GcDigestMatchesKeyAtOffset(info.key, kGcKeyHashOffsetKv2, GetGlobalCacheHashHexLen(),
                                          info.digest.data())) {
            ++digest_guard_skip_count;
            KLLM_LOG_WARNING << "[GC-PUT-GUARD] key/digest 不同源，拒写: key=" << info.key
                             << " key_hash=" << info.key.substr(kGcKeyHashOffsetKv2, GetGlobalCacheHashHexLen())
                             << " digest_hex=" << GcDigestShortHex(info.digest.data(), 16)
                             << " block=" << info.block_idx << " req_len=" << token_ids.size()
                             << " layer=" << layer_index << " tp=" << tp_rank << " pp=" << pp_rank_;
            continue;
          }
          // 填充 64B 头部（完整摘要 + 写入元信息）与 64B 尾部（覆盖头+payload 的 CRC32C）。
          FillGcValue(acquired_blks[j]->ptr, block_byte_size, info.digest.data(), value_meta);
          batch_keys.push_back(info.key);
          batch_slices.push_back({{acquired_blks[j]->ptr, value_bytes}});
          // 上传日志用：仅在开启上传日志时构造 block 号 + 4 位短 hash 标签。
          if (gc_put_log_) {
            batch_hash_tags.push_back("b" + std::to_string(info.block_idx) + ":" +
                                      GcDigestShortHex(info.digest.data(), 4));
          }
          ready_blks.push_back(acquired_blks[j]);
          acquired_blks[j] = nullptr;
        }
      } catch (const std::exception& e) {
        KLLM_LOG_WARNING << "Put D2H copy/sync failed: " << e.what();
        for (auto* blk : acquired_blks) {
          if (blk != nullptr) {
            staging_pool_->Put(blk);
          }
        }
        acquired_blks.clear();
      }

      // 兜底：未成功进入 ready 的 staging 还回池
      for (auto* blk : acquired_blks) {
        if (blk != nullptr) {
          staging_pool_->Put(blk);
        }
      }
    } else if (!acquired_blks.empty()) {
      for (auto* blk : acquired_blks) {
        staging_pool_->Put(blk);
      }
      acquired_blks.clear();
    }
    acquired_blks = std::move(ready_blks);

    // Phase 4: BatchPut（soft_pin：降低热前缀被提前淘汰的概率）
    if (!batch_keys.empty()) {
      mooncake::ReplicateConfig rep_config;
      rep_config.soft_pin_action = mooncake::SoftPinAction::ENABLE;
      // 上传信息一条打印完（不省略、不截断）：输入长度 + 本批每个块的「block 号:4 位短 hash」。
      // 用途是把「这次 put 到底按什么 token 长度、哪些块的摘要上传」留下可对账的记录——
      // 线上出现 digest_mismatch 时，可以直接拿这条日志和坏值头部的 req_len/block 对照，
      // 判断头部是否串了别的请求（KSAN-1285 就是这样定位到 block 142 与 req_len=17895 矛盾的）。
      if (gc_put_log_) {
        KLLM_LOG_INFO << FormatGcPutInfoLog("kv", device_id_, executor_id_, tp_rank, pp_rank_, layer_index,
                                            token_ids.size(), block_size, block_byte_size, batch_keys.size(),
                                            digest_guard_skip_count, batch_hash_tags);
      }
      // 传输完成等待受本次 put 操作剩余预算约束（至少 1ms，避免已耗尽时阻塞）。
      ScopedTransferTimeout transfer_timeout(std::max<int64_t>(GcRemainingMs(put_deadline), 1));
      decltype(client_->BatchPut(batch_keys, batch_slices, rep_config)) put_results;
      {
        // BatchPut 内部先做 PutStart/PutEnd 两个 metadata RPC，再走数据面；
        // 两个面都要受同一份剩余预算约束。入库前摘要核对通过 ValueVerifySpec 下沉到
        // 原生 Client::BatchPut（PutEnd 前 RDMA 回读 32B 摘要，不通过则 Revoke）。
        mooncake::Client::ValueVerifySpec verify_spec;
        verify_spec.value_offset = offsetof(GcValueHeader, digest);
        verify_spec.value_len = static_cast<uint32_t>(kGcValueDigestBytes);
        verify_spec.key_offset = kGcKeyHashOffsetKv2;
        verify_spec.key_len = static_cast<uint32_t>(GetGlobalCacheHashHexLen());
        ScopedRpcTimeout rpc_timeout(GcRemainingMs(put_deadline), rpc_timeout_ms_);
        put_results = client_->BatchPut(batch_keys, batch_slices, rep_config,
                                        {}, &verify_spec);
      }
      if (put_results.size() != batch_keys.size()) {
        KLLM_LOG_ERROR << "BatchPut size mismatch, expected=" << batch_keys.size() << ", got=" << put_results.size();
        for (auto* blk : acquired_blks) {
          staging_pool_->Put(blk);
        }
        if (put_ok_out != nullptr) {
          *put_ok_out = put_count;
        }
        return Status(RetCode::RET_RUNTIME_FAILED, "BatchPut result size mismatch");
      }
      for (size_t i = 0; i < put_results.size(); ++i) {
        if (!put_results[i].has_value()) {
          ++profile_errors;
          const auto err = put_results[i].error();
          if (err == mooncake::ErrorCode::RPC_TIMEOUT) {
            timed_out = true;
          }
          if (err != mooncake::ErrorCode::NO_AVAILABLE_HANDLE) {
            ++hard_fail_count;
          }
          KLLM_LOG_WARNING << "BatchPut failed for key=" << batch_keys[i] << ", error=" << err;
        } else {
          ++put_count;
        }
      }
    }

    mark(GC_STAGE_PUT);
    // Phase 5: Release staging buffers
    for (auto* blk : acquired_blks) {
      staging_pool_->Put(blk);
    }
  }

  if (put_ok_out != nullptr) {
    *put_ok_out = put_count;
  }
  mark(GC_STAGE_OTHER);
  {
    const int64_t elapsed_us = GcNowUs() - t_op_begin;
    RecordOpProfile(put_profile_, "Put", stage_us, elapsed_us, static_cast<uint64_t>(need_put.size()),
                    static_cast<uint64_t>(put_count),
                    static_cast<uint64_t>(put_count) * GcValueBytes(block_byte_size), profile_pool_blocked, 0,
                    profile_errors);
    const int64_t budget_elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now() - put_budget_begin)
                                          .count();
    LogBudgetLine("put", put_budget, budget_elapsed_us,
                  static_cast<int64_t>(put_count) * static_cast<int64_t>(GcValueBytes(block_byte_size)),
                  static_cast<int64_t>(put_count), static_cast<int64_t>(need_put.size()), timed_out);
  }
  // 操作预算耗尽：本次 put 停止（已成功的 block 已计入 put_ok_out），并把超时作为
  // 失败回传，让 put 侧熔断记住「存储当前很慢/不可用」，后续请求直接跳过 put。
  if (timed_out) {
    return Status(RetCode::RET_RUNTIME_FAILED, "put op timeout");
  }
  // 本批一个都没写成功且全是传输层硬失败：说明存储当前不可用。必须把失败回传给调用方，
  // 由 GlobalCachePutWorker 上报熔断器；否则 put 侧熔断永远不会打开，存储挂掉后每个请求
  // 仍会在 put 上耗掉一次完整 RPC 重试（实测 ~8.8s），请求侧再等满 put-done 超时（3s）。
  if (put_count == 0 && hard_fail_count > 0) {
    return Status(RetCode::RET_RUNTIME_FAILED, "all BatchPut failed (store unavailable)");
  }
  return Status();
}

// ======================== PutSwaBlocks ========================

Status MooncakeConnector::PutSwaBlocks(const std::vector<int>& token_ids, int tp_rank, int layer_index, int block_size,
                                       size_t swa_block_byte_size, const std::vector<size_t>& block_idxs,
                                       const std::vector<void*>& block_ptrs, int* put_ok_out) {
  if (put_ok_out != nullptr) {
    *put_ok_out = 0;
  }
  if (!initialized_ || block_size <= 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Connector not initialized or invalid block_size.");
  }
  if (swa_block_byte_size == 0) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "swa_block_byte_size is 0.");
  }
  if (block_idxs.size() != block_ptrs.size()) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "block_idxs and block_ptrs size mismatch.");
  }
  if (block_idxs.empty() || token_ids.empty()) {
    return Status();
  }

  // 与 PutGlobalCacheBlocks 共用同一个预算模型，但按 SWA 自己的 block 字节数计算。
  const auto put_op_begin = std::chrono::steady_clock::now();
  const int64_t put_cap_ms = put_timeout_ms_ > 0 ? static_cast<int64_t>(put_timeout_ms_) : 0;
  GcBudget put_budget = ComputeBudget(0, 0, /*is_put=*/true, put_cap_ms);
  auto put_deadline = put_op_begin + std::chrono::hours(24);

  InitSwaStagingPool(block_size, swa_block_byte_size);
  if (!swa_staging_pool_) {
    return Status(RetCode::RET_RUNTIME_FAILED, "swa staging pool unavailable.");
  }
  // 同 PutGlobalCacheBlocks：SWA staging 池的一次性分配不进操作预算。
  const auto put_budget_begin = std::chrono::steady_clock::now();

  // put worker 线程池已 SetDevice；此处再切一次，避免其它路径直接调入时读错卡。
  SetDevice(device_id_);

  const int total_tokens = static_cast<int>(token_ids.size());

  // SWA 各 TP 卡内容不同：每卡用本卡 tp_rank（= device_id）写全量选中块，不做主 KV 式分片跳过。
  struct SwaBlockInfo {
    size_t block_idx;
    size_t ptr_idx;
    std::string key;
    GcDigest digest;  // 该 block 前缀的完整 SHA-256 摘要，写入 value 头部供取回校验
  };
  std::vector<SwaBlockInfo> candidates;
  std::vector<std::string> all_keys;
  for (size_t i = 0; i < block_idxs.size(); ++i) {
    const size_t prefix_len =
        std::min((block_idxs[i] + 1) * static_cast<size_t>(block_size), static_cast<size_t>(total_tokens));
    // 一次 SHA-256 同时取截短的 hex（组 key）与完整摘要（写 value 头部）。
    uint8_t digest[kGcValueDigestBytes] = {0};
    const std::string prefix_hash = HashTokenPrefixWithDigest(token_ids.data(), prefix_len, digest);
    // 调用方传入的 tp_rank 应为 device_id；与 AlignHitBoundaryBySwa 的 device_id_ 对齐。
    const std::string key =
        MakeSwaBlockKey(prefix_hash, tp_rank, pp_rank_, layer_index, static_cast<int>(block_idxs[i]));
    GcDigest value_digest{};
    std::memcpy(value_digest.data(), digest, value_digest.size());
    candidates.push_back({block_idxs[i], i, key, value_digest});
    all_keys.push_back(key);
  }

  if (all_keys.empty()) {
    return Status();
  }

  // 第一段预算：只覆盖 BatchIsExist。
  put_budget = ComputeBudget(static_cast<int64_t>(all_keys.size()), 0, /*is_put=*/true, put_cap_ms);
  put_deadline = put_budget_begin + std::chrono::milliseconds(put_budget.budget_ms);

  decltype(client_->BatchIsExist(all_keys)) exist_results;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(put_deadline), rpc_timeout_ms_);
    exist_results = client_->BatchIsExist(all_keys);
  }
  if (exist_results.size() != all_keys.size()) {
    KLLM_LOG_ERROR << "PutSwaBlocks: BatchIsExist size mismatch, expected=" << all_keys.size()
                   << ", got=" << exist_results.size();
    return Status(RetCode::RET_RUNTIME_FAILED, "BatchIsExist result size mismatch");
  }

  // 同 PutGlobalCacheBlocks：存储不可达时直接失败，不做 staging / D2H / BatchPut 的无用功。
  {
    size_t rpc_failed = 0;
    for (const auto& r : exist_results) {
      if (!r.has_value()) {
        ++rpc_failed;
      }
    }
    if (rpc_failed == exist_results.size()) {
      KLLM_LOG_WARNING << "PutSwaBlocks: BatchIsExist all failed (store unavailable), device=" << device_id_;
      return Status(RetCode::RET_RUNTIME_FAILED, "all BatchIsExist failed (store unavailable)");
    }
  }

  std::vector<SwaBlockInfo> need_put;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (!(exist_results[i].has_value() && exist_results[i].value())) {
      need_put.push_back(candidates[i]);
    }
  }

  // 第二段预算：按真正要写的 SWA 块数与字节数重算（SWA block 比主 KV block 大得多）。
  put_budget = ComputeBudget(
      static_cast<int64_t>(all_keys.size()) + static_cast<int64_t>(need_put.size()),
      static_cast<int64_t>(need_put.size()) * static_cast<int64_t>(GcValueBytes(swa_block_byte_size)),
      /*is_put=*/true, put_cap_ms);
  put_deadline = put_budget_begin + std::chrono::milliseconds(put_budget.budget_ms);

  RecordSwaBlocksPerReq("PutSwa", need_put.size());
  int put_count = 0;
  int fail_count = 0;
  // 同 PutGlobalCacheBlocks：只统计传输层硬失败（不含段满）。
  int hard_fail_count = 0;
  bool timed_out = false;
  size_t offset = 0;
  while (offset < need_put.size()) {
    if (GcRemainingMs(put_deadline) <= 0) {
      KLLM_LOG_WARNING << "PutSwaBlocks: put op timeout, put_ok=" << put_count << "/" << need_put.size()
                       << ", timeout_ms=" << put_timeout_ms_ << ", device=" << device_id_;
      timed_out = true;
      break;
    }
    int digest_guard_skip_count = 0;
    std::vector<mooncake::ObjectKey> batch_keys;
    std::vector<std::vector<mooncake::Slice> > batch_slices;
    std::vector<StagingBuffer*> acquired_blks;
    std::vector<size_t> pending_info_idx;
    std::vector<std::string> batch_hash_tags;

    {
      const size_t want = std::min(need_put.size() - offset, swa_staging_pool_->BlockCount());
      std::vector<StagingBuffer*> bufs = swa_staging_pool_->GetN(want, staging_get_timeout_ms_);
      if (bufs.empty()) {
        KLLM_LOG_WARNING << "PutSwaBlocks: staging GetN timeout, need=" << want
                         << " timeout_ms=" << staging_get_timeout_ms_;
        break;
      }
      for (size_t k = 0; k < bufs.size(); ++k) {
        acquired_blks.push_back(bufs[k]);
        pending_info_idx.push_back(offset + k);
      }
      offset += bufs.size();
    }

    std::vector<StagingBuffer*> ready_blks;
    ready_blks.reserve(acquired_blks.size());
    if (!acquired_blks.empty() && !put_d2h_streams_.empty()) {
      try {
        SetDevice(device_id_);
        Stream& d2h_stream = GetPutD2HStream();
        for (size_t j = 0; j < acquired_blks.size(); ++j) {
          const auto& info = need_put[pending_info_idx[j]];
          void* dst = acquired_blks[j] != nullptr ? acquired_blks[j]->ptr : nullptr;
          void* src = (static_cast<size_t>(info.ptr_idx) < block_ptrs.size()) ? block_ptrs[info.ptr_idx] : nullptr;
          if (dst == nullptr || src == nullptr) {
            KLLM_LOG_WARNING << "PutSwaBlocks: D2H bad ptr for block=" << info.block_idx;
            continue;
          }
          // 同主 KV：数据体落在 value 头部之后。
          MemcpyAsync(static_cast<uint8_t*>(dst) + kGcValueHeaderBytes, src, swa_block_byte_size,
                      MEMCPY_DEVICE_TO_HOST, d2h_stream);
        }
        StreamSynchronize(d2h_stream);
        const GcValueMeta value_meta{GetGcValueEpochMs(), local_ip_v4_, executor_id_,
                                     static_cast<uint32_t>(token_ids.size())};
        const size_t swa_value_bytes = GcValueBytes(swa_block_byte_size);
        for (size_t j = 0; j < acquired_blks.size(); ++j) {
          const auto& info = need_put[pending_info_idx[j]];
          if (acquired_blks[j] == nullptr || static_cast<size_t>(info.ptr_idx) >= block_ptrs.size() ||
              block_ptrs[info.ptr_idx] == nullptr) {
            if (acquired_blks[j] != nullptr) {
              swa_staging_pool_->Put(acquired_blks[j]);
              acquired_blks[j] = nullptr;
            }
            ++fail_count;
            continue;
          }
          // SWA 写前语义自检（与主 KV 同口径）：key 里 hash 必须与 32B digest 前缀一致。
          if (!GcDigestMatchesKeyAtOffset(info.key, kGcKeyHashOffsetSwa, GetGlobalCacheHashHexLen(),
                                          info.digest.data())) {
            ++digest_guard_skip_count;
            KLLM_LOG_WARNING << "[GC-PUT-GUARD] SWA key/digest 不同源，拒写: key=" << info.key
                             << " key_hash=" << info.key.substr(kGcKeyHashOffsetSwa, GetGlobalCacheHashHexLen())
                             << " digest_hex=" << GcDigestShortHex(info.digest.data(), 16)
                             << " block=" << info.block_idx << " req_len=" << token_ids.size()
                             << " layer=" << layer_index << " tp=" << tp_rank << " pp=" << pp_rank_;
            continue;
          }
          // 填充 64B 头部（完整摘要 + 写入元信息）与 64B 尾部（覆盖头+payload 的 CRC32C）。
          FillGcValue(acquired_blks[j]->ptr, swa_block_byte_size, info.digest.data(), value_meta);
          batch_keys.push_back(info.key);
          batch_slices.push_back({{acquired_blks[j]->ptr, swa_value_bytes}});
          if (gc_put_log_) {
            batch_hash_tags.push_back("b" + std::to_string(info.block_idx) + ":" +
                                      GcDigestShortHex(info.digest.data(), 4));
          }
          ready_blks.push_back(acquired_blks[j]);
          acquired_blks[j] = nullptr;
        }
      } catch (const std::exception& e) {
        KLLM_LOG_WARNING << "PutSwaBlocks: MemcpyAsync D2H failed, error=" << e.what();
      }
      for (auto* blk : acquired_blks) {
        if (blk != nullptr) {
          swa_staging_pool_->Put(blk);
          ++fail_count;
        }
      }
    } else if (!acquired_blks.empty()) {
      KLLM_LOG_WARNING << "PutSwaBlocks: put_d2h_streams empty, skip D2H batch";
      for (auto* blk : acquired_blks) {
        swa_staging_pool_->Put(blk);
        ++fail_count;
      }
      acquired_blks.clear();
    }
    acquired_blks = std::move(ready_blks);

    if (!batch_keys.empty()) {
      if (gc_put_log_) {
        KLLM_LOG_INFO << FormatGcPutInfoLog("swa", device_id_, executor_id_, tp_rank, pp_rank_, layer_index,
                                            token_ids.size(), block_size, swa_block_byte_size, batch_keys.size(),
                                            digest_guard_skip_count, batch_hash_tags);
      }
      mooncake::ReplicateConfig rep_config;
      rep_config.soft_pin_action = mooncake::SoftPinAction::ENABLE;
      ScopedTransferTimeout transfer_timeout(std::max<int64_t>(GcRemainingMs(put_deadline), 1));
      decltype(client_->BatchPut(batch_keys, batch_slices, rep_config)) put_results;
      {
        // SWA 块走同一个原生校验分支，只是 key 前缀是 skv2_，hash 偏移为 5。
        mooncake::Client::ValueVerifySpec verify_spec;
        verify_spec.value_offset = offsetof(GcValueHeader, digest);
        verify_spec.value_len = static_cast<uint32_t>(kGcValueDigestBytes);
        verify_spec.key_offset = kGcKeyHashOffsetSwa;
        verify_spec.key_len = static_cast<uint32_t>(GetGlobalCacheHashHexLen());
        ScopedRpcTimeout rpc_timeout(GcRemainingMs(put_deadline), rpc_timeout_ms_);
        put_results = client_->BatchPut(batch_keys, batch_slices, rep_config,
                                        {}, &verify_spec);
      }
      if (put_results.size() != batch_keys.size()) {
        KLLM_LOG_ERROR << "PutSwaBlocks: BatchPut size mismatch, expected=" << batch_keys.size()
                       << ", got=" << put_results.size();
        for (auto* blk : acquired_blks) {
          swa_staging_pool_->Put(blk);
        }
        if (put_ok_out != nullptr) {
          *put_ok_out = put_count;
        }
        return Status(RetCode::RET_RUNTIME_FAILED, "BatchPut result size mismatch");
      }
      for (size_t i = 0; i < put_results.size(); ++i) {
        if (put_results[i].has_value()) {
          ++put_count;
        } else {
          const auto err = put_results[i].error();
          if (err == mooncake::ErrorCode::RPC_TIMEOUT) {
            timed_out = true;
          }
          // 段满时逐 key WARNING 会刷屏；汇总见下方 put_ok/put_fail。
          if (err != mooncake::ErrorCode::NO_AVAILABLE_HANDLE) {
            KLLM_LOG_WARNING << "PutSwaBlocks: BatchPut failed for key=" << batch_keys[i] << ", error=" << err;
            ++hard_fail_count;
          } else {
            KLLM_LOG_DEBUG << "PutSwaBlocks: BatchPut failed for key=" << batch_keys[i] << ", error=" << err;
          }
          ++fail_count;
        }
      }
    }

    for (auto* blk : acquired_blks) {
      swa_staging_pool_->Put(blk);
    }
  }

  if (fail_count > 0) {
    KLLM_LOG_WARNING << "PutSwaBlocks: put_ok=" << put_count << ", put_fail=" << fail_count << ", device=" << device_id_
                     << " (NO_AVAILABLE_HANDLE means the Mooncake KV pool is full; reduce swa_tail_block_num or "
                     << "enlarge the standalone mooncake_client segment, MOONCAKE_CLIENT_SEGMENT_SIZE_GB)";
  }
  {
    const auto put_elapsed = std::chrono::steady_clock::now() - put_budget_begin;
    const int64_t elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(put_elapsed).count();
    LogBudgetLine("swa_put", put_budget, elapsed_us,
                  static_cast<int64_t>(put_count) * static_cast<int64_t>(GcValueBytes(swa_block_byte_size)),
                  static_cast<int64_t>(put_count), static_cast<int64_t>(need_put.size()), timed_out);
  }
  if (put_ok_out != nullptr) {
    *put_ok_out = put_count;
  }
  // 同 PutGlobalCacheBlocks：预算耗尽按失败回传，触发 put 侧熔断。
  if (timed_out) {
    return Status(RetCode::RET_RUNTIME_FAILED, "put op timeout");
  }
  // 同 PutGlobalCacheBlocks：整批硬失败时把「存储不可用」回传给调用方以触发 put 侧熔断。
  if (put_count == 0 && hard_fail_count > 0) {
    return Status(RetCode::RET_RUNTIME_FAILED, "all BatchPut failed (store unavailable)");
  }
  return Status();
}

// ======================== PutFirstTokens ========================

// ======================== 分段耗时探针 ========================

void MooncakeConnector::LogOneProfileLine(const char* level, const char* op, const int64_t* stage_us, int64_t total_us,
                                          uint64_t blocks, uint64_t blocks_hit, uint64_t bytes,
                                          uint64_t pool_blocked, uint64_t retries, uint64_t errors) {
  // 单行、可 grep：分段耗时 + 本次搬运的 block 数/字节数。
  // 线上直接用 `grep GC-SLOW` 就能捞出所有卡顿调用。
  std::ostringstream oss;
  oss << "[" << level << "] op=" << op << " dev=" << device_id_ << " total=" << GcFmtUs(total_us)
      << " blocks=" << blocks_hit << "/" << blocks << " bytes=" << (bytes >> 20) << "MiB";
  for (int i = 0; i < GC_STAGE_COUNT; ++i) {
    oss << " " << kGcStageNames[i] << "=" << GcFmtUs(stage_us[i]);
  }
  oss << " pool_blocked=" << pool_blocked << " retries=" << retries << " errors=" << errors;
  if (std::strcmp(level, "GC-SLOW") == 0) {
    KLLM_LOG_WARNING << oss.str();
  } else {
    KLLM_LOG_INFO << oss.str();
  }
}

void MooncakeConnector::RecordOpProfile(GcOpProfile& p, const char* op, const int64_t* stage_us, int64_t total_us,
                                        uint64_t blocks, uint64_t blocks_hit, uint64_t bytes,
                                        uint64_t pool_blocked, uint64_t retries, uint64_t errors) {
  if (!profile_enabled_) {
    return;
  }
  const uint64_t seq = profile_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  p.calls.fetch_add(1, std::memory_order_relaxed);
  p.total_us.fetch_add(static_cast<uint64_t>(total_us), std::memory_order_relaxed);
  p.blocks.fetch_add(blocks, std::memory_order_relaxed);
  p.blocks_hit.fetch_add(blocks_hit, std::memory_order_relaxed);
  p.bytes.fetch_add(bytes, std::memory_order_relaxed);
  p.pool_blocked.fetch_add(pool_blocked, std::memory_order_relaxed);
  p.retries.fetch_add(retries, std::memory_order_relaxed);
  p.errors.fetch_add(errors, std::memory_order_relaxed);
  GcUpdateMax(p.max_us, static_cast<uint64_t>(total_us));
  for (int i = 0; i < GC_STAGE_COUNT; ++i) {
    p.stage_us[i].fetch_add(static_cast<uint64_t>(stage_us[i]), std::memory_order_relaxed);
    GcUpdateMax(p.stage_max_us[i], static_cast<uint64_t>(stage_us[i]));
  }

  const bool slow = total_us >= profile_slow_us_;
  if (slow) {
    p.slow.fetch_add(1, std::memory_order_relaxed);
  }
  const bool per_call = profile_every_ > 0 && (seq % static_cast<uint64_t>(profile_every_) == 0);
  if (slow || per_call) {
    LogOneProfileLine(slow ? "GC-SLOW" : "GC-PROFILE", op, stage_us, total_us, blocks, blocks_hit, bytes,
                      pool_blocked, retries, errors);
  }
  MaybeLogPeriodicProfile();
}

void MooncakeConnector::RecordSwaBlocksPerReq(const char* op, size_t n) {
  swa_ops_.fetch_add(1, std::memory_order_relaxed);
  swa_blocks_total_.fetch_add(n, std::memory_order_relaxed);
  GcUpdateMax(swa_blocks_max_, static_cast<uint64_t>(n));
  if (static_cast<int>(n) > swa_blocks_per_req_) {
    swa_over_limit_.fetch_add(1, std::memory_order_relaxed);
    // 说明 KLLM_GC_SWA_BLOCKS_PER_REQ 估小了：池子可能不够，或者调用方选点策略变了。
    KLLM_LOG_WARNING << "[GC-SWA-LIMIT] op=" << op << " dev=" << device_id_ << " blocks=" << n
                     << " > limit=" << swa_blocks_per_req_
                     << "（如需支持请调大 KLLM_GC_SWA_BLOCKS_PER_REQ，pool 会按新值重新估算；"
                     << " 已加载的池子需重启生效）";
  }
}

void MooncakeConnector::LogProfileSummary() {
  const int64_t now = GcNowUs();
  std::ostringstream oss;
  oss << "[GC-STAT] dev=" << device_id_;
  auto dump = [&](GcOpProfile& p, const char* name) {
    // 多线程下必须用 exchange(0) 读并清零：如果先 load 再 store(0)，
    // 两步之间其它线程 fetch_add 进来的计数会被直接覆盖掉，统计会系统性偏低。
    // 所有字段先原子取走，再基于取到的快照打印，保证这个窗口的数字自洽。
    const uint64_t n = p.calls.exchange(0, std::memory_order_relaxed);
    if (n == 0) {
      return;
    }
    const uint64_t total_us = p.total_us.exchange(0, std::memory_order_relaxed);
    const uint64_t max_us = p.max_us.exchange(0, std::memory_order_relaxed);
    const uint64_t blocks_hit = p.blocks_hit.exchange(0, std::memory_order_relaxed);
    const uint64_t blocks_all = p.blocks.exchange(0, std::memory_order_relaxed);
    const uint64_t bytes = p.bytes.exchange(0, std::memory_order_relaxed);
    const uint64_t pool_blocked = p.pool_blocked.exchange(0, std::memory_order_relaxed);
    const uint64_t slow = p.slow.exchange(0, std::memory_order_relaxed);
    const uint64_t errors = p.errors.exchange(0, std::memory_order_relaxed);
    p.retries.exchange(0, std::memory_order_relaxed);
    uint64_t stage_snap[GC_STAGE_COUNT];
    uint64_t stage_max_snap[GC_STAGE_COUNT];
    for (int i = 0; i < GC_STAGE_COUNT; ++i) {
      stage_snap[i] = p.stage_us[i].exchange(0, std::memory_order_relaxed);
      stage_max_snap[i] = p.stage_max_us[i].exchange(0, std::memory_order_relaxed);
    }
    const double avg_ms = static_cast<double>(total_us) / n / 1000.0;
    oss << " | " << name << ": n=" << n << " avg=" << avg_ms << "ms max="
        << (static_cast<double>(max_us) / 1000.0) << "ms slow=" << slow
        << " blocks=" << blocks_hit << "/" << blocks_all << " bytes="
        << (bytes >> 20) << "MiB pool_blocked=" << pool_blocked
        << " errors=" << errors << " stages_avg{";
    for (int i = 0; i < GC_STAGE_COUNT; ++i) {
      if (stage_snap[i] == 0) {
        continue;
      }
      oss << kGcStageNames[i] << "=" << (static_cast<double>(stage_snap[i]) / n / 1000.0) << "ms ";
    }
    oss << "} stages_max{";
    for (int i = 0; i < GC_STAGE_COUNT; ++i) {
      if (stage_max_snap[i] == 0) {
        continue;
      }
      oss << kGcStageNames[i] << "=" << (static_cast<double>(stage_max_snap[i]) / 1000.0) << "ms ";
    }
    oss << "}";
  };
  dump(query_profile_, "query");
  dump(put_profile_, "put");
  dump(swa_put_profile_, "swa_put");
  dump(first_tokens_profile_, "first_tokens");

  // staging pool 的瞬时/累计状态：free 掉到 0 就是多线程互相抢的直接证据。
  if (staging_pool_) {
    oss << " | staging_pool: blocks=" << staging_pool_->BlockCount() << " free=" << staging_pool_->FreeCount()
        << " getn=" << staging_pool_->BatchGets() << " getn_blocks=" << staging_pool_->BatchBlocks()
        << " getn_timeout=" << staging_pool_->BatchTimeouts()
        << " tryget_fail=" << staging_pool_->TryGetFails() << " wait=" << staging_pool_->GetsWithWait()
        << " max_wait=" << (static_cast<double>(staging_pool_->MaxWaitUs()) / 1000.0) << "ms";
  }
  if (swa_staging_pool_) {
    oss << " | swa_pool: blocks=" << swa_staging_pool_->BlockCount() << " free=" << swa_staging_pool_->FreeCount()
        << " getn=" << swa_staging_pool_->BatchGets() << " getn_timeout=" << swa_staging_pool_->BatchTimeouts();
  }
  {
    const uint64_t swa_ops = swa_ops_.exchange(0, std::memory_order_relaxed);
    if (swa_ops > 0) {
      oss << " | swa: ops=" << swa_ops << " blocks_total=" << swa_blocks_total_.exchange(0)
          << " blocks_max=" << swa_blocks_max_.exchange(0) << " limit=" << swa_blocks_per_req_
          << " over_limit=" << swa_over_limit_.exchange(0);
    }
  }
  {
    const uint64_t fb = stream_slot_fallbacks_.exchange(0, std::memory_order_relaxed);
    if (fb > 0) {
      oss << " | stream_slot_fallback=" << fb;
    }
  }
  oss << " | ts=" << now / 1000000;
  KLLM_LOG_INFO << oss.str();
}

void MooncakeConnector::MaybeLogPeriodicProfile() {
  if (!profile_enabled_ || profile_stats_interval_us_ <= 0) {
    return;
  }
  const int64_t now = GcNowUs();
  int64_t next = next_profile_log_us_.load(std::memory_order_relaxed);
  if (now < next) {
    return;
  }
  if (!next_profile_log_us_.compare_exchange_strong(next, now + profile_stats_interval_us_)) {
    return;
  }
  std::lock_guard<std::mutex> lock(profile_log_mu_);
  LogProfileSummary();
}

Status MooncakeConnector::PutFirstTokens(const std::vector<int>& token_ids, const std::vector<int>& tokens) {
  if (!initialized_) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Connector not initialized.");
  }
  if (token_ids.empty() || tokens.empty()) {
    return Status();
  }

  std::string prefix_hash = HashTokenPrefix(token_ids.data(), token_ids.size());
  std::string key = MakeFirstTokenKey(prefix_hash);

  // 单次 put 操作预算：1 个 key 的 IsExist + 1 个 key 的 Put，传输量就是 payload 字节数。
  // put_timeout_ms 仍是硬上限。预算从 IsExist 之前开始算，两个 RPC 共用同一份剩余预算。
  const auto op_begin = std::chrono::steady_clock::now();
  const GcBudget budget = ComputeBudget(2, static_cast<int64_t>(tokens.size() + 1) * sizeof(int), /*is_put=*/true,
                                        put_timeout_ms_ > 0 ? static_cast<int64_t>(put_timeout_ms_) : 0);
  const auto op_deadline = op_begin + std::chrono::milliseconds(budget.budget_ms > 0 ? budget.budget_ms : 60000);

  decltype(client_->IsExist(key)) exist_result;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(op_deadline), rpc_timeout_ms_);
    exist_result = client_->IsExist(key);
  }
  if (exist_result.has_value() && exist_result.value()) {
    return Status();
  }
  if (!AllowPutByHotkeyFrequency(key)) {
    KLLM_LOG_DEBUG << "PutFirstTokens skip by hotkey frequency, key=" << key;
    return Status();
  }

  std::vector<int> payload;
  payload.reserve(1 + tokens.size());
  payload.push_back(static_cast<int>(tokens.size()));
  payload.insert(payload.end(), tokens.begin(), tokens.end());
  size_t payload_bytes = payload.size() * sizeof(int);

  auto* blk = staging_pool_ ? staging_pool_->TryGet() : nullptr;
  if (!blk) {
    KLLM_LOG_WARNING << "PutFirstTokens: staging pool unavailable, key=" << key;
    return Status(RetCode::RET_RUNTIME_FAILED, "PutFirstTokens: staging pool unavailable");
  }

  memcpy(blk->ptr, payload.data(), payload_bytes);
  std::vector<mooncake::Slice> slices = {{blk->ptr, payload_bytes}};
  mooncake::ReplicateConfig rep_config;
  rep_config.soft_pin_action = mooncake::SoftPinAction::ENABLE;
  ScopedTransferTimeout transfer_timeout(budget.budget_ms > 0 ? budget.budget_ms : 60000);
  decltype(client_->Put(key, slices, rep_config)) put_result;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(op_deadline), rpc_timeout_ms_);
    put_result = client_->Put(key, slices, rep_config);
  }
  staging_pool_->Put(blk);
  {
    const int64_t elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - op_begin).count();
    const bool ok = put_result.has_value();
    LogBudgetLine("first_token_put", budget, elapsed_us, ok ? static_cast<int64_t>(payload_bytes) : 0, ok ? 1 : 0, 1,
                  !ok);
  }

  if (!put_result.has_value()) {
    return Status(RetCode::RET_RUNTIME_FAILED, "PutFirstTokens Put failed");
  }

  KLLM_LOG_DEBUG << "PutFirstTokens key=" << key << ", token_count=" << tokens.size();
  return Status();
}

// ======================== QueryFirstTokens ========================

Status MooncakeConnector::QueryFirstTokens(const std::vector<int>& token_ids, std::vector<int>& tokens, bool& found) {
  found = false;
  tokens.clear();

  if (!initialized_ || token_ids.empty()) {
    return Status();
  }

  std::string prefix_hash = HashTokenPrefix(token_ids.data(), token_ids.size());
  std::string key = MakeFirstTokenKey(prefix_hash);

  // 首 token 查询只有 1 个 key，直接以 get 的硬上限作为整段预算；三个 RPC 共用。
  const auto op_begin = std::chrono::steady_clock::now();
  const auto op_deadline =
      op_begin + std::chrono::milliseconds(get_timeout_ms_ > 0 ? get_timeout_ms_ : 60000);

  decltype(client_->IsExist(key)) exist_result;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(op_deadline), rpc_timeout_ms_);
    exist_result = client_->IsExist(key);
  }
  if (!exist_result.has_value() || !exist_result.value()) {
    return Status();
  }

  // QueryResult 不可默认构造/移动赋值，用立即执行的 lambda 包住守卫，直接按值返回。
  auto query_result = [&]() {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(op_deadline), rpc_timeout_ms_);
    return client_->Query(key);
  }();
  if (!query_result.has_value()) {
    return Status();
  }

  size_t total_size = 0;
  bool found_replica = false;
  for (const auto& replica : query_result.value().replicas) {
    if (replica.status != mooncake::ReplicaStatus::COMPLETE) continue;
    if (replica.is_memory_replica()) {
      const auto& mem_desc = replica.get_memory_descriptor();
      total_size = mem_desc.buffer_descriptor.size_;
      found_replica = true;
      break;
    } else if (replica.is_disk_replica()) {
      total_size = replica.get_disk_descriptor().object_size;
      found_replica = true;
      break;
    }
  }

  if (!found_replica || total_size == 0 || total_size < sizeof(int) || total_size % sizeof(int) != 0) {
    return Status();
  }

  auto* blk = staging_pool_ ? staging_pool_->TryGet() : nullptr;
  if (!blk) {
    KLLM_LOG_WARNING << "QueryFirstTokens: staging pool exhausted";
    return Status();
  }

  if (total_size > blk->capacity) {
    KLLM_LOG_ERROR << "QueryFirstTokens: total_size=" << total_size
                   << " exceeds staging buffer capacity=" << blk->capacity;
    staging_pool_->Put(blk);
    return Status();
  }

  std::vector<mooncake::Slice> slices = {{blk->ptr, total_size}};
  decltype(client_->Get(key, query_result.value(), slices)) get_result;
  {
    ScopedRpcTimeout rpc_timeout(GcRemainingMs(op_deadline), rpc_timeout_ms_);
    ScopedTransferTimeout transfer_timeout(std::max<int64_t>(GcRemainingMs(op_deadline), 1));
    get_result = client_->Get(key, query_result.value(), slices);
  }
  if (!get_result.has_value()) {
    staging_pool_->Put(blk);
    return Status();
  }

  size_t num_ints = total_size / sizeof(int);
  const int* payload_ptr = reinterpret_cast<const int*>(blk->ptr);
  int count = payload_ptr[0];
  if (count <= 0 || static_cast<size_t>(count) + 1 != num_ints) {
    staging_pool_->Put(blk);
    return Status();
  }

  tokens.assign(payload_ptr + 1, payload_ptr + num_ints);
  found = true;
  staging_pool_->Put(blk);

  KLLM_LOG_DEBUG << "QueryFirstTokens key=" << key << " hit, token_count=" << tokens.size();
  return Status();
}

// ======================== Shutdown ========================

Status MooncakeConnector::Shutdown() {
  KLLM_LOG_INFO << "Shutdown start, initialized=" << initialized_;

  if (!initialized_) {
    return Status();
  }

  DestroyCopyStreamPools();

  if (client_) {
    if (staging_pool_) {
      client_->unregisterLocalMemory(staging_pool_->BasePtr());
      staging_pool_.reset();
    }
    if (swa_staging_pool_) {
      client_->unregisterLocalMemory(swa_staging_pool_->BasePtr());
      swa_staging_pool_.reset();
    }

    client_.reset();
  }

  initialized_ = false;
  KLLM_LOG_INFO << "Shutdown done";
  return Status();
}

}  // namespace ksana_llm

// ======================== Plugin Export ========================

#ifdef __cplusplus
extern "C" {
#endif

ksana_llm::GlobalCacheConnectorInterface* CreateMooncakeConnector() { return new ksana_llm::MooncakeConnector(); }

#ifdef __cplusplus
}
#endif
