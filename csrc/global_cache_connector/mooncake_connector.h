/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "client_service.h"
#include "device/device_utils.h"
#include "global_cache_connector/global_cache_connector_interface.h"
#include "global_cache_connector/global_cache_key_utils.h"
#include "global_cache_connector/staging_buffer_pool.h"

namespace ksana_llm {

/**
 * @brief 分段耗时探针的阶段编号。
 *
 * 每个 Query/Put 调用都会记录这些阶段各自的耗时，用来回答"到底卡在哪一段"：
 * 是 master RPC（exist/get/put）、staging 池等待（pool）、还是 CUDA 拷贝（d2h/h2d）。
 */
enum GcStage : int {
  GC_STAGE_HASH = 0,  ///< 前缀 hash 增量计算
  GC_STAGE_EXIST,     ///< BatchIsExist RPC
  GC_STAGE_ALIGN,     ///< SWA 命中边界对齐（内部含 RPC）
  GC_STAGE_POOL,      ///< 取 staging buffer（含等待/重试）
  GC_STAGE_GET,       ///< BatchGet RPC（含远端数据搬运）
  GC_STAGE_PUT,       ///< BatchPut RPC（含远端数据搬运）
  GC_STAGE_D2H,       ///< GPU->Host 拷贝提交
  GC_STAGE_D2H_SYNC,  ///< D2H 流同步（GPU 忙时这里最耗时）
  GC_STAGE_H2D,       ///< Host->GPU 拷贝提交
  GC_STAGE_H2D_SYNC,  ///< H2D 流同步
  GC_STAGE_OTHER,     ///< 组 key、释放 buffer 等
  GC_STAGE_COUNT
};

/**
 * @brief 单个 op 类型（Query / Put / SwaPut）的累计统计。
 * 全部用 atomic，避免高频压测下加锁；汇总日志由单个线程按 CAS 抢到后打印。
 */
struct GcOpProfile {
  std::atomic<uint64_t> calls{0};
  std::atomic<uint64_t> total_us{0};
  std::atomic<uint64_t> max_us{0};
  std::atomic<uint64_t> blocks{0};      ///< 本次 op 涉及的 block 数（请求/写入）
  std::atomic<uint64_t> blocks_hit{0};  ///< 实际成功搬运的 block 数
  std::atomic<uint64_t> bytes{0};       ///< 实际搬运字节数
  std::atomic<uint64_t> pool_blocked{0};  ///< 池子空导致阻塞等待的次数
  std::atomic<uint64_t> retries{0};     ///< 重试轮次总和
  std::atomic<uint64_t> slow{0};        ///< 超过 slow 阈值的调用数
  std::atomic<uint64_t> errors{0};      ///< BatchGet/BatchPut 返回失败的 block 数
  std::atomic<uint64_t> stage_us[GC_STAGE_COUNT]{};      ///< 各阶段累计耗时
  std::atomic<uint64_t> stage_max_us[GC_STAGE_COUNT]{};  ///< 各阶段最大单次耗时
};

/**
 * @brief 基于 mooncake::Client 的 GlobalCacheConnector 后端实现。
 *
 * 通过 RDMA/TCP 与 Mooncake Store 通信，实现 KV cache 的全局存取。
 * 使用 BatchPut/BatchGet 批量操作提升传输效率。
 *
 * 该文件仅在 USE_MOONCAKE_REAL_STORE=ON 时编译为独立的 libmooncake_connector.so。
 */
class MooncakeConnector : public GlobalCacheConnectorInterface {
 public:
  MooncakeConnector() = default;
  ~MooncakeConnector() override;

  Status Initialize(const GlobalCacheConnectorConfig& config) override;

  Status QueryAndFetch(const std::vector<int>& token_ids, size_t local_cached_len, int tp_size, int tp_rank,
                       int layer_index, int block_size, size_t block_byte_size, const std::vector<void*>& block_ptrs,
                       std::vector<int>& matched_ranges, bool retry_until_full_hit = false, int timeout_ms = 5000,
                       const GlobalCacheSwaContext* swa_ctx = nullptr,
                       GlobalCacheSwaResult* swa_result = nullptr) override;

  Status PutGlobalCacheBlocks(const std::vector<int>& token_ids, int tp_size, int tp_rank, int layer_index,
                              int block_size, size_t block_byte_size, const std::vector<int>& block_ranges,
                              const std::vector<void*>& block_ptrs, int* put_ok_out = nullptr) override;

  Status PutSwaBlocks(const std::vector<int>& token_ids, int tp_rank, int layer_index, int block_size,
                      size_t swa_block_byte_size, const std::vector<size_t>& block_idxs,
                      const std::vector<void*>& block_ptrs, int* put_ok_out = nullptr) override;

  Status PutFirstTokens(const std::vector<int>& token_ids, const std::vector<int>& tokens) override;

  Status QueryFirstTokens(const std::vector<int>& token_ids, std::vector<int>& tokens, bool& found) override;

  Status Shutdown() override;

 private:
  std::shared_ptr<mooncake::Client> client_;

  // Staging buffer pool: eagerly initialized in Initialize() if block config is provided.
  // Falls back to lazy initialization on first Put/Get call if block_byte_size was not in config.
  // Blocks are registered with Mooncake for RDMA after allocation.
  void InitStagingPool(int block_size, size_t block_byte_size);

  // 初始化收尾：put 热 key 窗口、拷贝流、staging pool、日志。
  // 有/无本地 segment（embedded / pure requester）两条路径共用。
  Status FinishInitialize(const GlobalCacheConnectorConfig& config);

  // 按 max_concurrent_threads 预建 Query/Put 拷贝流；调用线程 TLS 与槽位 1:1 绑定。
  void InitCopyStreamPools(int max_concurrent_threads);
  Stream& GetQueryH2DStream();
  Stream& GetPutD2HStream();
  void DestroyCopyStreamPools();

  // Put 热 key 频率门控：窗口内第二次及以后才允许 Put，并刷新时间戳；首次或过期后重计为首次则跳过。
  // put_hotkey_window_us_==0 时恒允许。返回 true=允许上传。
  bool AllowPutByHotkeyFrequency(const std::string& key);

  std::once_flag staging_pool_init_flag_;
  std::unique_ptr<StagingBufferPool> staging_pool_;

  // SWA block 的字节数与主 KV block 不同（DSv4 实测约 7.6 倍），必须用独立的 staging pool。
  void InitSwaStagingPool(int block_size, size_t swa_block_byte_size);

  std::once_flag swa_staging_pool_init_flag_;
  std::unique_ptr<StagingBufferPool> swa_staging_pool_;

  // 在已查到的主 KV 连续前缀 fa_contig_end 上，再查 SWA、裁边界，并拉窗口 SWA。
  // 不再查主 KV（由 QueryAndFetch 入口统一 BatchIsExist）。
  // block_hashes[i] 对应全局 block (hash_start_block + i)。
  // 返回对齐后的 block 数；等于 start_block 表示没有可用的全局扩展。
  int AlignHitBoundaryBySwa(const std::vector<int>& token_ids, int tp_rank, int layer_index, int block_size,
                            int start_block, int fa_contig_end, const GlobalCacheSwaContext& swa_ctx,
                            GlobalCacheSwaResult* swa_result, const std::vector<std::string>& block_hashes,
                            const std::vector<GcDigest>& block_digests, int hash_start_block, int64_t remaining_ms);

  size_t max_step_tokens_ = 0;
  // 单请求最大 token 数；staging pool 按它申请，保证长 prompt 的全局 cache 能一次拉完。
  size_t max_token_len_ = 0;

  // [GCKEY-PUT]/[GCKEY-GET] 取证日志开关（yaml: debug_key_log）。
  bool debug_key_log_ = false;

  // [GC-PUT-INFO] 上传信息日志开关：每次 BatchPut 打一行「输入长度 + 本批每个块的
  // block 号与 4 位短 hash」，一条打完不截断，用于线上与坏值头部（req_len/block）对账。
  // 默认开启（每次 put 一行，量级与 miss 次数同级，可接受）；如需完全静音可置 0。
  bool gc_put_log_ = true;

  // Local hostname:port used during Client::Create
  std::string local_hostname_;

  // 多卡分片信息：PutGlobalCacheBlocks（主 KV）假设各卡内容一致，只让
  // (global_idx % device_count_ == device_id_) 的卡实际上传。
  // SWA 相反：各卡内容不同，PutSwaBlocks / AlignHitBoundaryBySwa 用 device_id_ 作 tp 分 key，
  // 每卡各自 put/get 全量选中块。
  int device_id_ = 0;
  int device_count_ = 1;
  // 写入 MakeBlockKey / MakeSwaBlockKey。blob 仍按本机打包，layer_index=0。
  int pp_rank_ = 0;
  int pp_size_ = 1;

  // Query(H2D) / Put(D2H) 各一组拷贝流；长度 = max_concurrent_threads，TLS 1:1 绑槽。
  std::vector<std::unique_ptr<Stream>> query_h2d_streams_;
  std::vector<std::unique_ptr<Stream>> put_d2h_streams_;
  std::atomic<size_t> query_h2d_next_slot_{0};
  std::atomic<size_t> put_d2h_next_slot_{0};

  int64_t put_hotkey_window_us_ = 0;
  std::mutex put_hotkey_mu_;
  std::unordered_map<std::string, int64_t> put_hotkey_last_us_;

  // 单次 put 操作（PutGlobalCacheBlocks / PutSwaBlocks / PutFirstTokens）的硬上限（毫秒）。
  // 到期后停止继续投递，已成功的 block 照常计数；<=0 表示不限制。
  int put_timeout_ms_ = 1500;
  // get 操作的硬上限（毫秒），来自 config.timeout_ms。
  int get_timeout_ms_ = 1500;
  // 单次 metadata RPC 的超时上限（毫秒），由 config.rpc_timeout_ms 再 clamp 到操作上限。
  // 每次 RPC 前用 min(本次操作剩余预算, 本值) 下发到 Mooncake 的线程本地 RPC 超时（补丁 0003）。
  int rpc_timeout_ms_ = 0;

  // ===== 超时预算模型参数（按实际工作量推导，标定值见 types.h 注释）=====
  // 初始值与 GlobalCacheConnectorConfig 的默认值保持一致（Initialize 会用 config 覆盖，
  // 这里同步是为了单独读代码/单测时不会看到两套不同的标定值）。
  int budget_fixed_overhead_ms_ = 50;
  int budget_per_key_us_ = 2;
  double budget_get_bw_mb_per_ms_ = 4.0;
  double budget_put_bw_mb_per_ms_ = 2.0;
  double budget_safety_ = 1.5;
  int budget_min_ms_ = 200;

  /**
   * @brief 一次 get/put 操作按实际工作量算出的预算明细。
   *
   * 日志与标定表都直接用它，保证「日志里看到的预算」和「真正用于 deadline 的值」同源。
   */
  struct GcBudget {
    int64_t budget_ms = 0;      ///< 最终生效预算（已 clamp 到 [min, cap]）
    int64_t fixed_us = 0;       ///< 固定开销部分
    int64_t rpc_us = 0;         ///< key 数 × 每 key RPC 开销
    int64_t transfer_us = 0;    ///< 字节数 / 有效带宽
    int64_t raw_ms = 0;         ///< clamp 前的原始预算
    int64_t cap_ms = 0;         ///< 硬上限
    int64_t keys = 0;           ///< 参与计算的 key 数
    int64_t bytes = 0;          ///< 参与计算的字节数
    bool capped = false;        ///< 是否被硬上限截断
    bool floored = false;       ///< 是否被预算下限抬高
  };

  /**
   * @brief 按 keys/bytes 计算预算。put 与 get 用不同的带宽；cap_ms<=0 表示不设上限。
   */
  GcBudget ComputeBudget(int64_t keys, int64_t bytes, bool is_put, int64_t cap_ms) const;

  /**
   * @brief 每个操作结束时打印一行预算对账：算出来的预算 / 实际耗时 / 实际字节 / key 数。
   */
  void LogBudgetLine(const char* op, const GcBudget& budget, int64_t elapsed_us, int64_t actual_bytes,
                     int64_t keys_done, int64_t keys_total, bool timed_out);

  // ===== 分段耗时探针 =====
  // 由环境变量控制（Initialize 时读取）：
  //   KLLM_GC_PROFILE=1|0            总开关，默认 1
  //   KLLM_GC_PROFILE_EVERY=N        每 N 次调用打一行明细（默认 0=只打慢调用）
  //   KLLM_GC_SLOW_MS=200           超过该耗时打 WARNING，带完整分段
  //   KLLM_GC_STATS_SEC=10          周期汇总间隔
  void RecordOpProfile(GcOpProfile& p, const char* op, const int64_t* stage_us, int64_t total_us, uint64_t blocks,
                       uint64_t blocks_hit, uint64_t bytes, uint64_t pool_blocked, uint64_t retries, uint64_t errors);
  void MaybeLogPeriodicProfile();
  void LogOneProfileLine(const char* level, const char* op, const int64_t* stage_us, int64_t total_us,
                         uint64_t blocks, uint64_t blocks_hit, uint64_t bytes, uint64_t pool_blocked,
                         uint64_t retries, uint64_t errors);
  void LogProfileSummary();

  bool profile_enabled_ = true;
  int profile_every_ = 0;
  int64_t profile_slow_us_ = 200 * 1000;
  int64_t profile_stats_interval_us_ = 10 * 1000 * 1000;
  std::atomic<int64_t> next_profile_log_us_{0};
  std::atomic<uint64_t> profile_seq_{0};
  std::mutex profile_log_mu_;
  GcOpProfile query_profile_;
  GcOpProfile put_profile_;
  GcOpProfile swa_put_profile_;
  GcOpProfile first_tokens_profile_;

  // staging pool 的规模参数（Initialize 时按 env + fetch_thread_num 计算）
  int staging_pool_threads_ = 1;
  double staging_pool_spare_ = 2.0;

  // 批量取 staging buffer 的超时（毫秒）。取不到就快速失败，
  // 而不是靠"把池子开得足够大"来避免线程互相等。
  int staging_get_timeout_ms_ = 500;

  // 一个请求最多传多少个 SWA block。SWA 是按「尾部 N 密存 + 前段等分中位点稀存」选点的，
  // 数量远小于主 KV 的 block 数，因此池子按「单请求上限 × 线程数」估算即可，
  // 不能再用 max_step_tokens/max_token_len（那样会申请出一个巨大且用不满的池子）。
  // KLLM_GC_SWA_BLOCKS_PER_REQ 可覆盖，默认 4。
  int swa_blocks_per_req_ = 4;

  // 实测每个请求真正传了几个 SWA block：用于校验上面的估算是否低估。
  void RecordSwaBlocksPerReq(const char* op, size_t n);
  std::atomic<uint64_t> swa_blocks_max_{0};
  std::atomic<uint64_t> swa_over_limit_{0};
  std::atomic<uint64_t> swa_ops_{0};
  std::atomic<uint64_t> swa_blocks_total_{0};

  // 线程数超过拷贝流池大小时的回退次数（不再抛异常，见 Get*Stream）。
  std::atomic<uint64_t> stream_slot_fallbacks_{0};

  // 写入方元信息（Initialize 时缓存，填进 64B value 头部便于校验失败定位写入来源）。
  uint32_t local_ip_v4_ = 0;
  int32_t executor_id_ = -1;

  bool initialized_ = false;
};

}  // namespace ksana_llm
