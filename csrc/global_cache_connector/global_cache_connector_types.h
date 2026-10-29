/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ksana_llm {

// 全局 cache 连接器的默认值：struct 默认值、yaml 解析默认值、单测断言统一引用这里，
// 避免同一套数字散落在 types.h / schedule_config_parser.cpp / 两个单测里各写一遍。
// 数值来源见各常量注释（标定值 + 线上故障后的收紧）。
namespace global_cache_defaults {

// get（QueryAndFetch）的硬上限：按工作量推导预算把默认值从 5000ms 降到 2000ms
// （commit cd48444b8「get/put 超时预算改为按工作量推导，默认值大幅下调」）。
inline constexpr int kGetTimeoutMs = 2000;
// 上限只防误配把请求路径拖死，不参与默认计算。
inline constexpr int kMaxGetTimeoutMs = 60000;
// 每个 executor 的并发 fetch 线程数（同 commit 由 4 提到 8）。
inline constexpr int kFetchThreadNum = 8;
// put 单次操作预算上限（同 commit）。
inline constexpr int kPutTimeoutMs = 2000;
// 独立 client 持段形态下 serving 不再挂段，这里只影响本进程的 staging/local buffer。
inline constexpr size_t kLocalBufferSize = 64ULL * 1024 * 1024;
// SWA 尾部密集存储的 block 数，examples/ksana_llm.yaml 与解析器都是 2。
inline constexpr int kSwaTailBlockNum = 2;
// 超时预算模型参数（yaml 的 budget_* 项，标定值见 examples/ksana_llm.yaml）。
inline constexpr int kBudgetFixedOverheadMs = 50;
inline constexpr int kBudgetPerKeyUs = 2;
inline constexpr double kBudgetGetBandwidthMbPerMs = 4.0;
inline constexpr double kBudgetPutBandwidthMbPerMs = 2.0;
inline constexpr double kBudgetSafetyFactor = 1.5;
// 预算下限：commit 04dadd2ec 由 150ms 提到 200ms（标定下限）。
inline constexpr int kBudgetMinMs = 200;
// 熔断参数（yaml 的 breaker_* 项）。
inline constexpr int64_t kBreakerBackoffBaseMs = 200;
inline constexpr int64_t kBreakerBackoffMaxMs = 30000;
inline constexpr int64_t kBreakerFastFailMs = 250;
inline constexpr int64_t kBreakerProbeLeaseMs = 10000;

}  // namespace global_cache_defaults

struct GlobalCacheConnectorConfig {
  // 后端类型，用于选择具体实现:
  //   "mooncake-mock" — 基于文件系统的 mock backend，用于本地测试
  //   "mooncake"      — 真实 Mooncake Store backend，基于 mooncake::Client
  std::string backend_type = "mooncake-mock";

  // 元数据服务器地址:
  //   - HTTP metadata server: "http://127.0.0.1:8080/metadata"
  //   - etcd metadata backend: "etcd://127.0.0.1:2379"
  std::string service_endpoint;

  int device_id = 0;
  int device_count = 1;
  // 运行时由 GlobalContext 注入（GetNodeRank / GetWorldSize）。yaml 不读这两项，避免和 NODE_RANK 对不上。
  int pp_rank = 0;
  int pp_size = 1;

  // 单次 get 操作（QueryAndFetch）的**硬上限**（毫秒）：从进入函数开始计时，覆盖
  // BatchIsExist、SWA 对齐、所有 BatchGet 与重试；到点立即停止并返回已拿到的
  // 部分命中，请求继续按 miss/部分命中处理。<=0 视为不限制。
  //
  // 注意：自「按工作量推导预算」改造后，实际生效的预算是下面 budget_* 模型算出来的
  // 值，本字段只作为它的上限（防止大 batch 算出天文数字）。
  int timeout_ms = global_cache_defaults::kGetTimeoutMs;
  int max_retry = 3;

  int fetch_thread_num = global_cache_defaults::kFetchThreadNum;

  // 角色配置:
  //   "prefill" — prefill 节点：计算完首 token(s) 后保存到全局 cache，仅卡 0 保存
  //   "decode"  — decode 节点：从全局 cache 拉取 KV + token(s)，仅卡 0 查询 token，不做 prefill 计算
  //   ""        — 单机模式：正常查询逻辑，不查询/保存 token
  std::string role;

  // ========== 真实 Mooncake Store 配置 (backend_type = "mooncake") ==========

  // 传输协议: "tcp" 或 "rdma"
  std::string protocol = "tcp";

  // RDMA 设备列表，多个设备用逗号分隔，例如 "mlx5_0,mlx5_1"
  // 首版使用 TCP 时可为空
  std::string rdma_devices;

  // Mooncake master server 地址
  std::string master_server_addr = "127.0.0.1:50051";

  // 本地 buffer 大小 (bytes)
  size_t local_buffer_size = global_cache_defaults::kLocalBufferSize;

  // 单次 Mooncake master RPC（BatchIsExist/Get/PutStart/PutEnd 等）的超时。
  // connector 在 Client::Create 之前写入 MC_RPC_TIMEOUT_MS / MC_RPC_CONNECT_TIMEOUT_MS；
  // 实际生效值还会被 clamp 到不超过一次 get/put 操作预算（见下面两个字段）。
  int rpc_timeout_ms = 0;
  int rpc_connect_timeout_ms = 0;

  // Mooncake 连接池的连接重试预算（补丁 0003），connector 在 Client::Create 之前写入
  // MC_RPC_CONNECT_RETRY_COUNT / MC_RPC_RECONNECT_WAIT_MS。默认 0/0 = 只连一次、失败不等待。
  //
  // 背景：Mooncake 默认 connect_retry_count=3、reconnect_wait_time=1000ms，master 挂掉后
  // 一次 metadata RPC 要先做 4 次连接尝试、每次之间固定 sleep 1~1.2s，合计约 4.4s 才返回；
  // 这段时间连接本身是秒回的 ECONNREFUSED，时间全花在 sleep 上，任何操作级超时都截不住。
  // 收窄后「发现 master 挂掉」的成本降到毫秒级，退避与探活由熔断器负责；
  // 恢复时下一次连接尝试即可成功，不影响恢复速度。
  int rpc_connect_retry_count = 0;
  int rpc_reconnect_wait_ms = 0;

  // 单个 put 操作（PutGlobalCacheBlocks / PutSwaBlocks / PutFirstTokens）的**硬上限**。
  // 超时后立即停止本次 put（已成功的 block 照常计数），由调用方继续处理请求。
  // 与 timeout_ms 一样，实际生效预算由下面的 budget_* 模型推导，本字段只是上限。
  int put_timeout_ms = global_cache_defaults::kPutTimeoutMs;

  // ========== get/put 超时预算模型（按实际工作量推导，不是固定常数）==========
  //
  //   budget_ms = fixed_overhead_ms
  //             + keys * per_key_us / 1000
  //             + bytes / bandwidth_mb_per_ms
  //
  // keys  = 本次操作涉及的 key 总数（存在性查询 + 数据面 BatchGet/BatchPut 的 key 数）
  // bytes = 本次操作实际需要搬运的字节数（命中/待写 block 数 × block_byte_size）
  //
  // 各项缺省值都来自本机（H20 + TCP loopback Mooncake）实测标定，标定方法、原始数据
  // 改动机器/协议/块大小时应重新标定，
  // 现场也可用 yaml 的 budget_* 项或同名环境变量临时覆盖。
  //
  // 固定开销：hashing、staging 池取放、CUDA H2D/D2H 提交与流同步等与 key/字节无关的部分。
  // 实测 get≈0.77ms / put≈0.5ms（见标定表），取 2ms 留约 2.5~4 倍余量。
  // 这里的 fixed 覆盖「与字节无关、但每次操作都要付」的部分。线上实测一次 9-block
  // 的 get：hash 0.04ms + exist 0.9ms + SWA 对齐/取 staging buffer 约 40ms +
  // BatchGet 27ms + H2D 0.2ms。SWA 对齐是固定成本，因此 fixed 取 50ms
  // （不是 bench 单进程里测到的 0.5~0.8ms —— bench 没有 SWA 对齐、没有 8 卡并发）。
  int budget_fixed_overhead_ms = global_cache_defaults::kBudgetFixedOverheadMs;
  // 单个 key 的 master RPC 开销。实测 BatchIsExist 斜率 ≈1.06us/key（1→1024 key），
  // 取 2us 留约 2 倍余量（含 key 组包/序列化的抖动）。
  int budget_per_key_us = global_cache_defaults::kBudgetPerKeyUs;
  // get/put 数据面的**整机聚合**带宽，单位 MB/ms（数值上等于 GB/s）。单流实测：
  //   get  ≈ 11.6 MB/ms（TCP loopback，268MB 有效载荷）
  //   put  ≈ 2.95 MB/ms（含 GPU→Host 拷贝，是 get 的 1/4）
  // 注意：线上 device_count 张卡会并发做同一次 put/get，共享同一条通道，所以
  // ComputeBudget 会把这里的聚合值除以 device_count 再参与计算（实测 8 卡并发时
  // 单卡有效带宽 ≈0.35MB/ms，正好是 2.95/8）。
  // 默认在实测值上打约 1.45 倍折扣，再叠加 budget_safety_factor。
  // 线上实测 get 聚合带宽只有约 1.1 MB/ms（3.7MB 用 27ms，且 8 卡各拉一份），
  // 远低于 bench 的 11.6 MB/ms（bench 的读端自己持段、单进程）。以线上口径为准取 4.0。
  double budget_get_bandwidth_mb_per_ms = global_cache_defaults::kBudgetGetBandwidthMbPerMs;
  double budget_put_bandwidth_mb_per_ms = global_cache_defaults::kBudgetPutBandwidthMbPerMs;
  // 安全系数：在实测值之上留的余量。1.5 表示预算 = 实测理想耗时 × 1.5。
  double budget_safety_factor = global_cache_defaults::kBudgetSafetyFactor;
  // 预算下限。不能只按「一次 RPC 往返」估：进程刚起来后的第一次 put/get 还要
  // 建立到远端 segment 的数据通道、触碰刚注册的 staging 内存，实测首包需要的余量
  // 明显大于稳态（稳态 put 1 个 block 只要 2ms，但 10ms 的预算曾把首包截断成
  // TRANSFER_FAIL，进而打开 put 熔断、连 get 一起停 30s）。取 200ms 兜住这个一次性成本，
  // 相对改造前的 5000ms 仍低 25 倍。
  // 另一条依据来自跨机实测：小命中（1–11 块）跨机单次 get 已接近 150ms，
  // T1 窗口 7285 次 query 里有 20 次（0.27%）在 150ms 下限处被 elapsed 截断
  // （elapsed 149–150ms、预算 150ms）；抬到 200ms 后同类小命中留出约 33% 余量。
  // 大命中不受影响——它们的预算由传输量算出，本来就在下限之上。
  int budget_min_ms = global_cache_defaults::kBudgetMinMs;

  // batch scheduler 最大 step tokens，用于确定 staging pool 大小
  size_t max_step_tokens = 0;

  // 单请求最大 token 数（max_seq_len），用于一次性容纳整段 prompt 的全局 cache 拉取。
  size_t max_token_len = 0;

  // block 配置，用于在 Initialize() 阶段提前初始化 staging pool（避免首次请求延迟）。
  // 若 block_byte_size > 0，Initialize() 会立即分配 staging buffer；否则回退到首次请求时延迟初始化。
  int block_token_num = 0;
  size_t block_byte_size = 0;

  // Put 热 key 时间窗（秒）：仅当同一 block key 在窗口内再次出现才允许 Put；首次一律跳过。
  // 0 = 关闭频率过滤（保持原行为）。例如 3600=1 小时，1800=30 分钟。
  int64_t put_hotkey_window_sec = 0;

  // ========== SWA (sliding window attention) 全局 cache 配置 ==========
  // SWA block 未压缩，字节数远大于主 KV block（DSv4 实测约 7.6 倍），全量存储会让
  // 全局 cache 占用翻倍，因此按「尾部 N 密存 + 前段等分中位点稀存」的策略选点。

  // N：尾部密集存储的 block 个数。
  int swa_tail_block_num = global_cache_defaults::kSwaTailBlockNum;

  // 前段（去掉尾部 N 之后）等分成多少份；默认 5。首尾两段不上传，只取中间 parts-2 份的中位点。
  int swa_front_equal_parts = 5;

  // ========== 熔断（原环境变量改为 yaml 配置） ==========
  // get/put 各自独立实例；任何一次失败/超时立即打开，退避 base→max 指数递增，
  // 退避到期后单飞探活，成功即复位。
  bool breaker_enabled = true;
  int64_t breaker_backoff_base_ms = global_cache_defaults::kBreakerBackoffBaseMs;
  int64_t breaker_backoff_max_ms = global_cache_defaults::kBreakerBackoffMaxMs;
  int64_t breaker_fast_fail_ms = global_cache_defaults::kBreakerFastFailMs;
  int64_t breaker_probe_lease_ms = global_cache_defaults::kBreakerProbeLeaseMs;

  // [GCKEY-PUT]/[GCKEY-GET] key 取证日志（默认关闭，仅排障时打开）。
  bool debug_key_log = false;

  // SWA block 字节数，与主 KV 的 block_byte_size 不同，需要独立的 staging pool。
  // 由 executor 创建 connector 时按 SWA block allocator 的配置填充；0 表示未启用 SWA。
  size_t swa_block_byte_size = 0;

  bool IsDecodeRole() const { return role == "decode"; }
  bool IsPrefillRole() const { return role == "prefill"; }
  bool IsStandalone() const { return role.empty(); }

  std::string ToString() const {
    std::string result = "GlobalCacheConnectorConfig {\n";
    result += "  backend_type: " + backend_type + "\n";
    result += "  service_endpoint: " + service_endpoint + "\n";
    result += "  device_id: " + std::to_string(device_id) + "\n";
    result += "  device_count: " + std::to_string(device_count) + "\n";
    result += "  pp_rank: " + std::to_string(pp_rank) + "\n";
    result += "  pp_size: " + std::to_string(pp_size) + "\n";
    result += "  timeout_ms: " + std::to_string(timeout_ms) + "\n";
    result += "  max_retry: " + std::to_string(max_retry) + "\n";
    result += "  fetch_thread_num: " + std::to_string(fetch_thread_num) + "\n";
    result += "  role: " + (role.empty() ? "(standalone)" : role) + "\n";
    result += "  protocol: " + protocol + "\n";
    result += "  rdma_devices: " + (rdma_devices.empty() ? "(none)" : rdma_devices) + "\n";
    result += "  master_server_addr: " + master_server_addr + "\n";
    result += "  local_buffer_size: " + std::to_string(local_buffer_size) + "\n";
    result += "  rpc_timeout_ms: " + std::to_string(rpc_timeout_ms) + "\n";
    result += "  rpc_connect_timeout_ms: " + std::to_string(rpc_connect_timeout_ms) + "\n";
    result += "  rpc_connect_retry_count: " + std::to_string(rpc_connect_retry_count) + "\n";
    result += "  rpc_reconnect_wait_ms: " + std::to_string(rpc_reconnect_wait_ms) + "\n";
    result += "  put_timeout_ms: " + std::to_string(put_timeout_ms) + "\n";
    result += "  budget{fixed_ms=" + std::to_string(budget_fixed_overhead_ms) + ", per_key_us=" +
              std::to_string(budget_per_key_us) + ", get_bw_mb_per_ms=" +
              std::to_string(budget_get_bandwidth_mb_per_ms) + ", put_bw_mb_per_ms=" +
              std::to_string(budget_put_bandwidth_mb_per_ms) + ", safety=" +
              std::to_string(budget_safety_factor) + ", min_ms=" + std::to_string(budget_min_ms) + "}\n";
    result += "  max_step_tokens: " + std::to_string(max_step_tokens) + "\n";
    result += "  block_token_num: " + std::to_string(block_token_num) + "\n";
    result += "  block_byte_size: " + std::to_string(block_byte_size) + "\n";
    result += "  put_hotkey_window_sec: " + std::to_string(put_hotkey_window_sec) + "\n";
    result += "  swa_tail_block_num: " + std::to_string(swa_tail_block_num) + "\n";
    result += "  swa_front_equal_parts: " + std::to_string(swa_front_equal_parts) + "\n";
    result += "  swa_block_byte_size: " + std::to_string(swa_block_byte_size) + "\n";
    result += "}";
    return result;
  }
};

/**
 * @brief QueryAndFetch 的 SWA 侧输入上下文；nullptr 表示该请求不涉及 SWA。
 *
 * SWA block 存在与否决定了「命中点是否合法」：恢复计算时 attention 需要窗口内的
 * SWA 内容，且 DSv4 里 compress_ratio == 0 的层的全部持久状态只在 SWA block 里。
 * 因此命中边界必须落在「末 swa_window_block_num 个位置都有 SWA」的地方。
 */
struct GlobalCacheSwaContext {
  // 本地已分配的 SWA block 在设备上的指针，与 local_swa_block_idxs 一一对应。
  // 拉取到的全局 SWA 内容只能写进这些位置，因此它同时是「命中点有落点」的判据。
  std::vector<void*> swa_block_ptrs;

  // swa_block_ptrs[i] 对应的 FA block 全局索引，升序。
  std::vector<size_t> local_swa_block_idxs;

  size_t swa_block_byte_size = 0;

  // W = ceil(sliding_window_size / block_token_num)，与本地 prefix 匹配用的同一个公式。
  size_t swa_window_block_num = 1;

  // 命中长度上限（token 数），由 engine 按 seq_len - 1 传入。
  // 必须在求边界之前参与约束：事后再截断会把命中点推到没有拉 SWA 的位置上。
  size_t max_hit_token_num = 0;

  int64_t req_id = -1;
};

/**
 * @brief QueryAndFetch 的 SWA 侧输出。
 */
struct GlobalCacheSwaResult {
  // 对齐后的命中 token 数（block 对齐）。0 表示没有可用的全局命中。
  size_t swa_aligned_hit_len = 0;

  // 实际写入了全局 SWA 内容的 FA block 索引。
  std::vector<size_t> filled_block_idxs;
};

}  // namespace ksana_llm
