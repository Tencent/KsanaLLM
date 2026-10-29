# Mooncake 补丁：心跳通道隔离 + RPC 诊断埋点

**Patch**: `cmake/patches/0003-mooncake-heartbeat-isolation-and-rpc-diag.patch`

**Base**: `v0.3.14-rc1`（commit `78566d45` `[CI/Build] Upload pre-release wheels to GitHub Releases (#3908)`）

**Files changed**: 10（+523 / -5）

```
mooncake-common/include/rpc_client_io_context.h       |   9 +
mooncake-store/include/client_service.h               |   2 +
mooncake-store/include/master_client.h                |  37 ++++
mooncake-store/include/rpc_diag.h                     |  65 ++++++++   (新增)
mooncake-store/include/rpc_helper.h                   |   2 +
mooncake-store/include/store_rpc_client_io_context.h  |  17 ++
mooncake-store/src/client_service.cpp                 | 166 +++++++++++++
mooncake-store/src/master_client.cpp                  |  36 ++++
mooncake-store/src/master_service.cpp                 | 153 ++++++++++++
mooncake-store/src/rpc_service.cpp                    |  41 +++++
```

---

## 1. 这个补丁解决什么问题

KsanaLLM 全局 KV cache（`libmooncake_connector.so`）在一次线上压测中反复出现
`TRANSFER_FAIL` / `client_expired`。根因不在 master，也不在 CPU/内存不足，而是：
**客户端进程被内核的 direct compaction 冻住，连带把心跳线程堵了 30~90 秒**，
master 的 10 秒 TTL 判死 client 并卸载 segment，后续写请求就打在已经消失的 segment 上。

完整因果链（ksana_llm 侧 `csrc/global_cache_connector/mooncake_connector.cpp`）：

```
MADV_HUGEPAGE（segment buffer）
  → 缺页要 order-9 连续块，池子不够（node0 约 49GB / node1 为 0）
  → direct compaction 持 mmap_lock
  → 全进程线程阻塞（D 状态）
  → 心跳线程的 ping RPC 发不出去（30~90s）
  → master 10s TTL 到期：client_expired / unmount_expired_mem_segment
  → 写请求发到已卸载的 segment → 等满传输超时 → TRANSFER_FAIL
```

**根治在 client 侧**（THP 默认关，见 ksana_llm 同一提交），本补丁是**加固 + 取证**两件事。

## 2. 补丁内容

### 2.1 心跳通道隔离（加固，防止再次被数据面拖死）

| 文件 | 改动 |
|---|---|
| `store_rpc_client_io_context.h`、`rpc_client_io_context.h` | 新增 `StoreHeartbeatIoContextPoolTag` / `GetStoreHeartbeatIoContextPool()`，心跳有**独立的 io_context 池**；`RpcClientPool::Reset()` 支持强制重建连接池 |
| `master_client.h` / `.cpp` | `HeartbeatTag` 构造函数 → 心跳专用 `MasterClient`；`MakeHeartbeatRpcClientPoolConfig()`：**连接池 8 条**（原 2 条会被在途请求占满）、**墙钟超时默认 3000ms**（`MC_HEARTBEAT_RPC_TIMEOUT_MS` 可覆盖）；新增 `Reconnect()` 自愈 |
| `client_service.h` / `.cpp` | `Client` 新增 `heartbeat_client_`，心跳只走这条通道；心跳线程带节拍记录与超时判定，慢 ping 打 `[GC-DIAG] Ping took` / `Ping over budget` |

要点：即使 master 侧异常或数据面把普通 RPC 池打满，心跳最多卡 3 秒就返回并重试，
不会再出现"一个 ping 卡 90 秒 → TTL 判死"。

### 2.2 RPC 诊断埋点（取证，下次出问题不用猜）

| 文件 | 改动 |
|---|---|
| `rpc_diag.h`（新增） | `RpcHandlerScope`：按 handler 名统计**在飞数、峰值、慢 handler 计数**；>1s 打 `[GC-DIAG] rpc handler slow` |
| `rpc_helper.h` | `execute_rpc` 公共路径统一挂 `RpcHandlerScope` |
| `rpc_service.cpp` | 26 个 handler 各自命名挂 scope；`Ping` 记录入口时刻 |
| `master_service.cpp` | `ping entry`（精确入口时刻）、`ping arrive gap`、`master client summary`（逐 client idle）、`client_expired` / `unmount_expired_mem_segment` 行补 `idle_ms` / `last_ping_age_ms` |
| `master_client.cpp` | `[GC-DIAG] rpc client pool wait`：区分"拿不到连接"和"master 处理/回包慢" |

这些埋点把"日志空档 17 秒"这种假信号变成可判定的数据：
`inflight` / `rpc handler slow` / `ping arrive gap` 三项就能定位是**线程不够**还是**进程被冻住**。

## 3. 协议兼容性

- **没有改 RPC 协议、没有改接口签名、没有改行为**，全部是新增通道 + 日志；
- 版本握手常量 `GetMooncakeStoreVersion() == "2.0.0"` 未动，
  所以 **base 版 master + 带本补丁的 client 可以混跑**；
- 反向也成立：带本补丁的 master 与旧 client 混跑同样没问题（只是少了新日志）。

## 4. 怎么用

当前 **没有** 接进 `cmake/external/mooncake.cmake` 的自动 patch 流程（该文件里现存的
`file(WRITE)` 只处理 TENT 测试守卫、`bits/stdint-uintn.h`、`FindYLT.cmake` 三处）。
手工应用：

```bash
# 1) 先让 FetchContent 把源码拉到 v0.3.14-rc1
#    （未拉取时直接 configure 一次，或看 MOONCAKE_SOURCE_ROOT）
cd <MOONCAKE_SOURCE_ROOT>          # 默认 build/temp.../third_party/install/mooncake_pd_v2
git status                          # 确认是干净的 v0.3.14-rc1

# 2) 应用补丁
git apply --check /path/to/KsanaLLM/cmake/patches/0003-mooncake-heartbeat-isolation-and-rpc-diag.patch
git apply         /path/to/KsanaLLM/cmake/patches/0003-mooncake-heartbeat-isolation-and-rpc-diag.patch

# 3) 重新编译（会重编 mooncake_store_client_objects / mooncake_store_master_objects）
```

补丁已验证可以在干净的 `v0.3.14-rc1`（`78566d45`）上 `git apply --check` 通过。

**注意**：`cmake/external/mooncake.cmake` 里有版本校验，如果删掉源码目录重新
configure，FetchContent 会重新拉一份**未打补丁**的上游源码，本补丁需要重新应用。
若要做到"clone 即修复"，应在该 cmake 里增加一步 configure 期自动应用（幂等判断
可以用补丁里的 `rpc_diag.h` 是否存在），当前刻意没有加，避免影响既有构建流程。

## 5. 验证结果（对应 ksana_llm 侧验收）

| 组 | `KLLM_GC_SEGMENT_THP` | AnonHugePages | compact_stall | D 状态线程 | 心跳停顿 | client_expired |
|---|---|---|---|---|---|---|
| A（对照） | `1` | 8.2 GB | +160 | 20 | 63~85 s | 7 |
| D / 验收轮 | 不设（默认关） | 0 | +0 | 1 | 0 | 0 |

验收轮：12 分 50 秒、3 轮 × 600 请求 / c=64、同款 120 GB 抖动压力。
`client_expired` / `unmount_expired_mem_segment` / `TRANSFER_FAIL` / `[GC-SLOW]` /
`insufficient space` 全 0；心跳 RTT max 47 ms、p99 1 ms；RPS 2.42/2.35/2.45；
压后 5 分钟 `/health` 持续 200。
