## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 三阶段全部落地。Phase A：key 插入 `_pp{rank}` + connector/engine/executor 注入 `pp_rank`/`pp_size`。Phase B：准入阶段 ControlChannel `CONTROL_REQ/RSP_GLOBAL_CACHE_QUERY`，worker `ModelDriver` 用 master 下发的 block id 走本节点 IPC，master Fetcher `device_id=pp*tp+local`。Phase C：Put-done 回传 master，PutTracker `device_count=world_size*tp`。约 30 个 C++ 文件，+986/−35（工作区未 commit）
- 调用链摘要（call_chain_summary）：`GlobalCacheQueryHook` → `GlobalCacheFetcher::SubmitRequest` → 本节点 IPC `DispatchGlobalCacheQuery`；`world_size>1` 时 `BroadcastGlobalCacheQuery` → worker `HandleDistributedGlobalCacheQuery` → 同名 IPC → 结果 remap 后 `OnDeviceComplete` → `FinalizePendingLocked`（FA min / SWA 不一致则整段放弃）→ 再 Schedule。Put：各节点 PutWorker → 本节点 put-done IPC → worker 控制面 `CONTROL_REQ_GLOBAL_CACHE_PUT_DONE` → master `OnDevicePutDone(pp*tp+local)`
- 兼容风险（compat_risks）：Mooncake key **整体换格式**（PP=1 也写 `_pp0`），旧 cache 作废、不迁。无新开关；回退=回滚提交。`ft_` first-token 不含 pp（本期不改）
- 测试前置（test_prep）：`dpv3_mn_test` 编三个 gtest：`global_cache_connector_test` / `global_cache_fetcher_test` / `global_cache_put_tracker_test`。仓库根若存在名为 `new` 的文件会污染 `#include <new>`（本机曾因此全量编译失败）。T06 需两机 PP=2 TP=2 DSv4 3L，本编码环境不能跑
- 需回源（needs_reread）：`1-change-plan.md` §B/§E/§G；方案 A（Get 仍在 Hook、未 Schedule）；worker **不建 CacheManager**、只用 master 下发 block id

## Verification Handoff【必填】
- 本地自检能力：有编译条件，**增量编译已通过**；下列增量用例 **已通过**。容器侧仍须自己重新编译（本字段不能替代权威编译）
  - 编译：`dpv3_mn_test` 对 17 个改动 TU 单独编译成功；`make global_cache_connector_test global_cache_fetcher_test global_cache_put_tracker_test` 链接成功（exit 0）
  - 单测（`LD_LIBRARY_PATH=.../dpv3_mn_test/lib`）：
    - `KeyUtilsTest.MakeBlockKeyFormat` PASSED
    - `KeyUtilsTest.MakeSwaBlockKeyFormatIncludesPp` PASSED
    - `MockConnectorPpRankTest.MockConnectorDifferentPpRankDifferentBlockByteSize` PASSED
    - `PpRanksTakeMinOnFaOnly.FourDevicesUseMinPrefix` PASSED
    - `PpSwaMismatchDropsAllGlobalHit.FourDevicesSwaMismatchAbandons` PASSED
    - `GlobalCachePpQuerySerializeTest.RoundTripRequestAndResults` PASSED
    - `PutTrackerPpExpandTest.FourDevicesRequiredBeforeEndSwaPutHold` PASSED
- 增量单测范围（unit_test_targets）：
  - `global_cache_connector_test`
  - `global_cache_fetcher_test`
  - `global_cache_put_tracker_test`
- 覆盖缺口对照：
  - T01（无 hook 不建 fetcher）：沿用现有 hook 关闭用例，未新增测试名
  - T02 key 格式 + mock 分 pp：已覆盖（connector 上述 3 条）
  - T03 PP min：已覆盖 `PpRanksTakeMinOnFaOnly.FourDevicesUseMinPrefix`
  - T04 SWA 不一致放弃：已覆盖 `PpSwaMismatchDropsAllGlobalHit.FourDevicesSwaMismatchAbandons`
  - T05 不同 pp 不同 blob size：已覆盖 `MockConnectorDifferentPpRankDifferentBlockByteSize`
  - T06 两机 3L 2+1 E2E：**未跑**（本环境无两进程 4 卡 DSv4）；需人工
  - Phase C PutTracker 4 device：已覆盖 `FourDevicesRequiredBeforeEndSwaPutHold`
  - 控制面 query 序列化：已覆盖 `GlobalCachePpQuerySerializeTest`（在 fetcher_test 内，未单独加 `control_channel_test`）
- 是否需要集成测试：是；`pending_integration_decision`（T06 人工触发 + 人工判定，不落 `scripts/e2e/`）
- 已知不确定项：
  - 工作区相对 `HEAD=d5b83eebefd66c212c95cd98530305e0520d8dd7` **未 commit**。容器若按 F5 核对 HEAD 会看不到本期代码 → **可能导致编译看起来“通过但缺功能”或 verify 拒收**。请先 commit 再跑 `ai-verify`
  - Worker Query 窗口内 `GetBlockPtrs(master 下发 id)` 是否被其它请求占用：§G 风险，单测无法证伪 → **可能导致 E2E 写串块**（T06）
  - 仓库根目录名为 `new` 的未跟踪文件会抢走 `#include <new>` → **可能导致容器编译失败**（与本期逻辑无关）
  - 跨 PP 控制面超时走现有 `fetch_timeout_ms` SweepTimeouts，无独立 PP 超时单测 → **可能导致测试失败/E2E hang 归因不清**

## 处理流程

与 `1-change-plan.md`「处理流程（方案 A）」一致。实现要点：

- Get 仍在 `GlobalCacheQueryHook`：master 先 prefix + `AllocateRequestBlocks`，再 `SubmitRequest`；**收齐 PP×TP 之后才 Schedule**。
- `DispatchQueryToExecutors`：本地只 IPC `0..tp-1`；`world_size>1` 再 `BroadcastGlobalCacheQuery`。Worker `HandleDistributedGlobalCacheQuery` 用 **master 随包下发的 block id** 调同名 IPC，`device_id` remap 成 `pp*tp+local` 后回包。
- Finalize：仅主 KV 取 min；SWA 不一致则主 KV+SWA 全局命中全放弃。
- Put-done：worker 无 tracker，经 `forwarder_` 回 master；`device_count=world_size*tp`。

## 实现对照 §B

### Phase A
- `MakeBlockKey` / `MakeSwaBlockKey` 签名增加 `pp_rank`，格式 `kv_{hash}_tp{tp}_pp{pp}_l{layer}_b{idx}`（`skv_` 同）
- `GlobalCacheConnectorConfig::{pp_rank,pp_size}` 默认 0/1；Mooncake 真/ mock connector Initialize 存 `pp_rank_`，所有 Make* 传入
- `inference_executor` / `inference_engine`：`pp_rank=GetNodeRank()`、`pp_size=GetWorldSize()`；原「无 pipeline rank 会覆盖」WARNING 改为 INFO 打 pp_rank
- yaml **不解析** pp

### Phase B
- 包类型 28–31：`CONTROL_REQ/RSP_GLOBAL_CACHE_QUERY`、`CONTROL_REQ/RSP_GLOBAL_CACHE_PUT_DONE`
- Query body：`SerializeGlobalCachePpQuery(pp_rank, tp_size, GlobalCacheQueryRequest)`；worker 以本节点 `GetNodeRank()` 为准
- `world_size==1` 不发控制面，保持原 IPC
- Worker 线程对本节点 `0..tp-1` `DispatchGlobalCacheQuery`，结果 `device_id` remap 后回包
- Fetcher：`SetPipelineShape` + `SetRemoteQueryFn`；本地只 dispatch `tp_size` 张卡

### Phase C
- PutTracker 构造 `device_count = world_size * tp`
- Worker 无 tracker 时 put-done 经 `forwarder_` 回 master `OnDevicePutDone(pp*tp+local, ...)`
