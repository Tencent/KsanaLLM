### A. 问题分析与方案总述【必填】

- 问题分析：代码里有三处叠加，不只是 key 缺字段。
  1. `MakeBlockKey` / `MakeSwaBlockKey` 只有 `tp` + `l`；Put/Get 还把 `layer_index` 写死为 0，块指针来自本节点 `GetBlockPtrs`，blob 内是**本 PP stage 的全部层**。`world_size>1` 时 `inference_executor.cpp` 已警告会互相覆盖。
  2. `GlobalCacheFetcher` / `GlobalCacheQueryHook` **只在 PP master 创建**（`inference_engine.cpp`：`!IsDistributedWorker()`）。`DispatchQueryToExecutors` 只对本节点 TP 卡做 IPC。Worker 收 `CONTROL_REQ_SCHEDULE` 才 `DispatchScheduleOutput`，**从不 QueryAndFetch**，worker 层 KV 不会从 Mooncake 填入。
  3. Fetcher 已有的「多卡连续前缀 min + SWA 必须各卡一致否则整段放弃」只覆盖 **本节点 TP**。PP 命中要对齐，必须把 worker 各卡结果算进同一套 `OnDeviceComplete`。
  4. `GlobalCachePutTracker` 同样只等本节点 `device_count`（TP）。Worker 的 `ReportGlobalCachePutDone` 打到 worker engine，**没有 tracker**，master 可能在 worker Put 未完成时复用同一套 block id。
- 方案总体思路（**已选方案 A，2026-09-01 确认**）：Get 位置与现在相同——`GlobalCacheQueryHook` 准入阶段、**尚未 Schedule 就拉取**。不是 Forward 前、也不是挂在 `CONTROL_REQ_SCHEDULE` 上。
  - **Key**：新格式带 `pp_rank`；**继续本 stage 打包、`layer_index=0`**（不改成全局 layer id）。2+1 时两 stage 的 `block_byte_size` 可以不同，靠 `pp_rank` 隔离。PP=1 也写 `_pp0`（破坏性换格式，与澄清 I8 一致）。
  - **Get（方案 A）**：master Hook 对本节点 TP 走现有 IPC；对每个 PP worker 走 **新控制面 Query 报文**（token / local_cached_len / master 已分配的 block ids / SWA 字段）。Worker 无 CacheManager，只用这套 id 做本节点 `QueryAndFetch`。结果回 master；`device_id = pp_rank * tp_size + local_id`，`total_devices = world_size * tp_size`。**复用** `GetAllDevicesContiguousPrefixLen`（仅主 KV → min）和现有 SWA `swa_consistent`（不一致 → 整段放弃）。收齐后再进入调度。
  - **相对方案 B/C 的取舍**：B（先 Schedule 再 Get）若 worker 命中更短需二次改 schedule 或带错长度 forward；C（只 master Get）worker 层 KV 仍空。均不采用。
  - **Put**：各节点 executor `PutWorker` 已存在；key 带 `pp_rank` 后不再覆盖。Put-done 从 worker **回传到 master tracker**，登记数改为 `world_size * tp_size`。
  - 不改 `pd_v2`、不改 Mooncake 部署、不迁旧 key。

### 处理流程（方案 A）

以下以验收拓扑 **PP=2 × TP=2**（master `pp_rank=0`，worker `pp_rank=1`，每节点 2 卡）说明。`world_size==1` 时不发控制面，只走图里「master 本地 IPC」那一支。

**身份与编号**

- Fetcher / QueryHook / PutTracker **只在 master** 创建。Worker **不建 CacheManager**，block id 只用 master 准入时已分配、随后 query / ScheduleOutput 下发的同一套。
- 全局 `device_id = pp_rank * tp_size + local_id`；`total_devices = world_size * tp_size`。本例：master 卡 `0,1`，worker 卡 remap 成 `2,3`。
- Mooncake key：`kv_{hash}_tp{tp}_pp{pp}_l{layer}_b{idx}`（SWA 为 `skv_`）。本 stage 仍整包、`layer_index=0`；2+1 切层时两 stage 的 `block_byte_size` 可以不同，靠 `pp_rank` 隔离。`pp_rank` 运行时取 `GetNodeRank()`，yaml 不解析。

**请求生命周期（Get 在 Schedule 之前）**

```mermaid
flowchart TD
  enter[请求进入 event-driven scheduler]
  hook[GlobalCacheQueryHook 准入]
  prefix[本机 prefix cache 查找]
  alloc["master CacheManager 分配 kv / swa block id"]
  submit[GlobalCacheFetcher.SubmitRequest]
  fanout["并行: 本节点 TP IPC + 控制面广播到 worker"]
  qf[各卡 QueryAndFetch 按本 pp_rank 读写 Mooncake]
  wait["master 收齐 total_devices 次 OnDeviceComplete"]
  fin[FinalizePendingLocked]
  minFa["仅主 KV: 连续前缀取 min"]
  swa{"启用 SWA?"}
  drop["任一卡对齐长度不一致 → 主 KV+SWA 全局命中全部放弃"]
  keep[各卡同一套对齐长度, 写入 workload]
  sched["Schedule + CONTROL_REQ_SCHEDULE 下发同一套 block id"]
  fwd[各 PP stage Forward 剩余 prefill]
  put[各节点 PutWorker 按本 pp_rank Put]
  putdone["Put-done 回 master tracker, 收齐 world_size×tp 后 EndSwaPutHold"]

  enter --> hook --> prefix --> alloc --> submit --> fanout --> qf --> wait --> fin
  fin --> minFa --> swa
  swa -->|否| keep
  swa -->|是且不一致| drop
  swa -->|是且一致| keep
  keep --> sched
  drop --> sched
  sched --> fwd --> put --> putdone
```

**Get：准入阶段如何拉齐各 PP 卡**

1. Hook 在 master 上先做本地 prefix，再 `AllocateRequestBlocks`。此时 worker 还没有 ScheduleOutput。
2. `SubmitRequest` 把 `total_devices=4` 记进 pending；线程池里 `DispatchQueryToExecutors`：
   - **本地**：只对 `0..tp-1` 发已有 IPC `DispatchGlobalCacheQuery`（token、`local_cached_len`、**已分配的** `kv_cache_blocks` / `swa_kv_cache_blocks`）。
   - **远程**（`world_size>1`）：`BroadcastGlobalCacheQuery` → 每个 worker 一条 `CONTROL_REQ_GLOBAL_CACHE_QUERY`（body = `pp_rank` + `tp_size` + 与 IPC 同构的 `GlobalCacheQueryRequest`）。广播失败则把 worker 各卡记为 `success=false` 的 completion，避免 pending 挂死。
3. Worker `ModelDriver::HandleDistributedGlobalCacheQuery`：反序列化后 **忽略包内 pp，以本节点 `GetNodeRank()` 为准**；对本地 `0..tp-1` 调同一套 IPC；executor `QueryAndFetch` 用本节点 connector 的 `pp_rank_` 拼 key，把 blob 写入 master 下发的那些 block id。
4. 本节点 IPC 回报：
   - master：`GlobalCacheQueryDoneCallable` → `fetcher->OnDeviceComplete`（`device_id` 已是 0/1）。
   - worker：无 fetcher，走 `GlobalCacheQueryCollector` 收齐本节点 TP → 把 `device_id` remap 成 `pp*tp+local` → `CONTROL_RSP_GLOBAL_CACHE_QUERY` 回 master → `ProcessGlobalCacheQueryResponse` 再 `OnDeviceComplete`。
5. `devices_completed >= total_devices` 后 `FinalizePendingLocked`：
   - 仅主 KV：`GetAllDevicesContiguousPrefixLen` 对 4 卡取 **min**，超出 min 的当没命中。
   - 只要走 SWA：各卡 `swa_aligned_hit_len` 必须一致且与主 KV 连续前缀对齐；对不上则 **主 KV + SWA 全局扩展全部清掉**，回退本地 prefix，请求继续冷预填。禁止「丢掉 SWA、主 KV 仍取 min」。
6. 回调 Hook → 请求才进入后续 Schedule。Get **不**挂在 `CONTROL_REQ_SCHEDULE` 上，也 **不**挪到 Forward 前。

```mermaid
sequenceDiagram
  participant Hook as QueryHook master
  participant Fetcher as Fetcher master
  participant Exec0 as Executor pp0 tp0/1
  participant CC as ControlChannel
  participant MD as ModelDriver worker
  participant Exec1 as Executor pp1 tp0/1
  participant Store as Mooncake

  Hook->>Hook: prefix + AllocateRequestBlocks
  Hook->>Fetcher: SubmitRequest total_devices=4
  par 本节点 TP
    Fetcher->>Exec0: IPC DispatchGlobalCacheQuery block ids
    Exec0->>Store: Get key 带 _pp0
    Store-->>Exec0: blob 写入 master 下发的 block
    Exec0->>Fetcher: IPC QueryDone device_id=0/1
  and PP worker
    Fetcher->>CC: CONTROL_REQ_GLOBAL_CACHE_QUERY
    CC->>MD: 入队
    MD->>Exec1: 同名 IPC, 同一套 block ids
    Exec1->>Store: Get key 带 _pp1
    Store-->>Exec1: blob 写入同一套 id
    Exec1->>MD: IPC QueryDone local_id
    MD->>MD: remap device_id = 1*tp + local
    MD->>CC: CONTROL_RSP_GLOBAL_CACHE_QUERY
    CC->>Fetcher: OnDeviceComplete device_id=2/3
  end
  Fetcher->>Fetcher: 收齐 4 卡 Finalize min / SWA 放弃
  Fetcher-->>Hook: CompletionCallback 后才 Schedule
```

**SWA 对齐（有 SWA 时）**

SWA 不是「各卡取 min」。命中点必须落在「末 `W` 个 FA block 既有全局 `skv_`、又有本地 SWA 落点」的位置，否则 restore 时窗口内没有 SWA 内容（DSv4 里 `compress_ratio==0` 的层状态只在 SWA block 里）。`W = ceil(sliding_window_size / block_token_num)`，与本地 prefix 判据同一公式。`max_cached_len = seq_len - 1` 必须在求边界之前生效，事后再截断会把命中点推到没拉 SWA 的位置上。

两段分工（对应 I5/I6）：

- **各卡独立算边界并拉窗口**：`QueryAndFetch` → `AlignHitBoundaryBySwa`。读的是**本卡** `skv_{hash}_tp{device}_pp{pp_rank}_l0_b{idx}`（2+1 切层靠 `pp_rank` 隔离，不混读另一 stage 的 blob）。
- **采纳权只在 master 做一遍**：`OnDeviceComplete` 收集全部 `PP×TP` 卡的 `swa_aligned_hit_len`；`FinalizePendingLocked` 要求各卡长度完全一致，且等于主 KV 连续前缀 `total_cached_len`。对不上则 **主 KV + SWA 全局扩展全部清掉**，回退本地 prefix。禁止「丢掉 SWA、主 KV 仍取 min」。

```mermaid
flowchart TD
  dispatch["Dispatch: 下发同一套 kv/swa block id<br/>W、max_cached_len=seq-1"]
  subgraph perCard["各卡 QueryAndFetch（本 pp_rank）"]
    cap["exist_end = min(总块数, max_hit/block_size, 满块数)"]
    faExist["主 KV BatchIsExist kv_…_pp{pp}_b{i}"]
    contig["fa_contig_end = 从 start_block 起连续命中上界"]
    scan["从 fa_contig_end 往回找最大 b<br/>使 [b-W, b) 每个 idx 都 swa_usable"]
    usable{"idx 已在本地 prefix 内?"}
    localOk["本地 prefix 已保证 SWA，视为可用"]
    globOk["skv_ 存在 且 本地有落点"]
    noB["找不到合法 b → boundary=start_block<br/>本卡 swa_aligned_hit_len=0"]
    fetchW["拉 [max(b-W, start), b) 的 skv_ 写入本地 SWA<br/>缺一块则整段放弃"]
    faGet["主 KV 只 Get 到 boundary<br/>matched_ranges 必须完整覆盖 [start, b)"]
    notFull["未完整覆盖 → 清空 matched + SWA 结果"]
    report["上报 matched_ranges<br/>swa_aligned_hit_len = b × block_size"]
  end
  subgraph master["master Fetcher 收齐 total_devices"]
    collect["OnDeviceComplete"]
    failDev{"任一卡 success=false?"}
    minFa["主 KV: 连续前缀取 min → total"]
    check{"各卡 L 相同且非 0<br/>且 total == L ?"}
    drop["主 KV+SWA 全局扩展清零<br/>回退本地 prefix"]
    keep["采纳 L，写入 workload<br/>global_swa_aligned_hit_len=L"]
    dropHook["后续冷预填"]
    keepHook["按 L-W 释放未写入的 SWA<br/>只留边界窗口"]
  end

  dispatch --> cap --> faExist --> contig --> scan
  scan --> usable
  usable -->|是| localOk
  usable -->|否| globOk
  localOk -.-> scan
  globOk -.-> scan
  scan -->|无合法 b| noB --> report
  scan -->|找到 b| fetchW --> faGet
  faGet -->|否| notFull --> report
  faGet -->|是| report
  report --> collect
  collect --> failDev
  failDev -->|是| drop --> dropHook
  failDev -->|否| minFa --> check
  check -->|否| drop
  check -->|是| keep --> keepHook
```

单卡求边界示意（`block_size=4`，`W=2`，`seq=16`，`max_cached_len=15` → `exist_end=3`）：

```mermaid
flowchart LR
  subgraph blocks["FA block 索引"]
    b0["0"]
    b1["1"]
    b2["2"]
    b3["3 超出 cap 不扫"]
  end
  b0 --> b1 --> b2 --> b3
```

- 主 KV 在 `[0,3)` 连续命中 → `fa_contig_end=3`。
- 从 `b=3` 起检查窗口 `[1,2]`：两处都有 `skv_` 且本地有落点 → `boundary=3`。
- 只把 **block 1、2** 的 SWA 从全局拉进本地；block 0 的 SWA 不拉（不在窗口内）。
- `swa_aligned_hit_len = 3 × 4 = 12`。主 KV `matched_ranges` 必须正好盖住这 12 个 token，否则本卡当没命中。

跨 PP 收口（PP=2×TP=2，device `0,1` 为本节点，`2,3` 为 worker remap）：

```mermaid
flowchart TD
  r0["device 0/1 报 L_pp0"]
  r1["device 2/3 报 L_pp1"]
  same{"四卡 L 全相同且非 0<br/>且等于主 KV min 前缀?"}
  ok["四卡同一套 L：F5 采纳"]
  ng["任一不等或为 0：F4 / I5 整段放弃"]
  r0 --> same
  r1 --> same
  same -->|是| ok
  same -->|否| ng
```

例：pp0 四卡里本节点报 32、worker 报 16 → 不一致，`prefill_start_offset` 回到本地 prefix（测例 `PpSwaMismatchDropsAllGlobalHit`）。四卡都报 32 且主 KV min 也是 32 → 采纳（测例 `PpSwaConsistentFourDevices`）。

Put 侧不另做对齐：各节点 `PutSwaBlocks` 按当时窗口的 FA 索引写本 `pp_rank` 的 `skv_`。下次 Get 用上面的规则找到「窗口内这些 `skv_` 都在」的最远边界。

**Put：各 stage 自己写，done 必须回到 master**

1. Schedule 之后各节点 Forward 剩余 prefill；PutWorker 本来就在每个 executor 上，key 带 `pp_rank` 后不再互相覆盖。
2. 本节点 Put 完成后 IPC `ReportGlobalCachePutDone(local_device_id, req_id, …)`。
3. master 的 callable 上有 tracker，直接 `OnDevicePutDone(local_id, …)`。
4. worker 的 callable **没有 tracker**，走 `forwarder_`：`CONTROL_REQ_GLOBAL_CACHE_PUT_DONE{node_rank, local_device_id, req_id, fa, swa}` → master `OnDevicePutDone(pp*tp+local, …)`。
5. tracker 的 `device_count = world_size * tp`。本例必须 4 次 done 才 `EndSwaPutHold` / 允许回收 block。少收 worker 会提前释放、写串块。

```mermaid
sequenceDiagram
  participant Exec0 as Executor master
  participant Track as PutTracker master
  participant Exec1 as Executor worker
  participant Eng1 as Engine worker
  participant CC as ControlChannel
  participant Store as Mooncake

  Exec0->>Store: Put key 带 _pp0
  Exec0->>Track: IPC put-done local_id=0/1
  Exec1->>Store: Put key 带 _pp1
  Exec1->>Eng1: IPC put-done local_id
  Eng1->>CC: CONTROL_REQ_GLOBAL_CACHE_PUT_DONE
  CC->>Track: OnDevicePutDone pp*tp+local
  Track->>Track: 4/4 后 EndSwaPutHold
```

**超时**：不另做 PP 专用无限等待。未收齐走已有 `fetch_timeout_ms` SweepTimeouts；worker 丢包视为该 `device_id` 失败，Finalize 不扩展全局命中。

### B. 代码定位【必填】

依赖：Phase A（key）可单独编译验证；Phase B（跨 PP Query）依赖 A；Phase C（Put-done 回传）依赖 B 的控制面通道，与 B 可同提交，但单测可拆。

**Phase A — key 含 `pp_rank`，本 stage 仍打包**

- `csrc/global_cache_connector/global_cache_key_utils.h` — `MakeBlockKey` / `MakeSwaBlockKey` 增加 `pp_rank`，格式 `kv_{hash}_tp{tp}_pp{pp}_l{layer}_b{idx}`（`skv_` 同）
- `csrc/global_cache_connector/global_cache_connector_types.h` — `GlobalCacheConnectorConfig` 增加 `pp_rank`（默认 0）、`pp_size`（默认 1）
- `csrc/global_cache_connector/mooncake_connector.cpp` / `mooncake_mock_connector.cpp` — 所有 `MakeBlockKey` / `MakeSwaBlockKey` 传入 `config.pp_rank`（Initialize 存到成员）
- `csrc/executor/inference_executor.cpp` — 创建 connector 时 `pp_rank = GetNodeRank()`、`pp_size = GetWorldSize()`；删掉「无 pipeline rank 会覆盖」的 WARNING（改为 INFO 打出 pp_rank）
- `csrc/engine/inference_engine.cpp` — engine 侧若填充 `global_cache_config`，同样写入 node_rank / world_size
- `csrc/global_cache_connector/global_cache_connector_test.cpp` — `KeyUtilsTest.MakeBlockKeyFormat` 期望串带 `_pp`

**Phase B — 准入阶段跨 PP Query**

- `csrc/distributed/packet_type.h` / `packet_util.cpp` / `control_message.h` — 增加变长包 `CONTROL_REQ_GLOBAL_CACHE_QUERY` / `CONTROL_RSP_GLOBAL_CACHE_QUERY`（body 用与 IPC `GlobalCacheQueryRequest` 同构的序列化，外加 `pp_rank`；响应为若干条 `GlobalCacheQueryResult`）
- `csrc/distributed/control_channel.cpp` / `distributed_control_coordinator.*` — master：向每个 worker 发 query 并收齐响应；worker：`ProcessGlobalCacheQuery` 回调
- `csrc/engine/model_driver.cpp` — worker 线程处理 query：对本地 `0..tp-1` 调 `IpcFuncWrapper::DispatchGlobalCacheQuery`（与 master `DispatchQueryToExecutors` 同一 IPC），收齐后回包。**Worker 无 CacheManager、不自建 CacheManager**；block id **只用 master 已分配、随 query 下发的** `kv_cache_blocks` / `swa_kv_cache_blocks`（用户 2026-09-01 确认；与后续 ScheduleOutput 同一套 id，两端 allocator 池大小已 `SynchronizeCacheBlockNum`）
- `csrc/batch_scheduler/global_cache_fetcher.cpp` / `.h` — `device_count_` 在 PP 下为 `world_size * tp`；`DispatchQueryToExecutors`：本地 IPC + coordinator 广播；`OnDeviceComplete` 的 `device_id` 用 `pp * tp + local`。`world_size==1` 保持现路径，不发控制面包
- `csrc/ipc/functions/global_cache_query.cpp` — 仍 `layer_index=0`；不改 IPC 字段也能工作（pp 在 connector 配置里）。若单测要断言 pp，只查 connector config 即可
- `csrc/ipc/functions/global_cache_query_done.*` — 控制面 RSP 的 `GlobalCacheQueryResult` 序列化/反序列化（worker 回 master）

**Phase C — Put-done 跨 PP 收齐**

- `csrc/batch_scheduler/global_cache_put_tracker.cpp` — 构造时 `device_count = world_size * tp_size`
- `csrc/engine/inference_engine.cpp` — 创建 PutTracker 传入 PP 展开后的 device 数
- `csrc/distributed/control_channel.cpp` + `csrc/ipc/functions/global_cache_put_done.cpp` — worker engine 收到本节点 put-done 后转发 master；master `OnDevicePutDone(pp * tp + local_id, ...)`
- `csrc/ipc/ipc_func_wrapper.*` — worker engine 注入 Query collector；put-done callable 在无 tracker 时转发 master
- `csrc/executor/inference_executor.cpp` — worker 节点照常创建 `GlobalCachePutWorker`（已有），无需再绕过

### C. 调用链影响【必填】

- Key 写入 — 调用方：`MooncakeConnector::{QueryAndFetch,PutGlobalCacheBlocks,PutSwaBlocks,AlignHitBoundaryBySwa}`、`MooncakeMockConnector` 同名；间接：`GlobalCacheQueryCallable::Call`（`csrc/ipc/functions/global_cache_query.cpp`）、`GlobalCachePutWorker::{PutRequestKVCache,PutRequestSwaCache}`
- Query 准入 — `EventDrivenScheduleProcessor` → `GlobalCacheQueryHook::Process` → `GlobalCacheFetcher::SubmitRequest` → **master 本地 IPC** `DispatchGlobalCacheQuery` **且**（`world_size>1`）`ControlChannel` → worker `ModelDriver` → 同名 IPC → `QueryAndFetch` → 响应回 master `OnDeviceComplete` → `FinalizePendingLocked`（min / SWA 放弃）→ `UpdateRequestWorkload` / `DropUnbackedSwaBlocks`
- Schedule 下发（不变入口）— master `DispatchScheduleOutput` + `CONTROL_REQ_SCHEDULE`；worker 用**同一套** block id 做剩余 prefill。Get 必须在此之前完成（仍挂在 Hook，不挪到 Schedule 之后）
- Put — 各节点 Forward 后 `SubmitBatchPut` → 本节点 IPC put-done →（worker）控制面 → master `GlobalCachePutTracker::OnDevicePutDone` → 全 PP×TP 完成后 `EndSwaPutHold` / `DestroyFinishedRequest`
- 配置 — `ScheduleConfigParser::InitGlobalCacheConnectorConfig` 不解析 pp（运行时从 `GlobalContext` 注入），避免 yaml 与 `NODE_RANK` 两套真源

### D. 数据兼容【真实无变更时整节删除】

- Mooncake 存储 key **整体换格式**（插入 `_pp{rank}`）。旧 `kv_{hash}_tp{r}_l{l}_b{b}` **不读、不迁、不测**。
- PP=1 也写 `_pp0`，与旧 PP=1 cache 不兼容。
- First-token key `ft_{hash}` 不含 pp；本期不改（token 与层无关）。若后续 PD+PP 再单独立项。
- `block_byte_size` 仍按本节点 layer 数；Get 只用本 `pp_rank` 的 blob，禁止用 stage0 的 size 去读 stage1。

### E. 测试要点【必填】

- T01 → `InferenceEngine` / hook 现有路径：无 hook 不建 fetcher。单测保持 `GlobalCacheQueryHook` 未注入时不 dispatch。映射 F1/I1。`check_id`: 现有 hook 关闭用例即可，不强制新名
- T02 → `KeyUtilsTest.MakeBlockKeyFormat` / `MakeSwaBlockKey`：PP=0 与 PP=1 字符串不同；`MockConnector` 同 hash 不同 `pp_rank` Put 后互不 Get 到。映射 I2/I3/F2
- T03 → `GlobalCacheFetcherTest`：注入 4 个 completion（模拟 PP=2×TP=2），仅主 KV、两 PP 命中长度不同 → `prefill_start_offset == min`。映射 I4/F3。`check_id`: 新增 `PpRanksTakeMinOnFaOnly`
- T04 → 同上夹具 SWA enabled，两 PP `swa_aligned_hit_len` 不一致 → 全局扩展为 0。映射 I5/I6/F4。`check_id`: 新增 `PpSwaMismatchDropsAllGlobalHit`（可仿现有 TP 不一致用例扩到 4 device）
- T05 → mock connector：pp=0 写入 2 层 blob size、pp=1 写入 1 层 blob size，各自 QueryAndFetch 成功且 key 不撞。映射 I3/I7/F5。`check_id`: 新增 `MockConnectorDifferentPpRankDifferentBlockByteSize`
- T06 → **manual**：DSv4 3L、两机各 2 卡、PP=2 TP=2、切层 2+1；冷 Put 再请求 Get，两 stage 命中前缀一致。不强制 `scripts/e2e/`。全量 DeepSeek V4 不测
- 补充（Phase C）：`PutTracker` 在 `device_count=4` 时需 4 次 `OnDevicePutDone` 才 `EndSwaPutHold`。`check_id`: 扩 `global_cache_put_tracker_test`
- 不测旧 key 可读

### F. 灰度回滚

- **无灰度、无新开关。** 回退 = 回滚本期提交；新 key cache 作废。
- 关 `ENABLE_GLOBAL_CACHE_HOOK` / 清空 `service_endpoint` 仍可让运行时不走 GlobalCache（PP 本身可跑），不是主回退手段。

### G. 风险待办【必填】

- Worker 在 Query 时还没有 ScheduleOutput：必须确认 worker `BlockAllocator::GetBlockPtrs(master 下发的 id)` 在「id 已在池内、尚未被其它请求占用」成立。若 worker 池被其它并发请求用了同一 id，会写串块。缓解：Query 窗口内 worker 无独立分配（无 CacheManager）；仅 master 分配 id。需在 worker 路径打日志 `node_rank/block_ids` 便于 E2E 对不上时区分「没拉到」vs「写错块」
- 控制面 query 超时：已有 `fetch_timeout_ms` SweepTimeouts。worker 丢包会当成该 device fail，Finalize 走失败/不扩展。不要单独无限等 PP
- `ft_` first-token 不含 pp：多 PP 同时 PutFirstTokens 可能互相覆盖。本期非 PD，standalone/PP 只 master 采样节点写 token；若 worker 误调 PutFirstTokens 会脏。PutWorker 已限制 prefill 角色 + device0；确认 worker 不是 sampling 节点时不会 PutFirstTokens
- 3L 2+1 E2E 配错切层/endpoint 会表现成 miss（澄清 R3），单测无法代替

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？**能**（改 C++ 头/实现 + gtest；`dpv3_mn_test` 可编 `global_cache_connector_test` / `global_cache_fetcher_test` / `global_cache_put_tracker_test`）。**不能**在本机无 4 卡两进程时自证 T06
- 是否涉及需要容器内才能验证的行为？**是**（两节点 PP、真 Mooncake、DSv4 3L GPU）
- 建议的验证范围（增量单测目标）：`global_cache_connector_test`（KeyUtils + Mock 分 pp）、`global_cache_fetcher_test`（PP 展开 min / SWA 放弃）、`global_cache_put_tracker_test`（4 device 收齐）、必要时 `control_channel_test` 序列化 query 包
- 是否预判需要集成测试：**是**；自动化程度：**需人工触发 + 人工判定**（T06，提出人验收；本期不落 `scripts/e2e/`）
