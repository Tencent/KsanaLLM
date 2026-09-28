### A. 问题分析与方案总述【必填】
- 问题分析：
  1. `6daaf0ec`（!2054）给 EDS 加了 `slot_occupancy_num`，只在 `GetRunningReqNum()==0` 时把 `prefilling_reqs` 里已有 KV 的续块种进去。`8e55dd9c`（!2031）在 `ProcessDecodingQueue` 里加了 inflight 跳过：请求还在飞、fast-path token 交接未开（`IsEnabledAtStartup()==false`）时 `continue`，人不进格子、`slot_occupancy_num` 不加。`5a09d4ae`（!2067）又让 `M=1` 在上一拍还在飞时组下一格。三者叠加后，在飞的 decode 已占 compressor slot 却不在任何一本账里。
  2. 崩溃形态：日志 `decoding_reqs=111, running_reqs=24`（甚至 0），`running_req_num / slot_occupancy_num` 为 4 或 63。8192 的块因 token 放不下被跳过，更小的新 prefill 仍能进格子。它发出去再 `Alloc` 就是第 129 个，executor 断言 `free_slot pool exhausted (in-flight=128)`。
  3. compressor slot 从第一次 prefill `Alloc` 到整条请求 finish/recompute 才 `Free`（`InflightResourceManager::ProcessScheduleOutput`）。所以「已占 slot 的人」= 未停的 `decoding_reqs` + `prefilling_reqs` 里已有 KV 的续块，与是否进本格无关。
- 方案总体思路：不动 lookahead 的组批/发射，不动 decode 的 inflight 跳过，不动 `slot_occupancy_num` 与 `IsDpBatchFull`。只在 `ProcessPrefillingQueue` 开头按队列现状数一次「已占 slot 的人」，新 prefill（KV 仍空）入格前比较，满 `max_batch_size` 则 `continue`。续块和 decode 复用自己的 slot，不受这刀影响。

### B. 代码定位【必填】
- `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp`
  - 匿名 namespace 新增 `CountLiveCompressorSlotHolders(context, dp_num)`：跨 row×dp 求和——`decoding_reqs` 里 `req != nullptr && !aborted && !IsStopped()` 计 1；`prefilling_reqs` 里 `IsEdsSplitFuseSlotHolder(*req)` 计 1。
  - `ProcessPrefillingQueue` 开头（`agg_by_dp` 之后）取一次基数：`size_t live_slot_holders = CountLiveCompressorSlotHolders(context, planning_batch.dp_batches.size());`
  - `IsRequestAcceptable` 通过、`const bool consume_slot = !IsEdsSplitFuseSlotHolder(*req)` 之后、`AllocateRequestBlocks` 之前：`if (consume_slot && live_slot_holders >= (size_t)batch_scheduler_config_.max_batch_size) { 日志; continue; }`。用 `continue` 不用 `break`，后面续块仍要能进。
  - `planning_batch.AddRunningReq(dp_idx, req, consume_slot)` 成功之后：`if (consume_slot) { ++live_slot_holders; }`。block 分配失败/阈值拒绝均在此之前 `continue`，不会误计。
- 不改：`ProcessDecodingQueue` 的 inflight `continue`；`IsDpBatchFull`；`Schedule()` 空格子播种；`IsRequestAcceptable` 里 `slot_occupancy_num >= max_batch_size` 分支；`CompressorSlotResource::{Init,Alloc,Free}`。

### C. 调用链影响【必填】
- `CountLiveCompressorSlotHolders` — 仅 `ProcessPrefillingQueue` 调用一次，读 `ScheduleContext` 的 `decoding_reqs` / `prefilling_reqs` 快照，不改状态。
- `ProcessPrefillingQueue` — 新增两处对 `live_slot_holders` 的读写，均在既有 prefill 准入循环内；对续块（`consume_slot==false`）、decode 路径无影响。
- `AddRunningReq` / `slot_occupancy_num` / `IsDpBatchFull` — 语义不变，本刀是并列的额外门，不替换现有门。
- executor 侧 `CompressorSlotResource` — 不改；本刀保证第 129 个新 `req_id` 到不了 `Alloc`。

### E. 测试要点【必填】
| # | 测试点（通过/不通过） | 类型 | 说明 |
|---|------|------|------|
| T1 | `max_batch_size=2`，2 个在飞 decode（不入格）+ 1 个已有 KV 续块占满名额，新 prefill 被拒、续块仍入格 | unit（白盒 `EventDrivenScheduleProcessorWhiteBox.PrefillRejectedWhenLiveCompressorSlotsFull`） | 复现崩溃路径的最小形态：格子外的在飞 decode 计入名额 |
| 回归 | 既有 lookahead / 续块 / TTFT 白盒用例 | unit | 确认本刀不误伤续块与 decode 准入 |

### Env 执行环境提示
- 编码环境（Darwin）无 nvcc，不能本地编译/跑单测（F4）。用户已在服务器上验证本刀修复崩溃。
- 容器侧需编译 + 跑 `event_driven_schedule_processor_test` 确认 T1 及回归。
