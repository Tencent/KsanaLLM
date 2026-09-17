### A. 问题分析与方案总述【必填】
- 问题分析：
  1. **Token（工作区已有豁免，保留）**：`IsRequestAcceptable` 原 per-DP 门是 `running>0 && running+per_dp>limit`。decode 先入批后豁免失效，8192>6144 整块拒。豁免加 `per_dp<=limit` 才拒，超限原子块只走全局门。判据必须是 `per_dp_step_token_num`。
  2. **槽**：compressor `Alloc` 在请求第一次进 `executor_running_reqs`，只在 finish/recompute `Free`。EDS `GetRunningReqNum()` 每步从 0 计 GPU 人数，中间块 `RetireChunkedReqs` 人回 `prefilling_reqs`、名额释放、槽不还。Batch 在 decode 准入前把 `split_fuse_holding_req_num_` 种进 `step_batch_size`（`continuous_batching.cpp:405`），waiting 续块 `holds_batch_slot` 不再 Increase（`:881-888`）。EDS 没有这本账。
  3. **count-once 必须拆队列**：decode **一律**占槽预算（即使有 KV）。只有 prefill 续块跳过 Increase。若把「kv 非空」当成所有 stage 的 holder，decode 会绕过预算、8/8 照样崩。禁止抄「预留 + 准入再 Increase」死锁版。
  4. **续块代理**：对齐 Batch waiting：`kContext && kv 非空`。decode 即使有 KV 也不是 holder（EDS 准入函数与 decode 共用）。
  5. **`IsRequestAcceptable` 是 `const`**，占用累加在 `PlanningBatch::AddRunningReq`。`Schedule()` 在 `GetRunningReqNum()==0` 时把 `prefilling_reqs` 续块数种进 `split_fuse_holding_req_num`（同 Batch 种进 `step_batch_size`）。上限仍是 `max_batch_size`。
- 方案总体思路：两段一起上，不回退 token 豁免。Token 仍只改 balancer per-DP 合取项。槽：与 Batch 同一形状——种续块、续块不 Increase、decode/首块 Increase。不改池容量、不改 Batch、不在 retire 时 Free。

### B. 代码定位【必填】

**Phase A — Token（工作区已实现，go 保留，勿回退）**
- `csrc/batch_scheduler/event_driven_scheduler/workload_balance/basic_workload_balancer.cpp` — `IsRequestAcceptable` per-DP 分支保持：
  ```cpp
  if (dp_batch.running_step_token_num > 0 &&
      dp_batch.running_step_token_num + per_dp_step_token_num > step_token_limit &&
      per_dp_step_token_num <= step_token_limit) {
    return false;
  }
  ```
  注释与 `workload_balancer_interface.h` 已同步。**签名不改。**
- `basic_workload_balancer.h` — **构造保持 4 参**，不引入 `max_pp_batch_num` / `slot_cap_`。
- 不改：`GetDpSchedulingOrderAndQuota`、`AddInferRequests`、`model_perf_workload_balancer.h`、`strategy/continuous_batching.cpp`、`inference_engine.cpp` 构造实参。

**Phase B — 槽 count-once（对齐 Batch `step_batch_size`；同一 PR）**
- 用户收窄（2026-09-15）：不要第二本 `slot_budget` 账、不要 `max_batch * pp` cap、不要 balancer 第五参。只把续块种进占用计数，续块准入不再 Increase。
- `event_driven_state.h`：
  ```cpp
  inline bool IsEdsSplitFuseSlotHolder(const InferRequest& req) {
    return req.infer_stage == InferStage::kContext && !req.kv_cache_blocks.empty();
  }
  ```
  对齐 Batch waiting 的 `!kv.empty()`；`kContext` 是因为 EDS 的 `IsRequestAcceptable` 与 decode 共用，decode 必须占名额。
  **该判据只在 `AllocateRequestBlocks` 之前有效**（alloc 会填 `kv_cache_blocks`，之后新 prefill 与续块不可区分），注释里必须写明。
  `PlanningBatch` 增 `slot_occupancy_num`（角色同 Batch `step_batch_size`：先种续块数，占名额的再 +1；播种后是**总占用**，不是续块数）。`Reset()` 清零。
- `AddRunningReq` 签名加 `bool consume_slot = true`：**不得在函数内就地判定 holder**（调用点在 alloc 之后，会把新 prefill 误判成续块白嫖名额）。默认 `true` 是故障安全方向（多计少准入，少计 assert）。
  `DpBatch::req_id_to_contribution` 的值类型由 `std::pair<size_t,size_t>` 改为 `ReqContribution{tokens, logits, consumed_slot}`，`RemoveRunningReq` 按 `consumed_slot` 回退名额（播种的续块无 contribution 记录，不会被误减）。
- `IsRequestAcceptable`：GPU 门之后：
  ```cpp
  if (!IsEdsSplitFuseSlotHolder(*req) && batch.slot_occupancy_num >= max_batch_size_) {
    return false;
  }
  ```
- `continuous_batching_backend.cpp`：
  - `Schedule()`：当 `GetRunningReqNum()==0` 时扫全部 row×dp 的 `prefilling_reqs`，把 count 写入 `planning_batch.slot_occupancy_num`。不改 backend 头文件成员，不按 `GetScheduleStep()` 做跨 PP 共享。
  - decode 路径（`:404` 附近）与 prefill 路径（`:645` 附近）各取一次 `const bool consume_slot = !IsEdsSplitFuseSlotHolder(*req);`，**位置必须在 `AllocateRequestBlocks` 之前**，再传给 `AddRunningReq`。
  - 两条 `IsRequestAcceptable=false` 的 skip 日志补 `slot_occupancy_num`，便于现场确认门是否生效。
- `IsDpBatchFull` **不改**。
- 单测：`basic_workload_balancer_test.cpp` E1–E8 + S1、S1b、S2、S3、S3b、S4、S4b、S4c、S5、S6。

### C. 调用链影响【必填】
- `IsRequestAcceptable` — 生产：`ProcessDecodingQueue`（`:363`，decode 非 holder）与 `ProcessPrefillingQueue`（`:612`，续块 holder / 首块非 holder）。`FakeWorkloadBalancer` 恒 true，processor 单测不覆盖槽门，槽门测必须走 `BasicWorkloadBalancer`。`ModelPerfWorkloadBalancer` 恒 true，本单不改（perf 路径无 compressor 过载验收）。
- `PlanningBatch::AddRunningReq` — 调用方：backend decode（`:405`）/ prefill（`:709`）、`model_perf_backend.cpp:745`，以及 balancer / processor / state 单测。**两条生产调用点都在 `AllocateRequestBlocks` 之后**，所以 holder 判定必须由调用方在 alloc 前求值后经 `consume_slot` 传入；`model_perf_backend` 与单测走默认 `true`（ModelPerf 路径无槽门，多计无影响）。
- `PlanningBatch::RemoveRunningReq` — 调用方：`event_driven_schedule_processor.cpp:399`（stop/recompute 摘人）。按 contribution 里的 `consumed_slot` 回退 `slot_occupancy_num`。
- `EventDrivenScheduleProcessor::NotifyNextPPMultiBatch` `:657-660` `RetireChunkedReqs` — **不改**。retire 后人在 `prefilling_reqs`、remaining.offset>0，下一步 CountHolders 计到。
- `UpdateAfterAsyncTaskFinished` — 仍只搬队列，不准入。
- `InflightResourceManager::ProcessScheduleOutput` / `CompressorSlotResource::{Init,Alloc,Free}` — **不改**。本单保证第 129 个新 `req_id` 到不了 Alloc。
- `ContinuousBatchingStrategy::{GetSplitFuseHoldingReqNum,holds_batch_slot}` — **不改**；只对齐语义。

### E. 测试要点【必填】
| # | 测试点（通过/不通过） | 类型 | 说明 |
|---|------|------|------|
| E1 | 空 DP、`per_dp=9000>8192`、全局 65536 → 仍接受 | unit | token 空 DP 豁免 |
| E2 | 非空 DP occupant=1、`per_dp=9000`、全局够 → 接受 | unit | token 超限块非空放行 |
| E3 | 12288/6144、occupant 330、8192 → 接受 | unit | 线上数字 |
| E4 | E3 后再同 DP 第二条 8192 → 全局拒 | unit | |
| E5 | 两 DP 各 330，先准入 8k 后另一 DP 8k → 全局拒 | unit | 先扫先得 |
| E6 | 4000+3000>6144 且 3000≤6144 → per-DP 拒 | unit | 短请求仍挤份额 |
| E7–E8 | 既有全局超限 / `dp=1` batch 上限 / small-large 配额 | unit | 回归 |
| S1 | `max_batch=2`、`slot_occupancy_num=2`、running=0、decode → **拒** | unit | 名额满时 decode 不得再占；`GetRunningReqNum()==0` 证明单靠人数门挡不住 |
| S1b | 同上，新 prefill（alloc 前 kv 空）→ **拒** | unit | 8/8 崩溃路径里被放进来的正是它 |
| S2 | `slot_occupancy_num=2`、prefill 续块（kContext、kv 非空）且 running<max → **接受**；`AddRunningReq(consume_slot=false)` 后名额**不变** | unit | count-once |
| S3 | running=0、名额=0、首块（kv 空）→ 接受；`AddRunningReq(consume_slot=true)` 后名额==1 | unit | 新请求占槽 |
| S3b | alloc 前取 `consume_slot=true` → 手动 `kv_cache_blocks.push_back(1)` 模拟 alloc → `IsEdsSplitFuseSlotHolder` 此时为 true，但 `AddRunningReq` 仍 +1 | unit | **回归 16:45 assert 的直接成因**：就地判定会白嫖名额 |
| S4 | holder 但 `GetRunningReqNum()>=max_batch_size` → **拒** | unit | GPU 门对续块仍在 |
| S4b | 空播种、`max_batch=2`、两 decode 依次准入并 `AddRunningReq` → 名额==2，第三个 decode **拒** | unit | 名额门与人数门同时到界 |
| S4c | 播种 1 + 占名额请求 1 → 名额 2；`RemoveRunningReq` 占名额者 → 1；再移除续块 → 仍 1 | unit | 回退对称且不误减播种量 |
| S5 | holder = kContext+kv；kDecode+kv → false；空 kv → false | unit | 对齐 Batch waiting，decode 仍占名额 |
| S6 | 既有 `SingleDpBatchAssembleRespectsBatchLimits` 仍 2 进 1 拒 | unit | 默认播种=0 不破坏 GPU 上限 |

8/8 真崩是进程级 assert，单测钉门；压测作人工回归，不挡 verify compile+unit。

### G. 风险待办【必填】
- Token：超限块 round-1 也跳过 per-DP（有意）；先扫先得不保证两 DP 轮流 8k；`dp>=3` 豁免无上界本单仍不修。
- 口径对齐后 0.7/1/1 残留 ~0.15s P99 不是饥饿，不作为回归失败。
- **pp>1**：本单不引入 `max_pp_batch_num` 因子；pp>1 时每个执行槽各自受 `max_batch_size` 约束，聚合上界由槽数隐式给出，不另做跨 PlanningBatch 账。8/8 现场 `max_pp_batch_num=1`。
- **本步口径的残留洞（review 20260915-1605 P1-1，已决策不修）**：`split_fuse_holding_req_num` 只算「续块 seed + 本步新准入」，不覆盖「上一步已 `Alloc`、本步因 `HasInflightTask()` 未被调度」的存活 decode。构造场景：100 存活 decode + 28 续块（槽满 128），本步仅 50 decode 可调度 → 计数 78 → 新 `req_id` 仍可被准入并 `Alloc` 第 129 槽。与 Batch 同构（Batch 靠抢占 `Free` 把存活拉近本步，EDS 跳过是非抢占的），故不扩口径；**改为把 8/8 人工压测升为合入放行条件**（见 `0-clarification.md §B(2)`）。若压测仍 assert → `ai-design --redo` 把存活已 Alloc 纳入 seed。
- **hook 首块**：与 Batch 相同，`kv` 非空即当续块。hook（pd_v2 / global cache async）已分配 KV 的首块会被判成 holder，既跳过名额门也不占名额，但它并未 Alloc 过 compressor 槽 → 少计。现场非 pd_v2，本单不修；若将来在 pd_v2 上跑 8/8，这是第一个要查的点（可用 prefill 路径已有的 `is_first_prefill_step` 收紧，无需新增 offset 管线）。
- **`consume_slot` 求值时点是本单最脆的约定**：两条生产调用点都在 `AllocateRequestBlocks` 之后，一旦有人把 `IsEdsSplitFuseSlotHolder` 挪回 `AddRunningReq` 内部就地判定，名额门会被静默架空（16:45 那次 assert 的直接成因）。S3b 是它的回归锁。
- ModelPerf 恒 true：无槽门。不在本单修。
- 种子只扫 `prefilling_reqs`：不要把 `decoding_reqs` 加进 holding。

### Env 执行环境提示【必填】
- 编码环境语法/类型审查：**能**。完整编译跑测需要 CMake `build/`（本机 Darwin 无 nvcc 则 **不能**声称已编译，F4）。
- 单测不需 GPU。8/8 assert 需 GPU 过载，**不**作为 `ai-verify` 门禁（容器侧只跑编译 + 单测），但**是合入放行条件**（人工执行，见 §G 与 `0-clarification.md §B(2)`）。
- 增量单测：`basic_workload_balancer_test`（E1–E8 + S1–S6）。
- 集成测试：否（verify）；8/8 人工回归建议但 `integration: not_run`。
