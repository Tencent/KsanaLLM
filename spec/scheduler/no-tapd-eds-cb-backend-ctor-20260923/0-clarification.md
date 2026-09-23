---
spec_version: "1"
spec_type: change
id: "no-tapd-eds-cb-backend-ctor-20260923"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: M
work_type: bugfix
---

> 复杂度：单子域 `scheduler`，只改白盒单测三处构造调用，无生产行为变化，定为 **M**。
> 来源：会话口述。用户确认：无 TAPD；`work_type=bugfix`；子域 `scheduler`；新建本目录（不并入 `no-tapd-eds-m1-lookahead-schedule-20260918`）。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（次要动机：合入竞态后的编译断裂；主类型仍是测试未跟随构造函数签名）

### B. 目标（goal）
修 **`event_driven_schedule_processor_test` 在 `ContinuousBatchingBackend` 改为双参构造后编不过**。

- **实际**：`ContinuousBatchingBackend` 现签名为 `(const BatchSchedulerConfig&, const RuntimeConfig&)`（`!2048` / `ab2f54af` 引入）。`!2067` 新增的三处白盒仍按旧单参 `(cfg_)` 构造：`LookaheadPrefillAdmitsQueueHeadInflightContinuation`、`MultiPpPrefillStillSkipsInflightContinuation`、`UpdateWithGenerationResultSkipsNotifyStepOnSplitPrefillChunk`。同文件更早的 backend 用例已传 `runtime_config_`。CI 编译失败：`candidate expects 2 arguments, 1 provided`（约 `:1458` / `:1491` / `:1505`）。
- **期望**：这三处与同文件已改用例、生产 `inference_engine.cpp`、`event_driven_scheduler_test.cpp` 一致，传入 fixture 已有的 `runtime_config_`。单测语义不变。
- **修复目标**：只改上述三处调用。不改构造函数、不改 EDS 组批/TTFT 生产逻辑。
- **范围外**：`ContinuousBatchingBackend` 为何需要 `RuntimeConfig`；lookahead / TTFT 行为本身（已在 `!2067`）；给单测新造一份语义不同的 `RuntimeConfig`。

**结论：三处白盒必须 `ContinuousBatchingBackend(cfg_, runtime_config_)`（或 `make_shared` 等价），编译通过且既有断言不变。**

现场依据：
- 现象摘要：`make` 在 `event_driven_schedule_processor_test.cpp` 中断，报 `ContinuousBatchingBackend(const BatchSchedulerConfig&)` 无匹配；头文件候选为两参。必现。
- 触发条件：`!2067` 与 `!2048` 均合入 master 之后编该单测。与 GPU / 运行时配置无关。
- 现场材料：编译日志（测试文件 `:1458`/`:1505` 与 `continuous_batching_backend.h:20`）。无 Venus/Pod。[待定] 编译机完整 commit `17fca308` 是否等于当前 `upstream/master`。
- 与已知模式的关系：`ai_docs` 写清 EDS 用 `ContinuousBatchingBackend`、配置汇聚有 `RuntimeConfig`，**未见**「backend 构造必须双参、单测漏传会编不过」的条目。
