# TAPD-1070131059137423925-eds-fastpath-build-ahead — Review 报告

> Source: TAPD 1070131059137423925  |  Subdomain: scheduler  |  Complexity: XL
> Date: 2026-09-04 10:26

## 0. Summary Card【必读，新增 review_mode】
- review_mode: verify_informed
- model: grok-4.6
- 基于 `3-verify-report.md` revision 2：compile=pass（远端 serving 证据），unit=pass（人工确认远端已跑），integration=pass（人工矩阵 `RESULTS-20260904-full-matrix.md`）
- 评审对象：HEAD `800179bd521f3f094bc80f568386f01682c17cc5` `[fix] preserve EDS scheduling and handoff ordering`
- `--redo`：作废同模式上一份 `4-reviews/20260904-1015-verify_informed.md`（会话压缩稿，未按模板写全 `file:line` / T07 误判）
- 输入缺口：无 `2-coding-snapshot.md`。祖先：`53f82593` → `529bb3fa` → `b74d4c66` → `d62feb54` → `3e8ed66c` → `800179bd`。测量树为 `3e8ed66c` + 工作区修复，事后提交即本 HEAD。
- Findings：P0=0 / P1=0 / P2=1
- Spec 偏离：minor=1 / major=0

## A. 总览【必填】
- Scope：本提交 8 文件 / +52 -20；相对 `upstream/master`（`407288a1`）89 文件 / +2849 -629
- 覆盖维度：DSV4 未写 `max_pp_batch_num` 的 YAML 探测、EDS-only `M=P`/`P+1`、未 launch plan 先二次 `Schedule()`、EDS 中间 stage（含 A0）send-done recv gate、人工 PP=1/2/4 + ShareGPT + DSV4 矩阵、L1+L2+L3、`0-context-snapshot.md §D`
- 总体判断：`800179bd` 不是新能力，是让「没写 `max_pp_batch_num` 的 EDS 配置」和「A0 仍会连续投 chunk」保持与澄清一致的 `M` 与 NCCL 顺序。DeepSeek V4 Flash PP=1 的错误落在第一点：缺键若被当成显式配置，`M` 停在默认 1，A1 无法形成第二拍 plan。人工矩阵 54/54 业务 case、24,576 请求全成功；DSV4 BA/no-BA/master 均跑完，BA 的 TTFT 全分位优于 no-BA，两条 dev 路径显著优于 `master_mb1`。PP=4 master warmup hang 对照旧 HOL，dev BA/global 512/512 跑完。T01/T02/T06/T07 远端 unit 按负责人确认记为 pass。

## D. P2 建议项

- `examples/ksana_llm.yaml:100-102` — 默认仍是 `mtp_step_num: 1`、`enable_xgrammar: true`。只打开 `enable_executor_build_ahead` 仍会 WARNING 后关掉 FastPath。evaluate / DSV4 压测模板已关掉这两项；示例 YAML 本身仍是脚枪。

## E. 需求完整度【必填】
- `1-change-plan.md §B` 改动点覆盖：Phase 1–5 + `800179bd` 三点（parser 缺键探测、`RunScheduleForBatches` 先 Schedule 再冻、`gate_hidden_recv_`）均在 Diff 中。MATCH。
- `0-clarification.md §E/§F` 业务规则：
  - B1–B5、B7：人工矩阵覆盖（LongBench PP=1/2/4、ShareGPT PP=1/2）。B6 master PP=4 hang 为基线，符合 E7/J。
  - DSV4 不在原 T03–T05 矩阵内，属加测；BA / no-BA / master 均完成，支持「未写 `max_pp_batch_num` 时 EDS 推导 `M`」以及 P=1 host-less ring 路径。
  - 中间 stage send-before-recv：dev PP=4 A1 与 A0 global 均完成 vs master hang → 行为证据 MATCH，不是只靠代码阅读。
  - T07：`csrc/models/qwen3_moe/qwen3_moe_weight_loader_test.cpp`（`b74d4c66`）覆盖 standalone / 首 / 中 / 末 stage 的 `lm_head` 路由，远端 unit 已通过；Qwen3-30B-A3B PP=1/2/4 serving 是集成侧证据。上一轮 go_only 写「T07 无独立单测」不成立。
- `0-context-snapshot.md §D` 约束清单核对：
  - 未写 `max_pp_batch_num` 时 `M=P+bool`；显式值只覆盖在途 SO 数 — 遵守（`SetPipelineConfig` 仅 EDS 推导）
  - YAML 缺键不得当显式配置 — 遵守（map 遍历，见下）
  - bucket 默认关、与 BA 互斥 — 遵守（本提交未改 gate）
  - EDS 中间 stage（含 A0）send-done；DEFAULT 不套 — 遵守（`gate_hidden_recv_`）
  - P>1 只有 host compact token — 遵守（本提交未改通路）
  - 结束步发布/flush — 遵守（`3e8ed66c`，本提交未回退）
  - MTP/PTP/PD/xgrammar 保持 gate；Qwen3 MoE `lm_head` 仅末 stage — 遵守（示例 YAML 仍是 P2 脚枪，不是 gate 失效）
  - 回归逐 case 记录 commit / 动态库 / workload — 遵守（RESULTS 环境节）

## SC. Spec Check Report【必填】

## Spec Check Report
- spec: 0-clarification.md ; 1-change-plan.md ; 3-verify-report.md ; RESULTS-20260904-full-matrix.md
- spec_type: change | change-plan
- level_run: L1+L2+L3
- result: PASS_WITH_WARNINGS
- summary: `800179bd` 对齐 EDS 推导与 NCCL gate；远端 unit 与人工 integration 均通过。无硬性性能线、plan/澄清仍写「P=4 未实测」为 warning / minor drift。

### Errors
- 无

### Warnings
- [R-QUAL-06] 无硬性 P99/吞吐门槛。ShareGPT PP=1 BA 降 TPOT、TTFT mean/P50 不总最优，需负责人取舍，不升 CODE_GAP。
- [R-TEST-02] T03–T05 为 manual；已有人工矩阵。
- [R-DIFF-01] 无。`800179bd` 路径均在 plan Phase 1/2/5。

### Passed
- [R-STRUCT-01]–[R-STRUCT-03]、[R-QUAL-01]–[R-QUAL-05]
- [R-PLAN-01]、[R-PLAN-02]、[R-PLAN-04]、[R-PLAN-05]
- [R-PLAN-03] T07 已映射到 `qwen3_moe_weight_loader_test`，远端 unit 通过
- [R-DIFF-02] 通信约束非「无」
- [R-DIFF-03] cache/executor/distributed/models 均有实现
- [R-TEST-01] T01/T02/T06/T07 远端 unit 按确认记为 pass（无本目录 XML，不编造条数）
- [R-TEST-03] 不适用 `integration: not_run`：integration 已人工跑过

## SR. Spec Reconciliation【必填；无偏离写"本次无 spec 偏离"】

### SR-1 [minor] `1-change-plan.md §G` / `0-clarification.md §J`：P=4 仍写成未实测
- **偏离描述**：spec 写「P=4 尚无真实 GPU 验证」「合入前最高风险」。实际 `RESULTS-20260904-full-matrix.md` 已完成 Qwen PP=4 BA / global / bucket，每档 512 请求；master RPS=4 warmup HANG、8/12 SKIP。
- **判定理由**：代码行为与澄清时序一致，是文档风险节未随人工矩阵更新，不是 CODE_GAP。
- **建议**：`ai-review --reconcile` 把 §G/§J 改成「P=4 已实测；master 对照 hang 印证旧 HOL；send/recv 仍为双线程同一 communicator，性能无硬性线」。

## 待修复清单【本项目新增，供 go 迭代回写，仅在同一 review_mode 内迭代，见 failure-modes F6】
- [x] FIX-2 [P0] 中间 stage NCCL 顺序 — 状态: resolved（`3e8ed66c` send-done；`800179bd` 扩展到 EDS A0；PP=4 人工矩阵跑通，master hang）
- [x] FIX-6 [P2] Stop 不唤醒 hidden_recv_waiter — 状态: resolved（`3e8ed66c`）
- [x] FIX-tests [P2] T07 lm_head 无独立单测 — 状态: resolved（`csrc/models/qwen3_moe/qwen3_moe_weight_loader_test.cpp`，`b74d4c66`；上一轮 go_only 误判）
- [ ] FIX-yaml [P2] `examples/ksana_llm.yaml:100-102` 默认 MTP/xgrammar 仍会 WARNING 关掉 BA — 状态: open
- [ ] SR-1 [minor] plan §G / 澄清 §J 仍写 P=4 未实测 — 状态: open（`--reconcile`）
