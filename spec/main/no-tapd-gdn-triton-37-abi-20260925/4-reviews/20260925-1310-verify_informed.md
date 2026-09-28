## Summary Card【必读】

- **模式**：`verify_informed`（结合 `3-verify-report.md` 的编译 / 单测 / 集成结果）
- **输入范围**：`git show 19e02ed4`（2 文件，+26/−30）+ `0-clarification.md` + `0-context-snapshot.md` + `1-change-plan.md` + `2-coding-snapshot.md` + `3-verify-report.md`
- **Findings**：P0=0 / P1=0 / P2=3（2 项如实标注为**本次不修**，见 §1）
- **Spec Reconciliation**：major=0 / minor=1（见 §2）
- **Spec Check**：L1 Passed / L1′ Passed / L2 1/1 MATCH / L3 Passed
- **结论**：diff 与计划逐条对齐、无未声明路径；主验证（`gdn_kernel_launch_test` 15/15）与端到端均已通过。**可推进合入。**

---

## §1 Findings

### P0（阻断合入）

无。

### P1（强烈建议修复）

无。

### P2（建议）

| # | 问题 | 处置 |
|---|---|---|
| 1 | **CMake 侧仍钉 `triton==3.7.1`，本次只删了 GDN 侧断言** —— 两处版本要求的矛盾被"单边拆除"而非"统一口径"。若将来有人升 triton，同类 ABI 漂移仍会发生。 | **本次不修**（`1-change-plan §G R2` 已记）。理由：CMake 那颗钉服务于 4 个 MoE 生成器，改它需连带验证 MoE，超出本次范围。**缓解**：手写实参数组已在本文件清零；新增 triton 调用一律走 `TritonArgs`。 |
| 2 | **`Qwen35DenseFp8ForwardTest` 缺 `EnsureGdnCubinsForTest`** —— 两个兄弟测试都有，它没有，且其几何（H=16/HV=16）与 dense 的 (16,32) 不同 ⇒ 依赖执行顺序的 flaky 源。它正是 CI 上 FAILED 的那条。 | **本次不修**（`0-context-snapshot §5(b)` 已记）。理由：属测试装置缺陷，与本次 ABI 修复正交；单独开更清晰。 |
| 3 | **`--mtp` 默认 0 导致清库后 3 个用例静默 SKIP** —— 本次实际踩到：只跑 mtp=0 时 `gdn_kernel_launch_test` 为 12 PASSED / 3 SKIP，表面"无失败"。 | **已在报告链中显式记录**（`1-change-plan §G R1`、`2-coding-snapshot` 末节、`3-verify-report` 复现命令给了 `for m in 0 1 2`）。未改生成脚本 —— 默认值属既有设计，改它影响面大于收益。 |

### 不计入 findings 的观察

- **断言注释的方向性错误已随删除消失**：原文 "新版本 value-1 特化剥签名槽" 与实测（尾部 +2、无剥槽）相反。删断言即消除该误导；`0-clarification §B` / `1-change-plan §A` 已用实测数据重述正确机理，避免后来者再被该注释误导。
- **`_compat.py` 中 `Version` 导入的删除是必要连带**：若只删断言不删导入，会留下未使用符号（仓库 lint 对未使用 import 有检查）。

---

## §2 Spec Reconciliation

**minor=1**：`0-clarification.md` 只写了 §A/§B（`bugfix` 占位模板的要求），§C 及之后的现场细节（A/B 对照、栈、排除项）写进了 `0-context-snapshot.md` 与 `3-verify-report.md`。模板索引明确"占位模板：仅 §A / §B，§C 及之后待后续按类型细化"，故**不构成结构缺陷**，但确实使"现场依据"分散在三个文件里，读者需跳转。已在 `0-clarification §B` 末给出交叉指向。

**major=0**：`0-clarification §B` 声明的修复范围（删断言 + 调用点对齐）与 `1-change-plan §B` 的改动点与 `19e02ed4` 的 diff 三者一致，无越界改动。

---

## §3 Spec Check（对照 `shared/spec-check-rules.md`）

### L1 — `0-clarification.md` 结构

| 规则 | 级别 | 结果 |
|---|---|---|
| R-STRUCT-01 | error | **PASS** —— `work_type=bugfix`，只要求 §A / §B，二者均非空且非占位；未硬套 feature 的 §C~§K |
| R-STRUCT-02 | error | **PASS** —— frontmatter 含 `spec_version` / `spec_type` |
| R-STRUCT-03 | error | **PASS** —— §A 与 `meta.yaml.work_type` 均为 `bugfix` |
| R-QUAL-01/02/03/04/05 | — | 均**仅适用 `feature`**，本条不适用 |
| R-QUAL-06 | warning | **PASS** —— 正文无未具名「待定」 |
| R-QUAL-07 | warning | **触发但已消解** —— 澄清为占位（仅 A/B）；`1-change-plan §E` 已按 R-PLAN-03 自补 4 条可二元判定的测试点，信息缺口已补齐 |

### L1′ — `1-change-plan.md` 结构

| 规则 | 级别 | 结果 |
|---|---|---|
| R-PLAN-01 | error | **PASS** —— §A / §B / §C / §E 均有且非空；Env 段齐（D 数据兼容、F 灰度回滚**真实无变更故整节删除**，非写 N/A） |
| R-PLAN-02 | error | **PASS** —— §B/§C/§E 条目均带文件路径 / 函数名 / 具体条件（如 `_compat.py` 行号、13 个数组名与长度、`triton_wrapper.cpp:333`） |
| R-PLAN-03 | warning | **PASS** —— 澄清无 `suggested_tests`（占位类型）⇒ 要求 §E 自补，已补 T1~T4 且各带期望值 |
| R-PLAN-04 | warning | **PASS** —— Env 明确回答"能自检 / 建议验证范围 / 需集成测试" |
| R-PLAN-05 | warning | **PASS** —— §A 给出备选方案与取舍理由（退版本 / 只删断言 两条已排除方案 + 为何选"对齐约定"） |

### L2 — Spec ↔ Diff

| 规则 | 级别 | 结果 |
|---|---|---|
| R-DIFF-01 | warning/error | **1/1 MATCH** —— diff 仅 2 个文件，均在 `1-change-plan §B` 中逐项声明；无未声明路径（已核 `git show --stat 19e02ed4`） |
| R-DIFF-02 | warning | 不适用 —— 未涉及通信 / 异构 / fallback |

### L3 — Spec ↔ 测试对齐

**Passed**：`1-change-plan §E` 的 T1~T4 在 `3-verify-report.md` 中均有对应实跑结果。

---

## §4 三分流（对照 `1-change-plan §B` vs diff）

- `_compat.py` — 计划：删除断言与无用导入。**实际**：删除第 32-35 行断言块 + `Version` 导入。**MATCH**
- `gdn_kernel_launch_test.cpp` — 计划：文件级零变量 + 13 数组补 `&kScratchZero` + 2 处 `static_assert` 17→19 + 删局部零变量 + `pd_args` 不动。**实际**：逐项一致（`git show 19e02ed4`）。**MATCH**

**CODE_GAP**：无。**SPEC_DRIFT**：无。

---

## §5 确认清单

1. `gdn_kernel_launch_test` 从 SIGSEGV 变为 15/15 PASSED —— 接受？**是**（`3-verify-report §1`）
2. 三文件 Spec 齐（含 `0-context-snapshot` / `2-coding-snapshot` / `2-handoff-manifest.json`）—— 接受？**是**
