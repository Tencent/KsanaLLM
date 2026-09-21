## Summary Card【必读】

- **模式**：`verify_informed`（结合 `3-verify-report.md` 的编译/单测/集成结果）
- **评审模型**：无独立评审模型。本轮为会话内自评审：一轮四路清理审查（复用 / 简化 / 效率 / 高度）+ 本地静态检查与覆盖率，**未调用 `ai-review` 的独立模型流程**，故本报告的 finding 不含跨模型对抗结论。
- **输入范围**：`git diff 40a089df..HEAD`（12 个文件，1 个 commit）+ `0-clarification.md` + `0-context-snapshot.md §D` + `1-change-plan.md §B/§E` + `2-coding-snapshot.md` + `3-verify-report.md`
- **Findings**：P0=0 / P1=0 / P2=2（均已在编码阶段处理，见 §1）
- **Spec Reconciliation**：minor=0 / major=0
- **Spec Check**：L1 Passed / L1′ Passed / L2 4/4 MATCH
- **结论**：diff 与计划逐条对齐，无未声明路径，无阻断项；可推进合入。

---

## §1 Findings

### P0（阻断合入）

无。

### P1（强烈建议修复）

无。

### P2（建议，均已处理）

| # | 问题 | 处理 |
|---|---|---|
| 1 | 上游状态机段有 3 处 `except Exception`（`qwen35_tool_parser.py:160/295/819`），CI 静态检查报 `broad-except` | 已收窄为具体异常类型（160 行兜底 / 295 行 XML 解析兜底 / 819 行字面量兜底），与仓库其余 16 个 parser 的写法一致；未加任何 lint 抑制注释。收窄后这 3 行与上游不再逐字节一致，已在 `0-clarification.md §J R5` 记录。复验 pylint 10.00/10，25 用例通过，非法字面量仍走兜底。 |
| 2 | wrapper 内 `prev_tool_call_arr` 逐条写入 name/arguments，但全仓没有任何读者按字段读取（仅 `serving_chat.py:707/:786` 的 `len(...) > 0` 与 `test_xgrammar_request_converter.py:761` 的真值判断） | 已塌成纯补齐下标 `while len(arr) <= tool_call.index: arr.append({})`；实测 `len == 2`、真值与改写前一致。同时清掉两处已证死分支（`DeltaToolCall.index` 为必填 `int`，12 个构造点全部传入）。 |

### 不计入 findings 的观察（供后续参考）

- `Qwen35ToolParser.__init__` 的 `logger.info` 与 `serving_chat.py:106` 的 `Tool parser '<name>' initialized successfully` 重复，且 parser 每请求实例化两次（`serving_chat.py:297` 与 `:1232`），等于每请求刷 2 行。两个独立审查源均建议删除；因属输出语义改动，留待需求方决定（`0-clarification.md §K`）。
- `test_xgrammar_request_converter.py` 的 2 行参数补充与其中的 4 个既有红用例，按「不动他人文件」原则挂起（`§K`）。

---

## §2 §D 约束清单核对

对照 `0-context-snapshot.md §D` 逐条核查 diff：

| 约束 | 核查结论 |
|---|---|
| 上游状态机段原则上逐字节不动 | ⚠️ 已知偏离 — 仅 3 处 `except Exception` 收窄为具体异常类型（已批准，见 §1 P2-1 与 `0-clarification.md §J R5`）；其余上游代码逐字节未动 |
| 不得在 `serving_chat.py` 增加针对 `qwen35` 的特判分支 | ✅ MATCH — diff 未触碰 `serving_chat.py` |
| `prev_tool_call_arr` 只允许被按长度/真值读取 | ✅ MATCH — 仓库内全部读写点已核查（`grep -rn prev_tool_call_arr python/`），无新增字段读取方 |
| README §4 映射表与 `structural_tag_model` 取值一致 | ✅ MATCH — 表格新增 `qwen35 → qwen_3_5`，与类属性字面相同 |

---

## §3 Spec Check Report

```
spec_type:  clarification + change-plan + coding-snapshot + verify-report + diff
level_run:  L1 + L1′ + L2 + L3
mode:       verify_informed
result:     PASS_WITH_WARNINGS
```

### L1（clarification 结构与质量）

| 规则 | 检查项 | 结果 |
|---|---|---|
| R-STRUCT-01 | `feature` 必填节 §A/§B/§D/§E/§F/§G/§I 全部存在 | ✅ Passed |
| R-STRUCT-02 | frontmatter 含 `spec_type` / `spec_version` | ✅ Passed |
| R-STRUCT-03 | `work_type=feature` 且与 `meta.yaml.work_type` 一致 | ✅ Passed |
| R-QUAL-01 | §E 不变量可证伪（I1–I7 均为可二元判定的断言） | ✅ Passed |
| R-QUAL-02 | §G 测试点 ≥1 且含 `scenario`/`expect` | ✅ Passed — T01–T09 |
| R-QUAL-03 | 测试点覆盖失败分支 | ✅ Passed — T06 覆盖 F6（上游丢尾文本），T09 覆盖 F3/F4/F5，T10 覆盖 F7 与截断（R6） |
| R-QUAL-05 | §I 回退可执行 | ✅ Passed — 删两文件 + revert 两处 3 行内改动，或运行期不传 `--tool-call-parser` |
| R-QUAL-06 | 正文「待定」项集中在 §K 且标注了归属 | ⚠️ Warning — §K 三项均为 [?]/[AUTO?]，无负责方与时限；不阻塞，已在确认清单点名 |

**L1 结论：Passed（1 warning）。**

### L1′（change-plan 结构与质量）

| 规则 | 检查项 | 结果 |
|---|---|---|
| R-PLAN-01 | §A/§B/§C/§E/Env 必填节全部存在 | ✅ Passed |
| R-PLAN-02 | §B/§C/§E 条目含文件路径与函数名 | ✅ Passed |
| R-PLAN-03 | §E 逐条映射 clarification §G，无遗漏无延期说明 | ✅ Passed — T01–T08 落到用例，T09 明确交集成验证 |
| R-PLAN-04 | Env 节回答「能否自检 / 是否需容器」 | ✅ Passed |
| R-PLAN-05 | §A 含方案比选与选型理由 | ✅ Passed — 说明为何移植上游而非自研或内联 |

**L1′ 结论：Passed，无 error，无 warning。**

### L2（Spec↔Diff）

| change-plan §B 改动点 | 对应 diff 区域 | 判定 |
|---|---|---|
| 1. 新增 `qwen35_tool_parser.py`（注册名 `qwen35`，`structural_tag_model="qwen_3_5"`） | `+1240` 行新增文件；`@register_module("qwen35")` 与类属性均在位 | ✅ MATCH |
| 2. `tool_parsers/__init__.py` 注册该类 | `+1` import、`+1` `__all__` 条目 | ✅ MATCH |
| 3. 新增 `test_qwen35_tool_parser.py`（25 用例） | `+309` 行，24 个 `test_` 方法（1 个参数化 ×2） | ✅ MATCH |
| 4. `structured_generation/README.md` §4 补映射行 | `+1` 表格行 | ✅ MATCH |
| 计划外新增：`spec/main/no-tapd-qwen35-tool-call-parser-20260918/` | 工作流产物，非代码路径 | ✅ 已在 plan §B 声明 |

**L2 结论：4/4 MATCH，无未声明代码路径，无 CODE_GAP，无 SPEC_DRIFT。**

### L3（Spec↔测试）

| clarification §G | 测试证据 | 判定 |
|---|---|---|
| T01–T10 | `python/tests/tool_parsers/test_qwen35_tool_parser.py` 25 用例，`25 passed`；行覆盖 85.5%（上游状态机段 85.0%、新增 wrapper 段 95.2%） | ✅ MATCH |
| T09（三类 tool_choice） | `3-verify-report.md §C.2` 5 场景表，全部 pass | ✅ MATCH |
| 边界场景（裸 `<` / `&` / 多行 JSON / 非本格式输出） | 全部已固化为用例：特殊字符 XML 转义往返、多行值、非本格式输出落入 content（F7 路径） | ✅ MATCH |

**L3 结论：Passed（1 warning）。**

---

## §4 Spec Reconciliation

无 SPEC_DRIFT 项（minor=0 / major=0）。

---

## §5 残留风险（已被 0-clarification §J 记录，不作为本次 findings）

- **R1** 冷进程首个挂 structural tag 的请求会在 `content` 残留 `'tool_call>\n'` 片段（`tool_calls` 始终正确）。三个探针确认与 ToolParser 无关、普通请求免疫；根因在 xgrammar 触发路径，本次未修。
- **R3** 外部压测 319 个请求期间出现 398 条 `not well-formed (invalid token)` 告警，位于上游逐字节段；离线用 9 类畸形流未复现，需要真实响应体（`responses.jsonl`）才能定位。
- **上游限制** `</tool_call>` 之后的文本不发射（F6），已用 T06 钉住；模型模板本身禁止调用后跟文本，实际不可达。
- **R6** 生成在 `</function>` 前被截断时 `arguments` 非法 JSON（`tools_called` 仍 True），触发条件是长度截断；已用 2 条参数化用例钉住，**本次不修**，等确认后单独立项（其定位难点是本仓库 `finish_reason` 恒为 `stop`）。

---

## §6 下一步建议

本轮无 P0/P1，spec↔code↔测试三方对齐。建议：直接推进合入；如需独立模型复核，再跑一轮 `ai-review --mode=verify_informed` 覆盖本报告。
