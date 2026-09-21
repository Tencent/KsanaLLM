# Kimi-K3 Parser Structural Tag — Review 报告

> Source: conversation（TAPD-1070131059137322509 已记录、同步按用户要求跳过）  |  Subdomain: main  |  Complexity: XL
> Date: 2026-08-25 15:53

## 0. Summary Card【必读】
- review_mode: verify_informed
- model: claude-opus-4-6（`meta.yaml.models.review=opus` 的实际解析模型）
- 基于 `3-verify-report.md` revision 1（compile=pass, unit=pass, integration=not_run）
- Findings：P0=0 / P1=0 / P2=0
- 非阻塞观察：P3=2
- Spec 偏离：minor=0 / major=0

## A. 总览【必填】
- Scope：生产代码 0 文件 / +0 -0 行；测试改动 3 文件 / +579 -0 行。
- 测试改动：`python/tests/test_kimi_k3_encoding.py`（新增 146 行）、`python/tests/test_kimi_k3_serving.py`（新增 401 行）、`python/tests/test_xgrammar_request_converter.py`（+32 -0 行）。
- Spec 证据：评审读取 `meta.yaml`、`0-clarification.md`、`0-context-snapshot.md`、`1-change-plan.md`、`2-coding-snapshot.md`、`2-handoff-manifest.json`、`3-verify-report.md`；Spec 文件不计入产品 diff。
- 覆盖维度：测试是否穿过真实生产调用链、fixture 隔离、流式/非流式语义、tool choice 与 strict 矩阵、Structural Tag 跨 Python/C++/IPC/PD v2 兼容性、XGrammar matcher 生命周期、验证证据与版本来源、L1/L1'/L2/L3 Spec compliance。
- 评审方式：独立 `claude-opus-4-6` 只读源码反查；仓库不存在可用 `graphify-out/graph.json`，因此以源码、调用方、测试和 Git 历史为证据。

## D. P3 非阻塞观察

- `spec/main/TAPD-1070131059137322509-kimi-k3-parser-structural-tag/2-handoff-manifest.json:3` — handoff SHA 不能单独复现本轮测试树。
  - 当前两个新增测试文件仍为 untracked，converter 测试为 unstaged；验证确实消费了同一工作树，并且 HEAD/produced/consumed commit 均一致，因此不影响本轮正确性。
  - 仅检出 `4d12e4bc7f0de4a782c1000f785aafeee00c610d` 无法恢复这 579 行测试改动。后续若跨机器重验，应先让 handoff 绑定包含这些测试的 commit，或显式携带可校验的 diff/tree 标识。
- `python/tests/test_kimi_k3_serving.py:363` — `tool_choice=none` 的自动 Parser bypass 只由非流式用例直接验证。
  - 当前 full/stream 共享同一资格判断，且计划只要求一个 Serving `none` 用例，所以不构成需求或代码缺口。
  - 若后续拆分 full/stream 分支，建议增加流式 `none` 用例，并让 `extract_tool_calls_streaming()` 在被误调用时直接失败。

## E. 需求完整度【必填】
- `1-change-plan.md §B` 改动点覆盖：3/3 个计划测试文件已实现；Phase C 的 7/7 个 C++ 目标均完成构建和执行。计划列出的生产路径作为回溯行为基线保留，新增测试未证明需要修改生产代码。
- `0-clarification.md §E/§F` 业务规则：新增 encoding/history、显式 Parser 配置、full/stream Serving 组合和 `none/auto/省略` 约束矩阵均已覆盖；既有测试覆盖 `required/named`、mixed-strict、parallel、fail-closed、互斥约束、matcher 生命周期和 reasoning wrapper bypass。
- 验证结果：Python 110 项与 C++ 103 项全部通过。T12 的非 Kimi 回归由 `test_xgrammar_request_converter.py` 中 DeepSeek、Kimi-K2、GLM、Hermes、Llama 等既有多模型 case，以及通用 C++ 约束目标覆盖。

### `0-context-snapshot.md §D` 约束清单核对

| # | 约束 | 结论 | 证据摘要 |
|---|------|------|----------|
| 1 | `none/auto/required/named` 启用矩阵 | PASS | 新增 5 组 converter matrix；既有 required/named 非 strict 原生 tag 用例通过。 |
| 2 | mixed-strict 与 `parallel_tool_calls=false` | PASS | 既有 per-tool Schema 与单调用收敛用例纳入 110 项 Python 验证。 |
| 3 | XTML 不泄漏，full/stream 语义一致 | PASS | Serving 组合测试比较两条路径并断言 reasoning/content 无 `<|` 标记。 |
| 4 | 四类约束互斥并绕过 legacy reasoning wrapper | PASS | 相关 `utils_test` 过滤用例和 `generation_controller_test` 均通过。 |
| 5 | 排除多模态、真实模型 E2E、非 NVIDIA 与性能压测 | PASS | 新增测试仅使用合成 XTML/fake tokenizer；验证范围未越界。 |
| 6 | Parser 仅由显式配置启用 | PASS | Serving fixture 显式配置 Kimi-K3 Tool/Reasoning Parser，没有 model type 自动检测。 |
| 7 | encoding 直接断言 token IDs 与历史 tool result | PASS | 新增 6 项 encoding 测试覆盖 direct-token、顺序、别名、未解析块和 thinking 参数。 |
| 8 | Serving 同时配置两类 Parser，并覆盖 choice 隔离和 full/stream | PASS | 新增 4 项 Serving 测试，双 choice 流式断言状态独立。 |
| 9 | 三类 strict 语义不混用 | PASS | 新增矩阵只控制 `tools[].function.strict`；源码反查未发现跨层合并。 |

## SC. Spec Check Report【必填】

- spec: `0-clarification.md`; `1-change-plan.md`
- spec_type: change; change-plan
- level_run: L1+L1'+L2+L3
- result: PASS
- summary: Spec 结构、计划可执行性、测试 diff 和验证证据一致，无阻断、warning 或 spec drift。

### Errors
- 无。

### Warnings
- 无。

### Passed
- [R-STRUCT-01] `feature` 所需 §A/§B/§D/§E/§F/§G/§I 均存在。
- [R-STRUCT-02] frontmatter 含 `spec_type` 与 `spec_version`。
- [R-STRUCT-03] clarification 与 `meta.yaml` 均为 `work_type=feature`。
- [R-QUAL-01] 行为不变量具体且可证伪。
- [R-QUAL-02] T01-T12 均含 scenario/expect/check_type。
- [R-QUAL-03] T06/T12 覆盖失败与兼容分支。
- [R-QUAL-04] §H 明确区分 CPU、NVIDIA/CUDA 与非性能验收边界。
- [R-QUAL-05] §I 提供配置级和代码级可执行回退。
- [R-QUAL-06] 无无负责方/时限的大量“待定”。
- [R-PLAN-01] 计划具备 §A/§B/§C/§E 与 Env 必填节。
- [R-PLAN-02] §B/§C/§E 均给出文件、函数、条件和通过标准。
- [R-PLAN-03] §E 逐条映射 T01-T12。
- [R-PLAN-04] Env 明确编码环境自检能力、CUDA 容器验证和无需集成测试。
- [R-PLAN-05] §A 说明冻结行为基线、补验收缺口、跑回归的设计意图。
- [R-DIFF-01] 3 个测试 diff 均在计划 Phase A/B 声明。
- [R-DIFF-02] 不适用；本轮未改通信、异构或 fallback 代码。
- [R-DIFF-03] 回溯 Spec 的宽影响面与测试优先方案一致，生产路径无漏改证据。
- [R-TEST-01] T01-T12 均有测试名称、近似行为或 C++ target 结果对应。
- [R-TEST-02] 不适用；不存在仅 manual/sandbox 的验收点。
- [R-TEST-03] integration=not_run，但计划 Env 明确预判“不需要”，不触发 warning。

## SR. Spec Reconciliation【必填】

本次无 spec 偏离。测试 diff 与 `1-change-plan.md §B` 一致，现有实现与 `0-clarification.md` 的约束矩阵及范围边界一致；没有静默缩窄、延期或越界改动。

## F. 验证与残余风险

- compile=pass；unit=213/213 pass；integration=not_run。未运行集成测试是已确认范围，但仍意味着没有真实模型/引擎 E2E 证据。
- Structural Tag compiler/matcher 仅在 NVIDIA H20、CUDA 12.8 环境验证；不据此声明 Ascend、Kunlun、Tops 等后端可用。
- 合成 XTML 与 fake tokenizer 无法覆盖真实 Kimi-K3 可能产生的全部协议变体。
- `ksana-code-quality` touched-file checker 对 3 个测试文件完成 Python 语法检查并通过；环境未安装 pylint，因此 `.pylintrc` 未执行。
