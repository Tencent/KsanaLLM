# Kimi-K2.6 Eagle3 Draft Model 支持 - Review 报告

> Source: TAPD 136538764 | Subdomain: models | Complexity: XL
> Initial review: 2026-08-20 23:19 | Confirmation review: 2026-08-21 10:42
> Clean-history verification: 2026-08-21 12:40

## 0. Summary Card【必读】

- review revision: 2（同一 `verify_informed` 模式的确认评审）
- review_mode: verify_informed
- model: gpt-5.6-sol max（沿用 revision 1 的用户授权评审模型；`meta.yaml.models.review` 默认值未改）
- 基于 `3-verify-report.md` revision 2（compile=pass, unit=pass, integration=not_run）
- Findings：P0=0 / P1=0 / P2=2
- revision 1 待修复清单：2/2 resolved，确认复核通过
- Spec 偏离：minor=0 / major=0
- 结论：passed_with_warnings。上一轮 P1/P2 代码项均已关闭，没有新的阻断项；真实模型 Integration 和正式比较仍未执行，不能据此宣称已完成生产验收或追平 SGLang。

## A. 总览【必填】

- Scope：清理后的 Eagle3 代码由 `6d259e63`、`476a46eb`、`9b1e56bd` 三个提交组成，相对 `origin/master` 变更 99 个文件（+2894 -198）；复核同时覆盖 9 个构建目标和 47 个聚焦测试。
- 覆盖维度：global/remote cache 启动门禁及解析时序、Target/Draft 双池生命周期、五字段请求状态恢复、MTP/DSpark 共享语义、多模态分支隔离、Target-only 回退、规格结构、Spec-Diff 映射和测试证据。

## CF. 已关闭项（revision 2 确认）

- `csrc/configure/schedule_config_parser.cpp:1338` - revision 1 P1 已关闭：Eagle3 active 时拒绝 global/remote cache connector。
  - 确认证据：`ParseScheduleConfig` 在 `UpdateModelConfig` 前完成 `InitGlobalCacheConnectorConfig`；门禁位于 `IsEagle3Active(...)` 分支内，并要求 `service_endpoint.empty()`。因此有效 Eagle3+step>0 会启动失败，step=0 的 Target-only 路径不受影响。
  - 验证证据：`ScheduleConfigParserTest.Eagle3RejectsGlobalCacheConnector` 在 revision 2 容器验证中 1/1 通过。
- `python/ksana_plugin/kimi_k25/` - revision 1 P2 已关闭：通过提交历史重写将三组超范围多模态插件差异完整移出 Eagle3 分支。
  - 确认证据：`origin/master..9b1e56bd` 在该路径下无差异，原多模态功能由独立 `Kimi_MultiModal` 提交 `14e228c0` 完整承载。
  - 验证证据：独立多模态提交的 tree 与修复后的原始多模态基线一致；Eagle3 分支的文件清单、祖先关系和路径差异检查均未发现多模态内容。

## D. P2 建议项

- `csrc/runtime/speculative/eagle3/eagle3_decoder.cpp:89` - 五字段 guard 已实现，但调用点注释仍称其只恢复 four fields。
  - 同类旧注释还位于 `csrc/runtime/speculative/mtp/mtp_decoder.cpp:68`、`:186` 和 `csrc/runtime/speculative/dspark/dspark_decoder.cpp:64`、`:126`；实现与测试已经包含 `sampling_token_num`，注释会误导后续状态字段审计。
  - 建议：后续顺手把这些注释统一为五字段，或直接引用 `MtpStateGuard` 契约，避免字段数再次漂移。该项不影响当前运行时行为。
- `spec/models/no-tapd-kimi-k2-6-eagle3-20260820/3-verify-report.md:6` - 正式 Integration 和性能比较仍未执行。
  - revision 2 的 47/47 单测覆盖 global-cache 门禁、状态恢复、独占、资源聚合、layout、FP8 stride、IPC 和基础 attention 契约，但没有启动真实 Kimi Target/Draft 服务。
  - 建议：在生产等价 TP8/8xH20 环境补齐 T01-T05，分别记录 `auto`、`fp8_e4m3`、三组数据集和线上 SGLang 的同口径结果；完成前不要给出真实模型正确性、长上下文稳定性或性能优劣结论。

## E. 需求完整度【必填】

- `1-change-plan.md §B` 改动点覆盖：29/29 已实现；revision 1 的 global/remote cache CODE_GAP 已由启动门禁关闭，Python 超范围差异已从 Eagle3 历史移除。
- `0-clarification.md §E/§F` 业务规则：Target-only、Target 验证后输出、五字段状态恢复、独占 decoder、双池边界、`auto`/E4M3/E5M2 分支均有实现落点；真实服务与数据集分支仍无 Integration 证据。
- `0-context-snapshot.md §D` 约束清单核对：
  - Target-only/API 不变：代码路径符合；T01 未执行。
  - Draft 机制互斥：解析门禁和双向 compatibility 符合；T02 完整启动矩阵未执行。
  - Target 验证、异常恢复：候选过滤、completion guard 和五字段 RAII 符合；guard 正常/异常 3/3 单测通过，fake executor/sampler 端到端错误注入未执行。
  - 双 KV 池：普通分配、回收、本地 prefix 生命周期符合；global/remote transfer 已在启动期明确拒绝。
  - dtype 边界：`auto`/`fp8_e4m3` 和 E5M2 拒绝逻辑符合；真实数据未验证。
  - 逻辑层 61/物理层 0：符合。
  - allocator IPC、block 数和 base ID：同版本路径符合并有聚焦测试。
  - 独占 decoder、Target/Draft 串行：符合。
  - `sampling_token_num` 正常/异常恢复：符合，3/3 guard 单测通过。
  - T03/T04/T05 验收口径：规格完整，执行证据缺失。

## Spec Check Report

- spec: `0-clarification.md`; `1-change-plan.md`
- spec_type: change; change-plan
- level_run: L1+L1'+L2+L3
- result: PASS_WITH_WARNINGS
- summary: 规格、计划及 revision 2 代码映射合格；仅保留 sandbox/manual Integration 未执行的测试证据警告。

### Errors

- 无。

### Warnings

- [R-TEST-03] `3-verify-report.md` 的 integration=not_run，而 change-plan Env 明确要求真实 checkpoint、TP8、FA3、长上下文和 SGLang 集成验证。
- [R-TEST-02] T01/T02 为 sandbox，T03-T05 为 manual；47 个聚焦单测不能替代这些正式测试点。

### Passed

- [R-STRUCT-01/02/03] feature 必填章节、frontmatter 和 `work_type` 完整一致。
- [R-QUAL-01/02/03/04/05/06] 不变量可证伪，T01-T05 含成功、失败和兼容分支，资源约束与可执行回退完整，无失控待定项。
- [R-PLAN-01/02/03/04/05] 计划具备 A-G/Env、29 个可执行代码定位、调用链和 T01-T05 映射，编码/容器边界明确。
- [R-DIFF-01/02/03] revision 2 的 C++ 改动对应计划和已确认 CODE_GAP；重写后的 Eagle3 差异不包含 Python 多模态插件路径；未发现漏改或合理实现被 spec 错误吸收的情况。
- [L3 supplementary] 干净代码提交 `9b1e56bd` 的 9 个目标编译通过，9 组聚焦测试共 47 passed / 0 failed；验证报告记录了 FA3 单测边界。

## SR. Spec Reconciliation

本次无 spec 偏离。global/remote cache 门禁符合专项设计的既定支持边界；Python 多模态插件差异已从 Eagle3 历史剥离，不需要扩写 Eagle3 spec。

## 待修复清单

- [x] FIX-1 [P1] `csrc/configure/schedule_config_parser.cpp:1338` Eagle3 active 时拒绝 global/remote cache connector，并补启动门禁测试 - 状态: confirmed resolved（revision 2，2026-08-21；容器测试 1/1 通过）
- [x] FIX-2 [P2] 从 Eagle3 提交历史移除三组无关 Kimi 多模态插件差异 - 状态: confirmed resolved（2026-08-21；独立 `Kimi_MultiModal` 提交 `14e228c0` 承载完整多模态功能）

> Confirmation 记录：revision 2 确认评审没有 P0/P1，允许进入 `/ai-reflect`。当前两个 P2 为非阻断建议，其中真实模型 Integration 属于最终验收证据缺口。
