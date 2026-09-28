# no-tapd-mm-split-fuse-20260924 — Review 报告

> Source: 会话口述  |  Subdomain: scheduler  |  Complexity: L
> Date: 2026-09-24 11:53

## 0. Summary Card
- review_mode: verify_informed
- model: grok-4.7（当前会话模型；`meta.yaml.models.review` 仍是 opus，未回写）
- 基于 `3-verify-report.md` revision 1（compile=pass, unit=blocked, integration=not_run）
- 另读 `e2e-results.md`：官方 verify 之后补跑的 Qwen2.5-VL 端到端。unit 仍是 blocked，不能当成 gtest 已通过。
- Findings：P0=0 / P1=0 / P2=2
- Spec 偏离：minor=0 / major=0

## A. 总览
- Scope：未提交 diff，4 个 C++ 文件，+141 −41。`ParseScheduleConfig` 对会改写图像的模型保留 split fuse；`ClipRefitToTail` 增加窗口右端；`PrepareInputRefit`、`PrepareDeepstack` 用 `[GetSkipTokenNum(), forwarding_tokens->size())`；`PrepareMRopePos` 首块只拷本块位置。
- 覆盖维度：对照 `0-context-snapshot.md` §D、`0-clarification.md` §E、`1-change-plan.md` §B，以及端到端表。

## D. P2 建议项
- `scripts/e2e/mm_split_fuse/runs/prefix_20260924_112446` — P03 贪心文本与 GOLD 不同。GOLD 说一张白块，SF64 与 SF40 都说两张白块。首 token 仍是 `The`，top-20 logprob 最大差 0.1202，接近整体平移。位置日志是 `win_begin=96 abs_pos=92 dst_in_req=0 kept_tokens=12`，第二张 `abs_pos=110 dst_in_req=14`。不是绝对下标写进当前块。两条切块配置彼此一致。
- `3-verify-report.md` — `schedule_config_parser_test` 未执行。`dpv3_mn_test` 的 Mooncake CMakeCache 生成在 `dpv3_mn_build`。窗口函数另用 assert 打开的独立程序跑过。

## E. 需求完整度
- `1-change-plan.md` §B：解析器白名单、refit 右端、mrope 首块截断、deepstack 按窗口裁，都在 diff 里。
- `0-clarification.md` §E：开关为 0 时不改位置；未切开时窗口右端等于整段长度；切开后用块内下标；不按模态分叉；batch shared 仍降纯文本。P03 的贪心文本不满足「与金标逐 token 一致」，见 P2。其余抽查的切块和 prefix 命中用例文本一致。
- `0-context-snapshot.md` §D：
  - `split_fuse_token_num = 0` 不改写位置：遵守。右端等于本次 `forwarding_tokens->size()`。
  - 未切开时位置与不切块相同：遵守。A03 日志 `win_begin=0 dst_in_req=abs_pos`。
  - 切开后不得使用绝对下标：遵守。`win_begin>0` 的续块 `dst_in_req=0`，或等于 `abs_pos - win_begin`。
  - 不按模态分叉：遵守。图像和视频都走 `ClipRefitToTail`。
  - 不新增开关：遵守。
  - batch shared 仍降纯文本：遵守。白名单模型开 batch shared 的用例仍期望 `is_visual=false`。
  - refit 同时裁右端：遵守。`model_input.cpp:675`。
  - mrope 首块只拷本块、deepstack 按同一窗口：遵守。`model_input.cpp:744`、`model_input.cpp:835`。Qwen3-VL 没有服务验收。

## SC. Spec Check Report

## Spec Check Report
- spec: spec/scheduler/no-tapd-mm-split-fuse-20260924/0-clarification.md ; 1-change-plan.md
- spec_type: change | change-plan
- level_run: L1+L2+L3
- result: PASS_WITH_WARNINGS
- summary: 实现和改动计划一致。官方 verify 的集成测试没跑，之后的 Qwen 端到端补上了切块和 prefix 命中；gtest 仍没跑。

### Errors
- 无

### Warnings
- [R-TEST-01] T01/T02 写在 `schedule_config_parser_test`，gtest 没有执行。T03/T10 的断言用抽出的头文件函数跑过。T11 的 deepstack 段裁剪没有独立进程内测试，只复用了同一个 `ClipRefitToTail`。
- [R-TEST-03] `3-verify-report.md` 的 integration 是 not_run。其后 `e2e-results.md` 记录了 Qwen2.5-VL 的切块和 prefix 命中对比，不能回写成官方 verify 已通过。

### Passed
- [R-STRUCT-01] [R-STRUCT-03] [R-QUAL-01] [R-QUAL-02] [R-QUAL-05]
- [R-PLAN-01] [R-PLAN-02] [R-PLAN-03]
- [R-DIFF-01] diff 路径都在 `1-change-plan.md` §B：`schedule_config_parser.cpp`、`schedule_config_parser_test.cpp`、`model_input.cpp`、`model_input.h`。

## SR. Spec Reconciliation
本次无 spec 偏离。

## 待修复清单
- [ ] FIX-1 [P2] P03 贪心文本与 GOLD 不同，位置日志未显示绝对下标错位 — 状态: open
- [ ] FIX-2 [P2] `schedule_config_parser_test` 因 Mooncake CMakeCache 路径未执行 — 状态: open
