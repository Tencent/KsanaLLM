# 3-verify-report — EAGLE3 draft d2t 词表映射（人工容器验证补录）

> **性质说明**：本报告为**人工验证补录**（非容器 agent 自动执行）——用户已在容器内人工完成编译与单测验证并确认通过，本报告据此落盘标注。逐用例 pass/fail 明细未留存（[待定]），结论以用户确认为准；真机侧证据引自 git 提交链（`f99f8b4ce` 等）实测记录。

## 0. Summary Card【必读】
- compile: result=pass（人工，kunlun 目标；期间 `0446eb708` / `7559a21a2` 两次编译缺陷已修复）
- unit: result=pass（人工运行；pass/fail 计数未留存 [待定]）
- integration: pass（部分）——真机 kimi-k2.6 EAGLE3 单请求 draft_hit_rate ~42% 已实测；T09 其余子项见 §C
- 归因：无（全通过）
- 建议下一步：`ai-review`（verify_informed 模式）→ `ai-reflect`

## A. Compile 结果【必填，前置于 Unit】
- 是否通过：**是**（用户人工确认）
- 过程记录：实现链期间两次编译缺陷均已闭环——`0446eb708`（首版编译错误，eagle3_draft_weight_loader / sampler）、`7559a21a2`（CUDA 平台零回归编译失败，model_input.cpp）；`e5d91a33e` lint 修复
- 工具链/编译环境标识：XPU 工具链（kunlun 编译目标）[容器镜像标识待定]

## B. Unit 测试结果【必填】
- 前置条件：Compile=pass ✓
- 覆盖目标（对照 `2-handoff-manifest.json` unit_test_targets，结论基于用户人工确认 + 提交链）：
  - `eagle3_draft_config_test` — pass（default rope 用例 T10 于 `c096fc85a` 引入）
  - `eagle3_draft_weight_loader_test` — pass（`8d288933b` 再增强 +112 行）
  - `samplers_test` — pass（回归；T06 独立桩仍未建，见 coding-snapshot 覆盖缺口）
  - `eagle3_draft_runtime_test` — pass（T11 于 `c096fc85a` 引入；`8d288933b` 增强）
  - `eagle3_llama_decoder_layer_test` — pass（concat_layer 于 `f750fb7b6` 接入）
  - `kunlun_kernel_test` — pass（`2d229588b`/`59182a06c`/`8d288933b` 扩展 MLA decode bs>1/q_seq_len>1 用例）
  - 增量覆盖：`model_input_test`（`f750fb7b6` +234 行、`9d9b11d67` verify slot、`8d288933b` 增强——T12 兑现）、`kunlun_attention_test`、`w4a8_layer_test`、`kunlun_layer_test`（concat）
- 失败详情：无（用户确认通过；逐用例明细未留存 [待定]）

## C. Integration 测试结果
- **已实测（部分）**：昆仑真机 kimi-k2.6 EAGLE3 TP 部署跑通；单请求 draft_hit_rate **0% → ~42%**（`f99f8b4ce` 修复 d2t 注入时序 + DMA/kernel 竞态后的实测记录，随提交入库）
- 修复过程中的真机缺陷全部闭环（见 `2-coding-snapshot.md` revision 9）：BOOL/INT64 dtype 映射崩溃（rev8）、draft_layer_kv shape=0 越界、verify 批 slot 不足污染 target KV、aux 拷贝竞态致接受率漂移、PD 分 batch aux/meta 互覆等
- **未逐项留档的 T09 子项**（[待定]，建议后续验收补记）：TP>1 rank 间采样一致性逐 token 断言、d2t 前 10 项语义 dump 复核、长序列（>8192 位置）default rope 稳定性

## D. 环境信息【必填】
- 容器镜像/环境标识：[待定]（XPU/kunlun 容器）
- 执行的 commit：`8d288933bc2f3a979f750b9e99bcbc49ace0214c`（= 验证时仓库 HEAD，实现链 `2eee348c2..8d288933b` 尾部）
- **版本一致性勘误**：`2-handoff-manifest.json.produced_by_commit = 40a089df` 为**误记**——该 commit 实为无关 master MR（"[perf] BatchShared采样gather优化 !2056"，2026-09-18）。本需求实现真源为 `2eee348c2`（feat: 支持kunlun kimi eagle3）起的提交链，验证覆盖至链尾 `8d288933b`
- 验证方式：人工（用户在容器内执行并确认）；补录时间 2026-10-08
