---
spec_version: "1"
spec_type: change
id: "no-tapd-dspark-own-logits-row-num-20260918"
status: draft
subdomain: main
cross_subdomains: []
complexity: M
work_type: bugfix
---

# DSpark per-step 采样 own_logits_row_num 未收窄 — 澄清共识

> 说明：本需求为**事后补档**——修复代码已由 commit `033c67a` 落地（`csrc/runtime/speculative/dspark/dspark_decoder.cpp`，一行赋值 + 注释），本文档基于该 commit 与代码调研还原澄清共识，未经过多轮问答。无 TAPD 关联单。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — 纠正 MR !2056 引入的字段拆分在 DSpark 路径上的回归 bug（`own_logits_row_num` 物理口径未被 per-step 收窄），非新功能。

### B. 目标（goal）

**修什么**：MR !2056（commit `40a089df0`，BatchShared 采样 gather 优化）将采样口径拆分为 `sampling_token_num`（逻辑输出位置数）与 `own_logits_row_num`（device logits buffer 自有物理行数，`logits_offset` 按它累加），sampler 自此消费 `own_logits_row_num`。DSpark 解码器的 `ExecuteForward` 在整块 block forward 前把 `sampling_token_num` 设为 `dspark_block_size`（`BuildModelInput(kMain)` 经 `ReorderInferRequests` 联动把 `own_logits_row_num` 也置为 `dspark_block_size`），随后 per-step 采样循环只把 `sampling_token_num` 收窄回 `kStepGenerateTokenNum`(=1)，**未同步收窄 `own_logits_row_num`**，导致 sampler 每请求按 `block_size` 行累加 bs、并从 `frozen_logits_offsets[i]=i` 起读 `block_size` 行，越过 per-step 的 `[batch_size, V]` logits 区域。

**期望行为 vs 实际行为**：
- 期望：per-step DSpark 采样每请求恰读 1 行 logits（step-major `[block_size, batch_size, V]` 布局中当前 step 的第 i 行），`bs = batch_size`。
- 实际（!2056 之后）：`bs = batch_size × block_size`（膨胀）；每请求读 `offset=i` 起 `block_size` 行 → 错乱 draft logits（草稿接受率显著偏低）+ 越过 per-step 区域的非法读（CUDA illegal memory access）。

**修复目标与范围**：在 step 循环内与 `sampling_token_num` 收窄并排，补一行 `reqs[i]->own_logits_row_num = kStepGenerateTokenNum;`，恢复与 !2056 之前等价的 per-step 采样语义。范围仅 `csrc/runtime/speculative/dspark/dspark_decoder.cpp` 一处；不改字段定义、不改 sampler、不改 kMain/kNextN 路径。

**现场依据**（事后补档，无独立日志存档）：
- 现象摘要：DSpark 草稿接受率异常偏低（draft logits 读错行）；CUDA illegal memory access（sampler 越过 per-step logits 区域读）。
- 触发条件：commit `40a089df0`（MR !2056）之后启用 DSpark speculative decoding 的 per-step 采样路径；`dspark_block_size > 1` 时必然触发。
- 现场材料：修复 commit `033c67a` 内注释完整记录因果链（bs 膨胀 + offset+block_size 越界读）；无独立堆栈/日志片段归档（`[待定]`，可复测补录）。
- 与已知模式的关系：`ai_docs/code_wiki` 中 DSpark 相关文档（3/5/5.1/6.1/8 篇）均未覆盖 !2056 的 `own_logits_row_num` 字段拆分语义——ai_docs 未见同类，属知识库缺口（见 `0-context-snapshot.md` §C）。

**一句结论**：per-step 采样前必须把 `own_logits_row_num` 与 `sampling_token_num` 一起收窄为 `kStepGenerateTokenNum`(=1)，否则 sampler 按 block_size 行读 per-step 单行区域。
