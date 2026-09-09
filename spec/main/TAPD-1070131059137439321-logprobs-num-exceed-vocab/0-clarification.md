---
spec_version: "1"
spec_type: change
id: "1070131059137439321"
status: draft
subdomain: main
cross_subdomains: []
complexity: M
work_type: bugfix
---

# 需求澄清 — 修复 logprobs num > vocab_size bug

> 补录说明：本需求在 dev-workflow 流程发布前已完成开发（master 分支 commit `fd0e4847` +
> 评审修复 `394cb839`，对应 MR !2011）。本文档按 bugfix 模板（§A/§B）事后补录，内容提炼自
> TAPD 单与 MR 评审过程，非交互澄清产物。

### A. 工作类型（work_type）

`bugfix` — bug 修复（纠正线上 Core 崩溃，语义对齐"请求参数超过词表时优雅降级"的预期）。

### B. 目标（goal）

**修什么**：客户端传入的 `logprobs_num` / `input_top_logprobs_num` 超过词表大小（如
`top_logprobs = 131072` 的特殊请求）时，采样阶段按该数量发起 topk（k > vocab_size）导致越界，
线上服务 Core 在 calculate logprobs 处崩溃。

- **复现路径**：请求携带 `logprobs_num` 或 `logits` target 的 `input_top_logprobs_num` 大于
  词表大小 → `Sampler::SamplingAndCalcLogprobs` / `Sampler::Sampling` 以超词表的 k 调用 topk 计算
  logprobs → 越界访问 / Core。
- **期望行为**：请求值超过词表时 clamp 到 `vocab_size_padded` 并打 WARNING，服务不崩溃、正常返回
  数量被截断的 logprobs。
- **实际行为（修复前）**：无任何限制，直接以超词表数量参与 topk 与结果分配，触发 Core。
- **修复目标与范围**：在采样器侧对两条路径（输出 token logprobs、输入 token top logprobs）统一
  clamp；不改动请求解析层（admission 阶段的显式参数校验留作后续独立 MR）。

**现场依据**：

- 现象摘要：线上服务 Core，崩溃点在 calculate logprobs；触发请求为 `top_logprobs = 131072` 的
  特殊请求（该值超过模型词表）。
- 触发条件：请求级参数 `logprobs_num` / `input_top_logprobs_num` > 词表大小即触发，与模型无关；
  TAPD 单附有崩溃现场截图与排查结论（见 TAPD 描述图片）。
- 现场材料：完整堆栈以 TAPD 单截图为准，本文档不再转录。
- 与已知模式的关系：ai_docs 未见同类记录（该参数此前从未被限制过）。
