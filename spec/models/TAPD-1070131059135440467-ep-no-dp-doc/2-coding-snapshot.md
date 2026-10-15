# 2-coding-snapshot.md

## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 全部 6 个改动点已落地：
  1. `ai_docs/code_wiki/7.2. 四类并行策略.md` §2.2 — DP 改述（不再前置必开）
  2. `ai_docs/code_wiki/7.2. 四类并行策略.md` §3.4（新增）— 多机 EP 与 DP 解耦
  3. `ai_docs/code_wiki/7.2. 四类并行策略.md` §3.5（新增）— Token-Parallel MoE（触发条件/几何/双计规避）
  4. `ai_docs/code_wiki/7.2. 四类并行策略.md` §3.6（新增）— DeepEP dispatch recv 校验
  5. `ai_docs/code_wiki/7.2. 四类并行策略.md` §3.7（原 3.4 顺延）+ §5.1/5.2 改述
  6. `ai_docs/code_wiki/8.1. 模型框架与实现.md` §3.2 / `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` §2.3 — token-parallel 补充
- 调用链摘要（call_chain_summary）：文档引用链 7.2 §3.5 ↔ 8.1 §3.2 ↔ 8.2 §2.3（"见第 3 章"交叉引用一致）；代码依据 base_moe_layer.h:129/185、base_moe_layer.cpp:19/70/123/134、deepseek_v3/v4_model.h:47/40、modules/basic/moe.h:37
- 兼容风险（compat_risks）：纯文档改动，无数据兼容/灰度/回滚负担；章节编号 §3.4-3.7 顺延（兄弟篇对"第 3 章"的模糊引用不受影响）
- 测试前置（test_prep）：manual 核对类测试，编码环境即可完成（无编译/容器需求）
- 需回源（needs_reread）：无

## Verification Handoff【必填】
- 本地自检能力：**部分自检（已完成 T01-T05 全部 manual 核对 + grep 检查）**——本次为纯 Markdown 文档改动，无编译需求，编码环境内即可完整验证：
  - T01 触发条件 5 因子 vs `IsTokenParallelMoeEnabled()`（base_moe_layer.h:129-132）✅ 一致
  - T02 chunk 几何 vs `TokenParallelChunkSize`/`TokenParallelTokenOffset`（base_moe_layer.h:93-99）✅ 一致
  - T03 grep "强制开启|前置必开" 于 7.2/8.1/8.2：5 处命中均为新写改述（"不再强制"语境），0 处旧表述残留 ✅
  - T04 8.1/8.2 与 7.2 §3.5 描述自洽 ✅
  - T05 mermaid 图未改动，与文字无冲突 ✅
- 增量单测范围（unit_test_targets）：**无需编译/单测**——文档类改动，无代码逻辑；验证方式为 manual 核对（见上）+ 容器侧可复查 grep 结果
- 覆盖缺口对照：
  - T01（触发条件核对）→ 已覆盖（本地 manual）✅
  - T02（几何核对）→ 已覆盖（本地 manual）✅
  - T03（旧表述 grep）→ 已覆盖（本地 grep）✅
  - T04（跨文件一致性）→ 已覆盖（本地人工）✅
  - T05（mermaid 一致性）→ 已覆盖（图未动，无冲突）✅
- 是否需要集成测试：**否**——纯文档交付，无运行时行为
- 已知不确定项（供容器侧失败归因参考）：无（无编译/测试失败可能；容器侧仅需复核文档内容与代码引用是否准确，若有异议属于内容性反馈而非代码缺陷）

## 修复历史
（首次交接，无）
