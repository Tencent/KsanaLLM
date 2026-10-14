# TAPD-1070131059138403906-eagle3-d2t-vocab-map — Review 报告（verify_informed）

> Source: TAPD story 138403906  |  Subdomain: models  |  Complexity: M
> Date: 2026-10-08 10:41
> Diff 范围：git `2eee348c2..8d288933b`（实现链全量，22 个提交，`csrc/` 60 文件 +2482/-205）

## 0. Summary Card【必读】
- review_mode: verify_informed
- model: **glm**（协议默认 opus，当前会话无法切换模型，经用户确认降级以当前模型执行；`meta.yaml.models.review` 保持 opus）
- 基于 3-verify-report.md revision 1（compile=pass, unit=pass, integration=pass[部分]）——**人工容器验证补录，非容器 agent 自动执行**；逐用例明细未留存
- Findings：P0=0 / P1=1 / P2=2
- Spec 偏离：minor=3 / major=0

## A. 总览【必填】
- Scope：60 个生产文件（eagle3 loader/config/runtime、sampler、forwarding_context、model_input、model_builder、inference_executor/engine、kunlun layers[concat/copy]、attention_layer、file_loader×2、测试×10）
- 覆盖维度：正确性（INV1-INV7 逐条）、spec-compliance（L1+L2+L3）、verify_informed 专项（根因修复 vs 症状掩盖、同类风险残留排查）、跨平台回归、并发/时序

## B. P0 必改项
无。

## C. P1 应改项
- `csrc/samplers/sampler.cpp:823` — d2t 映射 scratch→out 的 D2D 回拷使用 `MemcpyAsync`，与 `f99f8b4ce` 已修复的 DMA/kernel 竞态**同类风险残留**
  - 证据：`sampler.cpp:818-824`——`IndexSelect1D` kernel 写 `device_token_map_buffer_` 后，同 stream 紧跟 `MemcpyAsync(dev_out_tokens, device_token_map_buffer_, ...)` 读回。而 `f99f8b4ce`（commit message）明确：kunlun `MemcpyAsync` 封装 xpu_memcpy_async，为 DMA 提交，**不与同 stream kernel 队列保序**——"A copy queued after an RMSNorm/add kernel could execute before it finished"。EAGLE3 aux-hidden 拷贝曾因此出现接受率 33% vs 100% 随机漂移。
  - 风险评估：若回拷先于 `IndexSelect1D` 完成执行，draft token 拿到映射前旧值（garbage/越界 id）→ verify 拒绝（接受率下降）或越界 KV 写。真机单请求实测接受率 ~42% 未观察到漂移，可能因 DMA 提交延迟恰好覆盖 kernel 完成时间——**属于"未被观测到的时序碰巧"，不是正确性保证**。
  - 建议：与 `f99f8b4ce` 三处修复同模式，改用 kernel-launch `XpuCopy`（或经 `CopyLayer`）完成回拷；若确认该场景平台有保序保证，补注释说明依据并关闭本条。

## D. P2 建议项
- `csrc/executor/inference_executor.cpp:175-186` — d2t 注入双失败路径（sampler 不可用且 `executor_runtime_==null`）仅打 ERROR 继续启动，服务将以 0% 接受率带病运行；建议评估升级为 fatal 或配置开关（对照 INV3/BR3"禁止带病启动"精神，注入失败虽不在其字面范围，但后果同级）。
- `csrc/samplers/sampler.cpp:760-764` — `if (pruned_draft_vocab) continue;` 跳过 per-request 参数循环的**全部后续逻辑**（不只 penalty/ngram）；未来在该循环后段新增采样参数（min_p/eta cutoff 等）会被 draft 行静默跳过，建议将跳过范围收敛为显式的 penalty/ngram 两段，或加注释声明此隐式契约。

## E. 需求完整度【必填】
- `1-change-plan.md §B` 改动点覆盖：Phase A/B/C 9/9 已实现；Phase D 2/2、Phase E 5/5、Phase F 16 提交全部落地（真机联调批次为计划外改动，已由 change-plan rev5 Phase F 事后归集对账）
- `0-clarification.md §E/§F` 业务规则：BR1/BR2/BR4/BR5/BR6/BR7 与实现一致（BR7 非 kunlun 平台 `#else` 分支 fail-fast 报错，`sampler.cpp:825-830`）；INV1/2/4/5/6/7 一致；**INV3/BR3 的"单调递增+值域校验"已按 rev2 用户 review 决策移除**（见 SR-1）；INV6 映射时序（rank0 topk 后、TP 广播/D2H 前，`sampler.cpp:815` rank0 块内）+ kunlun TP broadcast（`c9dca623c`）真机 TP 部署跑通
- `0-context-snapshot.md §D` 约束清单核对：9 条中 8 条遵守（INV1 nullptr 短路+等值不分配、INV5 `max_draft_vocab_size`、INV6 时序、compute stream 异步、BR7 多平台构建[7559a21a2 修 CUDA 编译]、注入窗口 `RegisterPostInitCallback`、run_mode 参数线程化、forward_shape 语义）；**1 条不遵守**：INV3 fail-fast 校验（值域/单调性移除，SR-1）；另 §D 第 46 行"SetDraftVocabPad 同一公式"已随 rev4 字段改名（`BatchSchedulerConfig::max_draft_vocab_size`）未回写（SR-2）

## SC. Spec Check Report【必填】

## Spec Check Report
- spec: 0-clarification.md ; 1-change-plan.md ; 0-context-snapshot.md
- spec_type: change | change-plan
- level_run: L1+L2+L3
- result: PASS_WITH_WARNINGS
- summary: L1 全过；L2/L3 存在 3 处 minor SPEC_DRIFT（均为 rev2~rev5 演进未回写澄清文档）+ 2 处测试覆盖 warning（T06 无独立桩、T09 部分子项待补档），无 error。

### Errors
- 无

### Warnings
- [R-TEST-01] T06（sampler draft vocab 维度与映射单测）无独立测试桩——`samplers_test` 未新增 per-模式注入用例；由加载层用例 + T09 真机（~42% 接受率实证映射生效）兜底；`2-coding-snapshot.md` 已如实标注但未给延期计划
- [R-TEST-03] T09 真机验收部分完成：单请求 draft_hit_rate ~42% 已实测（`f99f8b4ce` 入库记录）；**TP>1 逐 token 一致性断言、d2t 前 10 项 dump 复核、长序列（>8192）default rope 稳定性未留档**（3-verify-report.md §C 已标 [待定]）——合入后建议补档

### Passed
- [R-STRUCT-01/02/03] feature 必填节齐备；frontmatter 完整；work_type 与 meta 一致
- [R-QUAL-01/02/03/04/05] invariants 可证伪、测试点 9 条含失败分支、资源约束具体、rollback 可执行（revert 即回退，nvidia 路径零差异）
- [R-PLAN-01/02/03/04/05] change-plan §A~§G+Env 齐备可施工；T01-T13 映射完整（T08 细化说明、T09 延期至真机）
- [R-DIFF-01/02/03] diff 路径全部可追溯到 change-plan Phase A-F 声明（Phase F 为事后归集，见 SR-2）；kernels 零改动与 rev2 决策一致（clarification §D 未删，见 SR-2）

## SR. Spec Reconciliation【必填】

> **[2026-10-08 --reconcile 已执行]**：SR-1/2/3 三条 minor 偏离已全部增量修订（各 spec 文件第 1 次 reconcile，F10 上限 3 次）；本节保留原判定供追溯。

### SR-1 [minor, reconciled] 0-clarification.md §E INV3 / §F BR3 / §G T02：加载期值域/单调性校验已被移除
- **偏离描述**：spec 写"d2t 校验失败（长度≠draft_vocab_size / 非单调 / 值越界）必须报错拒载，禁止带病启动"；实际实现（rev2 用户 review 定稿）仅保留 d2t/t2d 双存在性 + embed/lm_head 头宽校验，值域/单调性校验与用例 `RejectsInvalidD2tValues` 一并移除（信任模型正确性，hot map 长度跟随 d2t 自身 shape 防越界）
- **判定理由**：实现合理——校验属防御性检查，真实权重由上游保证；真机闭环（~42% 接受率）证明 d2t 语义正确，无需运行时兜底
- **建议**：~~`review --reconcile` 修订 INV3/BR3/T02~~ **已执行**：INV3/BR3/T02 已改为"双存在性+头宽校验"语义；§J d2t 语义风险标真机闭环、§K dump 项标已闭环（留 T09 补档注）

### SR-2 [minor, reconciled] 0-clarification.md §D 影响面 / 0-context-snapshot.md §B/§D：演进未回写
- **偏离描述**：clarification §D 仍列 `csrc/kernels/index_select_1d.*`（uint32 实例化，rev2 已取消、实际零改动），且不含 Phase D/E/F 实际触及的 model_input/model_builder/executor/kunlun layers/file_loader 等 40+ 文件；snapshot §D 第 46 行仍引用已删除的 `SetDraftVocabPad`
- **判定理由**：实现合理（Phase D/E/F 均有 change-plan 对应章节与 Phase F 事后归集）；属澄清/快照层未同步
- **建议**：~~`review --reconcile` 增补 §D 指引~~ **已执行**：§D 增补 reconcile 修订注（实际影响面以 change-plan Phase A-F §B 为准 + kernels 取消说明）；snapshot §D `SetDraftVocabPad` 条目标 stale 并注明 rev4 替代机制（`BatchSchedulerConfig::max_draft_vocab_size`）

### SR-3 [minor, reconciled] 0-clarification.md frontmatter：id/status 与 meta.yaml 失配
- **偏离描述**：frontmatter `id: "no-tapd-eagle3-d2t-vocab-map-20260918"` / `status: draft`，而 meta.yaml `source.type: tapd`（story 138403906，clarify 期间建单）且流程已推进至 reviewing
- **判定理由**：clarify 期间 TAPD 建单后 frontmatter 未回写，属文档滞后
- **建议**：~~`review --reconcile` 更新~~ **已执行**：id → `TAPD-1070131059138403906-eagle3-d2t-vocab-map`，status → `approved`

## 待修复清单
- [x] FIX-1 [P1] `csrc/samplers/sampler.cpp:823` d2t 回拷 MemcpyAsync 与 IndexSelect1D 的同类 DMA/kernel 竞态 — 状态: resolved（by 工作区修改[未 commit]，2026-10-08；用户确认采纳：回拷改为 kernel-launch `XpuCopy<int32_t>`[uint32 无实例化，位模式等价]，失败路径 `RET_INFER_FAILED`。⚠️ 编码侧无 XPU 工具链，**未编译验证**，需下次容器侧顺带回归编译 + `samplers_test`）
- [ ] FIX-2 [P2] `csrc/executor/inference_executor.cpp:175-186` 注入双失败路径仅 ERROR 不阻断（0% 接受率带病启动）— 状态: rejected（by 用户，2026-10-08，不采纳）
- [ ] FIX-3 [P2] `csrc/samplers/sampler.cpp:760-764` `continue` 隐式跳过循环后续全部参数填充 — 状态: rejected（by 用户，2026-10-08，不采纳）
- [x] FIX-4 [P2] SR-1/2/3 spec 文档 reconcile — 状态: resolved（by `--reconcile`，2026-10-08；0-clarification.md rev2[INV3/BR3/T02/§J/§K/§D/frontmatter] + 0-context-snapshot.md rev3[SetDraftVocabPad stale 标注]）
