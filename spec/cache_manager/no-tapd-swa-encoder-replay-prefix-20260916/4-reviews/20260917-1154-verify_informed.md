---
mode: verify_informed
model: Cursor Grok 4.6
meta_models_review: opus
model_note: "用户确认 Cursor Grok 4.6 具备 opus 能力；未改写 meta.yaml.models.review"
reviewed_at: "2026-09-17T11:54:00+08:00"
spec_id: "1070131059138320742"
produced_by_commit: "49c0b710489076bf21090ce38554509514a0c2a5"
code_status: uncommitted_on_top_of_handoff
---

# 评审报告 — verify_informed

评审模型：Cursor Grok 4.6（`meta.yaml.models.review=opus`；用户确认本模型具备 opus 能力）
范围：`0-clarification.md` A–K、`1-change-plan.md`、`0-context-snapshot.md` §D、相对 `49c0b710` 的未提交 diff（`csrc/`+`examples/` 30 files, +667/−25）、`2-coding-snapshot.md`、`3-verify-report.md`
未创建 MR；默认不改生产代码。

## A. 总结

功能主干对齐 fused-forward 方案：开关默认关；开则 FA 命中不按 SWA 截断，skip = `align_down(FA − window, block)`；`fa_cached` 只过滤 compressor write_plan；attention/SWA/`GetInputIdsLength()`/`extend_lens` 仍用 `kv_cached`；persist 全 0；全局 Query/Put/Fetcher 关 SWA 相位。`ShouldPersistSwaBlock` 空向量保持现网入库、越界不入库，配合 `persist_len = max(FA, SWA)`，修掉「只按 SWA 块数打 persist 导致越界 fail-open」的入库漏洞。

`3-verify-report.md`：compile pass、unit pass、integration `not_run`。会话后有人工 3L / 4 卡 Flash E2E（DEBUG：`last_swa=0 last_fa=4 skip=768 persist_ones=0`，无 `SetSWABlockContentFixed`），但未回写 verify 报告，本评审不以那次 E2E 替代 R-TEST-03。

无 P0。P1 是测试缺口：T04 packing 单测缺失（c4 短 suffix 覆盖已缓存 FA 是本方案点名风险）；T01 未构造「终点 SWA 无效 → skip 可为 0」。建议补测后再合入，不要把 serving smoke 当成 T04 已覆盖。

## B. P0 发现

（无）

## C. P1 发现

### [P1] T04 compressor/MQA packing 单测缺失，c4 短 suffix 覆盖已缓存 FA 无回归网
- 文件:行号: `csrc/models/deepseek_v4/attention_meta/deepseek_v4_compressor_builder.cpp:107`；`1-change-plan.md` Phase 6 / §E T04；`0-clarification.md` G.T04
- 问题: 实现已在 host 丢掉 `position < fa_cached` 的 write 条目，并跳过 encoder-replay 首步 tail-READ。change-plan 明确：c4 且新 suffix 少于 4 时，kernel `start_write_pos = seq/4*4-4` 会覆盖已缓存 FA 末 4 token，**本用例必须拦住**。diff 无 compressor/MQA builder packing 单测；`2-coding-snapshot.md` 自承 T04 未覆盖；`3-verify-report.md` 只跑了 PrefixCache/Fetcher/Put/parser。E2E 对话无法证明 write_plan 过滤。
- 建议: 按 T04 加 host packing 单测：首步 write_plan 全部 `position ≥ fa_cached`、`extend_lens == GetInputIdsLength()`、tail-READ 0 条、tail-WRITE 仍覆盖 replay 段；第二 chunk `fa_cached==0`。至少构造 c4 短 suffix（extend ≈ 末块 256）断言不会写出 FA 末 4 位。

### [P1] T01 未构造「FA 命中 + 终点 SWA 无效」现网截断
- 文件:行号: `csrc/cache_manager/prefix_cache_manager_test.cpp:2588`；`0-clarification.md` G.T01 / I1
- 问题: `EncoderReplayOffKeepsSwaAlignedSkip` 用 `RunFullRequest` 后查同前缀，断言 `shared_token_num == shared_block_num * block_token_num`。这是 SWA 有效的对齐命中，不是 spec 要求的「终点 SWA 窗口无效 → skip 落到 `last_swa_valid_idx`（可为 0）」。开关关时的原 bug 回归网仍空。
- 建议: 关开关夹具里让 FA 树上有命中、复用终点 `IsSWABlockValid==false`，断言 `shared_token_num == last_swa_valid_idx * block_token_num`（含 0）。

## D. P2 发现

### [P2] `IncrementHitCount` 无条件 DEBUG，开 DEBUG 的 serving 会刷屏且与「不写 SWA 可共享内容」观感冲突
- 文件:行号: `csrc/cache_manager/swa_cache_manager.cpp:192`
- 问题: 每次 SWA hit_count++ 都打 DEBUG，与 encoder-replay 开关无关。4 卡验收开 `KLLM_LOG_LEVEL=DEBUG` 时会看到大量 `SWA increment hit`，干扰「应完全查不到 SWA」的日志判别。`SetSWABlockContentFixed` 同样无门控 DEBUG。
- 建议: 删掉热路径 DEBUG，或只在 persist 决策 / query skip 路径保留（`prefix_cache_manager.cpp` 已有 `encoder_replay=1 last_fa last_swa skip`）。

### [P2] 远程 Confirm 路径仍无 persist 门控 `SetSWABlockContentFixed`
- 文件:行号: `csrc/cache_manager/prefix_cache_manager.cpp:1296`
- 问题: 本地 `AppendFilledCachedBlock` 已按 persist 门控。远程 SWA 命中仍无条件 content-fixed。注释写 encoder replay 不会走到这里（fetcher 关 SWA 相位），属残留路径。开关关时行为与现网一致；开关开但 fetcher 漏判时会把远程 SWA 标成可共享。
- 建议: 与本地路径共用 `ShouldPersistSwaBlock`；或对 encoder replay 直接跳过 Transfer/content-fixed。

### [P2] `ModelPerfBackend` 未调用 `ApplySwaEncoderReplayAfterAllocate`
- 文件:行号: `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp:624`
- 问题: change-plan §C 把该文件列为 `GetRequestPrefixBlockNumber` 调用方，要求 skip 走 `shared_token_num`。实现仍按入参 `prefix_len` 分配，不打 persist、不写 `fa_cached`。serving 两路 scheduler 已接 Apply；perf 工具在开关开时会得到「block 与 token 不成比例」的 prefix 查询结果却不走 replay 接线。
- 建议: 开关开时禁止走 ModelPerf prefix，或 Allocate 后同样 Apply 并用 `shared_token_num` 作 skip。

## E. Spec Check

### L1. Spec 结构完整性

| 规则 | 结果 | 说明 |
|------|------|------|
| R-CLAR-01 | PASS | A–K 齐全；I1–I10、F1–F6、T01–T07、K 清单已勾 |
| R-CLAR-02 | PASS | T01–T07 均有 scenario/expect/covers/check_type/check_id |
| R-PLAN-01 | PASS | A 方案、B 定位、C 调用链、D 兼容、E 测试要点均在 |

L1 结论: **PASS**

### L2. Spec ↔ Diff 对齐

| 规则 | 结果 | 说明 |
|------|------|------|
| R-DIFF-01 | PASS | §D / plan §B 列出的生产路径均有对应改动或显式不改（MQA/indexer builder、mooncake `AlignHitBoundaryBySwa`、PD v2） |
| R-DIFF-02 | PASS | 额外文件（`infer_request.*`、`schedule_output.*`、`compressor.cpp`、fetcher、两路 scheduler）均在 plan Phase 3–5 |
| R-DIFF-03 | PASS_WITH_WARNINGS | `examples/ksana_llm.yaml:84` 已加默认 false；clarification §D 的「DSv4 示例 yaml」不在本仓库（官方 `ksana_dpv4.yaml` 未改，会话用 `/tmp` 副本） |
| R-TEST-01 | FAIL | T04 在 spec/plan 中为 unit，diff 无 packing 单测。T02/T03/T05/T06/T07 可在 test diff 定位。T01 有测试名但对不齐 scenario（见 P1） |
| R-TEST-02 | PASS | T01–T03、T05–T07 的 covers 指向 I1–I4、I8–I9、F1–F2/F4–F6；I5/I6/F3 依赖缺失的 T04 |
| R-QUAL-03 | PASS | T01 关开关兼容、T06/T07 启动校验失败回退，属于失败/兼容类 |

L2 结论: **FAIL_WITH_FINDINGS**（T04）

### L3. 验证覆盖

| 规则 | 结果 | 说明 |
|------|------|------|
| R-TEST-03 | WARNING | `3-verify-report.md`：T01–T03、T05–T07 unit pass；T04 未跑；integration `not_run`。会话后人工 3L/4 卡 E2E 未写入该报告，本项仍按 verify 产物记 WARNING |

L3 结论: **PASS_WITH_WARNINGS**

### Spec Check 总表

| 层级 | 规则 | 结果 |
|------|------|------|
| L1 | R-CLAR-01 | PASS |
| L1 | R-CLAR-02 | PASS |
| L1 | R-PLAN-01 | PASS |
| L2 | R-DIFF-01 | PASS |
| L2 | R-DIFF-02 | PASS |
| L2 | R-DIFF-03 | PASS_WITH_WARNINGS |
| L2 | R-TEST-01 | FAIL |
| L2 | R-TEST-02 | PASS |
| L2 | R-QUAL-03 | PASS |
| L3 | R-TEST-03 | WARNING |

## SR. Spec 漂移

### [SR-1] persist 向量长度：plan 写「与 `swa_kv_cache_blocks` 等长」，实现按 FA 下标并对齐 max(FA,SWA)
- 类型: SPEC_DRIFT
- 严重度: minor
- 文件:行号: `csrc/runtime/infer_request.cpp:205`；`1-change-plan.md` Phase 3（`swa_block_persist` 与 `swa_kv_cache_blocks` 等长）
- 说明: 实现 `persist_len = max(kv_cache_blocks.size(), swa_kv_cache_blocks.size())`，`ShouldPersistSwaBlock` 越界返回 false。这是 E2E 发现「只按 SWA 长度 → 越界 fail-open 入库」后的正确修复；plan 原文会再次引入该 bug。
- 处理建议: 回写 plan/clarification：persist 按下标与 FA `cached_blocks` 对齐，长度至少覆盖 `last_fa`；越界不得入库。

### [SR-2] clarification I5「compressor/indexer 不写已缓存 FA」vs plan/code「indexer builder 不改」
- 类型: SPEC_DRIFT
- 严重度: minor
- 文件:行号: `0-clarification.md:54` I5；`1-change-plan.md` Phase 4（indexer **不改**，Q 仍按 `GetInputIdsLength()` 查已缓存 FA）
- 说明: 代码只过滤 compressor write_plan。Indexer 不读 `fa_cached`。与 plan 一致，与 clarification 字面「indexer 不写」不完全同句。设计意图是 replay 段 Q 必须查 FA，不是 indexer 再写一份 FA。
- 处理建议: I5 改为「compressor write_plan 丢掉 `position < fa_cached`；indexer/MQA 不改 extend，Q 仍查已缓存 FA」。

### [SR-3] `LaunchPlanningTask` 用 `kv_cached>0` 清 `fa_cached`，plan 原文挂在「首步 forward 完成」
- 类型: SPEC_DRIFT
- 严重度: minor
- 文件:行号: `csrc/runtime/infer_request.cpp:479`；`1-change-plan.md` Phase 3
- 说明: 首步 Allocate 时 `kv_cached==0`，清零不触发，随后 prefix 命中把 `kv_cached` 写成 skip，首步 forward 仍带着 `fa_cached`。后续 launch `kv_cached>0` 再清。满足 I6，只是挂钩点从「forward 完成」改到「下一次 Launch」。
- 处理建议: plan 改为「后续 `LaunchPlanningTask` 若 `kv_cached>0` 则清 `fa_cached`」，避免读者去 forward 完成回调里找清零。

## F. 已核对且匹配的约束（节选）

- I1 / 开关默认关：`examples/ksana_llm.yaml:84` `enable_swa_encoder_replay: false`；parser 缺省 false。
- I3/I4 skip 与 block 解耦：`GetRequestPrefixBlockNumberInternal` 开开关时 `shared_token_num = align_down(FA − window, block)`，`cached_blocks` 保留 `last_fa`。
- I2 本地不入库：`ApplySwaEncoderReplayAfterAllocate` persist 全 0；`MaybePersistSwaBlock` 走 `ShouldPersistSwaBlock`。
- I5 fused forward：MQA/`GetInputIdsLength()` 不读 `fa_cached`；compressor `AppendPrefillPlans` `position >= fa_cached`；`PrepareTailIndices` `fa_cached_token_num > 0` 跳过 tail-READ。
- I6 后续 chunk：`LaunchPlanningTask` 在 `kv_cached_token_num > 0` 时 `fa_cached_token_num = 0`。
- I7 无 decoder bounded replay：无对应新路径。
- I8 全局关 SWA：fetcher `swa_enabled` 不因已分配空 SWA 推断；query `use_swa=false`；Put 跳过 SWA。
- I9 双开关：同时 true → 两者强制 false。
- I10 无新 CUDA / 不改 PD v2。
- 禁止用 `prefix_cache_len` 表达 FA 长度：未改 `GetInputIdsLength()` 公式。
- Fetcher 不以 `swa_kv_cache_blocks.empty()` 推断 SWA 相位。

## G. 建议下一步

1. 补 T04 packing 单测（含 c4 短 suffix）与 T01 无效 SWA 终点夹具，assert 生效配置下重跑相关 gtest。
2. 回写 SR-1/SR-2/SR-3 到 plan/clarification；可选把会话 E2E 摘要补进 `3-verify-report.md` integration。
3. P2：热路径 DEBUG 收敛；远程 Confirm 与本地 persist 门控对齐；ModelPerf 明示不支持或同样 Apply。
4. 不创建 MR。合入前至少消化 P1。

## H. 确认清单（本轮已执行）

- [x] 读完 `0-clarification.md` A–K 与 `1-change-plan.md` 全文
- [x] 读完本次全部 diff（相对 `49c0b710` 的 cache/scheduler/runtime/compressor/yaml；未把 `.gitignore`/docs/spec 当生产 diff）
- [x] `verify_informed`：对照 `2-coding-snapshot.md` 与 `3-verify-report.md`
- [x] 每个发现有「文件:行号」
- [x] 未把「建议补测试」写成代码 P0
- [x] 未创建 MR
- [x] Spec Check L1+L2+L3 已填
- [x] SPEC_DRIFT 进 SR，未误标 CODE_GAP
- [x] `meta.yaml` `verifying` → `reviewing`（本报告落盘同时更新）
- [ ] 是否把 `models.review` 从 `opus` 改成当前模型名 — **未改，等你决定**
