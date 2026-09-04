# kunlun-decode-perf — Review 报告

> Source: [TAPD-1070131059137140377](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059137140377)  |  Subdomain: models  |  Complexity: L
> Date: 2026-08-27 21:10

## 0. Summary Card【必读】

- review_mode: verify_informed
- model: `cursor-grok-4.6`（`meta.yaml.models.review` 别名：`opus`；本会话未切到独立 Opus）
- 基于会话验证：compile=pass、unit=pass、integration=pass（Qwen3-14B / 440 / DEVICE=4）
- Findings：P0=0 / P1=0 / P2=2
- Spec 偏离：minor=0 / major=0
- 结论：四笔昆仑 decode 改动与 TAPD 目标一致——dummy page 0 + 冻结 graph `max_context_len`、TP=1 录 embed+lm_head、skip/pack/AddOne、yaml Fast BFP16 同时注入 `XSGL_INTERTYPE_BFP16`。压测约 1490–1500 tok/s，相对 xSGLang Fast BFP16（1443）约 +3%。两个 P2 是已知限制（prefix 关、INTERTYPE 用 unset），不阻塞合入。本目录只交本评审文件，不附 clarification / change-plan / meta。

## A. 总览【必填】

- Scope：相对 `965048b8` 共 44 文件，+1704/−347。四笔：`62ed9a65`、`2caf9490`、`7e250559`、`e5251a71`。
- 覆盖维度：乱码根因（dummy page / 冻结 `max_context_len`）、graph 捕获范围、decode H2D、Fast BFP16 acc、prefix 关闭约束、gtest 与 440 压测、MATCH/CODE_GAP/SPEC_DRIFT。
- 独立模型执行：按已落地 diff 与压测记录只读核对；未再跑一遍容器编译。

## D. P2 建议项【可折叠】

- `csrc/models/base/model_input.cpp` `PrepareATBKVCache` — skip 未变 `block_table` / 同页 `XpuAddOne` 假定 `enable_auto_prefix_cache: false`。
  - 证据：注释写明 prefix/CoW 不是本单失效条件；yaml `examples/ksana_llm_qwen3_14b_kunlun.yaml` 为 false。
  - 建议：不要在本 MR 加 prefix 失效；MR2 再做。误开 prefix 可能读到旧 table。
- `csrc/kernels/kunlun/basic_kernel_wrapper.cpp` `XpuFcFusionXbf16` — `getenv("XSGL_INTERTYPE_BFP16") != nullptr` 即开。
  - 证据：`schedule_config_parser.cpp` 关闭路径已 `unsetenv`；若手写 `XSGL_INTERTYPE_BFP16=0` 仍会走 xdnn_bf16 acc。
  - 建议：文档和 yaml 注释保持「关就 unset」，不必改 kernel 探测逻辑。

## E. 需求完整度【必填】

- TAPD / 实现对照：4/4 已落地。
  - `62ed9a65`：`DirectCacheManager::InitializeCachedBlocks` 预留 block 0；`paged_attention_layer.cpp` graph 路径 `max_context_len = max_position_embeddings_`。
  - `2caf9490`：`CommonModel::DecodeForwardWithGraph`，TP=1 录 embed+layers+lm_head。
  - `7e250559`：`block_table_cache_sig_` 未变则 skip H2D；同页 `XpuAddOneI32/I64`；graph 后无 host `StreamSynchronize`。
  - `e5251a71`：yaml `use_fast_bfp16_fc` 注入 `USE_FAST_BFP16_FC` / `KSANA_USE_FAST_BFP16_FC` / `XSGL_INTERTYPE_BFP16`；`MatMulLayer` 走 `XpuFcFusionXbf16`。
- 根因复核：空槽填 `-1` 或缩 graph `max_context_len` 会 719/乱码；每步 table H2D + graph 后 sync 拖 ITL；只开 FC、缺 INTERTYPE 时 acc 为 float，约 1400 tok/s。
- 范围：prefix 关；无 `3rdparty/infer_ops`；`cmake/kunlun.cmake` 相对 master 无 diff；可发布 yaml 无 `enable_xgrammar: false`。
- 验证：`ATBKVCacheTest.*`、`KunlunAttentionKernelTest.PagedAttentionDummyPagePad`（直接跑 binary）、`cache_manager_test` 通过。440 压测：关 Fast BFP16 ~845；开 + INTERTYPE 约 1490–1500。短 prompt TP=1 正常出 token。
- 约束核对：7/7 遵守。
  1. 只修昆仑 decode，不开 prefix：遵守。
  2. dummy page 0，不用 last-valid / `-1`：遵守。
  3. graph `max_context_len` 冻 `max_position_embeddings_`：遵守。
  4. TP=1 录 embed+lm_head，TP>1 只录 layers：遵守。
  5. skip/AddOne 假定 prefix 关：遵守。
  6. Fast BFP16 关时 unset INTERTYPE：遵守。
  7. 不摊 infer_ops、不改 kunlun.cmake：遵守。

## SC. Spec Check Report【必填】

## Spec Check Report

- spec: TAPD-1070131059137140377（会话口述 + 已落地 4 commit）；本文件为唯一合入文档
- spec_type: change
- level_run: L2+L3（对照 diff 与压测；无 clarification 树）
- result: PASS
- summary: 代码与 TAPD 目标 MATCH；无 CODE_GAP / SPEC_DRIFT。

### Errors

- 无。

### Warnings

- 无。本 MR 不附 `0-clarification.md` / `1-change-plan.md`，R-QUAL-07 / R-PLAN-03 不适用。

### Passed

- [R-DIFF-01] 实现路径落在四笔 commit 声明范围内。
- [R-DIFF-02] 无新增通信/异构 fallback。
- [R-DIFF-03] dummy page / graph / H2D / Fast BFP16 均出现在 diff 中。
- [R-TEST-01] 具名 gtest 已跑过。
- [R-TEST-02] 除压测外有自动化单测。
- [R-TEST-03] 440 压测 integration 为 pass。

## SR. Spec Reconciliation【必填】

本次无 spec 偏离。三分流：代码和测试均为 `MATCH`；无 `CODE_GAP`，无 `SPEC_DRIFT`，minor=0 / major=0。

## 待修复清单

- 无 open 代码修复项。两个 P2 为已知限制，不要求回到实现。
