## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3（均为配置/指标语境，**不是**本停表口径）
- 关键结论数：5；待确认缺口数：1
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：batch_scheduler / continuous batching 归 `scheduler`。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：切块开关 — 结论摘要：`split_fuse_token_num` 限制单轮单请求处理的最大 token 数；0 为关闭。
- `ai_docs/code_wiki/1.2. 核心特性与架构特点.md` — 相关原因：TTFT 作为延迟指标被提及 — 结论摘要：把 TTFT 定义为首 token 时延；未写 split-fuse 下停表点。
- 另有 PD/LinUCB 文档谈 TTFT **预算**（`9.` / `9.1` / `9.2`），与本 Batch 打表无关，未列入上表。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 只改 Batch `ContinuousBatchingStrategy::UpdateRunningRequests` 末尾：`infer_stage != kContext` 才 `NotifyStep()`。不要改 EDS `continue`、不要改 `RetireChunkedReqs` / `max_pp_batch_num`。
- 中间块必须保持 `infer_stage == kContext`（`UpdateAfter` 的 `IsSplitPrefillStep` 分支不清 stage）；末块走 else 置 `kDecode` 后才允许打表。
- `NotifyStep` 仍同时叫醒 `step_waiter`：中间块不再唤醒流式客户端（中间块本无新 token）。非流式 `step_waiter==nullptr`，行为只差停表。
- 单块 prefill（剩余 ≤ `split_fuse_token_num`）末块即唯一块，stage 转 decode，TTFT 与改前一致。
- `[design 补充]` 生产调用只有 `BatchScheduler::UpdateWithGenerationResult` → `UpdateRunningRequests`。门闩用 `infer_stage != kContext`，不要改 `NotifyStep` 本体。PD Prefill `:503` 保持原样。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- wiki 未写 `first_token_time_us` 与 `NotifyStep` 绑定 — 假设：字段注释「first decoded step observed」即预期口径 — 影响：会话已按 first-token 确认；修复后 Batch 长文本 TTFT 数字变大是预期。
- `[design 补充]` 单测已定为 `continuous_batching_test` E1/E2（中间块 first_token 保持 0；decode 步 StampOnce）。原先「是否补测」缺口关闭。

## D. 供 review 核对的约束清单【必填，可为空】
- Diff 应落在 `csrc/batch_scheduler/strategy/continuous_batching.cpp` 的 `UpdateRunningRequests`；不得改 EDS backend `continue`、不得改切块准入。
- `infer_stage == kContext` 时不得调用 `NotifyStep()`。
- 不得在未结束的 decode 请求上跳过 `NotifyStep()`。
- 无 PD 范围：不要顺手改 `GroupRole::PREFILL` 那段提前 `NotifyStep`。
- `[design 补充]` Diff 不得改 `infer_request.cpp` 的 `NotifyStep`/`UpdateAfterInflightTaskFinished`，不得改 EDS `continuous_batching_backend.cpp` 的 `continue`。
- `[design 补充]` 须有单测：split-fuse 中间块 `UpdateRunningRequests` 后 `first_token_time_us==0`；未结束 decode 步后非 0。
