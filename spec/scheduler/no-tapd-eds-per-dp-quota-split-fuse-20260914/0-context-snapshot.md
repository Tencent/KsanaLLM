## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（另有 pd_v2 `in_flight_admitted_` 低相关，未当修法）
- 关键结论数：6；待确认缺口数：1
- 最近一次更新阶段：design（`--redo` 2026-09-15，扩槽）

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 相关原因：EDS `IsRequestAcceptable` 与 `max_batch_size` — 结论摘要：依次校验整批人数、每 DP logits、per-DP 配额与全局 `max_step_token_num`；**未写**槽生命周期。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：双重校验 + 并发闸门 — 结论摘要：per-DP 是公平、全局是 kernel/显存。pd_v2 `in_flight_admitted_` 限制已准入未离场以免抽干 **KV**，不是 compressor 槽。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：`max_batch_size` 与 `split_fuse_token_num` 分列 — 结论摘要：无交叉约束。
- `ai_docs/code_wiki/5. 执行器与采样解码.md` — 相关原因：split-fuse 残留 — 结论摘要：只清 draft_tokens，不涉及 Alloc/Free。

## B. 关键结论（供 go 编码遵守）【必填】
- Token：`IsRequestAcceptable` per-DP 仅当 `per_dp<=limit` 才拒；判据用 `per_dp_step_token_num`；签名不改。
- 槽：对齐 Batch。`prefilling_reqs` 里 kv 非空的续块种进 `slot_occupancy_num`；续块准入不 Increase；decode 仍占 `max_batch_size`。不要第二本 slot_budget 账，不要 `max_batch*pp` cap。
- `[go 收窄]` holder = `kContext && !kv.empty()`。Count 只扫 `prefilling_reqs`。`GetRunningReqNum()==0` 时才重新种子。
- `[go 修复 r2]` **`IsEdsSplitFuseSlotHolder` 只在 `AllocateRequestBlocks` 之前可信**。alloc 填 `kv_cache_blocks` 之后，新 prefill 与续块不可区分。`AddRunningReq` 不得就地判定，必须由调用方在 alloc 前求值后经 `consume_slot` 传入。
- `[go 修复 r2]` 槽门必须真的读 `slot_occupancy_num`。只记账不设门 = 零效果：`GetRunningReqNum()` 是本步 forward 人数，chunk 退回 waiting 后归零，挡不住「已 Alloc 未 Free」的 req_id 累积。
- 不改 Batch / 池 Init / retire Free / ModelPerf / `AddInferRequests` / balancer 构造签名。`dp>=3` 公平上界不修。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- EDS 续块队列是 `prefilling_reqs` — `[design 补充]` 已确认；Count 扫全部 row×dp 的 `prefilling_reqs`。默认 EDS 请求在 row 0，空行 count 为 0。
- 槽占用代理 kv 非空 — `[go 收窄]` 与 Batch 相同，不再用 offset。

## D. 供 review 核对的约束清单【必填】
- Diff 不得改 Batch `holds_batch_slot` / 池 Init / `RetireChunkedReqs` 的 Free 语义。
- Token 豁免仍只用 `per_dp_step_token_num`；空 DP 与 `dp_num==1` 满额不得回退。
- decode 不得因 kv 非空而跳过占用计数；续块 `AddRunningReq` 不得 `++slot_occupancy_num`。
- GPU 门 `GetRunningReqNum()>=max_batch_size` 对续块仍拒绝。
- **`IsRequestAcceptable` 里必须存在读 `batch.slot_occupancy_num` 的拒绝分支**（只加计数器不加门是本单最容易复现的失效方式）。
- **`consume_slot` 在 backend 两条路径里都取自 `AllocateRequestBlocks` 之前**；`AddRunningReq` 内部不得出现 `IsEdsSplitFuseSlotHolder`。
- `RemoveRunningReq` 按 `consumed_slot` 回退名额，且不得减掉播种量。
- 单测 E1–E8 + S1、S1b、S2、S3、S3b、S4、S4b、S4c、S5、S6。
- `UpdateAfterAsyncTaskFinished` 只搬队列。
