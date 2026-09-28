## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：2
- 关键结论数：3；待确认缺口数：1
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：组 batch / prefill / decode 归 `scheduler`，代码在 `csrc/batch_scheduler/`。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：EDS 后端 — 结论摘要：`ContinuousBatchingBackend` 扫 `decoding_reqs` / `prefilling_reqs`。未写 `slot_occupancy_num`，也未写在飞 decode 被跳过时 compressor slot 仍占着。
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：build-ahead / fast-path — 结论摘要：build-ahead 与慢路径是执行器两条路径；未写调度侧跳过 inflight decode 与 slot 池的关系。

## B. 关键结论（供 go 编码遵守）
- 只在 `ProcessPrefillingQueue` 挡还没有 KV 的新 prefill。满了 `continue`，不要 `break`。
- 名额要算上未停的 `decoding_reqs`，以及 `prefilling_reqs` 里已有 KV 的续块。不要只看格子里的 `running_reqs` 或 `slot_occupancy_num`。
- 不改 decode 的 inflight `continue`，不改 `IsDpBatchFull`，不改空格子播种。上限用现有 `max_batch_size`。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- wiki 未写 compressor 池容量公式 — 假设：本次 PP=1，池子等于 `max_batch_size`（128）— 影响：若 `max_pp_batch_num>1`，按 128 会偏早拒绝新 prefill

## D. 供 review 核对的约束清单
- Diff 只加新 prefill 进格子前的人数检查，以及成功加入后的计数。
- 续块（已有 KV）和 decode 仍能进格子。
- 不得改 `ProcessDecodingQueue` 里 inflight 的 `continue`，不得改 `IsDpBatchFull`。
