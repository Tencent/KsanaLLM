---
spec_version: "1"
spec_type: change
id: "no-tapd-eds-compressor-slot-holders-20260924"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: M
work_type: bugfix
---

> 复杂度：单子域 `scheduler`，只补新 prefill 进格子前的 slot 人数检查，定为 **M**。
> 来源：会话口述。用户确认：无 TAPD；`work_type=bugfix`；子域 `scheduler`。不并入 `no-tapd-eds-lookahead-join-guard-20260921`。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）
（次要动机：M=1 在上一拍还在飞时组下一格；主类型仍是新 prefill 在 compressor slot 已满时仍被放进格子）

### B. 目标（goal）
修 **PP=1、fast-path token 交接未开时，EDS 在 decode 还在飞的情况下仍放入新 prefill，打满 compressor slot**。

- **实际**：`95e52c5a` 上同一条 inf、1215、`max_new_tokens=256` 能跑完。日志里 `decoding_reqs=128, running_reqs=128`，随后 `batch is full`，后面的 prefill 不再看。`6cb2db53` 上同一条压测大约 154 秒后 executor 退出：`CompressorSlotResource: free_slot pool exhausted (in-flight=128)`。客户端 `TransferEncodingError` 是进程先死、流被掐断。崩之前 decode 队列已有 111 人，格子里只有 24 人，有一拍是 0；`running_req_num` / `slot_occupancy_num` 是 4 或 63。8192 的块因 token 放不下被跳过，更小的新 prefill 仍能进。
- **原因**：`8e55dd9c` 在 decode 进格子前，人还在飞且 fast-path 交接没开就 `continue`。人不进格子，`slot_occupancy_num` 不加。slot 从第一次 prefill 占到整条请求结束。空格子重数只扫 prefill 续块，不扫 `decoding_reqs`。人数门和这本账都只看格子，4 和 63 都不到 128。`6cb2db53` 又允许 M=1 在上一拍还在 GPU 上时组下一格；这一格先发不出去，回包清掉 inflight 后再补 decode 并发射，新 prefill 已经在里面，再 `Alloc` 就是第 129 个。
- **期望**：已经拿着 compressor slot 的 decode 和已有 KV 的续块要算进名额。名额到 `max_batch_size`（本次配置 128）时，还没有 KV 的新 prefill 不再进格子。续块和 decode 仍能进，它们不再要一个新 slot。回包后 decode 仍补进同一格再发射。
- **修复目标**：在 `ProcessPrefillingQueue` 开头数一次「未 stop / 未 abort 的 `decoding_reqs` + `prefilling_reqs` 里已有 KV 的续块」。只对 `consume_slot == true` 的新 prefill 做比较，满了 `continue`，不要 `break`。成功 `AddRunningReq` 之后这个数再加 1。不改 decode 的 inflight `continue`，不改 `IsDpBatchFull`，不改空格子时对 prefill 续块的播种。
- **范围外**：重开 fast-path 交接；把在飞的 decode 重新塞回格子来占人数；改 compressor `Alloc` / `Free`；改 M>1 的池容量公式（池子是 `max_batch_size * max_pp_batch_num`，本次只按 PP=1 的 `max_batch_size`）。

**结论：新 prefill 进格子前，格子外已经占着 compressor slot 的 decode 和续块必须算进名额；满 128 就不再放新请求。**

现场依据：
- 现象摘要：executor 断言 `CompressorSlotResource: free_slot pool exhausted (in-flight=128)`，服务进程退出。必现于这条压测。
- 触发条件：`6cb2db53`（`fix/eds-lookahead-join-guard` 合入当时的 master），PP=1，fast-path token 交接未开，inf、1215、`max_new_tokens=256`。对照能跑完的版本是 `95e52c5a`。服务起来约 154 秒后崩（约 2026-09-24 10:39:55）。
- 现场材料：`/usr/local/trpc/log/ksana_log/ksana_llm_engine.log` 与 executor 日志。关键行：`ProcessDecodingQueue: decoding_reqs=111, running_reqs=24` 与 `running_reqs=0`；`running_req_num=4, slot_occupancy_num=4`；`Skip decoding ... running_req_num=63, slot_occupancy_num=63, batch_running_step_token=12283`；`Skip prefilling ... req_step_token_num=4631`。旧版对照：`decoding_reqs=128, running_reqs=128` 后 `batch is full`，无 `slot_occupancy_num`，无 `free_slot pool exhausted`。[待定] Venus / Pod / 任务实例号。
- 与已知模式的关系：`ai_docs` 写了 EDS 用 `ContinuousBatchingBackend`，以及 build-ahead / fast-path 交接。**未见**「在飞 decode 不进格子时，compressor slot 仍占着、新 prefill 仍可进」的条目。
