## 0. Summary Card【必读】

- 检索是否命中：是；命中文档数：6
- 关键结论数：6；待确认缺口数：3
- 最近一次更新阶段：review reconcile（删除 NVSHMEM 交付范围，对齐 host handoff 与结束步死锁修复）

## A. 检索到的相关文档【clarify 起草，design 补充】

- `ai_docs/code_wiki/4. 批量调度与动态Batching.md` — 描述 ScheduleOutput、EDS 与 pipeline depth；其中 build-ahead 细节部分已滞后。
- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 给出请求队列与 ScheduleOutput 快照调用链；可复用其 launch/inflight 约束。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 记录旧 PpBatchDistributor 固定分桶语义；本需求保留为兼容开关而非默认路径。
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 描述 ModelInput 双 slot、采样与结果回流；“仅 PP=1/DEFAULT”边界已滞后。
- `ai_docs/code_wiki/7.1. 集群建簇与通道.md` — 确认 PP hidden payload 由 DistributedDataCoordinator/NcclDataChannel 承载。
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 确认 P 是流水线 stage 数，不能与 TP/DP/EP world size 混用。

## B. 关键结论（供 go 编码遵守）

- `multi_batch_id` 在默认 EDS 路径只表示物理执行 slot；请求资格由 logical step 与 inflight generation 状态决定。
- ScheduleOutput launch 必须冻结竞争字段，并携带 placeholder 到真实 source schedule 的精确依赖。
- P=1 sampled token 使用本地 device ring；P>1 **只**使用紧凑 host handoff。NVSHMEM / device put+signal token 通路已从本需求删除，不是 host 的“fallback”，也不是验收项。hidden payload 继续走 NCCL。
- 末 stage 下一拍 hidden recv：先同步上一拍主计算流；仅当上一拍产出 sampled-token 时再等 feedback publish。中间 chunk 无 token 时不额外等 publish。Sampling(N+1) 另经 drain waiter 等 postprocess。中间 stage 用 `hidden_recv_waiter` 把 NCCL recv 推迟到 execute。
- A1 decode 可用 placeholder；不得再 launch 依赖即将 `max_new_tokens`/`max_token_len` 结束之 inflight 的一步。任何已采样 token（含结束步）必须能被 host handoff 冲刷出去。
- build-ahead 生命周期必须覆盖 KV/prefix/SWA block、ModelInput slot、sampling buffer 的复用边界。没有 NVSHMEM persistent token table。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）

- host token handoff 的尾延迟 — 当前没有硬性 P99 门槛 — 影响 build-ahead 的最终性能判定。
- P=4 中间 stage 的 NCCL communicator 排队行为 — 假设 execute 本地 ready 后再 `ncclRecv` 足以避免未匹配 recv；send/recv 仍是既有双线程 — 影响通用 PP 正确性。
- 性能通过阈值 — 当前只要求完整对比而未定义硬性 P99/吞吐门槛 — 影响最终是否判定性能验收通过。

## D. 供 review 核对的约束清单

- `max_pp_batch_num` 未显式配置时 `M=P+bool`；显式值覆盖 schedule plan 数量。该字段不表示 GPU ModelInput 数量，Executor 仍固定双 slot；无 `P==2` 特判、无 `A>1` 状态或配置。
- bucket 默认关闭且与 build-ahead gate 互斥：冲突时关 FastPath，进程继续，bucket 生效。A0/A1 默认均使用全局请求队列。
- 非首 stage 不提前投递未匹配 NCCL recv。BA 与 bucket 启动互斥：BA/全局队列在途 ScheduleResult 为 `M`；ModelInput 仅 BA 下固定双 slot。bucket 的 `kMaxPipelineDepth=2` 只作用于 B5，不影响 BA。
- P>1 **只有** host compact token handoff；不得接线 NVSHMEM device token 通路，也不得把 host 写成 NVSHMEM 失败后的静默 fallback。
- 结束步必须发布/冲刷 handoff token；不得对即将结束的 inflight 再 launch 依赖它的 build-ahead decode。
- speculative/MTP/PTP/PD 等未验证组合保持 gate；Qwen3 MoE lm_head 仅末 stage。
- 回归工具逐 case 运行，固定 workload trace/hash，并分别记录 dev/master commit 与动态库来源。
