# 0-context-snapshot — forwarding_tokens 增量传输

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（另有 2 篇低相关度未列出）
- 关键结论数：3；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/3.2. 请求主链路与上下文.md` — 相关原因：`InferRequestSerializationSnapshot` 竞态背景与 `SerializeScheduleOutput` 按 `patch_transfer` 分流 — 结论摘要：序列化必须优先读 launch 时刻快照而非 live 字段，规避 max_depth>1 时 schedule N+1 污染 step N 数据
- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 相关原因：`running_req_patches`（InferRequestPatch）增量补丁定位与快照统一路径 — 结论摘要：full/patch 双路径并存，patch 序列化在 ScheduleProcessor 锁内执行
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — 相关原因：InferRequest 字段跨端可见的五处同步约束 — 结论摘要：新增字段须同步 ExecutorInferRequest / InferRequestPatch / schedule_output.cpp（serialize+deserialize+patch 填充）/ executor_request_manager.cpp / model_builder.cpp 五处，缺一环断裂
- `ai_docs/code_wiki/5. 执行器与采样解码.md` — 相关原因：forwarding_tokens 的增长机制 — 结论摘要：MTP/DSpark 每步向 `forwarding_tokens` 追加新 token，这是全量传输量线性增长的根因
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：executor 侧 forwarding_tokens 消费方式 — 结论摘要：build-ahead 开启时 forwarding_tokens 深拷贝隔离，慢路径用 shared_ptr 别名共享

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- patch 序列化字段必须优先读 `req_serialization_snapshots`（launch 时刻快照），禁止读 live `req->*` 字段（max_depth=2 竞态），参见 ai_docs 3.2 / 4.1
- 涉及 InferRequest 新字段（如 `forwarding_tokens_synced_num`）走五处同步链路（见 §A 第三条，ai_docs 6.1）；`forwarding_tokens_offset` 语义变更需收发两端 lockstep 修改
- `forwarding_tokens` 随生成/MTP/DSpark 逐步追加、draft 拒绝时会收缩（ai_docs 5），增量 offset 必须以 `kv_cached_token_num` 钳制，从安全前缀重发

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- world_size>1 时同一 ScheduleOutput 被双路径序列化（本地 dispatch + 分布式发送）的行为 — 假设：序列化必须幂等，同步状态推进（synced_num）只能发生一次 — 影响：若假设错，多卡下第二次序列化 delta 为空、executor 数据缺失（已由 commit e731af2d 以 `SnapshotTransferState` 修复并加幂等单测覆盖）
- IPC 传输量/序列化耗时的基线与收益 benchmark — 假设：全量→增量可降低每步序列化字节数与调度锁持有时间 — 影响：perf 收益无法量化验证，目标指标维持 [待定]

## D. 供 review 核对的约束清单【必填，可为空】
- `SnapshotTransferState` 须在 `SerializeScheduleOutput` 之前恰好调用一次（HandleSchedule 内）：漏调则 patches 未生成，重复调用会重复推进 synced_num
- `SerializeScheduleOutput` 必须幂等：patches 快照后不可变、无锁序列化；full 路径序列化仍需持锁
- `forwarding_tokens_offset==0` 语义为全量替换；offset>0 时 executor 侧 resize 后将 delta 拷贝到 offset 起始位置
- `safe_tokens_synced = min(synced_num, kv_cached_token_num, forwarding_tokens.size())`，draft 拒绝收缩时从安全前缀重发
- `kv_cache_blocks`/`swa_kv_cache_blocks` 维持全量传输，不得套用增量；`sampling_result` 新线格式（GenerationResult 编码）收发两端序列化/反序列化顺序一致
