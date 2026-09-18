## 0. Summary Card【必读】
- 检索是否命中：是；高相关来源数：7（5 篇 ai_docs + 维护设计文档和当前代码/提交历史）
- 关键结论数：11；待确认缺口数：1
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分唯一来源 — 结论摘要：模型适配归 `models`，KV、调度和 IPC/TP 分别跨 `cache_manager`、`scheduler`、`distributed`。
- `ai_docs/code_wiki/5.2. 采样算法与投机解码.md` — 相关原因：描述 Draft 生成、Target 验证与接受链路 — 结论摘要：草稿必须按接受前缀过滤，命中率已有统一指标，投机解码会关闭 build-ahead。
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — 相关原因：描述 allocator 与 cache layout 契约 — 结论摘要：模型布局决定 K/V 偏移，engine/executor 分配器须经统一管理器保持 ID 与物理映射一致。
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：描述模型和 attention_meta 适配路径 — 结论摘要：模型配置、forward、attention 元数据和 cache layout 必须作为同一适配链路注入。
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：描述 Flash/Paged Attention 的分层落点 — 结论摘要：上层 modules/layers 组织语义，NVIDIA kernels wrapper 负责 FA3 等硬件接口差异。
- `[design 补充] docs/design/speculative_decoding/kimi-k2-6-eagle3.md` — 相关原因：维护现有实现的设计契约、验证边界和关键实施约束 — 结论摘要：完整范围是 checkpoint、Target hidden、Draft 编排、双 KV 池、paged FA3、E4M3 和 workspace；同时记录复合 KV block、FP8 stride 和 workspace 生命周期约束。
- `[design 补充] 当前分支 6d259e63/476a46eb/9b1e56bd` — 相关原因：正式代码投影基线 — 结论摘要：依次统一 speculative KV 预算和双向兼容性、完成 Eagle3 全链路、关闭验证发现；Kimi 多模态插件已从 Eagle3 提交历史中剥离。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 复用现有投机解码的候选验证和命中统计语义，不另建客户端协议或独立接受规则。
- Eagle3 同时跨模型 forward、attention_meta、cache layout 和 allocator，设计阶段必须沿整条数据链检查，不能只定位 Draft 模型文件。
- Target MLA 与 Draft MHA 的物理布局不同；共享逻辑 block ID 时必须保持 engine/executor 两侧数量和基址关系一致。
- FA3 差异应收敛在 NVIDIA attention wrapper 边界，上层继续消费统一的 paged 元数据。
- 投机解码与 build-ahead 存在既有互斥条件，性能比较必须记录实际启用/禁用状态。
- `[design 补充]` checkpoint 发现与运行开关分离：缺失/非 Eagle3 Draft 静默 Target-only，已识别但不兼容的 Eagle3 必须启动失败。
- `[design 补充]` Draft 权重和执行逻辑层号保持 61，双池中的物理 cache 层号固定为 0；两种层号不能混用。
- `[design 补充]` Eagle3 的共享 aux/chain hidden 要求采样节点串行 Target->Draft，且所有退出路径都必须恢复请求状态、清理 gather builder 并通知 waiter。
- `[design 补充]` 当前 `MtpStateGuard` 只保存 forwarding/KV/prefix/draft-num 四项，未覆盖 Eagle3 临时改写的 `sampling_token_num`；`ai-go` 必须补齐并验证共享 guard 对 MTP/DSpark 的影响。
- `[design 补充]` 调度必须独立聚合 `extra_kv_tokens`，不能用包含非 KV 工作量的 `workload_multiplier` 替代；V1、EDS 和 global cache hook 口径相同。
- `[design 补充]` paged FA3 只在 Draft、page size 64、SM90-99、RoPE 和动态接口齐备时启用；E4M3 Q 使用独立连续 workspace，E5M2 不在支持范围。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- 线上 SGLang 版本、镜像和比较值尚未提供 — 处置：最终验收前由需求方补齐且采用相同硬件、模型和请求口径 — 影响：当前只能定义比较方法，不能给出数值结论；不阻塞设计或实现。

## D. 供 review 核对的约束清单【必填，可为空】
- Eagle3 关闭或 checkpoint 缺失时保持 Target-only 与现有 API 行为。
- Eagle3 与其它 Draft 机制互斥，冲突配置在启动期失败。
- Draft token 仅在 Target 验证后返回，异常路径恢复临时请求状态。
- Target/Draft KV 池物理独立、逻辑 ID 和生命周期一致。
- 对外仅支持 `auto` 与 `fp8_e4m3`，不得将 E5M2 视为 Eagle3 已支持组合。
- Draft 的逻辑执行层 61 与物理 cache 层 0 必须同时保留，不能通过改层号简化寻址。
- engine/executor 的 Draft allocator IPC 必须同版本部署，两个 pool 的 block 数和 base ID 必须一致。
- Eagle3 独占 speculative decoder，且采样节点的 Target/Draft 共享 hidden 执行必须串行。
- Draft 正常和异常退出都必须恢复 `sampling_token_num`；不能只依赖当前四字段 `MtpStateGuard`。
- T03/T04 需覆盖 GSM8K 与两组 32K-128K 数据集；T05 只要求完整同口径比较记录，不预设数值门槛。
