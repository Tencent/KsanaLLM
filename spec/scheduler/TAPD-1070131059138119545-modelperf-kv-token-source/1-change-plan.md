### A. 问题分析与方案总述【必填】
- 问题分析：`ModelPerfBackend::LoadConfig()` 当前只解析 `token_seed` 等旧字段，`StartPerf()` 在构造请求时总是调用 `GenerateTokens()`，因此没有文件 token 的一次性校验/缓存层。`Schedule()` 的首轮路径在 `AllocateKvBlocksForReq()` 后直接将 `kv_cached_token_num` 设为 prefix，并把 query workload 加入 `PlanningBatch`；这只建立了逻辑长度，没有让 prefix token 经过 executor forward。现有 `round_idx_`、`needs_reset_` 和 profiler 标记只描述 warmup/stat 轮，直接复用会把 prefix chunk 计入轮数、指标或 profiler 窗。配置快照也只写旧字段，无法复现新 token 来源与 KV 开关。
- 方案总体思路：在 ModelPerf backend 内增加一次性配置/文件预读与按 batch 映射的请求 token 缓存，并让实际构造请求复用同一映射算法；对请求状态增加独立的 prefix 准备阶段/进度和完成后的 query 快照。首轮调度先分配块，再按调度器现有 `max_step_token_num`/chunked prefill 规则推进 prefix forward，收到执行回流后继续下一 chunk，全部完成后才进入原有 warmup/stat 状态机。prefix 阶段不设置 profile metrics、不推进 `round_idx_`，而 query 阶段继续复用现有多轮恢复路径。这样改动边界集中在 ModelPerf backend，不改变 cache manager 公共接口或普通 serving；配置默认值和 `GenerateTokens()` 保留旧路径，降低默认行为回归风险。

### B. 代码定位【必填】
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h` — 在 `ModelPerfConfig` 增加 `generate_input_token_kv_cache`、`input_token_generator`、`input_token_file`；在 `PerfReqState` 增加请求 token/prefix 准备进度、准备态和 query 快照所需字段；为文件预读/映射、prefix chunk 调度与完成切换增加 private helper 声明 — 涉及接口：`ModelPerfBackend::LoadConfig()`、`StartPerf()`、`Schedule()`、`UpdateWithGenerationResult()`、`WriteEffectiveConfigSnapshot()`。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp` — 在 `LoadConfig()` 解析并严格校验两个新字段；按 cwd 打开 `input_token_file`，忽略空行，校验每个实际会构造请求的映射行的十进制非负 token、`token_id < vocab_size_` 和长度，且在 `AddInferRequest()` 前完成全部 batch 预校验；在 `StartPerf()` 按 `dp_batches -> requests -> req_num` 给每个请求保存恰好 `input_token_len + query_token_num` 个 token，每个 batch 重置行游标，跳过的 batch 不消费行；`WriteEffectiveConfigSnapshot()` 追加生效字段但只保留路径 — 涉及函数：`ComputeBatchQueryTokenSum()`、`LoadConfig()`、`WriteEffectiveConfigSnapshot()`、`StartPerf()`。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp` — 将 `Schedule()` 首轮拆为 KV 分配、prefix 准备和 query 测量三个条件明确的阶段；prefix 准备 workload 的 `prefill_start_offset` 从已完成 prefix 长度开始、`prefill_token_num` 不超过既有单步预算，完成回流后才登记 prefix 快照并加入 query running set；`UpdateWithGenerationResult()` 对 prefix 回流只清理 inflight/更新 cache，不收集 stat、不递增 `round_idx_`，对 prefix 分配或 forward 失败沿整次 run 失败路径唤醒并停止全部请求 — 涉及函数：`AllocateKvBlocksForReq()`、`Schedule()`、`UpdateWithGenerationResult()`、`EmitStopForAllPerfReqs()`。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_token_utils.h` — 保持 `GenerateTokens()` 的 xorshift32 算法和黄金向量不变；仅在实现需要纯 token 行解析/校验单元测试时抽取无状态辅助函数，不引入新的 auto 算法或文件格式。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend_test.cpp` — 增加配置缺省/非法字段、文件行解析与空行、每 batch 游标重置、循环/截断、预校验阻止提交和 vocab 越界测试；增加 prefix 开关关闭、短 prefix 单次 forward、长 prefix 多 chunk、完成后进入 warmup/stat 且不计 profiler/指标的状态机测试；保留并更新现有 `PerfReqState` 构造与 auto 黄金向量测试以覆盖默认兼容。
- `docs/design/perf/model-perf-spec.md` — 实现阶段同步已确认契约：file 行游标改为每个 batch 重置，并将 token 取值校验改为启动前要求 `[0, vocab_size)`；补充与实现一致的 prefix 准备态/预校验说明。该文件是 ai-go 的文档同步改动点，本阶段不直接修改业务文档。

### C. 调用链影响【必填】
- `ModelPerfBackend::StartPerf()` (`csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp`) — 调用方：`InferenceEngine::Start()` 在 `csrc/engine/inference_engine.cpp:991-1003`；它负责按 batch 构造请求并在 `Wait()` 返回后推进下一 batch，因此预校验必须在首次 `AddInferRequest()` 前完成，prefix 失败必须让 waiter 返回后以非 0 失败。
- `ModelPerfBackend::Schedule()` / `UpdateWithGenerationResult()` — 调用方：`EventDrivenScheduleProcessor` 的 schedule/update 主循环；`Schedule()` 产出的 `PlanningBatch` 经 `event_driven_schedule_processor.cpp:1269-1307` 组装为 `ScheduleOutput`，`running_reqs`、workload 和 `kv_cached_token_num` 必须属于同一 prefix chunk 或 query chunk 快照。
- `ScheduleOutput::model_perf_capture_start/stop` — 下游调用方：`event_driven_schedule_processor.cpp:1288-1291` 转发，`executor/model_runner.cpp:337-353` 在真实 `Forward()` 前后执行 profiler Start/Stop；prefix 准备态不得设置这些标记，query 首轮/末轮仍遵循原 profiler 窗契约。
- `PlanningBatch::AddRunningReq()` (`csrc/batch_scheduler/event_driven_scheduler/event_driven_state.h:152-160`) — 被 `ModelPerfBackend::Schedule()` 调用并按 `GetPlanningQueryLen()` 累加单步 token；prefix chunk 只应按实际本 chunk workload 计费，不能把 `prefill_start_offset` 或已完成 prefix 重复计入预算。
- `CacheManagerInterface::GetRequestPrefixBlockNumber()` / `AllocateRequestBlocks()` / `UpdateRequestTokens()` — 调用方仍限于 `ModelPerfBackend` 的分配及每轮回流路径；不改公共接口，prefix forward 的 KV 内容由现有 executor/cache 更新链路产生，query 多轮仍恢复保存的 prefix 快照。

### D. 数据兼容
- 入口配置中缺少 `input_token_generator` 时按 `"auto"`，缺少 `generate_input_token_kv_cache` 时按 `false`，缺少 `input_token_file` 在 auto 模式忽略；因此旧配置继续使用原 xorshift32、逻辑 prefix 分配和既有 warmup/stat 轮。
- 生效配置快照新增上述字段及 `input_token_file` 路径字符串，不复制文件内容；旧快照没有这些字段不作为读取输入，结果 JSON schema、计时字段和 profiler 标记格式不变。
- `file` 模式的 token 序列只在请求构造前缓存一次，并在同一请求的 warmup/stat 轮复用；任何文件失败、非法 token、词表越界或实际映射行过短均在首个 batch 提交前失败，不产生部分结果。

### E. 测试要点【必填】
- T01（对应 clarification §G/T01）：新字段均缺省时，`StartPerf()` 仍走 `GenerateTokens()`，prefix 非零不新增 forward，现有 auto 黄金向量、多轮计数和结果结构保持不变；通过/不通过以单测断言判定。
- T02（对应 T02）：file 含 2 条有效行且一个 batch 展开 5 个请求时，请求 token 依次映射行 1、2、1、2、1，超长行只保留各请求的 `total_token_len` 前缀；通过/不通过以构造后的 `input_tokens` 断言判定。
- T03（对应 T03）：连续两个实际执行 batch 使用同一 file 时，两个 batch 的首个请求都映射文件第一条有效行；通过/不通过以两批构造 token 断言判定。
- T04（对应 T04）：文件含空行及空格/tab 分隔的十进制 token 时，空行不产生映射记录且其余行完整解析；通过/不通过以有效行数和 token 内容断言判定。
- T05（对应 T05）：文件缺失、无有效行、非整数、负数、`token_id >= vocab_size_`，以及 skip 规则后某实际映射行过短时，backend 构造失败且 `AddInferRequest()` 未被调用；通过/不通过以异常和零提交断言判定。
- T06（对应 T06）：`generate_input_token_kv_cache=false` 且 prefix 非零时，`Schedule()` 只登记既有 prefix 长度，不产生 prefix 准备 forward，首轮 workload 仍仅为 query；通过/不通过以调度事件和 workload 断言判定。
- T07（对应 T07）：开关为 true、prefix 非零且不超过单步预算时，首个 query warmup/stat 调度前恰好完成一次 prefix forward，prefix token 与 KV cached 长度一致，prefix 回流不进入 `current_stat_metrics_`；通过/不通过以状态转换、forward 次数和指标计数断言判定。
- T08（对应 T08）：开关为 true 且 prefix 超过单步预算时，按既有预算产生多个 prefix chunk，最后一个 chunk 完成后才进入 warmup/stat；任何 chunk 不超过预算，prefix 不触发 profiler Start/Stop；通过/不通过以每个 `PlanningBatch` workload、状态转换和 profiler 标志断言判定。
- 配置类型边界：非 bool 的 `generate_input_token_kv_cache`、非 string 的 generator/path、未知 generator 值均在 `LoadConfig()` 失败；通过/不通过以异常类型或错误消息断言判定。
- 失败回流：prefix KV 分配或 prefix forward 失败时，所有当前 perf 请求收到失败 stop 事件，`batch_waiter` 被唤醒且不会写入该 batch 的结果；通过/不通过以事件集合、waiter 和结果列表断言判定。

### F. 灰度回滚
- 灰度范围：功能仅在 ModelPerf 入口配置启用时生效，不改变普通 serving；默认配置相当于 `input_token_generator="auto"`、`generate_input_token_kv_cache=false`，可先仅开启 file 模式验证 token 来源，再单独开启 prefix KV 实算。
- 运行时回滚：删除两个新字段或显式恢复上述默认值即可回到旧 token/KV 行为；若 file 预校验或 prefix 实算失败，整次 ModelPerf run 失败，不允许降级为部分 batch 或普通 serving。
- 代码回滚：回退 backend 的新配置字段、文件缓存/校验、prefix 准备态和测试改动，保留既有 `GenerateTokens()`、KV 分配和 warmup/stat 状态机；不涉及 cache manager 公共接口迁移。

### G. 风险待办【必填】
- Prefix 准备态若仍被 `UpdateWithGenerationResult()` 的普通路径处理，可能递增 `round_idx_` 或写入 stat；必须用明确状态/阶段字段区分 prefix chunk 与 query 轮，并测试 warmup=0、stat=1 的边界。
- EDS 的 pipeline/异步回流可能在下一 chunk 前清理或改写 live workload；下发 `ScheduleOutput` 时要保证 forwarding tokens、cached token 数、workload 和 KV blocks 是同一 chunk 快照，必要时沿现有 request planning/remaining workload 双字段恢复。
- `GetRequestPrefixBlockNumber()` 可能命中已有 prefix cache；prefix 实算语义要求真实 token 计算且不得被缓存命中改写形状，需在实现时明确 ModelPerf 首轮注册/命中策略并由 sandbox 验证 KV 内容而非只看长度。
- 预校验映射若与 `StartPerf()` 构造循环的 batch、dp、request、req_num 顺序不共用 helper，skip batch 或多 requests 项会出现校验行与执行行错位；实现应让两处调用同一映射函数。
- 现有代码中 profiler 标记由 executor 消费且必须在同一执行线程 Start/Stop；prefix 阶段不能复用 query 轮标记，否则会把准备时间写入 nsys 窗。GPU/容器验证需覆盖 `capture_stat_range` 两种模式。
- 本次调研未发现需要扩大到普通 serving、cache manager 公共接口或额外子域的改动；若实现必须修改这些边界，规模将超出 clarify 预估，应回 `ai-clarify` 升档重做。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？能。改动是 C++ backend、header、token helper 和 gtest；可使用仓库既有构建目标编译相关 target 并运行 `model_perf_backend_test`。当前工作区未发现可直接复用的 `build*` 目录，因此本阶段未宣称已编译通过，ai-go 需按实际构建配置执行并记录结果。
- 是否涉及需要容器内才能验证的行为？是。prefix forward 的真实 KV 内容、长 prefix 的 GPU chunk 回流、异步 executor/EDS pipeline、OOM 失败回收及 nsys Start/Stop 窗需要模型、设备和运行时环境，不能仅靠编码环境单测证明。
- 建议的验证范围（增量单测目标）：`csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend_test.cpp` 中 token 解析/校验、默认兼容、file 映射、配置错误、prefix 状态机和 chunk 边界；同时编译 `model_perf_backend` 及其依赖的 EDS schedule output 目标。
- 是否预判需要集成测试：是 + 需求包含真实 executor forward、KV 内容和 profiler 窗边界；建议的自动化程度：配置/状态机部分可全自动，GPU prefix KV 与 profiler 产物需人工触发运行并人工判定结果。
