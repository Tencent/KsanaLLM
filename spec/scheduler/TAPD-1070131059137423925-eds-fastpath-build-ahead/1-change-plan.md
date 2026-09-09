### A. 问题分析与方案总述【必填】

- 问题分析：当前主链把 PP pipeline slot、请求归属 bucket 与 Executor build-ahead 深度混为同一维度。固定分桶会阻止 split-fuse/不同长度请求按真实可运行状态跨拍组合；而 P>1 若在末 stage 尚未完成本拍 forward/sampling 时提前 post NCCL recv，会让等待 kernel 抢占 SM 或形成 communicator 顺序死锁。ModelInput 若仍等 sampled token 后才形成，则 build-ahead 又退化成仅提前 PL/SO，拿不到关键路径收益。
- 方案总体思路：把三个概念拆清但不新增通用抽象。`P` 只表示实际 PP stage 数；未配置 `max_pp_batch_num` 时，一个 bool 产生 `M=P`/`P+1`，显式值则覆盖 schedule plan 数量。默认 EDS 以全局请求队列 + logical eligibility 选择真实请求，旧 bucket 只作显式兼容路径。Executor 使用现有双 ModelInput slot，不随 `M` 增加；首 stage 可提前准备 placeholder，非首 stage JIT 准备下一拍 MM。**P>1 sampled token 只走紧凑 host handoff**；不实现、不接线 `nvshmem_pp_fastpath` / device put+signal / `device_build_ahead_token_handoff`。NCCL hidden recv 仅在 execute 本地 ready 后由 `hidden_recv_waiter` 开放。改动按阶段拆分为可独立回退的提交落地，并按单 case 验证矩阵覆盖 P=1/2/4。

### B. 代码定位【必填】

#### Phase 1：P=1 build-ahead 与资源生命周期

- `csrc/configure/schedule_config_parser.cpp` — `ScheduleConfigParser::SetPipelineConfig` 默认由 pipeline `world_size` 与 build-ahead bool 派生 `max_pp_batch_num`；YAML 显式值覆盖自动推导。
- `csrc/runtime/fast_path_controller.cpp` — `FastPathController::InitializeAtStartup` 集中判定 build-ahead gate；与 bucket 冲突时 `MarkDisabled` 关 FastPath，进程继续，不把失败散落到执行热路径。
- `csrc/runtime/schedule_output.*`、`csrc/runtime/infer_request.*` — `LaunchScheduleOutput`/inflight task 保存 placeholder source 与冻结序列化字段。
- `csrc/cache_manager/prefix_cache_manager.*` — merge source FA/SWA block 挂入既有 inflight 生命周期延迟回收。
- `csrc/executor/model_input.cpp`、`csrc/models/common/common_model.cpp` — P=1 本地 ring/placeholder 回填与双 slot 输入。

#### Phase 2：默认非分桶 EDS 流水线

- `csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.cpp` — `RunScheduleForBatches` 使用 global queue、logical step、physical slot inflight，在途 ScheduleResult 上限为 `max_pp_batch_num_`（`M`）。`RunBucketedSchedule` 仅在 bucket 开启且 BA 已被启动 gate 关掉时进入；其 `kMaxPipelineDepth=2` 不作用于 build-ahead。
- `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp` — `ProcessDecodingQueue` 检查 pending generation、next eligible step、inflight 深度与即将结束的 decode（`max_new_tokens` / `max_token_len`）；split-fuse 中间 chunk 可逐 logical step 调度。generation 回流时 `HasInflightTask()` 则 `defer_merged_block_recycle`。
- `csrc/runtime/fast_path_controller.cpp` — `pp_multibatch_wb_strategy.enable` 与 build-ahead 明确互斥。
- `csrc/engine/inference_engine.cpp` — 仅显式 bucket 开关时构造 `PpBatchDistributor`，默认不提前分配请求。

#### Phase 3：Qwen3 MoE PP 权重修复

- `csrc/models/qwen3_moe/qwen3_moe_weight_loader.cpp` — `LoadWeightsFromFile`/registry 只在 standalone 或 `IsDistributedLastWorker()` 处理 `lm_head`。

#### Phase 4：任意 P>1 build-ahead

- `csrc/executor/model_runner.cpp` — `HandlePreprocess` 提前构造 ModelInput/MM；`HandleExecute` 按本地 ready、token source、hidden 前驱顺序启动 forward/sampling。
- `csrc/executor/model_runner_build_ahead.cpp` — 内聚 `OpenHiddenRecvGate`、`PrepareBuildAheadToken`、双 slot 释放与本地 ring 等 build-ahead 细节，避免拉长主体流水线。
- `csrc/executor/model_sampler.*`、`csrc/samplers/sampler.*` — 将 `LaunchSampling` 与 `FinalizeSampling` 分离，device sampling/D2H 可与 host finalize 解耦。
- `csrc/runtime/hidden_unit_buffer_pool.*` — 保持既有 NCCL payload 通道，仅为 recv meta 增加本地 waiter，避免未匹配 recv 提前占用通信资源。
- `csrc/engine/model_driver.*`、`csrc/ipc/functions/dispatch_schdule_output.*`、`csrc/runtime/sampling_output.*` — 用 source `schedule_id` 精确关联紧凑 host token，从普通 schedule 队列分流到 `token_handoff_queue_`；full sampling 路径只发送已有后继依赖的 token；无依赖的提前 token 随源结果清理。
- **不改** `csrc/distributed/nvidia/nccl_data_channel.*` 的通信协议，不新增 `nvshmem_pp_fastpath.*` 或 device token table。

#### Phase 5：结束步 host handoff 死锁修复

- `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp` — 跳过依赖即将 `max_new_tokens`/`max_token_len` 结束之 inflight 的 build-ahead launch。
- `csrc/executor/model_runner.cpp` — 末 stage 对任意非空 `sampling_result_tokens` 发布 compact token（含 EOS / 结束步），不再要求 `size==1`。
- `csrc/engine/model_driver.cpp` — 依赖已注册或 inflight>1 时补发 fallback handoff；无后继依赖的提前 token 不发送，并随源调度结果清理。

#### 验证方式

- 按 P=1/2/4 的 case matrix 在验证环境逐 case 构建、启动、压测并记录结果。

### C. 调用链影响【必填】

- `ScheduleConfigParser::SetPipelineConfig` — 调用方：引擎解析 pipeline topology；结果由 EDS processor、FastPathController、ModelRunner 共同消费。
- `EventDrivenScheduleProcessor::RunScheduleForBatches` — 调用方：`AsyncSchedulerLoop` 对 AddRequest/GetScheduleResult/GenerationResult 事件推进；产出经 `TryBuildAndLaunchScheduleResult` 进入 ModelDriver。
- `ScheduleOutput::LaunchScheduleOutput` — 调用方：EDS/默认 scheduler launch；其 dependency 由 IPC 序列化后在首 stage `PrepareBuildAheadToken` 消费。
- `ModelRunner::HandlePreprocess` — 调用方：preprocess worker；产出 `NewModelInput` 给 execute worker和 hidden recv waiter。
- `ModelRunner::HandleExecute` — 调用方：execute worker；依次调用 `OpenHiddenRecvGate`、`PrepareBuildAheadToken`、`ExecutorRuntime::Forward` 与 `ModelSampler::LaunchSampling`。
- `HiddenUnitBufferPool::ProcessBufferRecvLoop` — 调用方：recv worker；先等待 ModelRunner 开放本地 waiter，再按原接口进入 `DistributedDataCoordinator`/`NcclDataChannel`。
- `ModelSampler::{LaunchSampling,FinalizeSampling}` — 调用方：build-ahead execute/postprocess 两阶段；慢路径 `Sampling` wrapper 保持原调用契约。
- `Qwen3MoeWeightLoader` lm_head 分支 — 调用方：模型 load/process registry；必须与 GlobalContext 的 standalone/last-worker 角色一致。

### D. 数据兼容

- 新 YAML `enable_executor_build_ahead` 默认 false；旧配置不写新字段时保持原行为。
- `pp_multibatch_wb_strategy.enable` 默认 false；已有显式 true 配置继续走旧分桶，但不能与 build-ahead 同启。
- ScheduleOutput IPC 增加 build-ahead dependency 与 compact token 数据；发送端/接收端必须来自同一构建版本，不承诺跨版本二进制兼容。

### E. 测试要点【必填】

- T01 → `schedule_config_parser_test`、`fast_path_controller_test`：P=1/2/4 自动派生 M、显式值覆盖；bucket 冲突时 FastPath 关闭、进程继续；P>1 gate 不写死。
- T02 → `event_driven_schedule_processor_test`、`infer_request_test`、本地 DES：单请求/64+泊松请求、chunk=64/256、P=1/2/4、乱序 feedback；断言请求集合、logical eligibility、slot 复用与无空 batch。
- T03 → 验证矩阵：P=1 三组 × rps 1/2/3，每 case ≥384 LongBench 请求；断言 HTTP 成功数=请求数、无 executor 错误，并输出 TTFT/TPOT mean/P50/P90/P99 与吞吐。
- T04 → 验证矩阵：P=2 四组 × rps 2/4/6；除正确性外检查 warmup、空 forward、illegal access、死锁与 host handoff 日志。
- T05 → 验证矩阵：P=4 四组 × rps 4/8/12；重点检查所有中间 stage 的 recv/send/recv 顺序和 schedule_id 配对。
- T06 → `prefix_cache_manager_test`、`executor_infer_request_test`、`replace_last_token_test`：页边界、FA/SWA delayed recycle、placeholder token/block ID 与 frozen request。
- T07 → Qwen3 MoE weight loader/模型 warmup：非末 stage 不加载 lm_head，末 stage 正常采样。
- 每个 integration case 保存：`metadata.json`、rendered YAML、workload hash、各 rank server log、per-request JSONL、summary JSON；禁止用历史结果替代新分支结果。

### F. 灰度回滚

- Phase 5/4：关闭 `enable_executor_build_ahead` 并取消 `max_pp_batch_num` 显式覆盖，回到自动 `M=P` 与原 Executor 路径。无 NVSHMEM 开关可关。
- Phase 2：关闭 build-ahead 后可显式设置 `pp_multibatch_wb_strategy.enable=true` 回到旧 bucket 算法。
- 提交级按 Phase 5→4→3→2→1 逆序 revert；五提交必须能独立定位回归来源。

### G. 风险待办【必填】

- TAPD MCP 凭证在当前本机不可用，需求状态重开与 clarify+design 全文同步仍待 tmux dev 或人工凭证完成。
- P=4 尚无真实 GPU 验证；中间 stage 的共享 NCCL communicator 上 send/recv 仍是既有双线程，build-ahead 只把 recv 推迟到 execute ready。这是最高风险点。
- 未定义硬性性能通过线；回归验证需产出可比数据，但 P99 是否接受需测试后由负责人确认。不以 NVSHMEM 路径作为性能对照。
- abort/stop 掉仍被 head `PrepareBuildAheadToken` 等待的 source schedule 时，host handoff 没有取消协议，execute 线程可能阻塞。合入前应在 verify 中覆盖或补超时/取消。
- `ai_docs` 对默认 PP 分桶与 build-ahead gate 的描述已滞后，后续应通过 ai-reflect 单独更新，不在本次 design 阶段改写知识库。

### Env 执行环境提示【必填，本项目新增】

- 本次改动能否在编码环境内做语法/类型级自检？不能完整完成；本机缺少 nvcc 与可用 CUDA build。可执行 git diff/check 与文档静态检查。
- 是否涉及需要容器内才能验证的行为？是；NCCL hidden 顺序、CUDA stream/event、Qwen3 MoE warmup 与性能均需 tmux dev GPU 容器。
- 建议的验证范围：配置/gate、EDS processor、InferRequest/ScheduleOutput、prefix cache、replace token、sampler、Qwen3 MoE loader 的增量单测；随后运行 P=1/2/4 的 33 个独立 integration cases。
- 是否预判需要集成测试：是；需逐 case 启动、发送 384 请求并汇总指标，同时确认 GPU/端口空闲并判读 nsys/服务日志。
