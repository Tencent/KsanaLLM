### A. 问题分析与方案总述【必填】

- 问题分析：当前实现存在两套彼此割裂的控制面。Python serving CLI 不认识 ModelPerf 参数，C++ engine 只读 `ENABLE_MODEL_PERF/MODEL_PERF_CONFIG`；executor 的 nsys re-exec 又只读 `KSANA_NSYS_EXECUTOR_DIR/KSANA_MODEL_PERF_CAPTURE_STAT`。因此配置文件里的 `profile_tool` 无法成为总开关，CLI 参数无法随 `EngineArgs` 到达 spawn 子进程，`capture_stat_range=false` 只能退化成“从 executor 启动采集”，无法实现规范要求的首请求到末请求单窗。Backend 也没有 output dir、配置快照与相对结果路径解析。
- 方案总体思路：以 `EngineArgs` 作为唯一的进程间参数载体：CLI 解析并校验入口配置，历史 env 只作为 CLI 缺省时的兼容来源；engine/executor 构造 `libtorch_serving.Serving` 时显式传递 config/output-dir，不依赖环境继承。C++ 沿 `ServingOp → InferenceSupervisor → InferenceService → InferenceEngine → ModelPerfBackend` 透传。Backend 解析 `profile_tool` 并按 output dir 解析结果、写有效配置快照；scheduler 根据 `profile_tool + capture_stat_range + 当前 batch/round` 产生分段或单窗 Start/Stop。executor wrapper 直接读 `EngineArgs`，用 `repeat` 或 `stop` 启动每 rank nsys。`tools/perf_agent` 改为调用标准 CLI，保留旧参数作为兼容入口但不再要求 env。

### B. 代码定位【必填】

**Phase A：标准 CLI 与多进程参数链**

- `python/ksana_llm/model_perf_args.py`（新增）+ `python/ksana_llm/arg_utils.py` — 纯配置解析/校验 helper 独立放入无 PyYAML/Transformers 依赖的轻量模块，供单测直接加载；`EngineArgs` 新增 `model_perf_config`、`model_perf_output_dir`、`model_perf_profile_tool`、`model_perf_capture_stat_range`；`from_command_line()` 注册 `--model-perf-config` / `--model-perf-output-dir`，支持 argparse 原生 `=`/空格写法。CLI 优先，缺省时兼容 `ENABLE_MODEL_PERF=1 + MODEL_PERF_CONFIG`；仅允许 `profile_tool in {none, nsys}`；`nsys` 强制 output dir、`nsys` 可执行文件与空的 `<output_dir>/nsys`。
- `python/ksana_llm/ksana_engine.py` — `KsanaLLMEngine.__init__` / `from_engine_args` 把两个 ModelPerf 路径显式传给 engine 侧 `libtorch_serving.Serving`。
- `python/ksana_llm/ksana_executor.py` — `KsanaExecutor.__init__` 把同一组路径显式传给 executor 侧 `Serving`，保证 spawn 子进程不依赖环境变量判断本趟模式。
- `csrc/torch_op/serving_op.{h,cpp}` — `ServingOp` pybind 构造函数增加两个带缺省值的字符串参数并传入 supervisor，保留旧 4 参数调用兼容。
- `csrc/supervisor/inference_supervisor.{h,cpp}` — 构造时保存 ModelPerf CLI 参数；`InitService` 传给 `InferenceService`。
- `csrc/service/inference_service.{h,cpp}` — 构造函数接收 ModelPerf 参数并传给 `InferenceEngine`。
- `csrc/engine/inference_engine.{h,cpp}` — 构造函数保存显式 config/output-dir；`InitModelPerfBackend` 与非 EDS 拦截优先使用显式配置，显式配置为空时才回退 `ModelPerfRequestedByEnv()` 历史别名；构造 backend 时传 output dir。

**Phase B：配置、产物与 profiler 状态机**

- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.h` — `ModelPerfConfig` 增加 `profile_tool`、`output_dir`；backend 构造函数增加 output dir；增加当前 batch 索引状态，供整次 run 单窗判断。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.cpp`
  - `LoadConfig`：合法化 `profile_tool`；只有 `nsys` 才让 `capture_stat_range` 生效；`nsys` 无 output dir 失败；给出 output dir 时创建目录并把相对 `output_file` 解析到其下，无 output dir 时保持 cwd。
  - `WriteEffectiveConfigSnapshot`（新增私有函数或 `LoadConfig` 内等价逻辑）：把 `batch_config/output_file/output_level/token_seed/sync_ops/profile_tool/capture_stat_range/metrics_granularity` 的生效值写到 `<output_dir>/model_perf_config.json`；无 output dir 时写到结果文件所在目录；打开/flush/close 任一步失败均 throw。
  - `StartPerf`：设置 `current_batch_idx_`。
  - `Schedule`：`profile_tool=none` 时 start/stop 恒 false；`nsys + capture=true` 沿用首 stat/末 stat 的每 batch窗；`nsys + capture=false` 仅 `batch_idx==0 && round==0` Start，仅末 batch末 round Stop。
- `csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend_test.cpp` — 扩展 `WriteModelPerfConfig`/构造 helper；覆盖非法 profile_tool、nsys 缺 output dir、none 忽略 capture、output_file 解析、配置快照默认值、分段窗和单窗跨 batch边界。

**Phase C：executor nsys 与工具编排**

- `python/ksana_llm/nsys_executor_wrap.py` — 移除“是否等待 Start”对 `KSANA_MODEL_PERF_CAPTURE_STAT` 的唯一依赖；`maybe_reexec_executor_under_nsys` 从 `engine_args.model_perf_profile_tool/output_dir/capture_stat_range` 决定是否 wrap 及目录；`build_executor_nsys_argv` 接受 capture end mode，`true→repeat`、`false→stop`，两者都带 `--capture-range=cudaProfilerApi`。历史 env 仅在没有显式 EngineArgs 生效值时兼容。
- `tools/perf_agent/orchestrate.py` — Run M/Run N 的 serving command 追加 `--model-perf-config` 与 `--model-perf-output-dir`；不再要求设置 ModelPerf/nsys 控制 env。根据配置的 `profile_tool/capture_stat_range` 决定验收：分段窗为 `count_executed_stat_ranges`，单窗为 1，none 不验 nsys。
- `tools/perf_agent/run.sh` — 生成的 Run M 配置显式 `profile_tool=none`，Run N 配置显式 `profile_tool=nsys`；继续复用原 serving 入口。
- `tools/perf_agent/test_perf_agent.py` — 更新 wrapper argv、dry-run contract/env 与 run.sh 配置断言；新增 `repeat`/`stop`、标准 CLI command 与 expected_ranges 两模式测试。
- `examples/model_perf/README.md` + `docs/ksana_env_guide.md` + `docs/design/perf/perf-opt-agent.md` — 使用说明与闭环设计切换到标准 CLI，把旧环境变量标为历史兼容；补 `profile_tool`、output dir、JSON-only / 分段 / 单窗示例。

### C. 调用链影响【必填】

- `EngineArgs.from_command_line` — 调用方：`python/serving_server.py` 主进程；同一对象传给 `KsanaService` 和 `mp.spawn(start_executor, engine_args, ...)`。
- `libtorch_serving.Serving(...)` — 调用方：`KsanaLLMEngine`（engine）与 `KsanaExecutor`（每 rank executor）；新增参数具有默认值，仓内旧构造调用保持可编译/可运行。
- `ServingOp → InferenceSupervisor → InferenceService → InferenceEngine` — 仅 engine 创建 `ModelPerfBackend`；executor 显式携带参数用于一致性与后续扩展，实际 Start/Stop 仍消费 `ScheduleOutput`。
- `ModelPerfBackend::Schedule` — `PlanningBatch.model_perf_capture_start/stop → EventDrivenScheduleProcessor → ScheduleOutput` 序列化 → `ModelRunner::HandleExecute` 调用 `cudaProfilerStart/Stop`；无需改 IPC wire shape。
- `nsys_executor_wrap.maybe_reexec_executor_under_nsys` — `serving_server.start_executor` 在 `torch.cuda.set_device` 前调用；新增基于 `EngineArgs` 的 wrap 决策保证 CUPTI 在 CUDA context 前启动。
- `tools/perf_agent` — 仍是辅助编排，不是新 serving 入口；最终调用命令必须回到 `python/serving_server.py --model-perf-config ... --model-perf-output-dir ...`。

### D. 数据兼容【真实有变更】

- 入口 JSON 新增 `profile_tool`，缺省按 `none`。历史仅设置 `capture_stat_range=true` 的配置将变为 JSON-only；这是新契约明确语义，旧 Run N 工具会同步补写 `profile_tool=nsys`。
- 保留 `ENABLE_MODEL_PERF/MODEL_PERF_CONFIG` 历史别名；CLI 优先。结果 JSON schema 不变。
- `output_file` 相对路径在给出 output dir 后改为相对 output dir；绝对路径及未给 output dir 的旧行为不变。

### E. 测试要点【必填】

- T16（Python unit）：`EngineArgs` ModelPerf helper 对 CLI/env 优先级、非法 `profile_tool`、nsys 缺 output dir、非空 nsys 目录做二元断言。
- T17（Python unit）：`build_executor_nsys_argv` 在 `repeat` / `stop` 下都含 `cudaProfilerApi`，capture end 分别正确；`profile_tool=none` 不 re-exec。
- T18（C++ unit）：`profile_tool` 缺省/none 时 `capture_stat_range=true` 被忽略，所有轮 start/stop=false；非法值构造失败。
- T19（C++ unit）：`profile_tool=nsys` 无 output dir 构造失败；相对 `output_file` 解析到 output dir，绝对路径不改。
- T20（C++ unit）：有效配置快照存在且补齐默认字段；无法写快照时报错。
- T21（C++ unit）：`nsys,capture=true` 保留按 batch stat 边界；`nsys,capture=false` 两个实际 batch 仅第一批第一轮 Start、最后批最后轮 Stop，中间轮/批均 false。
- T22（Python unit）：`orchestrate` 生成的 serving argv 使用两个标准 CLI；分段模式 expected_ranges=N，单窗模式=1，none 不验 nsys。
- T23（shell/Python unit）：`run.sh` Run M/N 生成配置分别含 `profile_tool=none/nsys`，现有 sync_ops/capture 断言不回退。
- T01–T15（回归）：上一轮 backend/profile_metrics/perf_agent 用例保留并继续通过。
- T24（容器/GPU）：每 rank 分段模式报告数等于有 stat 的实际 batch 数；单窗模式每 rank 恰好 1 份且含首批 warmup和末批最后 forward；JSON 与配置快照同时存在。

### F. 灰度回滚【真实有变更】

- 回滚代码时可继续使用历史 env 路径；新 CLI 参数具有默认空值，不影响普通 serving。
- 若 nsys 单窗在目标版本工具上不兼容，可临时使用 `profile_tool=nsys,capture_stat_range=true` 的已有 repeat 路径，不回退 JSON-only 与标准 CLI。

### G. 风险待办【必填】

- `EngineArgs.from_config_file()` 被测试和其它 Python API 直接调用；新增字段必须有 dataclass 默认值，不能破坏手工构造与旧 pickle。
- nsys 目录空校验必须在 spawn 前完成；backend 初始化时 executor 已可能在目录写 payload，不能重复以“非空”误杀。
- 单窗 Stop 仍由末轮 `ScheduleOutput` 驱动，实际调用点在 `forward()` 返回后、engine 收到 generation result 前；这与现有跨进程协议的“末轮结束”锚点一致，不额外扩展 IPC。
- profile_tool=nsys 的工具可用性检查应在主进程尽早失败；executor 仍保留防御性 `shutil.which("nsys")`。
- output dir 配置快照可能与用户传入配置同名同目录；写快照必须在完整读取/解析后进行，避免边读边覆盖。

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？**部分能**：可跑 Python unittest/py_compile；C++ 若无现成 build 目录只能做静态检查。
- 是否涉及需要容器内才能验证的行为？**是**：pybind 构造签名、C++ gtest、真实 CUDA profiler Start/Stop 与 nsys 报告。
- 建议的验证范围（增量单测目标）：`model_perf_backend_test`、`profile_metrics_test`、`serving_op_test`（编译兼容）；`tools/perf_agent/test_perf_agent.py`；新增/现有 Python EngineArgs 单测。
- 是否预判需要集成测试：**是**；CLI 参数到 spawn executor、每 rank nsys 与 output dir 产物需要 GPU 容器人工触发，产物份数可自动判定。
