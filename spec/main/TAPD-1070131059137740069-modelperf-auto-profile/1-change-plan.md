### A. 问题分析与方案总述【必填】
- 问题分析：
  1. `ModelPerfOpEnd` 在 metrics 非空时默认 `DeviceSynchronize()`；L2 须 `sync_ops=false`。
  2. attn/ffn 的 `MODEL_PERF_OP` 旁须有同名 `PROFILE_EVENT_SCOPE`，否则无法按 op 桶切 kernel。
  3. 父进程 `nsys profile` 包 `serving_server.py` **打不到** `mp.spawn` 子进程的 CUDA context（`--trace-fork-before-exec` 不够）。
  4. Engine 若不把 `SamplingOutput.profile_metrics` 写回 `GenerationOutputGroup`，ModelPerf JSON 的 `forward_metrics` 为空；`schedule_dispatch_time_ns` 未写则 interval 为 epoch 量级。
  5. 全程 nsys 会被加载/warmup 冲掉 kernel 表；Run N 须只采 stat，且多 batch 时 warmup 间隙也要跳过。
  6. `LoadConfig` 超 `max_step_token_num` 仍可 skip；编排器发跑前须用同一公式失败。
- 方案总体思路：Phase A+B。热路径：`sync_ops`、同名 NVTX、capture 标志 IPC、指标回传。L2 用 **per-executor nsys re-exec** + `cudaProfilerApi`/`repeat`，禁止父进程包 engine。L2 禁止带着默认 sync 的 ModelPerf 宣称 overlap。不改 ContinuousBatching 策略、不做 ncu。

### B. 代码定位【必填】

**Phase A — 可脚本化证据**
- `tools/nvtx_analyzer.py` — `--json-out`、`--rank`/`--pid`、`by_rank`；名字桥 `attn`/`ffn` 精确匹配。
- `tools/perf_agent/orchestrate.py` — `run-m` / `run-n`。Run M：`ENABLE_MODEL_PERF`，不设 `ENABLE_PROFILE_EVENT` / `KSANA_NSYS_EXECUTOR_DIR`。Run N：**不** nsys 包 engine；设 `KSANA_NSYS_EXECUTOR_DIR`、`KSANA_MODEL_PERF_CAPTURE_STAT=1`、`ENABLE_PROFILE_EVENT=1`；跑完 `validate_executor_nsys_dir`（`rank{N}.sqlite` 或 `rank{N}.{k}.sqlite` 各至少 1 个 kernel pid）。
- `tools/perf_agent/lib.py` — `collect_rank_sqlites`、`validate_executor_nsys_dir`、`stop_nsys_wrapped_executors`、`build_executor_nsys_argv` 所用校验。
- `tools/perf_agent/select_hotspot.py` / `emit_nsys_job.py` / `diff_model_perf.py` / `attribute.py` / `correlate_nvtx_cuda.py` / `nvtx_catalog.yaml` — 同初版。
- `tools/perf_agent/demo/` — T08：`dsv2_lite_tp2`（两 batch 验证 repeat）、`dsv4_flash_tp4`。
- `examples/model_perf/` — identity 说明；文档区分用法 A（ModelPerf stat 窗口）与用法 B（普通 serving 全程 nsys）。
- `python/ksana_llm/nsys_executor_wrap.py`（新建）— `maybe_reexec_executor_under_nsys`：仅 `KSANA_NSYS_EXECUTOR_DIR` 时在 `torch.cuda.set_device` **之前** re-exec；`capture_stat_range_enabled()` 时加 `--capture-range=cudaProfilerApi --capture-range-end=repeat`；`resolve_ipc_name` 钉住 engine pid。
- `python/serving_server.py` — `start_executor` 调 wrap；`--ksana-executor-entry` 消费 payload；条件写 `executor_map.json`（子进程 pid）。未设 nsys dir 时零包装。

**Phase B — 名字桥、sync_ops、stat 窗口、指标回传**
- `csrc/runtime/profile_metrics.h/.cpp` — `SetModelPerfSyncOps`；`ModelPerfOpEnd`/`EndStream` 看 flag。
- `csrc/profiler/profile_event.h/.cpp` — `StartModelPerfCapture` / `StopModelPerfCapture`（cudaProfilerStart/Stop + NVTX）。
- `csrc/batch_scheduler/.../model_perf_backend.h/.cpp` — `sync_ops`、`capture_stat_range`（JSON 或 `KSANA_MODEL_PERF_CAPTURE_STAT`）；`Schedule` 在 stat 首轮 `model_perf_capture_start`、末轮 `model_perf_capture_stop`；`StartPerf` 调 setter；结果 JSON `timing_mode`。
- `csrc/batch_scheduler/.../event_driven_state.h`、`event_driven_schedule_processor.cpp` — 把 capture 标志拷到 `ScheduleOutput`（不改 CB 调度语义）。
- `csrc/runtime/schedule_output.h/.cpp` — `schedule_dispatch_time_ns`、`model_perf_capture_start/stop` 序列化。
- `csrc/engine/model_driver.cpp` — Dispatch 写 `schedule_dispatch_time_ns`；把 `SamplingOutput` 的 `profile_metrics` 拷进 `generation_output_group`。
- `csrc/executor/model_executor.cpp` / `model_runner.cpp` — 按 `enable_profile_metrics` 采指标；`model_perf_capture_start` 时 `StartModelPerfCapture` 后**重写** dispatch 时间戳；stop 在末轮 forward 后。
- 同名 NVTX：五处模型文件 `MODEL_PERF_OP` 成对包 `"attn"`/`"ffn"`（simple_decoder / dsv3 / dsv4 / kimi_k3 / kimi_linear）。
- 测试：`profile_metrics_test`、`model_perf_backend_test`（含 capture 标志）、`model_driver_test`、`schedule_output_test`、`tools/perf_agent/test_perf_agent.py`（wrap argv、`rank{N}.{k}.sqlite`）。
- 文档：`docs/ksana_env_guide.md`、`examples/model_perf/README.md`。

**明确不改**
- `ContinuousBatchingBackend` 调度策略、OTel `REPORT_METRIC`、`InitModelPerfBackend` 激活条件。
- ncu / `KSANA_NCU_RANK` / KernelWiki。
- `is_profile_mode` / `g_profile_layer_forwarding_round`。
- 用父进程 nsys 包 `serving_server.py` 作为 L2 路径。

### C. 调用链影响【必填】
- `ModelPerfOpEnd` — 全局 `sync_ops` flag，无宏签名变化。
- `ModelPerfBackend::Schedule` — 仅 ModelPerf 路径写 `enable_profile_metrics` 与 capture 标志；processor 透传到 `ScheduleOutput` IPC。
- `ProfileEvent::Start/StopModelPerfCapture` — 仅 executor 线程、仅 capture 标志为真时；普通 serving 不调用。
- `model_driver` HandleSchedule / HandleSampling — 回传 metrics；未开 profile 时不写 dispatch 时间戳。
- `start_executor` — 仅 env 打开时 re-exec nsys；`KsanaExecutor::init_ipc/start` 语义不变。
- `nvtx_analyzer` — 新 flag 默认关。

### E. 测试要点【必填】
- T01 → `profiler_test`、`profile_metrics_test`；未设 `KSANA_NSYS_EXECUTOR_DIR` 不 wrap。
- T02 → `profile_metrics_test`：`sync_ops=false`。
- T03 → `model_perf_backend_test`：`sync_ops` 缺省/false；`capture_stat_range` start/stop。
- T04 → 五处 `"attn"`/`"ffn"` `PROFILE_EVENT_SCOPE` grep。
- T05 → `nvtx_analyzer` `--json-out` fixture。
- T06 → orchestrate 超限非 0；缺 rank sqlite / 空 kernel 失败；`rank{N}.{k}.sqlite`。
- T07 → correlate 排序相反失败。
- T08 → demo `dsv2_lite_tp2` / 可选 `dsv4_flash_tp4`，manual。
- T09 → `model_driver_test` 回传 metrics；`schedule_output_test` 序列化 capture 标志。

### G. 风险待办【必填】
- nsys 改 ppid：IPC 名必须钉 engine pid。
- 首次 CUPTI 激活：capture start 后重写 `schedule_dispatch_time_ns`。
- 名字桥精确匹配 `attn`/`ffn`。
- `KSANA_EXECUTOR_ID` 父进程会被覆盖；map 用子进程 pid。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？**能**：C++ 单测 + `python3 -m unittest tools.perf_agent.test_perf_agent`；不依赖 GPU。
- 是否涉及需要容器内才能验证的行为？**部分**：T08 真机 nsys；unit 不要求 nsys/GPU。
- 建议的验证范围：`profile_metrics_test`、`model_perf_backend_test`、`profiler_test`、`model_driver_test`、`schedule_output_test`、`tools/perf_agent` unittest。
- 是否预判需要集成测试：**否**（T08 人工）。
