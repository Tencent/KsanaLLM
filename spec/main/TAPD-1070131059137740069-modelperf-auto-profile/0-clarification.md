---
spec_version: "1"
spec_type: change
id: "1070131059137740069"
status: draft
subdomain: main
cross_subdomains: [models]
complexity: L
work_type: feature
---

按「新增编排 + 跨 `tools` / `models` NVTX 名字桥 + executor 侧 nsys」定为 **L**（主子域仍为 `main`）。架构真源：[`docs/design/perf/perf-opt-agent.md`](../../../docs/design/perf/perf-opt-agent.md)。本 TAPD **只落地该方案 Phase A+B**（可脚本化 L1/L2 + 归因 + attn/ffn 同名 NVTX）；NCU / KernelWiki 闭环不在本单。

后续提交（相对初版 go）已纳入本澄清：`232fd296` 指标回传与 dispatch 时间戳；`9a7ebad9` 按 executor 包装 nsys + stat 窗口；`a152a011` nsys `--capture-range-end=repeat` 分 batch 采 stat。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：让固定 batch 的性能剖析可被 Agent/脚本消费，而非改某一模型的生产时延数字。

### B. 目标（goal）
人工对着 ModelPerf JSON 与 nsys GUI 无法形成可复现闭环：缺 workload 身份、缺同名范围、默认同步计时会毁掉 overlap；父进程 `nsys profile` 包 `serving_server.py` **采不到** `mp.spawn` 的 executor CUDA context。

1. 提供 `tools/perf_agent/`：Run M（仅 ModelPerf）选出 `(batch_id, op)`；Run N 同构负载、`sync_ops=false`，**每个 executor 在 `start_executor` 内 re-exec 进 nsys**（`KSANA_NSYS_EXECUTOR_DIR`），不包 engine。
2. 补 `attn`/`ffn` 与 `MODEL_PERF_OP` 同范围的 `PROFILE_EVENT_SCOPE`，以及 `sync_ops` / `capture_stat_range`。
3. `nvtx_analyzer` 可 `--json-out` / 按 rank 切开；归因脚本输出 `hotspots.json`，并做 ModelPerf vs NVTX 占比**排序**一致性检查。
4. Engine 把 executor 采到的 `ProfileMetrics` 从 `SamplingOutput` 写回调度器；Dispatch 写入 `schedule_dispatch_time_ns`，否则 interval 会变成 epoch 量级、JSON `forward_metrics` 为空。
5. Run N 用 `cudaProfilerApi` 窗口只采 ModelPerf **stat** 轮：`--capture-range-end=repeat` 为每个 batch 单独一段，跳过 batch 间 warmup。产物为 `rank{N}.sqlite` 或 `rank{N}.{k}.sqlite`。

**结论：本单交付可脚本化的「ModelPerf 宏观选点 → 同构 nsys 根因」链路，不自动改 kernel、不自动合入。**

### C. 非目标（non_goals）
- 不实现 ncu-report-skill / KernelWiki / `kernel-opt-loop`（方案 Phase C–E）。
- 不自动改 `ContinuousBatchingBackend` 调度策略，不自动 merge。
- 不把 `MODEL_PERF_OP_*` 同步墙钟当成生产 QPS；不把 ModelPerf ns 与 kernel GPU ns 相减当对齐。
- 不替代 OTel；不在 ACL 上强制跑 `StartPerf()`（当前不执行）。
- 不删除或替换现有 `ENABLE_PROFILE_EVENT` / ModelPerf / `examples/model_perf/` 的人工用法。
- **不**用父进程 nsys 包整个 `serving_server.py` 冒充 L2（`mp.spawn` 子进程 CUPTI 不可靠）。
- 未设 `KSANA_NSYS_EXECUTOR_DIR` 时 **不** re-exec nsys（普通 serving 无包装）。

### D. 影响面（impact_surface）
`tools/perf_agent/`（含 `orchestrate.py`、`lib.py`、`demo/`）、`tools/nvtx_analyzer.py`、`python/serving_server.py`、`python/ksana_llm/nsys_executor_wrap.py`、`csrc/runtime/profile_metrics.{h,cpp}`、`csrc/runtime/schedule_output.{h,cpp}`、`csrc/engine/model_driver.cpp`、`csrc/executor/model_executor.cpp`、`csrc/executor/model_runner.cpp`、`csrc/profiler/profile_event.{h,cpp}`、`csrc/batch_scheduler/event_driven_scheduler/model_perf/model_perf_backend.{h,cpp}`、`event_driven_state.h` / `event_driven_schedule_processor.cpp`（仅透传 capture 标志）、`csrc/models/common/simple_decoder_layer.cpp`、`csrc/models/deepseek_v3/deepseek_v3_model.cpp`、`csrc/models/deepseek_v4/deepseek_v4_model.cpp`、`csrc/models/kimi_k3/kimi_k3_model.cpp`、`csrc/models/kimi_linear/kimi_linear_model.cpp`、`examples/model_perf/`、`docs/ksana_env_guide.md`

### E. 行为不变量（invariants）
- 未设置 `ENABLE_PROFILE_EVENT` / `ENABLE_MODEL_PERF` / `KSANA_NSYS_EXECUTOR_DIR` 时，serving 启动路径与改前一致（无 nsys re-exec、无 `sync_ops`/`capture_stat_range` 行为变化）。
- `ENABLE_PROFILE_EVENT` 未设置时 `PROFILE_EVENT_SCOPE` 仍为零成本早退（与现 `ProfileEvent::PushEvent` 一致）。
- `MODEL_PERF_OP_*` 在 `current_forward_metrics == nullptr` 时仍不记时、不强制为「生产路径」引入新的必经 sync（`sync_ops` 仅在已开启 profile metrics 时生效）。
- ModelPerf 仍替代 warmup、跑完 JSON 退出、不接 RPC。
- 一卡一 executor、`mp.spawn` 模型不变；nsys 只包 **executor 子进程**，engine 不包。
- 默认同步：`sync_ops` 缺省为 true，与今日 `ModelPerfOpEnd` 的 `DeviceSynchronize` 一致。
- `capture_stat_range` 缺省 false；仅 JSON 显式 true 或环境变量 `KSANA_MODEL_PERF_CAPTURE_STAT` 时，stat 窗口驱动 `cudaProfilerStart/Stop`。

### F. 功能分支（functional_branches）
- F1 Run M：`ENABLE_MODEL_PERF=1` + 全 suite，`ENABLE_PROFILE_EVENT` 关、`KSANA_NSYS_EXECUTOR_DIR` 关 → 写出 `model_perf_result.json` + `identity.yaml`。JSON 须含非空 `forward_metrics`（依赖 Engine 回传）。
- F2 Run N：同一 `WorkloadIdentity`；`ENABLE_PROFILE_EVENT=1`；`sync_ops=false`；`KSANA_NSYS_EXECUTOR_DIR` + `KSANA_MODEL_PERF_CAPTURE_STAT=1`；每个 rank `start_executor` re-exec nsys（`--capture-range=cudaProfilerApi --capture-range-end=repeat`）。
- F3 某 rank 缺少 sqlite，或该 sqlite 中 `CUPTI_ACTIVITY_KIND_KERNEL` 无 globalPid → 编排器失败，不得用 engine 空表归因。
- F4 `Σ(query_token_num×req_num) > max_step_tokens` → 编排器失败（相对今日 LoadConfig 静默 skip）。
- F5 结构一致性：ModelPerf `attn`/`ffn` 占比排序与 NVTX 父 range GPU 时间排序相反 → 归因标失败，不产出可执行 RCA。
- F6 `sync_ops=true`（默认）与 `false`：后者 END 走 `ModelPerfOpEndNoSync`（或等价），供 L2。
- F7 TP>1：每个 executor 一份 nsys 报告（`rank{N}` 或 `rank{N}.{k}`）；`by_rank` / 校验条目须覆盖全部 spawn 的 executor。
- F8 `capture_stat_range`：仅 stat 轮 `model_perf_capture_start/stop`；warmup 与 batch 间隙不进 nsys 窗口。`repeat` 使每个 batch 一段 range。
- F9 普通 serving（无 ModelPerf）若仍设 `KSANA_NSYS_EXECUTOR_DIR`：全程 CUDA/NVTX，**不**加 `--capture-range=cudaProfilerApi`。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 未设 ENABLE_PROFILE_EVENT / ENABLE_MODEL_PERF / KSANA_NSYS_EXECUTOR_DIR 时 ProfileEvent 与 MODEL_PERF 宏路径
  expect: 单测 `profiler_test` / `profile_metrics_test` 仍过；宏空路径不 DeviceSynchronize；serving 不 re-exec nsys
  covers: E 未开采集零开销
  check_type: unit
- id: T02
  scenario: `sync_ops=false` 时 MODEL_PERF_OP_END
  expect: 不调用 DeviceSynchronize 仍累加时间（可用 fake metrics 单测）
  covers: F6
  check_type: unit
- id: T03
  scenario: LoadConfig 解析 `sync_ops` / `capture_stat_range`；缺省 true / false
  expect: `model_perf_backend_test` 覆盖缺省、显式 false、`capture_stat_range` 置 start/stop
  covers: F6 F8
  check_type: unit
- id: T04
  scenario: attn/ffn 与 MODEL_PERF_OP 成对 NVTX（编译期存在 PROFILE_EVENT_SCOPE 字符串 "attn"/"ffn"）
  expect: 相关模型 .cpp 在 OP_BEGIN/END 范围内有同名 scope；`profile_metrics_test` 不回归
  covers: D 名字桥
  check_type: unit
- id: T05
  scenario: nvtx_analyzer --json-out（可用最小 sqlite fixture 或 mock）
  expect: 写出含 parent/kernels 的 JSON；非法输入非 0
  covers: F7 的解析面（无 GPU 时用 fixture）
  check_type: unit
- id: T06
  scenario: 编排器对 skip batch / 每 rank nsys sqlite
  expect: 超 max_step_tokens 的 identity 使 orchestrate 以非 0 退出；缺 `rank{N}.sqlite` 或 kernel pid 为空时失败；识别 `rank{N}.{k}.sqlite`
  covers: F3 F4 F7
  check_type: unit
- id: T07
  scenario: 结构一致性脚本对排序相反的两份摘要
  expect: correlate/attribute 返回失败码或 hotspots 标记 misaligned
  covers: F5
  check_type: unit
- id: T08
  scenario: GPU 手工 Run M→Run N（demo：`tools/perf_agent/demo/dsv2_lite_tp2`；可选 dsv4_flash_tp4）
  expect: 主导 op 与 nsys 父 range GPU 排序一致；多 batch 时 nsys 段数对应 stat 窗口而非含 warmup
  covers: F1 F2 F8
  check_type: manual
- id: T09
  scenario: SamplingOutput 的 profile_metrics 回传到 GenerationOutputGroup；Dispatch 写 schedule_dispatch_time_ns
  expect: `model_driver_test` / `schedule_output_test` 覆盖拷贝与序列化 capture 标志
  covers: F1 指标非空
  check_type: unit

### H. 资源/硬件约束（resource_constraints）
- L1/L2 真机 nsys 需要 NVIDIA GPU + nsys CLI；编码环境以单测/脚本为主。
- L2 必须采全部 executor；禁止只 nsys engine、禁止单卡冒充 TP>1。
- `ENABLE_ACL` 下 `StartPerf()` 不跑，本单不交付国产卡闭环。

### I. 回退方案（rollback）
- 环境变量与 `sync_ops` 缺省保持现网：不设采集开关即无行为变化。
- 去掉 `KSANA_NSYS_EXECUTOR_DIR` 即关闭 per-executor nsys。
- 新增 `tools/perf_agent/` 与 analyzer 新 flag 可整目录/整 flag 回退，不影响 serving。
- 名字桥仅增加 NVTX 字符串，关闭 `ENABLE_PROFILE_EVENT` 后无 GPU 开销；若需回退代码，还原各模型 `MODEL_PERF_OP` 旁的 scope 即可。

### J. 风险备注（risk_notes）
- 父进程 nsys 对 `mp.spawn` 会丢子进程：L2 **必须** `start_executor` re-exec；engine 不包。
- nsys 改 ppid 后 shm 名须用 engine pid（`resolve_ipc_name` / `KSANA_IPC_NAME`）。
- 同名 NVTX `attn`/`ffn` 过短、与动态格式化事件并存时，analyzer 子串匹配可能误伤，catalog 须用精确/锚定匹配。
- `sync_ops=false` 的 JSON 墙钟与默认 sync 不可比，必须写入 `identity.yaml` 的 `timing_mode`。
- 首次 `cudaProfilerStart` 可能数秒，须在 start 后重写 `schedule_dispatch_time_ns`，否则 interval 含 CUPTI 激活。

### K. 需要人确认的点（待确认清单）
- [x] [BLOCK] work_type — `feature`（TAPD「自动化 Profile」+ 方案交付物是编排/归因，不是某次推理加速数字）（由用户要求按方案生成澄清确认）
- [x] [BLOCK] 本 TAPD 范围 — 仅方案 Phase A+B；Phase C–E 为非目标（由方案文档 + TAPD 标题收束）
- [x] [BLOCK] 主子域 — `main`，`cross_subdomains: [models]`（modules.md 无 profiler 子域）（由方案落点确认）
- [ ] [?] TAPD 标题是否改为更贴「Agent L1/L2」的表述（当前「基于ModelPerf的自动化Profile」可保留）
- [x] [AUTO?] per-executor nsys — 初版澄清写「本单不做 `start_executor` 包装」；`9a7ebad9`/`a152a011` 已落地包装 + stat `repeat` 窗口。未设 `KSANA_NSYS_EXECUTOR_DIR` 时仍不包装（由后续 commit 查实）
