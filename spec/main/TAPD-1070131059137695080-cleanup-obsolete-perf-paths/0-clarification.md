---
spec_version: "1"
spec_type: change
id: "1070131059137695080"
status: draft
subdomain: main
cross_subdomains: [models]
complexity: L
work_type: refactor
---

按对外入口下线与跨 `profiler` / `models` / `tools` 定为 **L**（主子域仍为 `main`）。

### A. 工作类型（work_type）【必填，先于目标】
`refactor` — 架构重构（结构/可维护性，默认行为不变）

次要动机：离线/手工 profile 路径已失效或被 ModelPerf / NVTX / OTel 替代，删除以降低维护面；不新增采集能力。

### B. 目标（goal）
下线并删除已失效的性能采集/压测入口，不改变正常 serving 与其余仍在用的 profile 能力。

1. **`KLLM_SCHED_TRACE_LEVEL` / ScheduleEventTracer**：删除 `csrc/profiler/sched_event_tracer.{h,cpp}`、`tools/profiler/`（CSV→Chrome Trace 脚本与 README）、文档中的环境变量说明，以及模型/调度侧全部 `RecordRequestSchedEvents*` 调用与仅为 tracer 存在的 `BatchRequestSchedInfo` 状态。
2. **`tools/model_performance/` 整目录下线**：删除 `run_model_performance`、`run_communication_performance`（CMake 中拼写为 `run_communcation_performance`）、对应 runner/测试/JSON 配置，以及 `tools/CMakeLists.txt` 对该子目录的引用。**不删除** `RuntimeConfig::is_profile_mode` / `g_profile_layer_forwarding_round` / GroupedTopk 随机 topk（与本目录无关，其它入口仍可能使用）。
3. **明确保留**：`ENABLE_PROFILE_EVENT`（NVTX）、`ENABLE_MODEL_PERF` / ModelPerfBackend、OpenTelemetry `REPORT_METRIC`、`RuntimeConfig::is_profile_mode`。

**结论：从代码与文档中移除 ScheduleEventTracer 与 `tools/model_performance` 整套失效入口；线上推理行为与保留的三条采集路径不变。**
