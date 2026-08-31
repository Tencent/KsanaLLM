### A. 问题分析与方案总述【必填】
- 问题分析：
  1. `ScheduleEventTracer` 由 `KLLM_SCHED_TRACE_LEVEL` 打开，写 `sched_events_node_<NODE_RANK>.csv`；`IsEnabled()` 为 false 时调用方仍组 `BatchRequestSchedInfo`。调用几乎全在 Forward（`PrepareForwarding` / `EmbLookup` / `LmHead` / `MTP`），`RecordRequestSchedEventsWithStartTime` 无引用；`batch_scheduler.cpp` 只 `#include` 未使用。
  2. `tools/model_performance/` 提供 `run_model_performance`、`run_communcation_performance`（拼写少一个 m）及三组 `cpp_test`。serving YAML 的 `model_performance_runner_config`（`examples/ksana_llm2-7b.yaml`）无解析代码。`RuntimeConfig::is_profile_mode` / `g_profile_layer_forwarding_round` **不属于**本工具专属路径，其它入口仍可能使用，本单不删。
  3. 现行替代已存在且不在删除范围：NVTX（`ENABLE_PROFILE_EVENT` / `ProfileEvent`）、ModelPerfBackend（`ENABLE_MODEL_PERF`）、OTel（`REPORT_METRIC`）。
- 方案总体思路：按依赖从外到内删除 tracer 与 `tools/model_performance` 入口，不留死符号、不改 serving 语义。不引入兼容开关或 stub。**不改** `is_profile_mode` 及相关 LayerForward/GroupedTopk 分支。

### B. 代码定位【必填】

**Phase 1 — 删除 `tools/model_performance/` 与构建入口**
- `tools/model_performance/` — 整目录删除（runner、communication runner、`run_*.cpp`、三组 `*_test.cpp`、`test_config.json`、`CMakeLists.txt`）。
- `tools/CMakeLists.txt` — 去掉 `add_subdirectory(model_performance)`，保留 `cpp_client`。
- `README.md`（约 382–391 行「Test performance of the model」）— 删除 `./bin/run_model_performance` / nsys 示例；nsys 说明改指向仍保留的 `ENABLE_PROFILE_EVENT` + 正常 server（或删段，不另写新压测 CLI）。
- `examples/ksana_llm2-7b.yaml` — 删除无消费者的 `model_performance_runner_config` 段。

**Phase 2 — 删除 ScheduleEventTracer 与全部埋点**
- `csrc/profiler/sched_event_tracer.h`、`sched_event_tracer.cpp` — 整文件删除（含 `BatchRequestSchedInfo`、`RequestSchedEvent`、`RecordRequestSchedEvents*` 内联）。`csrc/profiler/CMakeLists.txt` 已 GLOB，删文件即可，勿改 GLOB 以免误伤 `profiler.cpp`。
- `tools/profiler/` — 删除 `sched_event_trace_process.py`、`README.md`、`README_cn.md`（本仓该目录仅此三文件；勿动 `3rdparty/**/cutlass/tools/profiler`）。
- `docs/ksana_env_guide.md` — 删除 `KLLM_SCHED_TRACE_LEVEL` 行；保留 `ENABLE_PROFILE_EVENT`。
- `docs/technology/design/unified_request_id.md` — §4 列表去掉 `BatchRequestSchedInfo::RequestSchedInfo::req_id`（类型将不存在）。
- `csrc/models/base/forwarding_context.h` — 去掉 `#include "profiler/sched_event_tracer.h"`、`GetBatchRequestSchedInfo()`、`batch_event_info_`。
- `csrc/models/common/common_model.cpp` — 删除 `RecordRequestSchedEventWithFContext` 及所有调用（`Forward` 里 `BuildBatchRequestSchedInfoFromForwardingReqs` / PrepareForwarding / EmbLookup；两处 `LmHead` 的 Begin/End）。
- MTP/DSpark 成对 Begin/End：`csrc/models/deepseek_v3/deepseek_v3_model.cpp`、`deepseek_v4_model.cpp`、`deepseek_v4_dspark.cpp`、`glm4_moe/glm4_moe_model.cpp`、`hy_v3/hy_v3_model.cpp` — 删除 `RecordRequestSchedEvents` 与对应 `#include`。
- `csrc/batch_scheduler/batch_scheduler.cpp` — 删除未使用的 `#include "profiler/sched_event_tracer.h"`。

**明确不改**
- `csrc/profiler/profiler.*`、`reporter.*`、`timer.*`；`csrc/runtime/profile_metrics.*`；`csrc/batch_scheduler/event_driven_scheduler/model_perf/`；`examples/model_perf/`。
- `RuntimeConfig::is_profile_mode`、`g_profile_layer_forwarding_round`、`GroupedTopkLayer::is_profile_mode_` / `FillRandomInts` profile 分支、`CommonModel::Forward` 的 profile 循环、`grouped_topk_layer_test` 的 profile 用例。

### C. 调用链影响【必填】
- `ScheduleEventTracer::IsEnabled` / `RecordRequestSchedEvents*` — 调用方：上列模型 Forward / MTP；无 scheduler 热路径调用。删除后 CSV 线程与 `KLLM_SCHED_TRACE_LEVEL` 全部消失。
- `ForwardingContext::GetBatchRequestSchedInfo` — 仅 `common_model.cpp` 赋值 + 各 `RecordRequestSchedEvents`；无其它语义。
- `RuntimeConfig::is_profile_mode` / `g_profile_layer_forwarding_round` — **本单不改**；与 ScheduleEventTracer / `tools/model_performance` 解耦。删除 runner 后仓内可能暂无写入点，但字段与消费路径保留。
- CMake 目标 `run_model_performance` / `run_communcation_performance` / `model_performance_runner_test` / `communication_performance_runner_test` / `run_model_performance_test` — 无仓内脚本再引用；删除目录即从 `cpp_test` 列表消失。
- `csrc/distributed/expert_parallel/deepep_wrapper_test.cpp` — 仅注释提到 `communication_performance_runner_test.cpp` 模式，可改一句注释，无链接依赖。

### E. 测试要点【必填】
澄清为 refactor 占位、无 §G；本阶段自补：

- T01（compile）：全量编译通过；`nm`/链接产物中无 `ScheduleEventTracer`、`run_model_performance`、`CommunicationPerformanceRunner`。
- T02（unit）：`grouped_topk_layer_test` 含 profile 段在内仍过（本单不改 `is_profile_mode`）。
- T03（unit）：`profiler_test` 仍过（OTel/NVTX 基础设施未动）。
- T04（cmake）：`tools/CMakeLists.txt` 不再 `add_subdirectory(model_performance)`；configure 日志无上述三个 test target。
- T05（grep 门禁，coding-snapshot 可手工）：仓库（排除 `3rdparty/` 与 `spec/`）无 `KLLM_SCHED_TRACE_LEVEL`、`run_model_performance`、`run_communication_performance`、`run_communcation_performance`、`ScheduleEventTracer`。
- T06（manual/不阻塞）：未设 `ENABLE_PROFILE_EVENT` 时 serving 启动与改前一致（无 CSV 文件、无 model_performance 二进制）。

不要求 GPU 上重跑已删的 `run_model_performance_test`。

### G. 风险待办【必填，可为空】
- `is_profile_mode`：用户确认与 tracer/`model_performance` 无关，必须保留字段与全部消费路径。
- README 旧路径 `src/ksana_llm/model_performance/test_config.csv` 已过时，删除示例即可，不必复活该文件。
- `tools/profiler` 与 cutlass `3rdparty/**/tools/profiler` 目录名相同，删除时必须限定本仓 `tools/profiler/`。
- MTP 各模型只剥事件宏，不改 MTP 计算；review 若看到 MTP 文件 diff，应对齐「仅删 Record*」而非算法变更。

### Env 执行环境提示【必填，本项目新增】
- 本次改动能否在编码环境内做语法/类型级自检？**能**：删文件与去引用后可编译、跑 `grouped_topk_layer_test` / `profiler_test`；不依赖 GPU 才能证明符号消失。
- 是否涉及需要容器内才能验证的行为？**否**（完整回归 serving 可选，非本单闸门）。
- 建议的验证范围（增量单测目标）：`grouped_topk_layer_test`、`profiler_test`；编译目标不再包含 `model_performance*`。`grouped_topk_layer_test` 的 profile 用例必须仍存在。
- 是否预判需要集成测试：**否**；T05 grep + 全量编译足够。T06 可选人工。
