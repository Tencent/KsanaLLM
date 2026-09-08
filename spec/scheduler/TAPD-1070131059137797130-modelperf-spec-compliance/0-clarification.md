---
spec_version: "1"
spec_type: change
id: "1070131059137797130"
status: draft
subdomain: scheduler
cross_subdomains: []
complexity: XL
work_type: bugfix
---

按「启动 CLI → Python 多进程参数链 → C++ engine/backend → executor nsys wrapper → 调度窗 → 产物验收」覆盖 6 个以上模块，定为 **XL**。本轮为 `model-perf-spec.md` 再次修订后的澄清重跑（revision 4）。

### A. 工作类型（work_type）【必填，先于目标】
`bugfix` — bug 修复（纠正实现与最新功能契约不一致的行为；已由用户显式确认）

次要动机：补齐标准 CLI 和统一 profiler 生命周期，但不把 ModelPerf 做成新的独立入口。

### B. 目标（goal）

对照当前工作区 [`docs/design/perf/model-perf-spec.md`](../../../docs/design/perf/model-perf-spec.md) 的新增契约，修正 KsanaLLM 仍依赖环境变量、把 `capture_stat_range` 当作 profiler 总开关、缺少产物根目录与配置快照、只支持按 batch `repeat` 窗的问题。

**已由上一轮实现且必须保留**

- 非 event-driven 调度下启用 ModelPerf 必须失败；非法配置、OOM、写盘失败、空 batch / 全 skip 均失败。
- 超 `max_step_tokens` 的 batch 被 skip 并写入 `skipped_batches`；token seed 使用 JSON 原始下标。
- `sync_ops=false` 不采集、不写 `ops.*`；`forward_time_ns` 在出口设备同步。
- `capture_stat_range=true` 的已有按 batch stat 窗：仅实际执行且 `stat_rounds>=1` 的 batch 产生 Start/Stop；skip 与 warmup-only 不占段。
- Start/Stop 标志经 `PlanningBatch → ScheduleOutput → executor` 传递；每个 executor 独立 nsys session；TP 单 writer、ACL 既有边界不改。

**期望 vs 当前实现（本轮须修）**

| 契约点 | 期望 | 当前实现 |
| --- | --- | --- |
| 标准激活 CLI | `python/serving_server.py` 原入口支持 `--model-perf-config`、`--model-perf-output-dir`，两种 argparse 写法均可；CLI 覆盖历史别名 | `EngineArgs` 无这两个字段，只识别 `ENABLE_MODEL_PERF=1 + MODEL_PERF_CONFIG` |
| 多进程参数链 | ModelPerf 参数随 `EngineArgs`/框架既有 spawn 机制进入 engine 与 executor，不依赖调用方额外导出 env | engine C++ 直接读 env；executor wrapper 也只读 env |
| profiler 总开关 | `profile_tool` 缺省/`none` 为 JSON-only，忽略 `capture_stat_range` 且不得 Start/Stop；`nsys` 才启 profiler；其它值失败 | C++ 无 `profile_tool`；`capture_stat_range` 或 `KSANA_MODEL_PERF_CAPTURE_STAT` 直接决定打窗 |
| 两种 nsys 窗 | `capture_stat_range=true`：每个有 stat 的已执行 batch 一段、`repeat`；`false`：整次 run 只有一段、从首个执行 batch 第一轮到末个执行 batch 最后一轮、`stop` | 只有前一种；`false` 完全不发 Start/Stop，wrapper 退化为从进程启动采集 |
| output dir | `profile_tool=nsys` 必须给 output dir；`<output_dir>/nsys` 启动前必须为空；JSON 相对 `output_file` 落 output dir | 无 output dir；结果相对 cwd；nsys 目录由外层 env 任意指定 |
| 配置快照 | 成功路径写 `<output_dir>/model_perf_config.json`（补齐默认字段）；无 output dir 时写到结果文件所在目录 | 不写生效配置快照 |
| 工具编排 | `tools/perf_agent` 应驱动标准 CLI，按窗模式校验每 rank 段数 | `orchestrate.py` 设置多组 env，并用 `--enable-model-perf` 表达旧的 Run N 模式 |

**兼容边界**

- 保留 `ENABLE_MODEL_PERF` / `MODEL_PERF_CONFIG` 作为历史别名；仅在 CLI 未提供配置路径时生效。CLI 同时出现时必须覆盖别名。
- `output_file` 为绝对路径时不重定位；为相对路径且给出 output dir 时落到该目录；无 output dir 时保持 cwd 语义。
- `profile_tool=none` 不要求 output dir，也不得创建 `nsys/`；`profile_tool=nsys` 在 CPU-only / 无 nsys 环境启动失败。
- 不新增 `python -m ...` 第二入口，不修改模型路径、TP/DP、设备可见性等原参数语义。
- 不改变 §5 JSON 字段、算子宏边界、结果单 writer、skip/OOM 语义。

**非本轮范围**

- 不新增 `nsys` 之外的 profiler 实现；其它字符串只做非法配置拒绝。
- 不重构 ScheduleOutput 的两个 bool 为新协议类型；现有 Start/Stop bool 足以表达两种窗。
- 不强制 CUDA graph capture 必须发生在 warmup。
- 不把 profiler 报告缺失转成 `ModelPerfBackend::Finalize` 写 JSON 失败；报告合格性仍由编排层验收。

**复现与现场依据**

- 复现：当前 `EngineArgs.from_command_line()` 传 `--model-perf-config` 只会进入 unknown 列表；不设置 env 时 ModelPerf 不激活。
- 复现：当前配置即使写 `"profile_tool":"none","capture_stat_range":true`，C++ 仍会按 stat 发 Start/Stop。
- 复现：当前 `"profile_tool":"nsys","capture_stat_range":false` 没有 run 级 Start/Stop，executor wrapper 也不会使用 `cudaProfilerApi + stop`。
- 环境锚点：当前提交 `a0f5fdfc` 加工作区规范 diff；无需线上实例，静态调用链与无 GPU 单测即可稳定复现主要缺口。
- 现场材料：`python/ksana_llm/{arg_utils,nsys_executor_wrap}.py`、`csrc/{torch_op,supervisor,service,engine,batch_scheduler}/`、`tools/perf_agent/` 与规范 diff。
- 与已知模式：`ai_docs/modules.md` 将入口与调度编排归入 `scheduler`；其它知识文档没有 `profile_tool` / 标准 CLI 的既有方案。

**最终目标：使用框架原有 serving 命令加两个标准 CLI 参数即可完成 JSON-only 或 nsys ModelPerf；`profile_tool` 决定是否剖析，`capture_stat_range` 仅决定按 batch 多段还是整次 run 单段，并按规范写出确定的产物布局。**
