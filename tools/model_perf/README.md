# ModelPerf 使用说明

本目录是本仓对 [`docs/design/perf/model-perf-spec.md`](../../docs/design/perf/model-perf-spec.md) 的配置示例与辅助校验。激活必须**同时**满足 `ENABLE_MODEL_PERF=1` 与 `--model-perf-config`，缺一则走原 serving。没有独立入口脚本。

```text
export ENABLE_MODEL_PERF=1
python/serving_server.py [框架原有参数...] \
  --model-perf-config=<path> \
  --model-perf-output-dir=<dir>
```

## 前置

- runtime yaml 使用 event-driven scheduler（`scheduler_type: 1`）。
- 已编译；工作目录为 `${KSANA_BUILD_DIR:-<repo>/build}`，以便加载 `./lib`。入口配置引用的相对路径（含 `batch_config` 和 `input_token_file`）相对该入口 `model_perf_config.json` 所在目录解析。
- `profile_tool=nsys` 时 PATH 中要有 `nsys`，且必须给出 `--model-perf-output-dir`。
- `ENABLE_ACL` 路径下不会执行 `StartPerf()`，请在 GPU 环境使用。
- batch 里 `dp_id > 0` 时，yaml 的 `setting.global.attn_data_para_size` 须覆盖到对应 DP。
- 必须同时 `export ENABLE_MODEL_PERF=1` 并给出 `--model-perf-config`；只设其一不会进入 ModelPerf。`MODEL_PERF_CONFIG` 不能单独激活。

需要 `PYTHONPATH` 指向 `python/`、`LD_LIBRARY_PATH` 指向 `build/lib`（与普通 serving 相同）。

## 示例配置

可运行的 runtime / batch / 入口 JSON 在 [`demo/`](demo/README.md)（DeepSeek-V2-Lite TP2、V4 Flash TP4）。

```bash
cd ${GIT_PROJECT_REPO_ROOT}/build
export CUDA_VISIBLE_DEVICES=6,7
export PYTHONPATH=${GIT_PROJECT_REPO_ROOT}/python${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=${PWD}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ENABLE_MODEL_PERF=1

DEMO=../tools/model_perf/demo/dsv2_lite_tp2
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config.json \
  --model-perf-output-dir ../runs/dsv2_lite_tp2/json
```

## JSON-only（`profile_tool` 缺省或 `none`）

```json
{
  "batch_config": "batch_config.json",
  "output_file": "model_perf_result.json",
  "profile_tool": "none",
  "sync_ops": true
}
```

JSON-only 命令与上一节 demo 相同，入口文件用 `model_perf_config.json`。

成功路径（给出了 output dir）至少包含：

| 路径 | 内容 |
| --- | --- |
| `<output_dir>/model_perf_config.json` | 补齐默认字段后的入口配置快照 |
| `<output_dir>/input_tokens.json` | 实际执行 request 的 prefix/query token 快照 |
| `<output_dir>/model_perf_result.json` | 宏观计时 JSON（若 `output_file` 为相对路径） |

此时**不得**出现 nsys 报告，也不得要求 `cudaProfilerApi` 等待。未给出 `--model-perf-output-dir` 时，相对 `output_file` 相对 cwd，快照写到结果文件所在目录。

## nsys（`profile_tool=nsys`）

入口配置示例：

```json
{
  "batch_config": "batch_config.json",
  "output_file": "model_perf_result.json",
  "profile_tool": "nsys",
  "capture_stat_range": true,
  "sync_ops": false
}
```

```bash
cd ${GIT_PROJECT_REPO_ROOT}/build
export ENABLE_MODEL_PERF=1
DEMO=../tools/model_perf/demo/dsv2_lite_tp2
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config_nsys.json \
  --model-perf-output-dir ../runs/dsv2_lite_tp2/nsys
```

- `capture_stat_range=true`：每个已执行且 `stat_rounds>=1` 的 batch 一段（`repeat`）。skip / warmup-only 不占段。
- `capture_stat_range=false`：每个计算进程恰好一段，从第一个实际执行 batch 的第一轮（含 warmup）到最后一个实际执行 batch 的最后一轮（`stop`）。

报告只出现在 `<output_dir>/nsys/`。不要用 `nsys profile` 包整个 `serving_server.py`：每个 executor 由框架自己开独立 session。需要 NVTX 时再 `export ENABLE_PROFILE_EVENT=1`。

普通 serving（非 ModelPerf）全程 nsys：设 `ENABLE_PROFILE_EVENT=1` 与 `KSANA_NSYS_EXECUTOR_DIR`，**不要同时**设 `ENABLE_MODEL_PERF=1` 与 `--model-perf-config`，也不要设 `KSANA_MODEL_PERF_CAPTURE_STAT`，否则会空等 Start API。

## 失败语义

与规范一致：超 `max_step_tokens` 的 batch 写入 `skipped_batches`，不静默改形状。下列情况 serving 以非 0 退出：

- 缺 `batch_config`、非法 `profile_tool` / `output_level`
- `profile_tool=nsys` 但未给 `--model-perf-output-dir`
- `config_dir` 与 `output_dir` 相同，或 `config_dir` 位于 `output_dir` 内
- 调度器不支持本模式、OOM、写盘失败、空 batch / 全部 skip
- `warmup_rounds + stat_rounds == 0`

## 自定义 Profile 采集项

除内置 `attn` / `ffn` 外，可在模型 `LayerForward` 中 `ForwardProfileOpRegistry::Register` 并埋 `MODEL_PERF_OP_*`，结果进入 JSON 的 `ops`。关闭 ModelPerf 时 `current_forward_metrics == nullptr`，宏空展开。详见 `csrc/runtime/profile_metrics.h` 与 `profile_metrics_test.cpp`。

## 相关代码

- `csrc/batch_scheduler/event_driven_scheduler/model_perf/`
- `csrc/runtime/profile_metrics.{h,cpp}`
- `csrc/engine/inference_engine.cpp`（`InitModelPerfBackend` / `Start`）
- `python/ksana_llm/model_perf_args.py`、`nsys_executor_wrap.py`

## 单测

```bash
cd tools/model_perf && python3 -m unittest test_model_perf.py
```

覆盖 token 黄金向量（§3.4）、配置校验、标准 CLI argv、窗模式期望段数、产物路径解析、`demo/` 入口配置。`lib.py` 供单测复用，不是启动入口。
