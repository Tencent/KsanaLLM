# perf_agent demo

T08 手工 Run M / Run N。当前默认 **DeepSeek-V2-Lite、2 卡 TP、PP=1**（GPU 6,7）。

## dsv2_lite_tp2

| 文件 | 作用 |
|------|------|
| `runtime.yaml` | 服务配置：拷自 `DSTest_DeepSeek-V2_DeviceNum_2`，`scheduler_type: 1`，模型 `/data1/models/DeepSeek-V2-Lite-Chat-17868` |
| `batch_config.json` | 两个 batch：`prefill_2req_512`（warmup/stat 各 2）与 `prefill_1req_256`（warmup/stat 各 2），用于验证 nsys `repeat` 排除每段 warmup |
| `run.sh` | 从 `build/` 调 `orchestrate.py` |

```bash
cd ${GIT_PROJECT_REPO_ROOT}/build
export CUDA_VISIBLE_DEVICES=6,7
../tools/perf_agent/demo/dsv2_lite_tp2/run.sh run-m
../tools/perf_agent/demo/dsv2_lite_tp2/run.sh run-n
```

产物：`${GIT_PROJECT_REPO_ROOT}/runs/t08_dsv2_lite_tp2/{run-m,run-n}`。这是 **用法 A（ModelPerf Run N）**：`KSANA_MODEL_PERF_CAPTURE_STAT` + nsys `--capture-range-end=repeat`，每个 batch 只采 stat、跳过 warmup。普通 serving 的全程 nsys（用法 B）见 `examples/model_perf/README.md`。编排器校验 `rank{N}.sqlite` 或 nsys repeat 的 `rank{N}.{k}.sqlite`。

## dsv4_flash_tp4

DeepSeek V4 Flash、4 卡 TP，用法见该目录 `run.sh`（默认 `CUDA_VISIBLE_DEVICES=4,5,6,7`）。
