# DeepSeek-V2-Lite TP2 PP1

示例配置。默认在 GPU `6,7` 上跑，模型 `/data1/models/DeepSeek-V2-Lite-Chat-17868`。

| 文件 | 作用 |
|------|------|
| `runtime.yaml` | 服务配置：`scheduler_type: 1`，`tensor_para_size: 2`，`max_step_tokens: 4096` |
| `batch_config.json` | 两个 batch：`prefill_2req_512` 与 `prefill_1req_256`（warmup/stat 各 2），用于验证 nsys `repeat` 排除每段 warmup |
| `model_perf_config.json` | JSON-only（`profile_tool=none`，`sync_ops=true`） |
| `model_perf_config_tensor_save.json` | prefix 实算 + 第 1 个 query 轮 tensor save（`txt`，`profile_tool=none`，`sync_ops=true`） |
| `model_perf_config_tensor_save_file.json` | 使用 `input_tokens.txt` 的 file-input tensor save demo |
| `model_perf_config_nsys.json` | nsys 分段窗（`profile_tool=nsys`，`capture_stat_range=true`，`sync_ops=false`） |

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
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv2_lite_tp2/json
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config_tensor_save.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv2_lite_tp2/tensorsave
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config_tensor_save_file.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv2_lite_tp2/tensorsave_file
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config_nsys.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv2_lite_tp2/nsys
```
