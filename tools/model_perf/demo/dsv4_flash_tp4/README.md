# DeepSeek V4 Flash TP4 PP1

示例配置。默认在 GPU `4,5,6,7` 上跑，模型见 `runtime.yaml`。

| 文件 | 作用 |
|------|------|
| `runtime.yaml` | 服务配置：`scheduler_type: 1`，`tensor_para_size: 4`，`max_step_tokens: 98304` |
| `batch_config.json` | `prefill_2req_dp0`（warmup/stat 各 3） |
| `model_perf_config.json` | JSON-only（`profile_tool=none`，`sync_ops=true`） |
| `model_perf_config_nsys.json` | nsys 分段窗（`profile_tool=nsys`，`capture_stat_range=true`，`sync_ops=false`） |

```bash
cd ${GIT_PROJECT_REPO_ROOT}/build
export CUDA_VISIBLE_DEVICES=4,5,6,7
export PYTHONPATH=${GIT_PROJECT_REPO_ROOT}/python${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=${PWD}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ENABLE_MODEL_PERF=1
DEMO=../tools/model_perf/demo/dsv4_flash_tp4

python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv4_flash_tp4/json
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config_nsys.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv4_flash_tp4/nsys
```
