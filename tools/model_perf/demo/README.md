# ModelPerf demo

可复现的 runtime yaml、`batch_config.json` 与入口 JSON。入口 JSON 中的 `batch_config` 和 `input_token_file` 路径按规范相对 **入口 JSON 所在目录** 解析，因此示例使用 `batch_config.json` 或 `input_tokens.txt`。

```bash
cd ${GIT_PROJECT_REPO_ROOT}/build
export CUDA_VISIBLE_DEVICES=6,7
export PYTHONPATH=${GIT_PROJECT_REPO_ROOT}/python${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=${PWD}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ENABLE_MODEL_PERF=1

DEMO=../tools/model_perf/demo/dsv2_lite_tp2

# JSON-only
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv2_lite_tp2/json

# nsys：每个有 stat 的 batch 一段（capture_stat_range=true）
python ../python/serving_server.py \
  --config_file $DEMO/runtime.yaml \
  --model-perf-config $DEMO/model_perf_config_nsys.json \
  --model-perf-output-dir ${GIT_PROJECT_REPO_ROOT}/runs/dsv2_lite_tp2/nsys
```

Agent 两趟协议尚未落地；本目录只提供 ModelPerf 示例配置。

## dsv2_lite_tp2

DeepSeek-V2-Lite、2 卡 TP、PP=1。详见该目录 `README.md`。

## dsv4_flash_tp4

DeepSeek V4 Flash、4 卡 TP。详见该目录 `README.md`。
