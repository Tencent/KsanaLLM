#!/bin/bash
# Launch KsanaLLM on the 8-layer truncated Qwen3.8-Flash-Next-FP8 checkpoint, TP=1.
#
# This is the KsanaLLM side of the layer-by-layer comparison against sglang.
# Both engines load the same truncated checkpoint
# (/data1/xingjinglu/models/Qwen3.8-Flash-Next-FP8-8L) and receive the same
# fixed prompt, so their activations can be compared directly. The sglang side
# is captured by ../../run_sglang/launch_qwen4exp_8l_tp1_dump.sh.
#
# KSANA_TRITON_KERNEL_PATH is required because this is an out-of-tree build:
# without it the GDN lazy cubin ensure step and the kernel wrapper resolve to
# two different kernel trees.
set -euo pipefail

SRC=/data1/xingjinglu/KsanaLLM-lxj
BUILD=/data1/xingjinglu/rdma_build
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-7796}
GPU=${GPU:-0}

cd "$SRC"
export PYTHONPATH=$BUILD/lib:${PYTHONPATH:-}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$BUILD/tbb_install/lib64:$BUILD/lib
export SELECT_ALL_REDUCE_BY_SIZE=1
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export CUDA_VISIBLE_DEVICES=$GPU
export MULTI_STREAM=0
# The block budget must satisfy
#   KLLM_MAX_DEVICE_BLOCKS >= ceil(max_token_len / block_token_num) + launch_block_threshold
# or the parser silently lowers max_step_token_num and the startup warmup blocks
# forever on the request it cannot admit. The config here uses max_token_len 1024,
# block_token_num 64 and launch_block_threshold 2, so 32 blocks is enough
# (16 + 2 = 18). Raising max_token_len to 2048 needs at least 34. See
# docs/ksana_env_guide.md, "KLLM_MAX_DEVICE_BLOCKS and the context length budget".
export KLLM_MAX_DEVICE_BLOCKS=32
export KSANA_TRITON_KERNEL_PATH=/data1/xingjinglu
SYS_LIBSTDCPP=$(g++ --print-file-name=libstdc++.so.6)
export LD_PRELOAD="$SYS_LIBSTDCPP${LD_PRELOAD:+:$LD_PRELOAD}"

exec python "$SRC/python/serving_server.py" \
  --config_file "$HERE/qwen4_exp_tp1_8l.yaml" \
  --port "$PORT" --host 127.0.0.1
