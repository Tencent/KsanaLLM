#!/bin/bash
# Kimi-K3 TP=2 冒烟启动脚本（复现用，见 kimi_k3_tp2.yaml 头部说明）。
# 与 launch_plain.sh 的差异：
#   - CUDA_VISIBLE_DEVICES=1,2 —— GPU0 常驻占用
#   - 不导出 SELECT_ALL_REDUCE_BY_SIZE —— 保留 custom all-reduce 路径
#   - 不导出 QSA_* —— 那是 Qwen4-Exp QSA attention 专属调试开关
# 用法：bash launch_kimi_k3_tp2.sh /abs/path/to/kimi_k3_tp2.yaml [port]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONFIG=${1:-$HERE/kimi_k3_tp2.yaml}
PORT=${2:-7796}

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/data1/xingjinglu/rdma_build/tbb_install/lib64:/data1/xingjinglu/rdma_build/lib
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export CUDA_VISIBLE_DEVICES=1,2
export MULTI_STREAM=0
export KLLM_MAX_DEVICE_BLOCKS=200
SYS_LIBSTDCPP=$(g++ --print-file-name=libstdc++.so.6)
export LD_PRELOAD="$SYS_LIBSTDCPP${LD_PRELOAD:+:$LD_PRELOAD}"

# Kimi-K3 的 tokenizer 是 tiktoken 的 blobfile 格式（tiktoken.model）。tiktoken 0.9.0
# 读本地文件要 blobfile 包，env-3.10 没装。read_file_cached 会先查 TIKTOKEN_CACHE_DIR
# 下 sha1(blobpath) 命名的缓存文件——把 tiktoken.model 预置进去即可绕过 blobfile，
# 不必改动 conda 环境。
MODEL_DIR=${KIMI_MODEL_DIR:-/data1/models/Kimi-k3-lattle-test-winmin}
TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-/tmp/kimi_repro/tiktoken_cache}
export TIKTOKEN_CACHE_DIR
mkdir -p "$TIKTOKEN_CACHE_DIR"
CACHE_KEY=$(python3 -c "import hashlib;print(hashlib.sha1(b'$MODEL_DIR/tiktoken.model').hexdigest())")
if [ ! -f "$TIKTOKEN_CACHE_DIR/$CACHE_KEY" ]; then
  cp "$MODEL_DIR/tiktoken.model" "$TIKTOKEN_CACHE_DIR/$CACHE_KEY"
fi

exec python /data1/xingjinglu/KsanaLLM-lxj/python/serving_server.py \
  --config_file "$CONFIG" \
  --port "$PORT" --host 0.0.0.0
