#!/bin/bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/data1/xingjinglu/rdma_build/tbb_install/lib64:/data1/xingjinglu/rdma_build/lib
export SELECT_ALL_REDUCE_BY_SIZE=1 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export QSA_DEBUG_SYNC=1 CUDA_LAUNCH_BLOCKING=1 QSA_DECODE_FA2=1
export CUDA_VISIBLE_DEVICES=0,1 MULTI_STREAM=0 KLLM_MAX_DEVICE_BLOCKS=200
SYS_LIBSTDCPP=$(g++ --print-file-name=libstdc++.so.6)
export LD_PRELOAD="$SYS_LIBSTDCPP${LD_PRELOAD:+:$LD_PRELOAD}"
exec python /data1/xingjinglu/KsanaLLM-lxj/python/serving_server.py \
  --config_file /root/.claude/jobs/81fb04aa/tmp/qwen4_exp_tp2.yaml \
  --port 7795 --host 0.0.0.0
