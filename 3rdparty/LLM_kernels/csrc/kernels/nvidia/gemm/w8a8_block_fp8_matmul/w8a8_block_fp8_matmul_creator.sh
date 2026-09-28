#!/bin/bash
# Copyright 2026 Tencent Inc. All rights reserved.

# Use only one GPU for compilation & tuning.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    export CUDA_VISIBLE_DEVICES=${devices[0]}
fi

DIR=$1
OUTPUT_DIR=$2

# One row per kernel variant family; empty compute_type / needs_masking means
# "generate both" (BF16+FP16 / unmasked+masked). BLOCK_SIZE_K empty means
# group_k (one k-tile per scale group, required by the runtime KLLM_CHECK).
# Tile sizes must stay in sync with the hardcoded constants in
# csrc/kernels/nvidia/triton_wrapper.cpp (InvokeW8a8BlockFp8Matmul); tune only
# picks num_warps/num_stages, which live in the .json, not the file name.
#
#   0 group_n
#   1 group_k
#   2 compute_type    ('' = BF16+FP16)
#   3 needs_masking   ('' = False+True)
#   4 BLOCK_SIZE_M
#   5 BLOCK_SIZE_N
#   6 BLOCK_SIZE_K    ('' = group_k)
#   7 GROUP_SIZE_M
#   8 num_warps       (baseline when tuning)
#   9 num_stages      (baseline when tuning)
#  10 tune
#  0   1   2  3  4   5    6  7   8  9  10
PARAM_LIST=(
  "32, 32,  ,  , 64, 128,  , 32, 4, 3, --tune,"
)

for param in "${PARAM_LIST[@]}"; do
  IFS=',' read -ra param_arr <<< "${param// /}"
  cmd="python $DIR/w8a8_block_fp8_matmul.py --output_dir $OUTPUT_DIR"
  [[ -n ${param_arr[0]} ]]  && cmd+=" --group_n ${param_arr[0]}"
  [[ -n ${param_arr[1]} ]]  && cmd+=" --group_k ${param_arr[1]}"
  [[ -n ${param_arr[2]} ]]  && cmd+=" --compute_type ${param_arr[2]}"
  [[ -n ${param_arr[3]} ]]  && cmd+=" --needs_masking ${param_arr[3]}"
  [[ -n ${param_arr[4]} ]]  && cmd+=" --BLOCK_SIZE_M ${param_arr[4]}"
  [[ -n ${param_arr[5]} ]]  && cmd+=" --BLOCK_SIZE_N ${param_arr[5]}"
  [[ -n ${param_arr[6]} ]]  && cmd+=" --BLOCK_SIZE_K ${param_arr[6]}"
  [[ -n ${param_arr[7]} ]]  && cmd+=" --GROUP_SIZE_M ${param_arr[7]}"
  [[ -n ${param_arr[8]} ]]  && cmd+=" --num_warps ${param_arr[8]}"
  [[ -n ${param_arr[9]} ]]  && cmd+=" --num_stages ${param_arr[9]}"
  [[ -n ${param_arr[10]} ]] && cmd+=" --tune"
  echo "$cmd"
  eval $cmd
done
