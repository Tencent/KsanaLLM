#!/bin/bash
set -euo pipefail

SOURCE_DIR=$1
OUTPUT_DIR=$2
GPU_ARCH=${3:-gfx936}

if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra devices <<< "${HIP_VISIBLE_DEVICES}"
  export HIP_VISIBLE_DEVICES=${devices[0]}
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra devices <<< "${CUDA_VISIBLE_DEVICES}"
  export CUDA_VISIBLE_DEVICES=${devices[0]}
fi

mkdir -p "${OUTPUT_DIR}"
python "${SOURCE_DIR}/qwen_gdn_prefill.py" --output_dir "${OUTPUT_DIR}" --arch "${GPU_ARCH}"
