#!/bin/bash
# Copyright 2026 Tencent Inc. All rights reserved.
set -euo pipefail

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    export CUDA_VISIBLE_DEVICES=${devices[0]}
fi

DIR=$1
OUTPUT_DIR=$2

# P=2..6, ring=4-1+P. Buckets may contain any N in [2,P]; N=1 uses decode-update.
for P in {2..6}; do
    for ((N=2; N<=P; ++N)); do
        python "${DIR}/generate_kpool_write_tail.py" \
            --num-tokens "$N" --tail-size "$((3 + P))" --output_dir "$OUTPUT_DIR"
    done
done
