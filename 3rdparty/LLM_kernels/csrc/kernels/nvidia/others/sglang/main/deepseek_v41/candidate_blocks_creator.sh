#!/bin/bash
# Copyright 2026 Tencent Inc.  All rights reserved.

set -e

# Use only one GPU for compilation.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    export CUDA_VISIBLE_DEVICES=${devices[0]}
fi

DIR=$1
OUTPUT_DIR=$2

# Candidate-block configurations for the DSV4.1 indexer pre-filter.
#   group = candidate_block_size (model constant, baked into the cubin)
#   ld/li = logits / seq_lens dtypes (torch dtype names accepted by
#           generate_candidate_blocks.py; short tags f32/bf16/i32/i64 are
#           derived inside the generator for file naming only)
CONFIGS=(
    "8 float32 int32"
)

for cfg in "${CONFIGS[@]}"; do
    read -r GROUP LD LI <<< "$cfg"
    echo "Generating candidate_blocks kernels for group=${GROUP}, logits=${LD}, lens=${LI}..."
    python "${DIR}/generate_candidate_blocks.py" \
        --group "${GROUP}" \
        --logits-dtype "${LD}" \
        --lens-dtype "${LI}" \
        --output_dir "${OUTPUT_DIR}"
done

echo "Done. candidate_blocks kernel artifacts written to ${OUTPUT_DIR}"
