#!/bin/bash
# Copyright 2026 Tencent Inc.  All rights reserved.

# Use only one GPU for compilation.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    export CUDA_VISIBLE_DEVICES=${devices[0]}
fi

DIR=$1
OUTPUT_DIR=$2

# GLM-5.3-Flash DSA kpool assemble/scatter config.
#   pool_size (index_kpool) = 4
#   head_dim                 = 128  (INDEX_HEAD_DIM)
#   slots_per_page           = 64
#   tail_size                = index_kpool - 1 + decode_token_num_threshold
#                            = 4 - 1 + 1 = 4  (no MTP: 1-token decode step)
#                            = 4 - 1 + 2 = 5  (MTP step 1: 2-token verify step)
#                            = 4 - 1 + P, P=1..6 (MTP K=0..5)
#   preshuffle_tile          = 0    (CUDA; preshuffle is a HIP/ROCm-only layout)
# ROUND_SCALE is fixed to True inside the generator.
# HAS_WRITE_MASK is compiled in both 0 and 1 variants.
for TAIL_SIZE in {4..9}; do
    python "${DIR}/generate_kpool_assemble_scatter.py" \
        --pool-size 4 \
        --tail-size ${TAIL_SIZE} \
        --slots-per-page 64 \
        --head-dim 128 \
        --preshuffle-tile 0 \
        --output_dir "${OUTPUT_DIR}" || exit 1
done

echo "Done. kpool_assemble_scatter kernel artifacts written to ${OUTPUT_DIR}"
