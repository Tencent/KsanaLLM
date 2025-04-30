#!/bin/bash
DIR=$1
OUTPUT_DIR=$2

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" --top_k 8 \
    --compute_type "FP16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "True" --top_k 1 \
    --compute_type "FP16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" --top_k 8 \
    --compute_type "BF16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "True" --top_k 1 \
    --compute_type "BF16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "False" --top_k 8 \
    --compute_type "FP16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "True" --top_k 1 \
    --compute_type "FP16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "False" --top_k 8 \
    --compute_type "BF16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 64 --BLOCK_SIZE_N 128 --BLOCK_SIZE_K 128 --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "True" --top_k 1 \
    --compute_type "BF16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 16 --BLOCK_SIZE_N 32 --BLOCK_SIZE_K 64 --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" --top_k 8 \
    --compute_type "FP16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune

python $DIR/fused_moe_gptq_int4_fp8_kernel.py \
    --BLOCK_SIZE_M 16 --BLOCK_SIZE_N 32 --BLOCK_SIZE_K 64 --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" --top_k 8 \
    --compute_type "BF16" \
    --group_size 128 \
    --m 32 --n 4096 --k 7168 --num_experts 256 \
    --output_dir $OUTPUT_DIR --tune