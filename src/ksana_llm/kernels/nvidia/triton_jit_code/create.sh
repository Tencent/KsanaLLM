#!/bin/bash

DIR=$(dirname $(readlink -f $0))
output_dir="./triton_kernel_files"
mkdir -p $output_dir

# Mla Decode Atten
#   BF16
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 128 \
    --kv_group_num 128 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 64 \
    --kv_group_num 64 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 32 \
    --kv_group_num 32 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 16 \
    --kv_group_num 16 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 8 \
    --kv_group_num 8 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 4 \
    --kv_group_num 4 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 2 \
    --kv_group_num 2 \
    --input_type "BF16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 1 \
    --kv_group_num 1 \
    --input_type "BF16"

python $DIR/decode_softmax_reducev_fwd.py \
    --output_dir $output_dir \
    --input_type "BF16"

#   FP16
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 128 \
    --kv_group_num 128 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 64 \
    --kv_group_num 64 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 32 \
    --kv_group_num 32 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 16 \
    --kv_group_num 16 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 8 \
    --kv_group_num 8 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 4 \
    --kv_group_num 4 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 2 \
    --kv_group_num 2 \
    --input_type "FP16"
python $DIR/decode_grouped_att_m_fwd.py \
    --output_dir $output_dir \
    --q_head_num 1 \
    --kv_group_num 1 \
    --input_type "FP16"

python $DIR/decode_softmax_reducev_fwd.py \
    --output_dir $output_dir \
    --input_type "FP16"


# Fused MOE
#   BFP16
python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 64 \
    --BLOCK_SIZE_K 32 \
    --GROUP_SIZE_M 8 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 8 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False"

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 16 \
    --BLOCK_SIZE_N 32 \
    --BLOCK_SIZE_K 64 \
    --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 8 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --m 300

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 64 \
    --BLOCK_SIZE_K 32 \
    --GROUP_SIZE_M 8 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 6 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False"

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 16 \
    --BLOCK_SIZE_N 32 \
    --BLOCK_SIZE_K 64 \
    --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 6 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --m 300

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 64 \
    --BLOCK_SIZE_K 32 \
    --GROUP_SIZE_M 8 \
    --MUL_ROUTED_WEIGHT "True" \
    --top_k 1 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --n 2048

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 16 \
    --BLOCK_SIZE_N 32 \
    --BLOCK_SIZE_K 64 \
    --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "True" \
    --top_k 1 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --m 300

#   FP16
python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 64 \
    --BLOCK_SIZE_K 32 \
    --GROUP_SIZE_M 8 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 8 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False"

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 16 \
    --BLOCK_SIZE_N 32 \
    --BLOCK_SIZE_K 64 \
    --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 8 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --m 300

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 64 \
    --BLOCK_SIZE_K 32 \
    --GROUP_SIZE_M 8 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 6 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False"

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 16 \
    --BLOCK_SIZE_N 32 \
    --BLOCK_SIZE_K 64 \
    --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 6 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --m 300

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 64 \
    --BLOCK_SIZE_K 32 \
    --GROUP_SIZE_M 8 \
    --MUL_ROUTED_WEIGHT "True" \
    --top_k 1 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --n 2048

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 0 \
    --group_k 0 \
    --BLOCK_SIZE_M 16 \
    --BLOCK_SIZE_N 32 \
    --BLOCK_SIZE_K 64 \
    --GROUP_SIZE_M 1 \
    --MUL_ROUTED_WEIGHT "True" \
    --top_k 1 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "False" \
    --use_int8_w8a16 "False" \
    --m 300

#   FP8-BFP16
python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 128 \
    --group_k 128 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 128 \
    --BLOCK_SIZE_K 128 \
    --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 8 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "True" \
    --use_int8_w8a16 "False"

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 128 \
    --group_k 128 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 128 \
    --BLOCK_SIZE_K 128 \
    --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 6 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "True" \
    --use_int8_w8a16 "False"

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 128 \
    --group_k 128 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 128 \
    --BLOCK_SIZE_K 128 \
    --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "True" \
    --top_k 1 \
    --compute_type "BF16" \
    --use_fp8_w8a8 "True" \
    --use_int8_w8a16 "False"

#   FP8-FP16
python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 128 \
    --group_k 128 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 128 \
    --BLOCK_SIZE_K 128 \
    --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 8 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "True" \
    --use_int8_w8a16 "False" 

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 128 \
    --group_k 128 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 128 \
    --BLOCK_SIZE_K 128 \
    --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "False" \
    --top_k 6 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "True" \
    --use_int8_w8a16 "False" 

python $DIR/triton_fused_moe.py \
    --output_dir $output_dir \
    --group_n 128 \
    --group_k 128 \
    --BLOCK_SIZE_M 64 \
    --BLOCK_SIZE_N 128 \
    --BLOCK_SIZE_K 128 \
    --GROUP_SIZE_M 32 \
    --MUL_ROUTED_WEIGHT "True" \
    --top_k 1 \
    --compute_type "FP16" \
    --use_fp8_w8a8 "True" \
    --use_int8_w8a16 "False"
# end Fused MOE

# Per Token Group Quant FP8
python $DIR/triton_per_token_group_quant_fp8.py \
    --output_dir $output_dir \
    --compute_type "FP16" \
    --group_size 128 \
    --colmajor "True"

python $DIR/triton_per_token_group_quant_fp8.py \
    --output_dir $output_dir \
    --compute_type "FP16" \
    --group_size 128 \
    --colmajor "False"

python $DIR/triton_per_token_group_quant_fp8.py \
    --output_dir $output_dir \
    --compute_type "BF16" \
    --group_size 128 \
    --colmajor "True"

python $DIR/triton_per_token_group_quant_fp8.py \
    --output_dir $output_dir \
    --compute_type "BF16" \
    --group_size 128 \
    --colmajor "False"
# end Per Token Group Quant FP8

echo "All triton kernel has been generated in "$output_dir
