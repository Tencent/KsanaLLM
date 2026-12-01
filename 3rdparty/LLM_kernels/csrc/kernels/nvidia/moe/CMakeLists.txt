# Copyright 2025 Tencent Inc.  All rights reserved.

add_subdirectory(cutlass_moe)
add_subdirectory(expert_map)
add_subdirectory(fp8_to_mxfp4_quant)
add_subdirectory(humming_wfp4afp8_decode_moe)
if(HAS_SM120 OR HAS_SM120A)
  add_subdirectory(humming_fp4_moe_ops)
endif()
add_subdirectory(moe_wna16)
add_subdirectory(fused_moe_gptq_int4_fp8_kernel)
# hpc-ops FP8 fused MoE. Built unconditionally: the target pins its own
# CUDA_ARCHITECTURES to 90a rather than relying on the SM guard below.
add_subdirectory(hpc_moe)
# For Triton/TileLang kernels,
# generation can be omitted for lower SM architectures.
if(HAS_SM90 OR HAS_SM90A OR HAS_SM120 OR HAS_SM120A)
  add_subdirectory(fused_moe)
  add_subdirectory(fused_batched_moe)
endif()
if(HAS_SM90 OR HAS_SM90A OR HAS_SM120 OR HAS_SM120A)
  add_subdirectory(humming_triton_moe_fused_mul_sum)
endif()
if(HAS_SM90 OR HAS_SM90A OR HAS_SM120 OR HAS_SM120A)
  add_subdirectory(humming_triton_fp8_quant)
  if(HAS_SM120 OR HAS_SM120A)
    add_subdirectory(humming_triton_fp4_quant)
  endif()
endif()
if(HAS_SM90 OR HAS_SM90A)
  add_subdirectory(fused_moe_kernel_gptq_awq)
  add_subdirectory(fused_moe_wfp4afp8)
  add_subdirectory(qwen4_exp_hc_mix)
endif()
