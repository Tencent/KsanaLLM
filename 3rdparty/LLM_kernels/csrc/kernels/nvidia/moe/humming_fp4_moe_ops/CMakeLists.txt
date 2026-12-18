# Copyright 2026 Tencent Inc.  All rights reserved.

add_library(llm_kernels_nvidia_kernel_humming_fp4_moe_ops STATIC humming_fp4_moe_ops.cu)
set_target_properties(llm_kernels_nvidia_kernel_humming_fp4_moe_ops PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17)
target_link_libraries(llm_kernels_nvidia_kernel_humming_fp4_moe_ops PUBLIC -lcudart)
