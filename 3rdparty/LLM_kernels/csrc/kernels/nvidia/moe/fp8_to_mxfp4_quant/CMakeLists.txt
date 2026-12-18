# Copyright 2026 Tencent Inc.  All rights reserved.

add_library(llm_kernels_nvidia_kernel_fp8_to_mxfp4_quant STATIC fp8_to_mxfp4_quant.cu)
set_target_properties(llm_kernels_nvidia_kernel_fp8_to_mxfp4_quant PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17
  CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_link_libraries(llm_kernels_nvidia_kernel_fp8_to_mxfp4_quant PUBLIC -lcudart)
